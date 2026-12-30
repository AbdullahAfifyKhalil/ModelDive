//! Time machine over a training run and Franken-models (a file each), and the Sound of a model,
//! whose work is in `analysis::sonify`.

use std::sync::Arc;

use modeldive_analysis::sonify;
use modeldive_core::{obj, Json, Source};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::components::stagecraft;
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

#[path = "timemachine.rs"]
mod timemachine;
pub use timemachine::TimeMachine;

#[path = "frankenmodel.rs"]
mod frankenmodel;
pub use frankenmodel::Franken;

// ---------------------------------------------------------------------------------------------
// Sound of a model

enum SoundEvent {
    Scored(usize, usize),
    Done(Arc<sonify::Piece>),
    Failed(String),
}

#[derive(Default)]
pub struct Sound {
    stream: Option<Stream<SoundEvent>>,
    piece: Option<Arc<sonify::Piece>>,
    scored: (usize, usize),
    player: Option<std::process::Child>,
    playing: Option<std::time::Instant>,
    save: String,
    saved: Option<String>,
    error: Option<String>,
}

impl Sound {
    fn make(&mut self, ctx: &Ctx) -> bool {
        let Some(m) = &ctx.model else { return false };
        if self.stream.is_some() {
            return false;
        }
        let src: Arc<dyn Source> = m.source.clone();
        self.piece = None;
        self.error = None;
        self.stream = Some(
            Stream::spawn(move |send, _p| {
                let progress = modeldive_analysis::Progress::new();
                let r = sonify::piece(&*src, &progress, &mut |i, n| {
                    if i % 4 == 0 || i == n {
                        send(SoundEvent::Scored(i, n));
                    }
                });
                send(match r {
                    Ok(p) => SoundEvent::Done(Arc::new(p)),
                    Err(e) => SoundEvent::Failed(e.to_string()),
                });
            })
            .named(&tr("Sound of the model")),
        );
        true
    }
    fn pump(&mut self) {
        if let Some(s) = self.stream.as_mut() {
            let open = s.pump();
            for e in s.items.drain(..) {
                match e {
                    SoundEvent::Scored(i, n) => self.scored = (i, n),
                    SoundEvent::Done(p) => self.piece = Some(p),
                    SoundEvent::Failed(e) => self.error = Some(e),
                }
            }
            if !open {
                self.stream = None;
            }
        }
        if let (Some(at), Some(p)) = (self.playing, &self.piece) {
            if at.elapsed().as_secs_f64() > p.seconds() + 0.2 {
                self.stop();
            }
        }
    }
    fn stop(&mut self) {
        if let Some(mut c) = self.player.take() {
            let _ = c.kill();
        }
        self.playing = None;
    }
    fn play(&mut self) -> bool {
        if self.playing.is_some() {
            self.stop();
            return false;
        }
        let Some(p) = &self.piece else { return false };
        let path = crate::settings::dir().join("model-sound.wav");
        let _ = std::fs::create_dir_all(crate::settings::dir());
        if std::fs::write(&path, sonify::wav(&p.samples)).is_err() {
            return false;
        }
        self.player = crate::voice::player(&path).and_then(|mut c| c.spawn().ok());
        self.playing = Some(std::time::Instant::now());
        true
    }
    fn write(&mut self, path: &str) -> Result<(), String> {
        let p = self.piece.as_ref().ok_or("make the sound first")?;
        std::fs::write(path, sonify::wav(&p.samples)).map_err(|e| e.to_string())?;
        self.saved = Some(path.to_string());
        Ok(())
    }
}

impl View for Sound {
    fn name(&self) -> &'static str {
        mark("Sound of the model")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Hear the weights: every tensor a note — spread sets the pitch, heavy tails the brightness, size the loudness")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        self.stop();
        *self = Sound::default();
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.piece {
            Some(p) => format!("Sound of the model: {} notes (one per tensor), {:.1} s at {} Hz{}.", p.notes.len(), p.seconds(), sonify::RATE, if self.playing.is_some() { ", playing" } else { "" }),
            None => "Sound of the model: not made yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! { "piece" => self.piece.as_ref().map(|p| p.to_json(32)), "playing" => self.playing.is_some(), "saved" => self.saved.clone(), "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("make", mark("Make the model's sound"), "Turn the open model's weights into sound: one note per tensor in file order; pitch from the tensor's spread (ranked, A-minor pentatonic over three octaves from 220 Hz), brightness from heavy tails (kurtosis), loudness from size. Deterministic; reads 256 values per tensor.").long(),
            A::new("play", mark("Play or stop the sound"), "Play the model's sound through the speakers, or stop it if playing."),
            A::new("save", mark("Save the sound as WAV"), "Write the sound as a 16-bit mono WAV file at 22,050 Hz.").path("path", "Where to write the .wav file.").req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "make" => Some(if self.make(ctx) { "making the sound".into() } else { "no model is open, or work is running".into() }),
            "play" => Some(if self.piece.is_none() { "make the sound first".into() } else if self.play() { "playing".into() } else { "stopped".into() }),
            "save" => {
                let p = args.get("path").and_then(Json::as_str).unwrap_or_default().to_string();
                Some(match self.write(&p) {
                    Ok(()) => format!("saved {p}"),
                    Err(e) => e,
                })
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let r = super::header(ui, r, &tr("Sound of the model"), &tr("Every tensor becomes one note, in the order the file stores them. Wide tensors sound high, tensors with heavy tails sound brassy, big tensors sound loud. Two copies of one model sound the same; a fine-tune keeps the tune."));
        if ctx.model.is_none() {
            super::empty(ui, r, &tr("No model open"), &tr("Open a model to hear it."));
            return;
        }
        if self.piece.is_none() && self.stream.is_none() && self.error.is_none() {
            self.make(ctx);
        }
        self.pump();
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        ui.state.animating |= running || self.playing.is_some();
        let mut y = r.y;
        let label = if self.playing.is_some() { tr("Stop") } else { tr("Play") };
        if ui.button_enabled(ui.at(r, 0.0, 110.0, y, 30.0), &label, ButtonKind::Primary, self.piece.is_some()) {
            self.play();
        }
        let fw = (r.w - 260.0).clamp(140.0, 460.0);
        ui.text_field(id("snd-save"), ui.at(r, 122.0, fw, y, 30.0), &mut self.save, &tr("Save as… (path ending in .wav)"));
        if ui.button_enabled(ui.at(r, 132.0 + fw, 110.0, y, 30.0), &tr("Save WAV"), ButtonKind::Normal, self.piece.is_some() && !self.save.trim().is_empty()) {
            let p = self.save.trim().to_string();
            if let Err(e) = self.write(&p) {
                self.error = Some(e);
            }
        }
        y += 40.0;
        let p = self.piece.clone();
        if let Some(e) = &self.error {
            ui.label(ui.at(r, 0.0, r.w, y - 4.0, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, t.critical);
            y += 24.0;
        }
        if let Some(s) = &self.saved {
            ui.label(ui.at(r, 0.0, r.w, y, 18.0), &trf("Saved {}", &[s]), 12.0, Font::Regular, t.good);
            y += 22.0;
        }
        if running {
            ui.progress(ui.at(r, 0.0, 200.0, y + 6.0, 6.0), self.scored.0 as f32 / self.scored.1.max(1) as f32);
            ui.label(ui.at(r, 210.0, r.w - 210.0, y, 18.0), &trf("Listening to tensor {} of {}", &[&self.scored.0, &self.scored.1]), 11.5, Font::Regular, t.muted);
            y += 24.0;
        }
        let Some(p) = p else { return };
        // The score is the picture: time runs along it, pitch goes up, and the tune is the line
        // through the notes. While it plays, the notes heard light up and the one sounding rings.
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y).max(140.0));
        stagecraft::ground(ui, stage);
        let (low, high) = p.notes.iter().fold((f64::MAX, 0.0f64), |a, n| (a.0.min(n.hz), a.1.max(n.hz)));
        stagecraft::chips(ui, stage, 10.0, &[
            (format!("{} {}", tr("Notes"), p.notes.len()), Some(t.series), tr("The score, tensor by tensor")),
            (format!("{} {:.1} s", tr("Length"), p.seconds()), None, String::new()),
            (format!("{low:.0}–{high:.0} Hz"), None, format!("{} · {}", tr("Lowest note"), tr("Highest note"))),
        ]);
        let roll = stage.pad(16.0, 48.0, 16.0, 64.0);
        let end = p.notes.last().map_or(1.0, |n| n.start + n.seconds).max(1e-6);
        let now = self.playing.map(|a| a.elapsed().as_secs_f64());
        let (lo, hi) = (sonify::pitch(0).ln(), sonify::pitch(14).ln());
        let mirror = ui.state.rtl;
        for k in 0..=14 {
            let yy = roll.bottom() - ((sonify::pitch(k).ln() - lo) / (hi - lo)) as f32 * (roll.h - 10.0) - 5.0;
            ui.canvas.line(roll.x, yy, roll.right(), yy, 1.0, t.grid.with_alpha(if k % 7 == 0 { 0.9 } else { 0.4 }));
        }
        let place = |n: &sonify::Note| {
            let x0 = (n.start / end) as f32 * roll.w;
            let w = ((n.seconds / end) as f32 * roll.w).max(1.0);
            let x = if mirror { roll.right() - x0 - w } else { roll.x + x0 };
            (x, roll.bottom() - ((n.hz.ln() - lo) / (hi - lo)) as f32 * (roll.h - 10.0) - 5.0, w)
        };
        let tune: Vec<(f32, f32)> = p.notes.iter().map(|n| { let (x, yy, w) = place(n); (x + w / 2.0, yy) }).collect();
        if tune.len() > 1 && tune.len() <= 400 {
            ui.canvas.polyline(&tune, 1.2, t.series.with_alpha(0.28));
        }
        let mut hovered = None;
        for (i, n) in p.notes.iter().enumerate() {
            let (x, yy, w) = place(n);
            let on = now.is_some_and(|s| s >= n.start && s < n.start + n.seconds);
            let heard = now.is_none_or(|s| s >= n.start);
            let c = t.series_strong.mix(t.warning, n.bright as f32);
            let c = if on { t.critical } else { t.track.mix(c, (0.4 + 0.6 * n.loud as f32) * if heard { 1.0 } else { 0.45 }) };
            let tall = 6.0 + 6.0 * n.loud as f32;
            let cell = Rect::new(x, yy - tall / 2.0, (w - 1.0).max(1.0), tall);
            ui.canvas.fill_round_rect(cell, (tall / 2.0).min(cell.w / 2.0), c);
            if on {
                let u = now.map_or(0.0, |s| ((s - n.start) / n.seconds.max(1e-6)) as f32);
                ui.canvas.stroke_circle(x + w / 2.0, yy, 8.0 + 14.0 * u, 1.6, t.critical.with_alpha(0.7 * (1.0 - u)));
            }
            if ui.hover(Rect::new(x, roll.y, w, roll.h)) {
                hovered = Some(i);
                ui.canvas.stroke_round_rect(Rect::new(cell.x - 2.0, cell.y - 2.0, cell.w + 4.0, cell.h + 4.0), 5.0, 1.4, t.ink);
            }
        }
        if let Some(s) = now {
            let x0 = (s / end).min(1.0) as f32 * roll.w;
            let x = if mirror { roll.right() - x0 } else { roll.x + x0 };
            ui.canvas.fill_rect(Rect::new(x, roll.y, 2.0, roll.h), t.critical.with_alpha(0.8));
        }
        let full = tr("Point at a note to see its tensor. Colour: blue for smooth tensors, amber for heavy-tailed ones.");
        match hovered {
            Some(i) => {
                let n = &p.notes[i];
                let say = trf("{} · {} Hz · brightness {} · loudness {}", &[&n.tensor, &format!("{:.0}", n.hz), &format!("{:.2}", n.bright), &format!("{:.2}", n.loud)]);
                stagecraft::caption(ui, stage, &say, &say, 8.0);
            }
            None => {
                stagecraft::caption(ui, stage, &stagecraft::one_sentence(&full), &full, 8.0);
            }
        }
    }
}

impl Drop for Sound {
    fn drop(&mut self) {
        self.stop();
    }
}
