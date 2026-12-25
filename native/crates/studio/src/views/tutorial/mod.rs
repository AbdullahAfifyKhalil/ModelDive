//! Tutorial: an animated course about the model that is open, written from its own numbers.
//!
//! The lessons depend on the kind of model: a language model gets tokens, embeddings, attention,
//! heads, the feed-forward block (or its experts), the residual stream, positions, the output head
//! and, when its weights are quantised, quantisation; translation, speech and vision models get
//! their encoder–decoder, spectrogram and patch lessons; general networks get convolution and
//! pooling, recurrence and gates, layers and activations, or the bottleneck.
//!
//! Each lesson is a sequence of scenes: a motion graphic on the dark stage and a sentence of
//! narration that quotes the model's real sizes. Glossary words in the narration are underlined
//! and explain themselves on hover. The narration can be read aloud (see `voice`).
//!
//! For snapshots: MODELDIVE_LESSON (number or title), MODELDIVE_SCENE (number) and MODELDIVE_T
//! (seconds into the scene) freeze any moment; MODELDIVE_TERM opens a term's card;
//! MODELDIVE_TUTORIAL_PAGE=glossary shows the glossary.

use crate::lang::{mark, tr, tr_dyn, trf};
use std::collections::HashMap;

use modeldive_analysis::anatomy;
use modeldive_core::Json;
use modeldive_engine::graph::Family;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{self, arrow, ease, hash01, looped, phase, pulse, wave, Ease, Path};
use modeldive_ui::{id, Cursor, Font, Ui};

use super::{header, working, View};
use crate::glossary::{self, c, white, Anim, BG, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, TEAL};
use crate::util;
use crate::voice::{self, How, Speaker, State};
use crate::{Ctx, ModelKind, Runner};
use super::tutorial_data::{self as data, Measured};
use super::tutorial_seq as data_seq;
use super::tutorial_seq_draw as seq_draw;
use std::sync::Arc;

const SPEEDS: [(&str, f32); 4] = [("0.5×", 0.5), ("1×", 1.0), ("1.5×", 1.5), ("2×", 2.0)];


mod check;
mod facts;
mod scenes;
#[cfg(test)]
mod tests;

pub use facts::*;
pub(crate) use scenes::numeric;
use scenes::*;

#[derive(Default, PartialEq, Clone, Copy)]
enum Page {
    #[default]
    Course,
    Glossary,
}

pub struct Tutorial {
    page: Page,
    built: Option<(String, Facts, Vec<Lesson>)>,
    waiting: bool,
    lesson: usize,
    scene: usize,
    t: f32,
    playing: bool,
    speed: usize,
    narrate: bool,
    voice: usize,
    speaker: Speaker,
    spoken: Option<(usize, usize)>,
    finished_at: Option<f32>,
    last_time: f64,
    env_done: bool,
    forced_term: Option<&'static str>,
    hover: Option<(Rect, &'static str)>,
    lines: HashMap<String, Vec<(std::ops::Range<usize>, &'static str)>>,
    search: String,
    selected: usize,
    selected_explicit: bool,
    scrub: bool,
    /// Real numbers for the scenes: the background run, its result, and why there is none.
    measure: Option<(String, crate::jobs::Job<Measured>)>,
    measured: Option<Arc<Measured>>,
    measure_why: Option<String>,
    measured_key: Option<String>,
    /// The answer picked in this lesson's question, and a lesson of "Start here" asked for.
    answer: Option<usize>,
    learn: Option<&'static str>,
}

impl Default for Tutorial {
    fn default() -> Self {
        Tutorial { page: Page::Course, built: None, waiting: false, lesson: 0, scene: 0, t: 0.0, playing: true, speed: 1, narrate: false, voice: 0, speaker: Speaker::default(), spoken: None, finished_at: None, last_time: 0.0, env_done: false, forced_term: None, hover: None, lines: HashMap::new(), search: String::new(), selected: 0, selected_explicit: false, scrub: false, measure: None, measured: None, measure_why: None, measured_key: None, answer: None, learn: None }
    }
}

impl Tutorial {
    fn lessons(&self) -> &[Lesson] {
        self.built.as_ref().map(|b| &b.2[..]).unwrap_or(&[])
    }

    fn current(&self) -> Option<&Scene> {
        self.lessons().get(self.lesson).and_then(|l| l.scenes.get(self.scene))
    }

    fn go(&mut self, lesson: usize, scene: usize) {
        if lesson != self.lesson || scene == 0 {
            self.answer = None;
        }
        self.lesson = lesson;
        self.scene = scene;
        self.t = 0.0;
        self.finished_at = None;
        if self.spoken != Some((lesson, scene)) {
            self.speaker.stop();
            self.spoken = None;
        }
    }

    fn next(&mut self) -> bool {
        let Some(l) = self.lessons().get(self.lesson) else { return false };
        if self.scene + 1 < l.scenes.len() {
            self.go(self.lesson, self.scene + 1);
            true
        } else if self.lesson + 1 < self.lessons().len() {
            self.go(self.lesson + 1, 0);
            true
        } else {
            false
        }
    }

    fn prev(&mut self) {
        if self.t > 1.5 {
            self.go(self.lesson, self.scene);
        } else if self.scene > 0 {
            self.go(self.lesson, self.scene - 1);
        } else if self.lesson > 0 {
            let s = self.lessons()[self.lesson - 1].scenes.len().saturating_sub(1);
            self.go(self.lesson - 1, s);
        }
    }

    /// The voices on offer: the service's when it can speak, then the system's.
    fn voices(&self, ctx: &Ctx) -> (Vec<String>, bool) {
        let p = ctx.settings.provider();
        let api = p.kind == crate::settings::ApiKind::OpenAi && !p.key(&ctx.settings).is_empty();
        let mut out = vec![tr("System voice")];
        out.extend(voice::system_voices().into_iter().map(|(n, _)| n));
        if api {
            out.extend(voice::API_VOICES.iter().map(|v| format!("{v} · {}", p.name)));
        }
        (out, api)
    }

    fn how(&self, ctx: &Ctx) -> (How, How) {
        let rate = SPEEDS[self.speed].1;
        let system_list = voice::system_voices();
        let system = |i: usize| How::System { voice: if i == 0 { None } else { system_list.get(i - 1).map(|v| v.0.clone()) }, rate };
        let first_api = 1 + system_list.len();
        if self.voice >= first_api {
            let p = ctx.settings.provider();
            let key = p.key(&ctx.settings);
            if let Some(v) = voice::API_VOICES.get(self.voice - first_api) {
                if p.kind == crate::settings::ApiKind::OpenAi && !key.is_empty() {
                    return (How::Api { base: p.base_url.clone(), key, voice: v.to_string() }, system(0));
                }
            }
        }
        (system(self.voice.min(system_list.len())), system(0))
    }

    fn apply_env(&mut self) {
        if self.env_done || self.built.is_none() || self.waiting {
            return;
        }
        self.env_done = true;
        if let Ok(v) = std::env::var("MODELDIVE_LESSON") {
            let found = v.parse::<usize>().ok().map(|i| i.saturating_sub(1)).or_else(|| self.lessons().iter().position(|l| l.title.eq_ignore_ascii_case(&v) || tr_dyn(l.title).eq_ignore_ascii_case(&v)));
            if let Some(i) = found {
                self.lesson = i.min(self.lessons().len().saturating_sub(1));
            }
        }
        if let Some(s) = std::env::var("MODELDIVE_SCENE").ok().and_then(|v| v.parse::<usize>().ok()) {
            let max = self.lessons().get(self.lesson).map_or(1, |l| l.scenes.len());
            self.scene = s.saturating_sub(1).min(max - 1);
        }
        if let Some(t) = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.t = t;
            self.playing = false;
        }
        if let Ok(id) = std::env::var("MODELDIVE_TERM") {
            if let Some(i) = glossary::TERMS.iter().position(|t| t.id == id) {
                self.forced_term = Some(glossary::TERMS[i].id);
                self.selected = i;
                self.selected_explicit = true;
            }
        }
        if std::env::var("MODELDIVE_TUTORIAL_PAGE").is_ok_and(|v| v == "glossary") {
            self.page = Page::Glossary;
        }
    }

    /// Advance the clock, the voice, and the scene.
    fn tick(&mut self, ui: &mut Ui, ctx: &Ctx) {
        let now = ui.input.time;
        let gap = now - self.last_time;
        // Coming back to the view after a while: speak the scene again from its start.
        if self.last_time > 0.0 && gap > 1.0 {
            self.spoken = None;
            self.finished_at = None;
        }
        let dt = if self.last_time > 0.0 { gap.clamp(0.0, 0.1) as f32 } else { 0.0 };
        self.last_time = now;
        self.speaker.beat();
        let state = self.speaker.poll();
        if !self.playing || ui.state.reduced_motion {
            return;
        }
        let Some((text, asks)) = self.current().map(|s| (s.text.clone(), s.pic == Pic::Check)) else { return };
        // A question waits for its answer.
        let waits = asks && self.answer.is_none();
        if !(waits && self.t > duration(&text) && !matches!(state, State::Speaking)) {
            ui.state.animating = true;
        }
        self.t += dt * SPEEDS[self.speed].1;
        if self.narrate {
            if self.spoken != Some((self.lesson, self.scene)) {
                let (how, fallback) = self.how(ctx);
                self.speaker.speak(&text, &how, fallback);
                self.spoken = Some((self.lesson, self.scene));
                self.finished_at = None;
            } else if state == State::Finished && self.finished_at.is_none() {
                self.finished_at = Some(self.t);
            }
            // A short breath after the voice ends, and never shorter than the picture needs.
            if let Some(at) = self.finished_at {
                if !waits && self.t > at + 0.8 && self.t > 4.0 && !self.next() {
                    self.playing = false;
                }
            }
        } else if !waits && self.t >= duration(&text) && !self.next() {
            self.finished_at = Some(self.t);
            self.playing = false;
        }
    }

    /// Run the model once in the background for the scenes' real numbers (one run at a time,
    /// never for a model that does not fit in free memory). Results are kept per model.
    fn measure(&mut self, ctx: &mut Ctx) {
        let Some(m) = ctx.model.as_mut() else {
            self.measure = None;
            self.measured = None;
            self.measure_why = None;
            self.measured_key = None;
            return;
        };
        let key = m.path.display().to_string();
        if self.measured_key.as_deref() != Some(key.as_str()) {
            self.measure = None;
            self.measured = None;
            self.measure_why = None;
            self.measured_key = Some(key.clone());
        }
        if self.measured.is_some() {
            return;
        }
        if let Some(c) = data::cached(&key) {
            self.measured = Some(c);
            return;
        }
        if let Some((_, job)) = self.measure.as_mut() {
            match job.done() {
                None => {}
                Some(Ok(v)) => {
                    let v = Arc::new(v.clone());
                    data::store(&key, v.clone());
                    self.measured = Some(v);
                }
                Some(Err(e)) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
            }
            return;
        }
        if std::env::var("MODELDIVE_TUTORIAL_SKETCH").is_ok() {
            self.measure_why = Some(tr("Sketch: illustrative numbers."));
            return;
        }
        let words = self.built.as_ref().map(|b| b.1.vocab_sample.clone()).unwrap_or_default();
        let bits = self.built.as_ref().and_then(|b| b.1.quant.as_ref().map(|q| q.1));
        match m.kind {
            ModelKind::TextGeneration | ModelKind::Unknown => {
                let bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
                let avail = modeldive_ui::sys::memory_available().unwrap_or(u64::MAX) as f64;
                if m.engine.is_none() && bytes > avail * 0.8 {
                    self.measure_why = Some(trf("Sketch: at {} this model is too large to run here now.", &[&util::bytes(bytes)]));
                    return;
                }
                let Some(e) = m.engine() else {
                    if let crate::EngineState::Failed(e) = m.engine_state() {
                        self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()]));
                    }
                    return;
                };
                // On the model queue: it waits while another view runs the model.
                let job = crate::jobs::Job::spawn_model(move |p| data::measure_lm(&e, bits, &words, p)).named(&tr("Measuring the model for the tutorial"));
                self.measure = Some((key, job));
            }
            // Diffusion: one small run of the pipeline (with the adapters already loaded).
            ModelKind::ImageGeneration => {
                let loras = m.diffusion.as_ref().map(|(l, _)| l.clone()).unwrap_or_default();
                match m.diffusion(&loras) {
                    Runner::Ready(pipe) => {
                        let job = crate::jobs::Job::spawn_model(move |p| super::tutorial_sd::measure(&pipe, p)).named(&tr("Measuring the model for the tutorial"));
                        self.measure = Some((key, job));
                    }
                    Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                    Runner::Loading(..) => {}
                }
            }
            ModelKind::Network(_) => match m.network() {
                Runner::Ready(net) => {
                    let job = crate::jobs::Job::spawn_model(move |p| data::measure_net(&net, p)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Translation | ModelKind::SpeechToText | ModelKind::VisionEncoder => self.measure_seq(m, key),
            ModelKind::TextToSpeech if m.audio_runner_kind().is_some_and(|k| k == "musicgen" || k == "speecht5") => match m.audio() {
                Runner::Ready(a) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_sound::measure(&a)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::TextToSpeech => self.measure_why = Some(tr("Sketch: illustrative numbers.")),
            ModelKind::Forecaster => match m.forecaster() {
                Runner::Ready(fc) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_ts::measure(&fc)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Generative => match m.generative() {
                Runner::Ready(g) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_gen::measure_gen(&g)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Recommender => match m.rec() {
                Runner::Ready(run) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_rec::measure(&run)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Gnn => match m.gnn() {
                Runner::Ready(g) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_gnn::measure(&g)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Policy => match m.policy() {
                Runner::Ready(pol) => {
                    let job = crate::jobs::Job::spawn_model(move |_| data::measure_policy(&pol)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Encoder => match m.encoder() {
                Runner::Ready(enc) => {
                    let job = crate::jobs::Job::spawn_model(move |p| super::tutorial_enc::measure_encoder(&enc, p)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
        }
    }

    /// Start the translation, speech or vision run (one model job at a time, memory permitting).
    fn measure_seq(&mut self, m: &mut crate::Opened, key: String) {
        let bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
        // Half-precision weights are widened to 32-bit floats in memory.
        let need = if m.kind == ModelKind::SpeechToText { bytes * 2.0 } else { bytes };
        let avail = modeldive_ui::sys::memory_available().unwrap_or(u64::MAX) as f64;
        let loaded = m.vlm.is_some() || m.translator.is_some() || m.listener.is_some() || m.vision.is_some() || m.vit.is_some() || m.clip.is_some();
        if !loaded && need > avail * 0.8 {
            self.measure_why = Some(trf("Sketch: at {} this model is too large to run here now.", &[&util::bytes(bytes)]));
            return;
        }
        let label = tr("Measuring the model for the tutorial");
        let fail = |e: &str| trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()]);
        let job = match m.kind {
            ModelKind::Translation => match m.translator() {
                Runner::Ready(s) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_translation(&s, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            ModelKind::SpeechToText => match m.listener() {
                Runner::Ready(w) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_speech(&w, data_seq::CLIP, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.vlm_model => match m.vlm() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| super::tutorial_vlm::measure(&v, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.contrastive => match m.clip() {
                Runner::Ready(c) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vit(&c.vision, Some(&c), p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.image_classifier => match m.vit() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vit(&v, None, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ => match m.vision() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vision(&v, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
        };
        self.measure = Some((key, job.named(&label)));
    }

    fn pending(&self) -> bool {
        self.measured.is_none() && self.measure_why.is_none()
    }

    fn set_playing(&mut self, on: bool) {
        self.playing = on;
        if !on {
            self.speaker.stop();
            self.spoken = None;
        } else if self.spoken.is_none() {
            // Restart the voice (and the scene) when resuming.
            self.t = if self.narrate { 0.0 } else { self.t };
        }
    }
}

impl View for Tutorial {
    fn name(&self) -> &'static str {
        mark("Tutorial")
    }
    fn group(&self) -> &'static str {
        mark("Learn")
    }
    fn hint(&self) -> &'static str {
        mark("An animated course about the open model, built from its own numbers, with a glossary of every term")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        self.speaker.stop();
        *self = Tutorial::default();
    }
    fn busy(&self) -> bool {
        self.measure.as_ref().is_some_and(|(_, j)| j.result.is_none())
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let Some((_, f, lessons)) = self.built.as_ref() else { return "Tutorial view: the course is being prepared.".into() };
        let list: Vec<String> = lessons.iter().enumerate().map(|(i, l)| format!("{}. {}", i + 1, l.title)).collect();
        let mut s = format!("Tutorial view (an animated course about this model, kind {:?}). Lessons: {}. ", f.kind.unwrap_or(ModelKind::Unknown), list.join("; "));
        if self.page == Page::Glossary {
            s.push_str(&format!("Showing the glossary ({} terms); selected: {}.", glossary::TERMS.len(), glossary::TERMS.get(self.selected).map_or("", |t| t.name)));
        } else if let (Some(l), Some(sc)) = (lessons.get(self.lesson), self.current()) {
            s.push_str(&format!("Now on lesson {} \"{}\", scene {} of {}{}. Narration: \"{}\"", self.lesson + 1, l.title, self.scene + 1, l.scenes.len(), if self.playing { ", playing" } else { ", paused" }, sc.text));
        }
        s
    }

    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_lesson" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").to_lowercase();
                let found = self.lessons().iter().position(|l| {
                    let (a, b) = (l.title.to_lowercase(), tr_dyn(l.title).to_lowercase());
                    !name.is_empty() && (a.contains(&name) || b.contains(&name) || name.contains(&a))
                });
                let found = found.or_else(|| name.parse::<usize>().ok().map(|i| i.saturating_sub(1)).filter(|i| *i < self.lessons().len()));
                match found {
                    Some(i) => {
                        self.page = Page::Course;
                        self.go(i, 0);
                        self.playing = true;
                        Some(format!("Opened lesson {} \"{}\".", i + 1, self.lessons()[i].title))
                    }
                    None => Some(format!("No lesson matches \"{name}\". Lessons: {}", self.lessons().iter().map(|l| l.title).collect::<Vec<_>>().join(", "))),
                }
            }
            "glossary" => {
                self.page = Page::Glossary;
                Some("Showing the glossary.".into())
            }
            "open_term" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").to_lowercase();
                let i = glossary::TERMS.iter().position(|t| t.id == name || t.name.to_lowercase() == name)?;
                self.page = Page::Glossary;
                self.selected = i;
                self.selected_explicit = true;
                Some(format!("Showing \"{}\" in the glossary.", glossary::TERMS[i].name))
            }
            _ => None,
        }
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("glossary", mark("Show the glossary"), "Show the Tutorial's glossary of terms."),
            A::new("open_lesson", mark("Open a lesson"), "Open a Tutorial lesson by title (or part of it) or by number, and play it.").str("name", "Lesson title, part of it, or its number from 1.").req(),
            A::new("open_term", mark("Open a glossary term"), "Show one glossary term's card.").str("name", "The term's id or name, e.g. attention or logit lens.").req(),
        ]
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(id) = target.term.as_deref() {
            if id.is_empty() {
                self.page = Page::Glossary;
                self.set_playing(false);
            } else if let Some(i) = glossary::TERMS.iter().position(|t| t.id == id) {
                self.page = Page::Glossary;
                self.selected = i;
                self.selected_explicit = true;
                self.set_playing(false);
            }
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let key = ctx
            .model
            .as_ref()
            .map(|m| format!("{}|{}", m.path.display(), crate::lang::code()))
            .unwrap_or_else(|| format!("starter|{}", crate::lang::code()));
        if self.built.as_ref().map(|b| &b.0) != Some(&key) || self.waiting {
            let (f, waiting) = Facts::read(ctx).unwrap_or_else(|| (Facts::starter_transformer(), false));
            let l = check::with_checks(lessons(&f));
            let same = self.built.as_ref().is_some_and(|b| b.0 == key);
            self.waiting = waiting;
            self.lesson = self.lesson.min(l.len().saturating_sub(1));
            if !same {
                self.scene = 0;
            }
            self.scene = self.scene.min(l.get(self.lesson).map_or(1, |l| l.scenes.len()) - 1);
            self.built = Some((key, f, l));
            self.lines.clear();
        }
        self.apply_env();
        self.measure(ctx);
        let name = self.built.as_ref().map(|b| b.1.name.clone()).unwrap_or_default();
        let body = header(ui, r, &tr("Tutorial"), &trf("A short animated course about {}, told with its own numbers. Hover an underlined word for its explanation.", &[&name]));
        // The Tutorial draws its own term cards (in the stage's colours), so adopt any header-subtitle term hover/click.
        self.hover = crate::components::terms::take_hover();
        if let Some(term) = crate::components::terms::take_click() {
            if let Some(idx) = glossary::TERMS.iter().position(|t| t.id == term) {
                self.page = Page::Glossary;
                self.selected = idx;
                self.selected_explicit = true;
                self.set_playing(false);
            }
        }

        // Top control row (responsive so controls never collide on compact 680×500 windows).
        let compact_bar = body.w < 680.0;
        let row = Rect::new(body.x, body.y, body.w, 28.0);
        let seg_w = 210.0f32.min(row.w);
        if let Some(i) = super::segmented(ui, ui.at(row, 0.0, seg_w, row.y, 28.0), &[mark("Course"), mark("Glossary")], self.page as usize) {
            self.page = if i == 0 { Page::Course } else { Page::Glossary };
            if self.page == Page::Glossary {
                self.set_playing(false);
            }
        }
        let (names, _) = self.voices(ctx);
        self.voice = self.voice.min(names.len().saturating_sub(1));
        let nl = tr("Narrate");
        let nw = ui.text_width(&nl, 13.0, Font::Regular) + 30.0;
        if !compact_bar {
            let vw = 210.0f32.min((row.w - seg_w - nw - 60.0).max(120.0));
            let dd = ui.at(row, row.w - vw, vw, row.y, 28.0);
            if let Some(i) = ui.dropdown(id("tutorial-voice"), dd, &names, self.voice) {
                self.voice = i;
                self.speaker.stop();
                self.spoken = None;
            }
            let mut on = self.narrate;
            if ui.checkbox(ui.at(row, row.w - vw - 14.0 - nw, nw, row.y + 2.0, 24.0), &nl, &mut on) {
                self.narrate = on;
                self.speaker.stop();
                self.spoken = None;
                self.finished_at = None;
                if on {
                    self.t = 0.0;
                    self.playing = true;
                }
            }
            if let Some(e) = self.speaker.error.clone() {
                let short: String = e.chars().take(40).collect();
                let text = trf("Voice service failed ({}); using the system voice.", &[&short]);
                let ew = (ui.text_width(&text, 11.0, Font::Regular) + 8.0).min((row.w - vw - 28.0 - nw - seg_w - 20.0).max(80.0));
                if ew >= 80.0 {
                    let at = ui.at(row, row.w - vw - 28.0 - nw - ew, ew, row.y + 4.0, 20.0);
                    ui.label(at, &text, 11.0, Font::Regular, ui.theme.warning);
                    ui.tooltip(at, e);
                }
            }
            // Ask the assistant about the scene on screen when space permits.
            if self.page == Page::Course {
                let pw = crate::components::ask::width(ui);
                if seg_w + 12.0 + pw + 16.0 < row.w - vw - 14.0 - nw {
                    if let Some((l, sc)) = self.lessons().get(self.lesson).and_then(|l| l.scenes.get(self.scene).map(|sc| (l.title, sc.text.clone()))) {
                        let data = format!("tutorial lesson {} \"{}\", scene {}\nnarration: {}", self.lesson + 1, l, self.scene + 1, sc);
                        crate::components::ask::pill(ui, ui.at(row, seg_w + 12.0, pw, row.y + 3.0, 22.0), &tr("Explain this scene in more depth."), &trf("scene {}", &[&(self.scene + 1)]), &data);
                    }
                }
            }
        } else if row.w - seg_w - 10.0 >= nw {
            let mut on = self.narrate;
            if ui.checkbox(ui.at(row, row.w - nw, nw, row.y + 2.0, 24.0), &nl, &mut on) {
                self.narrate = on;
                self.speaker.stop();
                self.spoken = None;
                self.finished_at = None;
                if on {
                    self.t = 0.0;
                    self.playing = true;
                }
            }
        }
        let rest = body.pad(0.0, 40.0, 0.0, 0.0);
        if self.waiting {
            working(ui, rest, &tr("Loading the network"), 0.3);
            ui.state.animating = true;
            return;
        }
        match self.page {
            Page::Course => {
                self.tick(ui, ctx);
                self.course(ui, rest);
                if let Some(id) = self.learn.take() {
                    self.set_playing(false);
                    super::course::open(ctx, id);
                }
            }
            Page::Glossary => {
                self.speaker.beat();
                self.speaker.poll();
                self.glossary_page(ui, ctx, rest);
            }
        }
        // The hovered term's card, over everything (honours Settings → Hover explanations).
        let ct = self.clock(ui);
        if ctx.settings.hover_explanations {
            if let Some((rect, term)) = self.hover {
                if let Some(t) = glossary::get(term) {
                    glossary::term_card(ui, rect, t, ct);
                }
            }
        }
    }
}

impl Tutorial {
    /// Time for looping pictures outside the scene clock (cards, the glossary).
    fn clock(&self, ui: &Ui) -> f32 {
        if ui.input.time > 0.0 {
            ui.input.time as f32
        } else {
            self.t
        }
    }

    fn course(&mut self, ui: &mut Ui, r: Rect) {
        let th = ui.theme.clone();
        let list_w = (r.w * 0.30).clamp(146.0, 236.0);
        let (list, main) = ui.lead(r, list_w);
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 16.0, 0.0) } else { main.pad(16.0, 0.0, 0.0, 0.0) };
        // Lessons (scrollable so 10+ lesson courses and compact panes never clip).
        ui.label(ui.at(list, 4.0, list.w - 8.0, list.y, 18.0), &tr("Lessons").to_uppercase(), 10.5, Font::Bold, th.muted);
        let mut chosen = None;
        let titles: Vec<(&'static str, usize)> = self.lessons().iter().map(|l| (l.title, l.scenes.len())).collect();
        let cur_lesson = self.lesson;
        let cur_scene = self.scene;
        let list_area = Rect::new(list.x, list.y + 24.0, list.w, (list.h - 24.0).max(40.0));
        ui.scroll(id("tutorial-lessons"), list_area, |ui, a| {
            let mut y = a.y;
            let iw = (a.w - 8.0).max(60.0);
            for (i, (title, scenes)) in titles.iter().enumerate() {
                let on = i == cur_lesson;
                let text = tr_dyn(title);
                let lines = ui.text.wrap(&text, (iw - 46.0).max(40.0), 13.0, if on { Font::Medium } else { Font::Regular }, ui.canvas.scale).len().max(1);
                let h = 12.0 + lines as f32 * 18.0 + if on { 14.0 } else { 0.0 };
                let item = Rect::new(a.x, y, iw, h);
                if y + h >= list_area.y && y <= list_area.bottom() {
                    if on {
                        ui.canvas.fill_round_rect(item, 8.0, th.series.with_alpha(if th.dark { 0.2 } else { 0.1 }));
                    } else if ui.hover(item) {
                        ui.canvas.fill_round_rect(item, 8.0, th.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let badge = ui.at(item, 8.0, 22.0, y + 8.0, 22.0);
                    ui.canvas.fill_circle(badge.x + 11.0, badge.y + 11.0, 11.0, if on { th.series_strong } else { th.grid });
                    ui.label_center(badge, &(i + 1).to_string(), 11.0, Font::Bold, if on { Color::WHITE } else { th.ink2 });
                    ui.paragraph(ui.at(item, 38.0, (item.w - 46.0).max(30.0), y + 6.0, h), &text, 13.0, if on { Font::Medium } else { Font::Regular }, if on { th.series_strong } else { th.ink });
                    if on {
                        for s in 0..*scenes {
                            let dot = ui.at(item, 38.0 + s as f32 * 14.0, 8.0, item.bottom() - 16.0, 8.0);
                            let col = if s < cur_scene { th.series } else if s == cur_scene { th.series_strong } else { th.grid };
                            ui.canvas.fill_circle(dot.x + 4.0, dot.y + 4.0, if s == cur_scene { 4.0 } else { 3.0 }, col);
                        }
                    }
                    if ui.clicked(item) {
                        chosen = Some(i);
                    }
                }
                y += h + 4.0;
            }
            y - a.y
        });
        if let Some(i) = chosen {
            self.go(i, 0);
            self.playing = true;
        }

        // The stage.
        ui.canvas.fill_round_rect(main, 12.0, c(BG));
        let (strip, rest) = main.take_top(34.0);
        let (controls, rest) = rest.take_bottom(46.0);
        let Some(lesson) = self.lessons().get(self.lesson) else { return };
        let title = tr_dyn(lesson.title);
        let count = lesson.scenes.len();
        let (pic_kind, text) = match lesson.scenes.get(self.scene) {
            Some(s) => (s.pic, s.text.clone()),
            None => return,
        };
        let narr_lines = ui.text.wrap(&text, (rest.w - 56.0).clamp(160.0, 1000.0), 16.0, Font::Regular, ui.canvas.scale).len().max(1);
        let narr_h = (narr_lines as f32 * (16.0 * 1.55) + 26.0).clamp(88.0, (rest.h * 0.44).max(88.0));
        let (narr, pic) = rest.take_bottom(narr_h);
        // The strip: where we are, and the model's key numbers.
        let head = format!("{} · {}", title, trf("scene {} of {}", &[&(self.scene + 1), &count]));
        ui.label(ui.at(strip, 16.0, strip.w * 0.55, strip.y + 8.0, 20.0), &head, 12.0, Font::Bold, c(INK));
        let facts = self.built.as_ref().map(|b| b.1.clone()).unwrap_or_default();
        let chips = chips(&facts);
        let mut dx = 16.0;
        for (k, v) in chips.iter().rev() {
            let v = &numeric(v);
            let kw = ui.text_width(k, 10.5, Font::Mono);
            let vw = ui.text_width(v, 11.5, Font::Mono);
            let w = kw + vw + 6.0;
            if dx + w > strip.w * 0.42 {
                break;
            }
            let at = ui.at(strip, strip.w - dx - w, w, strip.y + 9.0, 18.0);
            ui.text.draw(ui.canvas, k, at.x, at.y + 13.0, 10.5, Font::Mono, c(MUTED));
            ui.text.draw(ui.canvas, v, at.x + kw + 6.0, at.y + 13.0, 11.5, Font::Mono, c(INK));
            dx += w + 18.0;
        }
        ui.canvas.fill_rect(Rect::new(strip.x + 12.0, strip.bottom() - 1.0, strip.w - 24.0, 1.0), white(0.06));

        // The picture.
        let area = if uses_data(pic_kind, &facts) { pic.inset(24.0).pad(0.0, 18.0, 0.0, 0.0) } else { pic.inset(24.0) };
        ui.canvas.push_clip(pic);
        let measured = self.measured.clone();
        let m = measured.as_deref().filter(|m| has_data(pic_kind, m));
        if pic_kind == Pic::Check {
            self.question(ui, area.inset(-8.0));
        } else {
            draw_pic(ui, area, pic_kind, self.t, &facts, m);
        }
        ui.canvas.pop_clip();
        // Say which numbers are measured and which are a sketch.
        if uses_data(pic_kind, &facts) {
            let (text, col) = match (m, &self.measure_why) {
                _ if pic_kind == Pic::Quant && facts.file_quant.is_some() => (tr("Read from this file's quantised weights"), c(TEAL)),
                (Some(m), _) if m.seq.as_ref().is_some_and(|s| s.kind == data_seq::SeqKind::Speech) => (tr("Measured on this model, with a short recording of speech"), c(TEAL)),
                (Some(m), _) => (if m.picture.is_some() && matches!(pic_kind, Pic::Kernel | Pic::Maps | Pic::Pool | Pic::Patches) { tr("Measured on this model, with a generated test picture") } else if m.tokens.is_empty() || matches!(pic_kind, Pic::Map | Pic::Quant) { tr("Measured on this model") } else { trf("Measured on this model: \"{}\"", &[&sample_text(m).trim()]) }, c(TEAL)),
                (None, Some(why)) => (why.clone(), c(MUTED)),
                (None, None) if self.pending() && measured.is_none() => (tr("Sketch: measuring the model…"), c(GOLD)),
                (None, None) => (tr("Sketch: illustrative numbers."), c(MUTED)),
            };
            let w = (ui.text_width(&text, 11.0, Font::Regular) + 30.0).min(pic.w - 24.0);
            let b = ui.at(pic, pic.w - 12.0 - w, w, pic.y + 8.0, 20.0);
            ui.canvas.fill_round_rect(b, 10.0, white(0.06));
            ui.canvas.fill_circle(if ui.state.rtl { b.right() - 10.0 } else { b.x + 10.0 }, b.y + 10.0, 3.0, col);
            ui.text.draw_in(ui.canvas, &text, b.pad(if ui.state.rtl { 6.0 } else { 18.0 }, 0.0, if ui.state.rtl { 18.0 } else { 6.0 }, 0.0), 11.0, Font::Regular, c(INK).with_alpha(0.85), if ui.state.rtl { 1.0 } else { 0.0 });
            if self.pending() {
                ui.state.animating = true;
            }
        }

        // The narration, with glossary words underlined.
        ui.canvas.fill_rect(Rect::new(narr.x + 12.0, narr.y, narr.w - 24.0, 1.0), white(0.06));
        let text_r = narr.pad(28.0, 14.0, 28.0, 8.0);
        let reveal = if ui.state.reduced_motion || !self.playing { 1.0 } else { 0.78 + 0.22 * phase(self.t, 0.0, 0.35, Ease::OutCubic) };
        let text_w = text_r.w.min(1000.0);
        let text_x = if ui.state.rtl { text_r.right() - text_w } else { text_r.x };
        self.narration(ui, Rect::new(text_x, text_r.y + 4.0 * (1.0 - reveal), text_w, text_r.h), &text, reveal);

        // Controls.
        self.controls(ui, controls.pad(16.0, 6.0, 16.0, 12.0));
        if let Some(id) = self.forced_term {
            if self.hover.is_none() {
                let anchor = Rect::new(main.x + main.w / 2.0 - 40.0, narr.y - 6.0, 80.0, 1.0);
                self.hover = Some((anchor, id));
            }
        }
    }

    /// Two answers, a kind word on the one picked, and the way to the lesson from zero.
    fn question(&mut self, ui: &mut Ui, r: Rect) {
        use super::course::player::{answer_cards, card_heights, learn_chip};
        let Some(q) = self.lessons().get(self.lesson).and_then(|l| check::of(l.title)) else { return };
        // The right answer is not always first.
        let right = q.title.bytes().map(usize::from).sum::<usize>() % 2;
        let plain = tr(q.plain);
        let mut texts = vec![(tr(q.right), trf("Right. {}", &[&plain])), (tr(q.wrong), trf("Not quite. {}", &[&plain]))];
        if right == 1 {
            texts.swap(0, 1);
        }
        let w = r.w.min(560.0);
        let x = r.x + (r.w - w) / 2.0;
        let pad = if r.h < 200.0 { 6.0 } else { 11.0 };
        let hs: f32 = card_heights(ui, w, &texts, self.answer, pad).iter().map(|h| h + 8.0).sum();
        let y = r.y + ((r.h - hs - 34.0) / 2.0).max(0.0);
        let before = self.answer;
        let y = answer_cards(ui, x, y, w, &texts, right, pad, &mut self.answer);
        if self.answer != before {
            // Time to read the explanation before the next lesson.
            self.t = 0.0;
            ui.state.animating = true;
        }
        if y + 26.0 <= r.bottom() + 8.0 {
            let label = tr("Learn it from zero");
            let bw = (ui.text_width(&label, 12.0, Font::Medium) + 26.0).min(w);
            if learn_chip(ui, Rect::new(x + (w - bw) / 2.0, y + 4.0, bw, 24.0), &label, c(TEAL)) {
                self.learn = Some(q.learn);
            }
        }
    }

    fn narration(&mut self, ui: &mut Ui, r: Rect, text: &str, alpha: f32) {
        let size = 16.0;
        let lh = size * 1.55;
        let lines = ui.text.wrap(text, r.w, size, Font::Regular, ui.canvas.scale);
        let rtl = ui.state.rtl;
        for (i, line) in lines.iter().enumerate() {
            let y = r.y + i as f32 * lh;
            let right_to_left = |c: char| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF);
            let line_rtl = rtl && line.chars().any(right_to_left);
            let shown = if line_rtl { format!("\u{200F}{line}") } else { line.clone() };
            let lw = ui.text_width(&shown, size, Font::Regular);
            let x0 = if rtl { r.right() - lw } else { r.x };
            ui.text.draw(ui.canvas, &shown, x0, y + size * 1.1, size, Font::Regular, c(INK).with_alpha(alpha));
            let terms = self.lines.entry(line.clone()).or_insert_with(|| glossary::find_terms(line)).clone();
            let shift = shown.len() - line.len();
            for (range, term) in terms {
                // Where the term was really drawn (bidi-aware), else measured from the prefix.
                let pieces = ui.text.span(&shown, range.start + shift..range.end + shift, size, Font::Regular, ui.canvas.scale).filter(|p| !p.is_empty()).unwrap_or_else(|| {
                    let before = ui.text_width(&line[..range.start], size, Font::Regular);
                    let w = ui.text_width(&line[range.clone()], size, Font::Regular);
                    vec![if line_rtl { (lw - before - w, lw - before) } else { (before, before + w) }]
                });
                for (l, r) in pieces {
                let (x, w) = (x0 + l, r - l);
                let hit = Rect::new(x, y, w, lh);
                let hot = ui.hover(hit) || self.forced_term == Some(term);
                ui.canvas.fill_rect(Rect::new(x, y + size * 1.32, w, if hot { 2.0 } else { 1.2 }), c(TEAL).with_alpha(alpha * if hot { 1.0 } else { 0.7 }));
                if ui.hover(hit) {
                    ui.set_cursor(Cursor::Hand);
                    self.hover = Some((hit, term));
                    if ui.input.pressed {
                        if let Some(idx) = glossary::TERMS.iter().position(|t| t.id == term) {
                            self.page = Page::Glossary;
                            self.selected = idx;
                            self.selected_explicit = true;
                            self.set_playing(false);
                        }
                    }
                } else if self.forced_term == Some(term) && self.hover.is_none() {
                    self.hover = Some((hit, term));
                }
                }
            }
        }
    }

    fn controls(&mut self, ui: &mut Ui, r: Rect) {
        use crate::components::playback::{transport, Event, Transport};
        let Some(lesson) = self.lessons().get(self.lesson) else { return };
        // The rail: every scene of the lesson, as long as it takes to say.
        let durs: Vec<f32> = lesson.scenes.iter().map(|s| duration(&s.text)).collect();
        let scenes = lesson.scenes.len();
        let d = durs.get(self.scene).copied().unwrap_or(1.0).max(1e-3);
        let speeds: Vec<String> = SPEEDS.iter().map(|s| s.0.to_string()).collect();
        let bar = Transport {
            playing: self.playing,
            position: self.scene as f32 + (self.t / d).clamp(0.0, 1.0),
            len: scenes,
            speeds: &speeds,
            speed: self.speed,
            start: false,
            ticks: None,
            segments: Some(&durs),
            tip: None,
            count: format!("{} / {}", self.scene + 1, scenes),
            extra_w: 0.0,
            ink: c(INK),
            accent: c(TEAL),
        };
        let wid = id("tutorial-rail");
        let was_scrubbing = self.scrub;
        let (events, _) = transport(ui, Rect::new(r.x, r.y, r.w, 28.0), wid, &bar);
        self.scrub = ui.state.active == Some(wid);
        for e in events {
            match e {
                Event::Back => self.prev(),
                Event::Next => {
                    self.next();
                }
                Event::Toggle => {
                    let playing = self.playing;
                    if !playing && self.scene + 1 >= scenes && self.lesson + 1 >= self.lessons().len() && self.finished_at.is_some() {
                        self.go(0, 0);
                    }
                    self.set_playing(!playing);
                }
                Event::Speed(k) => self.speed = k,
                Event::Seek(p) => {
                    let i = (p.floor() as usize).min(scenes.saturating_sub(1));
                    if i != self.scene {
                        self.go(self.lesson, i);
                    }
                    self.t = (p - i as f32).clamp(0.0, 1.0) * durs.get(i).copied().unwrap_or(0.0);
                    self.speaker.stop();
                    self.spoken = None;
                    ui.state.animating = true;
                }
                Event::Start => self.go(self.lesson, 0),
            }
        }
        if was_scrubbing && !self.scrub && self.narrate {
            // Read the scene from its start after a scrub.
            self.spoken = None;
            self.t = 0.0;
        }
    }

    fn glossary_page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let th = ui.theme.clone();
        let list_w = (r.w * 0.32).clamp(220.0f32.min(r.w * 0.44), 336.0);
        let (list, main) = ui.lead(r, list_w);
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 16.0, 0.0) } else { main.pad(16.0, 0.0, 0.0, 0.0) };
        ui.text_field(id("glossary-search"), Rect::new(list.x, list.y, list.w, 30.0), &mut self.search, &tr("Search the glossary"));
        let q = self.search.to_lowercase();
        let shown: Vec<usize> = (0..glossary::TERMS.len())
            .filter(|&i| {
                let t = &glossary::TERMS[i];
                q.is_empty() || glossary::name(t).to_lowercase().contains(&q) || t.name.to_lowercase().contains(&q) || tr_dyn(t.short).to_lowercase().contains(&q)
            })
            .collect();
        let mut sorted = shown.clone();
        sorted.sort_by_key(|&i| glossary::name(&glossary::TERMS[i]).to_lowercase());
        if !self.selected_explicit && !sorted.is_empty() {
            self.selected = sorted[0];
            self.selected_explicit = true;
        }
        let count = trf("{} terms", &[&sorted.len()]);
        ui.label(Rect::new(list.x, list.y + 36.0, list.w, 16.0), &count, 11.0, Font::Regular, th.muted);
        ui.canvas.fill_rect(
            Rect::new(list.x, list.y + 55.0, list.w, 1.0),
            th.border.with_alpha(if th.dark { 0.45 } else { 0.55 }),
        );
        let area = Rect::new(list.x, list.y + 62.0, list.w, (list.h - 62.0).max(40.0));
        let mut pick = None;
        let selected = self.selected;
        let card_h = 58.0;
        let card_gap = 7.0;
        ui.scroll(id("glossary-list"), area, |ui, a| {
            let mut y = a.y;
            let cw = (a.w - 10.0).max(120.0);
            for &i in &sorted {
                let t = &glossary::TERMS[i];
                let row = Rect::new(a.x, y, cw, card_h);
                if y + card_h >= area.y && y <= area.bottom() {
                    let on = i == selected;
                    let hov = ui.hover(row);
                    let pressed = hov && ui.input.down;
                    let (topic_raw, col) = glossary_anim_meta(t.anim, th.dark);

                    // Subtle ambient drop shadow for physical card separation.
                    let sh_dy = if pressed { 0.5 } else if on || hov { 1.8 } else { 1.2 };
                    let sh_a = if on || hov {
                        if th.dark { 0.30 } else { 0.065 }
                    } else if th.dark {
                        0.20
                    } else {
                        0.04
                    };
                    ui.canvas.fill_round_rect(
                        Rect::new(row.x + 0.5, row.y + sh_dy, row.w - 1.0, row.h),
                        9.0,
                        Color::BLACK.with_alpha(sh_a),
                    );

                    // Pro rounded card surface + semantic border + leading accent rail.
                    let mut bg = if on {
                        th.surface.mix(col, if th.dark { 0.16 } else { 0.07 })
                    } else if hov {
                        th.surface.mix(col, if th.dark { 0.08 } else { 0.035 })
                    } else {
                        th.surface
                    };
                    if pressed {
                        bg = bg.mix(th.ink, if th.dark { 0.06 } else { 0.03 });
                    }
                    let bd = if on {
                        col.with_alpha(if th.dark { 0.80 } else { 0.62 })
                    } else if hov {
                        col.with_alpha(if th.dark { 0.48 } else { 0.42 })
                    } else {
                        th.border.with_alpha(if th.dark { 0.48 } else { 0.70 })
                    };
                    ui.canvas.fill_round_rect(row, 9.0, bg);
                    ui.canvas.stroke_round_rect(row, 9.0, if on { 1.35 } else if hov { 1.1 } else { 1.0 }, bd);
                    if on {
                        let bar = ui.at(row, 2.5, 3.2, row.y + 9.0, row.h - 18.0);
                        ui.canvas.fill_round_rect(bar, 1.6, col);
                    } else if hov {
                        let bar = ui.at(row, 2.5, 2.2, row.y + 13.0, row.h - 26.0);
                        ui.canvas.fill_round_rect(bar, 1.1, col.with_alpha(0.45));
                    }

                    // Machined 32x32 pure-vector concept icon badge on the leading edge.
                    let icon_r = ui.at(row, 10.0, 32.0, row.y + (row.h - 32.0) * 0.5, 32.0);
                    draw_glossary_icon(ui.canvas, icon_r, t.anim, col, on, th.dark);

                    // Top line: term name (leading) + semantic topic pill (trailing).
                    let tx = 50.0;
                    let avail_w = (row.w - tx - 10.0).max(40.0);
                    let topic_lbl = tr_dyn(topic_raw);
                    let topic_w = (ui.text_width(&topic_lbl, 9.0, Font::Medium) + 12.0).min(avail_w * 0.40);
                    let show_topic = avail_w >= topic_w + 56.0;
                    let title_w = if show_topic { (avail_w - topic_w - 6.0).max(36.0) } else { avail_w };
                    let title_font = if on { Font::Bold } else { Font::Medium };
                    let name_txt = glossary_ellipsize(ui, &glossary::name(t), title_w, 12.5, title_font);
                    ui.label(
                        ui.at(row, tx, title_w, row.y + 9.0, 16.0),
                        &name_txt,
                        12.5,
                        title_font,
                        if on { col } else { th.ink },
                    );

                    if show_topic {
                        let pr = ui.at(row, tx + avail_w - topic_w, topic_w, row.y + 9.0, 16.0);
                        ui.canvas.fill_round_rect(
                            pr,
                            4.5,
                            col.with_alpha(if on { if th.dark { 0.28 } else { 0.16 } } else if th.dark { 0.16 } else { 0.095 }),
                        );
                        let ptxt = glossary_ellipsize(ui, &topic_lbl, topic_w - 8.0, 9.0, Font::Medium);
                        ui.label_center(pr, &ptxt, 9.0, Font::Medium, col);
                    }

                    // Bottom line: concise 1-line plain-English definition.
                    let short_txt = glossary_ellipsize(ui, &tr_dyn(t.short), avail_w, 10.5, Font::Regular);
                    ui.label(
                        ui.at(row, tx, avail_w, row.y + 30.0, 15.0),
                        &short_txt,
                        10.5,
                        Font::Regular,
                        th.ink2.with_alpha(if th.dark { 0.84 } else { 0.78 }),
                    );

                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, &glossary::name(t), on) {
                        pick = Some(i);
                    }
                }
                y += card_h + card_gap;
            }
            y - a.y + 4.0
        });
        if let Some(i) = pick {
            self.selected = i;
            self.selected_explicit = true;
        }
        // The chosen term, large (scrollable on compact panes so formula & related chips never clip).
        let Some(term) = glossary::TERMS.get(self.selected) else { return };
        let (detail_topic, detail_col) = glossary_anim_meta(term.anim, th.dark);
        ui.canvas.fill_round_rect(main, 12.0, c(BG));
        let inner = main.inset(24.0);
        let anim_t = self.clock(ui);
        let mut next_selected = None;
        ui.scroll(id("glossary-detail"), inner, |ui, a| {
            let w = (a.w - 10.0).clamp(160.0, 820.0);
            let col = ui.at(a, 0.0, w, a.y, a.h);
            let mut y = col.y;
            // The view that shows this idea on the open model.
            let mut title_w = w;
            if let Some(view) = crate::components::terms::view_for(term.id).filter(|v| ctx.views_here.contains(v)) {
                let label = trf("See it in {}", &[&tr_dyn(crate::shell::sidebar::display_name(view))]);
                let bw = ui.text_width(&label, 12.0, Font::Medium) + 24.0;
                let b = ui.at(col, w - bw, bw, y + 4.0, 26.0);
                let hot = ui.hover(b);
                ui.canvas.fill_round_rect(b, 13.0, c(TEAL).with_alpha(if hot { 0.28 } else { 0.14 }));
                ui.label_center(b, &label, 12.0, Font::Medium, c(TEAL));
                if hot {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(b) {
                    ctx.open_in(view, crate::workspace::Target::new().term(term.id));
                }
                title_w = (w - bw - 10.0).max(60.0);
            }
            // Ask the assistant about the term (with model numbers if a model is open).
            let pw = crate::components::ask::width(ui);
            let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let ask_prompt = if model.is_empty() {
                tr("Explain this term simply with a concrete example.")
            } else {
                tr("Explain this term with the open model's own numbers.")
            };
            let data = format!("glossary term: {}\nshort: {}\nlong: {}\nformula: {}\nopen model: {model}", glossary::name(term), term.short, term.long, term.formula);
            crate::components::ask::pill(ui, ui.at(col, (title_w - pw).max(0.0), pw, y + 6.0, 22.0), &ask_prompt, &glossary::name(term), &data);
            title_w = (title_w - pw - 8.0).max(60.0);

            // Matching glowing concept icon badge beside the large term heading.
            let hero_ic = ui.at(col, 0.0, 36.0, y, 36.0);
            draw_glossary_icon(ui.canvas, hero_ic, term.anim, detail_col, true, th.dark);
            let head_w = (title_w - 46.0).max(60.0);
            let head_txt = glossary_ellipsize(ui, &glossary::name(term), head_w, 22.0, Font::Bold);
            ui.label(ui.at(col, 46.0, head_w, y + 2.0, 30.0), &head_txt, 22.0, Font::Bold, c(INK));
            let topic_lbl = tr_dyn(detail_topic).to_uppercase();
            let tpw = ui.text_width(&topic_lbl, 9.5, Font::Bold) + 14.0;
            let tpr = ui.at(col, 46.0, tpw, y + 34.0, 17.0);
            ui.canvas.fill_round_rect(tpr, 5.0, detail_col.with_alpha(if th.dark { 0.22 } else { 0.14 }));
            ui.label_center(tpr, &topic_lbl, 9.5, Font::Bold, detail_col);
            y += 60.0;

            let short = tr_dyn(term.short);
            y += ui.paragraph(Rect::new(col.x, y, w, 120.0), &short, 15.0, Font::Medium, c(INK)) + 16.0;
            let stage_h = (inner.h * 0.36).clamp(140.0, 290.0);
            let stage = Rect::new(col.x, y, w, stage_h);
            ui.canvas.fill_round_rect(stage, 10.0, c(PANEL));
            ui.canvas.stroke_round_rect(stage, 10.0, 1.0, white(0.06));
            glossary::animate(ui, stage.inset(22.0), term.anim, anim_t);
            ui.state.animating = true;
            y += stage_h + 18.0;
            let long = tr_dyn(term.long);
            y += ui.paragraph(Rect::new(col.x, y, w, 240.0), &long, 13.5, Font::Regular, white(0.75)) + 14.0;
            if !term.formula.is_empty() {
                let f = Rect::new(col.x, y, w, 32.0);
                ui.canvas.fill_round_rect(f, 6.0, white(0.05));
                ui.text.draw_in(ui.canvas, term.formula, f.pad(14.0, 0.0, 14.0, 0.0), 14.0, Font::Mono, c(GOLD), 0.0);
                y += 46.0;
            }
            if let Some((lesson, idea)) = check::teaches(term.id) {
                let mut x = 0.0;
                for (k, label) in [tr("Learn it from zero"), tr("The maths behind it")].into_iter().enumerate() {
                    if k == 1 && idea.is_empty() {
                        continue;
                    }
                    let bw = (ui.text_width(&label, 12.0, Font::Medium) + 26.0).min(w);
                    if x > 0.0 && x + bw > w {
                        x = 0.0;
                        y += 34.0;
                    }
                    if super::course::player::learn_chip(ui, ui.at(col, x, bw, y, 26.0), &label, c([TEAL, GOLD][k])) {
                        if k == 0 {
                            super::course::open(ctx, lesson);
                        } else {
                            crate::foundations::request(idea, crate::foundations::Evidence { view: "Tutorial".into(), what: tr_dyn(term.short), ..Default::default() });
                        }
                    }
                    x += bw + 8.0;
                }
                y += 40.0;
            }
            if !term.related.is_empty() {
                let label = tr("See also");
                let lw = ui.text_width(&label, 12.0, Font::Regular) + 10.0;
                ui.label(ui.at(col, 0.0, lw, y, 24.0), &label, 12.0, Font::Regular, c(MUTED));
                let rel_items: Vec<(usize, String, f32)> = term
                    .related
                    .iter()
                    .filter_map(|rid| {
                        let i = glossary::TERMS.iter().position(|t| t.id == *rid)?;
                        let n = glossary::name(&glossary::TERMS[i]);
                        let nw = ui.text_width(&n, 12.0, Font::Medium) + 18.0;
                        Some((i, n, nw))
                    })
                    .collect();
                let rel_tot: f32 = rel_items.iter().map(|(_, _, nw)| *nw).sum::<f32>() + (rel_items.len().saturating_sub(1)) as f32 * 8.0;
                let strip_r = ui.at(col, lw + 4.0, (w - lw - 4.0).max(60.0), y, 26.0);
                crate::components::hstrip(ui, id("glossary-see-also"), strip_r, rel_tot, c(BG), |ui, sr, sx| {
                    let mut dx = 0.0f32;
                    for (i, n, nw) in &rel_items {
                        let chip = ui.at(sr, dx - sx, *nw, sr.y + 1.0, 24.0);
                        let hot = ui.hover(chip);
                        ui.canvas.fill_round_rect(chip, 12.0, c(TEAL).with_alpha(if hot { 0.28 } else { 0.14 }));
                        ui.label_center(chip, n, 12.0, Font::Medium, c(TEAL));
                        if hot {
                            ui.set_cursor(Cursor::Hand);
                        }
                        if ui.clicked(chip) {
                            next_selected = Some(*i);
                        }
                        dx += *nw + 8.0;
                    }
                });
                y += 34.0;
            }
            y - col.y + 8.0
        });
        if let Some(i) = next_selected {
            self.selected = i;
            self.selected_explicit = true;
        }
    }
}

/// Semantic topic label and Light/Dark-tuned accent color for every Visual Glossary concept family.
fn glossary_anim_meta(anim: Anim, dark: bool) -> (&'static str, Color) {
    match anim {
        Anim::Tokens => ("Tokens", if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }),
        Anim::Embed => ("Embeddings", if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) }),
        Anim::Attention | Anim::Heads | Anim::CrossAttention => ("Attention", if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }),
        Anim::Cache | Anim::Window => ("Context", if dark { Color::hex(0x38bdf8) } else { Color::hex(0x0284c7) }),
        Anim::Residual | Anim::Norm => ("Layers", if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }),
        Anim::Rotary => ("Position", if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) }),
        Anim::Mlp | Anim::Activation | Anim::Experts => ("Neural Net", if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }),
        Anim::Softmax | Anim::Sampling | Anim::Curve => ("Probabilities", if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }),
        Anim::Quant | Anim::File | Anim::LowRank => ("Weights", if dark { Color::hex(0xfb923c) } else { Color::hex(0xea580c) }),
        Anim::Lens | Anim::Patch | Anim::Sparse => ("Interpret", if dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) }),
        Anim::Spectrogram | Anim::Patches | Anim::Kernel | Anim::Pool => ("Multimodal", if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0f766e) }),
        Anim::Recurrent | Anim::Gate => ("Sequence", if dark { Color::hex(0xa5b4fc) } else { Color::hex(0x6366f1) }),
        Anim::Diffusion | Anim::Schedule | Anim::Guidance | Anim::UShape => ("Diffusion", if dark { Color::hex(0xc084fc) } else { Color::hex(0x9333ea) }),
        Anim::Bottleneck => ("Autoencoder", if dark { Color::hex(0xc084fc) } else { Color::hex(0x7c3aed) }),
        Anim::Speed | Anim::Bench | Anim::Train => ("Training", if dark { Color::hex(0xf87171) } else { Color::hex(0xdc2626) }),
    }
}

/// UTF-8 safe single-line ellipsis for glossary cards.
fn glossary_ellipsize(ui: &mut Ui, s: &str, max_w: f32, size: f32, font: Font) -> String {
    if s.is_empty() || max_w <= 8.0 {
        return String::new();
    }
    if ui.text_width(s, size, font) <= max_w {
        return s.to_string();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let byte_end = if mid < chars.len() { chars[mid].0 } else { s.len() };
        let cand = format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'));
        if ui.text_width(&cand, size, font) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return "…".to_string();
    }
    let byte_end = if lo < chars.len() { chars[lo].0 } else { s.len() };
    format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'))
}

/// Pure-vector AI/ML concept emblem inside a machined rounded tile covering all 36 `glossary::Anim` variants.
fn draw_glossary_icon(c: &mut Canvas, r: Rect, anim: Anim, col: Color, selected: bool, dark: bool) {
    let bg_a = if selected {
        if dark { 0.28 } else { 0.16 }
    } else if dark {
        0.16
    } else {
        0.095
    };
    let bd_a = if selected {
        if dark { 0.54 } else { 0.42 }
    } else if dark {
        0.30
    } else {
        0.22
    };
    c.fill_round_rect(r, 8.5, col.with_alpha(bg_a));
    c.stroke_round_rect(r, 8.5, 1.0, col.with_alpha(bd_a));

    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 26.0).max(0.8);
    let sw = 1.4;

    match anim {
        Anim::Tokens => {
            // Segmented sub-word token chips.
            c.fill_round_rect(Rect::new(cx - 6.0 * k, cy - 3.6 * k, 5.2 * k, 3.0 * k), 1.2, col);
            c.fill_round_rect(Rect::new(cx + 0.6 * k, cy - 3.6 * k, 5.4 * k, 3.0 * k), 1.2, col.with_alpha(0.75));
            c.fill_round_rect(Rect::new(cx - 6.0 * k, cy + 0.8 * k, 7.2 * k, 3.0 * k), 1.2, col.with_alpha(0.85));
            c.fill_round_rect(Rect::new(cx + 2.6 * k, cy + 0.8 * k, 3.4 * k, 3.0 * k), 1.2, col.with_alpha(0.55));
        }
        Anim::Embed => {
            // Coordinate axes + semantic vector arrows.
            c.line(cx - 5.2 * k, cy + 4.8 * k, cx - 5.2 * k, cy - 5.0 * k, 1.1, col.with_alpha(0.45));
            c.line(cx - 5.2 * k, cy + 4.8 * k, cx + 5.4 * k, cy + 4.8 * k, 1.1, col.with_alpha(0.45));
            c.line(cx - 5.0 * k, cy + 4.6 * k, cx + 3.4 * k, cy - 3.6 * k, sw, col);
            c.fill_circle(cx + 3.4 * k, cy - 3.6 * k, 1.9 * k, col);
            c.fill_circle(cx - 0.6 * k, cy - 2.6 * k, 1.5 * k, col.with_alpha(0.7));
            c.fill_circle(cx + 3.8 * k, cy + 1.2 * k, 1.5 * k, col.with_alpha(0.7));
        }
        Anim::Attention | Anim::Heads | Anim::CrossAttention => {
            // Query-to-Key attention arcs connecting token nodes.
            let y_bot = cy + 3.8 * k;
            let xs = [cx - 4.8 * k, cx, cx + 4.8 * k];
            c.polyline(&[(xs[0], y_bot), (cx - 2.4 * k, cy - 2.2 * k), (xs[1], y_bot)], 1.2, col.with_alpha(0.75));
            c.polyline(&[(xs[0], y_bot), (cx, cy - 4.8 * k), (xs[2], y_bot)], sw, col);
            for &nx in &xs {
                c.fill_circle(nx, y_bot, 1.9 * k, col);
            }
        }
        Anim::Cache | Anim::Window => {
            // Sliding memory window / stacked KV cache blocks.
            c.stroke_round_rect(Rect::new(cx - 5.6 * k, cy - 4.4 * k, 11.2 * k, 8.8 * k), 2.0, 1.2, col.with_alpha(0.55));
            c.fill_round_rect(Rect::new(cx - 3.8 * k, cy - 2.5 * k, 3.4 * k, 5.0 * k), 1.0, col.with_alpha(0.65));
            c.fill_round_rect(Rect::new(cx + 0.4 * k, cy - 2.5 * k, 3.4 * k, 5.0 * k), 1.0, col);
        }
        Anim::Residual | Anim::Norm => {
            // Residual highway skip connection over layer block.
            c.stroke_round_rect(Rect::new(cx - 3.2 * k, cy - 1.2 * k, 6.4 * k, 5.0 * k), 1.6, 1.2, col.with_alpha(0.8));
            c.polyline(
                &[(cx - 5.4 * k, cy + 1.2 * k), (cx - 5.4 * k, cy - 4.4 * k), (cx + 5.4 * k, cy - 4.4 * k), (cx + 5.4 * k, cy + 1.2 * k)],
                sw,
                col,
            );
            c.fill_circle(cx + 5.4 * k, cy + 1.2 * k, 1.7 * k, col);
        }
        Anim::Rotary => {
            // Rotating positional phase circle + angle hand.
            c.stroke_circle(cx, cy, 5.0 * k, 1.25, col.with_alpha(0.72));
            c.line(cx, cy, cx + 3.4 * k, cy - 3.4 * k, sw, col);
            c.fill_circle(cx, cy, 1.4 * k, col);
            c.fill_circle(cx + 3.4 * k, cy - 3.4 * k, 1.8 * k, col);
        }
        Anim::Activation => {
            // Smooth S-curve / GELU activation plot.
            c.line(cx - 5.4 * k, cy + 3.8 * k, cx + 5.4 * k, cy + 3.8 * k, 0.9, col.with_alpha(0.38));
            c.polyline(
                &[
                    (cx - 5.2 * k, cy + 3.6 * k),
                    (cx - 1.6 * k, cy + 3.2 * k),
                    (cx + 0.6 * k, cy + 0.2 * k),
                    (cx + 4.8 * k, cy - 4.4 * k),
                ],
                1.6,
                col,
            );
        }
        Anim::Mlp | Anim::Experts => {
            // 2-layer feed-forward neural net nodes + synapses.
            let left = [(cx - 4.4 * k, cy - 3.2 * k), (cx - 4.4 * k, cy + 3.2 * k)];
            let right = [(cx + 4.4 * k, cy - 3.2 * k), (cx + 4.4 * k, cy + 3.2 * k)];
            for &a in &left {
                for &b in &right {
                    c.line(a.0, a.1, b.0, b.1, 1.0, col.with_alpha(0.55));
                }
            }
            for (nx, ny) in [left[0], left[1], right[0], right[1]] {
                c.fill_circle(nx, ny, 1.9 * k, col);
            }
        }
        Anim::Softmax | Anim::Sampling | Anim::Curve => {
            // Probability distribution bars.
            let bw = 2.6 * k;
            let gap = 1.6 * k;
            let x0 = cx - (bw * 3.0 + gap * 2.0) * 0.5;
            let base = cy + 5.4 * k;
            for (i, &(bh, a)) in [(4.8f32, 0.55), (10.8, 1.0), (6.6, 0.72)].iter().enumerate() {
                let h = bh * k;
                c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + gap), base - h, bw, h), 1.1, col.with_alpha(a));
            }
        }
        Anim::Quant | Anim::File | Anim::LowRank => {
            // 2x2 quantised weight matrix / LoRA grid.
            let cell = 4.2 * k;
            let gap = 1.8 * k;
            let x0 = cx - cell - gap * 0.5;
            let y0 = cy - cell - gap * 0.5;
            c.fill_round_rect(Rect::new(x0, y0, cell, cell), 1.2, col);
            c.fill_round_rect(Rect::new(x0 + cell + gap, y0, cell, cell), 1.2, col.with_alpha(0.45));
            c.fill_round_rect(Rect::new(x0, y0 + cell + gap, cell, cell), 1.2, col.with_alpha(0.65));
            c.fill_round_rect(Rect::new(x0 + cell + gap, y0 + cell + gap, cell, cell), 1.2, col.with_alpha(0.9));
        }
        Anim::Lens | Anim::Patch | Anim::Sparse => {
            // Interpretability inspection lens / probe.
            c.stroke_circle(cx - 1.2 * k, cy - 1.2 * k, 4.1 * k, sw, col);
            c.line(cx + 1.8 * k, cy + 1.8 * k, cx + 5.4 * k, cy + 5.4 * k, 1.75, col);
            c.fill_circle(cx - 1.2 * k, cy - 1.2 * k, 1.4 * k, col.with_alpha(0.8));
        }
        Anim::Spectrogram | Anim::Patches | Anim::Kernel | Anim::Pool => {
            // Multimodal signal / feature wave.
            let mut pts = [(0.0f32, 0.0f32); 9];
            for (i, pt) in pts.iter_mut().enumerate() {
                let u = i as f32 / 8.0;
                *pt = (cx - 5.6 * k + u * 11.2 * k, cy - (u * std::f32::consts::TAU).sin() * 4.0 * k);
            }
            c.polyline(&pts, sw, col);
        }
        Anim::Recurrent | Anim::Gate => {
            // Recurrent feedback loop arrow.
            c.stroke_circle(cx, cy, 4.4 * k, 1.35, col.with_alpha(0.85));
            c.polyline(&[(cx + 2.4 * k, cy - 4.4 * k), (cx + 4.8 * k, cy - 2.6 * k), (cx + 2.2 * k, cy - 1.2 * k)], 1.3, col);
        }
        Anim::Diffusion | Anim::Schedule | Anim::Guidance | Anim::UShape => {
            // Denoising 4-point sparkle + orbiting noise grains.
            c.line(cx, cy - 5.2 * k, cx, cy + 5.2 * k, 1.4, col);
            c.line(cx - 5.2 * k, cy, cx + 5.2 * k, cy, 1.4, col);
            c.fill_circle(cx, cy, 2.0 * k, col);
            c.fill_circle(cx - 4.0 * k, cy - 3.8 * k, 1.2 * k, col.with_alpha(0.65));
            c.fill_circle(cx + 4.2 * k, cy + 3.6 * k, 1.2 * k, col.with_alpha(0.65));
        }
        Anim::Bottleneck => {
            // Hourglass autoencoder encoder -> latent -> decoder.
            c.polyline(
                &[
                    (cx - 5.2 * k, cy - 4.4 * k),
                    (cx - 1.2 * k, cy - 1.2 * k),
                    (cx + 1.2 * k, cy - 1.2 * k),
                    (cx + 5.2 * k, cy - 4.4 * k),
                ],
                sw,
                col,
            );
            c.polyline(
                &[
                    (cx - 5.2 * k, cy + 4.4 * k),
                    (cx - 1.2 * k, cy + 1.2 * k),
                    (cx + 1.2 * k, cy + 1.2 * k),
                    (cx + 5.2 * k, cy + 4.4 * k),
                ],
                sw,
                col,
            );
            c.fill_circle(cx, cy, 1.7 * k, col);
        }
        Anim::Speed | Anim::Bench | Anim::Train => {
            // Training loss descent curve.
            c.polyline(
                &[
                    (cx - 5.2 * k, cy - 4.2 * k),
                    (cx - 2.2 * k, cy + 0.6 * k),
                    (cx + 1.2 * k, cy + 2.8 * k),
                    (cx + 5.0 * k, cy + 3.8 * k),
                ],
                1.5,
                col,
            );
            c.fill_circle(cx + 5.0 * k, cy + 3.8 * k, 1.8 * k, col);
        }
    }
}

/// The model's key numbers in symbols, for the strip (no words, so nothing to translate).
fn chips(f: &Facts) -> Vec<(String, String)> {
    let mut v = Vec::new();
    if f.family.is_some() {
        v.push(("params".into(), util::count(f.params)));
        v.push(("ops".into(), f.nodes.to_string()));
        if f.classes > 0 {
            v.push(("out".into(), f.classes.to_string()));
        }
        return v;
    }
    if f.contrastive {
        // Both towers: the picture's numbers, then the text's.
        let pair = |a: i64, b: i64| format!("{a} | {b}");
        v.push(("L".into(), pair(f.layers, f.text_layers)));
        v.push(("d".into(), pair(f.width, f.text_width)));
        v.push(("H".into(), pair(f.heads, f.text_heads)));
        if f.proj > 0 {
            v.push(("emb".into(), f.proj.to_string()));
        }
        if f.vocab > 0 {
            v.push(("V".into(), util::thousands(f.vocab as u64)));
        }
        return v;
    }
    if f.layers > 0 {
        v.push(("L".into(), f.layers.to_string()));
    }
    if f.width > 0 {
        v.push(("d".into(), f.width.to_string()));
    }
    if f.heads > 0 {
        v.push(("H".into(), if f.kv_heads > 0 && f.kv_heads != f.heads { format!("{}/{}", f.heads, f.kv_heads) } else { f.heads.to_string() }));
    }
    if f.is_moe() {
        v.push(("E".into(), format!("{}/{}", f.experts_used, f.experts)));
    }
    if f.vocab > 0 {
        v.push(("V".into(), util::thousands(f.vocab as u64)));
    }
    v
}

