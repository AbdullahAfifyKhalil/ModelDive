//! The Live view's diffusion style (Stable Diffusion pipelines): the sample travels from noise to
//! a picture along the sigma schedule; the UNet's down, mid and up stages light up per step
//! with their activation magnitude and time; one prompt token's cross-attention lies over the
//! forming picture; and the conditional and unconditional predictions meet under guidance.
//! A finished run replays from the stored per-step latents and summaries (no recomputing) on
//! the shared playback bar, and the stage can be recorded.

use std::sync::Arc;

use modeldive_engine::sd_nn::Map;
use modeldive_engine::sd_pipe::{Guided, Pipeline, Preview, Request, StageTime};
use modeldive_engine::sd_unet::Stage;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, Font, Ui};

use super::generate::fit;
use super::media::{ORANGE, TEAL};
use super::sd_run::{stage_name, Event};
use crate::components::prompt_box;
use crate::glossary::{c, BG, INK, MUTED, PANEL};
use crate::jobs::Stream;
use crate::lang::{tr, trf};
use crate::workspace::PromptSync;
use crate::Ctx;

const VIOLET: u32 = 0x9B7BFF;
/// Steps per second for the replay speeds.
const SPEEDS: [(&str, f32); 4] = [("1/s", 1.0), ("3/s", 3.0), ("8/s", 8.0), ("30/s", 30.0)];
/// At most this many steps are kept (a run's history stays a few tens of MB).
const MAX_STEPS: usize = 150;

/// What one step leaves behind for the replay.
struct Step {
    sigma: f32,
    t: f32,
    seconds: f32,
    /// The noisy sample (planar `c × h × w`) the sampler held after the step.
    latent: (usize, usize, usize, Vec<f32>),
    stages: Vec<StageTime>,
    guided: Option<Guided>,
    /// Cross-attention averaged over the stages, per prompt token: `grid × tokens`.
    attn: Vec<f32>,
    grid: (usize, usize),
    tokens: usize,
    /// Channel 0 before the step, of the network's output and of the clean estimate.
    before: Vec<f32>,
    noise: Vec<f32>,
    clean: Vec<f32>,
    rule: Option<modeldive_engine::sd_sched::Rule>,
}

pub struct LiveSd {
    /// The app-wide clock revision last seen (`Workspace::clock`, steps).
    clock_rev: u64,
    pub prompt: String,
    sync: PromptSync,
    stream: Option<Stream<Event>>,
    steps: Vec<Step>,
    total: usize,
    sigmas: Vec<f32>,
    tokens: Vec<String>,
    token: Option<usize>,
    guidance: f32,
    /// The guidance the shown run was made with (flow models have their own default).
    used_guidance: f32,
    image: Option<(usize, usize, Vec<u32>)>,
    stage_now: Option<(usize, Stage)>,
    /// Playback position in steps (0..=len); None follows the run.
    position: Option<f32>,
    playing: bool,
    speed: usize,
    last: Option<std::time::Instant>,
    /// The shown step's picture: (step, w, h, ARGB).
    shown_rgb: Option<(usize, usize, usize, Vec<u32>)>,
    autostarted: bool,
    /// Set while this is the style being drawn (a diffusion model is open).
    pub active: bool,
    record_request: bool,
    #[cfg(target_os = "macos")]
    recorder: Option<modeldive_ui::mac::video::Recorder>,
    finished_at: Option<f64>,
    failed: bool,
    scaled: bool,
}

impl Step {
    fn after0(&self) -> f32 {
        self.latent.3.first().copied().unwrap_or(0.0)
    }
}

impl Default for LiveSd {
    fn default() -> LiveSd {
        LiveSd {
            clock_rev: 0,
            prompt: std::env::var("MODELDIVE_GEN_PROMPT").unwrap_or_else(|_| "a lighthouse on a cliff at sunset, oil painting".into()),
            sync: PromptSync::default(),
            stream: None,
            steps: Vec::new(),
            total: 0,
            sigmas: Vec::new(),
            tokens: Vec::new(),
            token: std::env::var("MODELDIVE_GEN_TOKEN").ok().and_then(|v| v.parse().ok()),
            guidance: 7.5,
            used_guidance: 7.5,
            image: None,
            stage_now: None,
            position: None,
            playing: false,
            speed: 1,
            last: None,
            shown_rgb: None,
            autostarted: false,
            active: false,
            record_request: std::env::var_os("MODELDIVE_RECORD").is_some(),
            #[cfg(target_os = "macos")]
            recorder: None,
            finished_at: None,
            failed: false,
            scaled: false,
        }
    }
}

#[cfg(target_os = "macos")]
fn now_s() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl LiveSd {
    pub fn busy(&self) -> bool {
        // Not started yet (the pipeline is loading) counts as busy: the run starts on its own.
        (self.stream.is_some() && !super::sd_run::snapshot_ready(self.steps.len())) || self.recording() || (!self.autostarted && !self.failed)
    }

    pub fn snapshot_hold(&self) -> bool {
        self.stream.is_some() && super::sd_run::snapshot_ready(self.steps.len())
    }

    pub fn load_failed(&mut self) {
        self.failed = true;
    }

    pub fn run(&mut self, prompt: Option<&str>) {
        if let Some(p) = prompt {
            self.prompt = p.to_string();
        }
        self.autostarted = false;
        self.steps.clear();
    }

    pub fn context(&self) -> String {
        let mut s = format!("Live view, diffusion style, prompt \"{}\". ", self.prompt);
        let k = self.shown();
        if let Some(st) = k.and_then(|k| self.steps.get(k)) {
            let stages: Vec<String> = st.stages.iter().map(|x| format!("{} {}×{}×{} |a| {:.2} {:.0} ms", stage_name(x.stage), x.stat.h, x.stat.w, x.stat.c, x.stat.magnitude, x.seconds * 1000.0)).collect();
            s.push_str(&format!("Step {} of {} (sigma {:.3}, t {:.0}). UNet stages: {}. ", k.unwrap_or(0) + 1, self.total, st.sigma, st.t, stages.join("; ")));
            if let Some(g) = &st.guided {
                s.push_str(&format!("Guidance {:.1}: conditional |ε| {:.3}, unconditional {:.3}, their gap {:.3}. ", self.guidance, g.cond_mag, g.uncond_mag, g.gap));
            }
        }
        s.push_str(if self.stream.is_some() { "Still running." } else { "Finished." });
        s
    }

    fn recording(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.recorder.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn start(&mut self, pipe: Arc<Pipeline>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        let size = pipe.native_size().min(512);
        let flow = pipe.family.is_flow();
        let (flow_steps, flow_guidance, _) = modeldive_engine::sd_flowpipe::defaults(&pipe);
        let steps = std::env::var("MODELDIVE_GEN_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(if flow { flow_steps } else { 20 });
        let guidance = if flow { flow_guidance } else { self.guidance };
        self.used_guidance = guidance;
        let req = Request { prompt: self.prompt.clone(), negative: "blurry, low quality".into(), steps, guidance, width: size, height: size, seed: 42, preview: Preview::None, maps: true, tile: Some(64), ..Request::default() };
        if let Some(f) = &pipe.flow {
            // Rectified flow: σ runs from 1 to 0 by the scheduler's shift (Flux: by picture size).
            self.scaled = false;
            let seq = (size / pipe.vae.factor / 2).pow(2);
            let flux = pipe.family == modeldive_engine::sd_pipe::Family::Flux;
            let c = &f.sched;
            let mu = (flux || c.dynamic).then(|| modeldive_engine::sd_flow::calculate_shift(seq, c.base_seq, c.max_seq, c.base_shift, c.max_shift));
            let sig = flux.then(|| (0..steps).map(|i| 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps.max(2) - 1) as f64).collect());
            let sched = modeldive_engine::sd_flow::FlowScheduler::new(c.clone(), steps, sig, mu).ok();
            self.sigmas = sched.as_ref().map(|s| s.sigmas[..s.steps()].to_vec()).unwrap_or_default();
            self.total = steps;
            self.steps.clear();
            self.image = None;
            self.position = None;
            self.playing = false;
            self.shown_rgb = None;
            self.finished_at = None;
            self.stream = Some(super::sd_run::spawn(pipe, req));
            return;
        }
        // The whole schedule, so the curve can be drawn before the steps arrive.
        let mut cfg = pipe.scheduler.clone();
        if let Some(k) = req.scheduler {
            cfg = cfg.with_kind(k);
        }
        // Euler-style samplers hold the sample scaled by sqrt(σ² + 1); the picture divides it out.
        self.scaled = matches!(cfg.kind, modeldive_engine::sd_sched::Kind::Euler | modeldive_engine::sd_sched::Kind::EulerAncestral);
        let sched = modeldive_engine::sd_sched::Scheduler::new(cfg, steps).ok();
        self.sigmas = sched.as_ref().map(|s| (0..s.steps()).map(|i| s.sigma_at(i)).collect()).unwrap_or_default();
        self.steps.clear();
        self.total = sched.map_or(steps, |s| s.steps());
        self.image = None;
        self.position = None;
        self.playing = false;
        self.shown_rgb = None;
        self.finished_at = None;
        self.stream = Some(super::sd_run::spawn(pipe, req));
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Event::Tokens(t) => self.tokens = t,
                Event::Step(f) => {
                    if self.steps.len() >= MAX_STEPS {
                        continue;
                    }
                    let (gh, gw) = f.grid;
                    let cells = gh * gw;
                    let all_tok = f.maps.first().map_or(0, |m| m.maps.len() / cells.max(1));
                    // Keep the prompt's own tokens (start, words, end) only.
                    let keep = self.tokens.len().min(all_tok);
                    let mut attn = vec![0f32; cells * keep];
                    for m in &f.maps {
                        for p in 0..cells {
                            for k in 0..keep {
                                attn[p * keep + k] += m.maps.get(p * all_tok + k).copied().unwrap_or(0.0) / f.maps.len() as f32;
                            }
                        }
                    }
                    let (w, hc, data) = f.latent;
                    // The frame stacks every channel; the clean estimate's height gives one's.
                    let h = f.denoised.1.max(1);
                    let ch = (hc / h).max(1);
                    self.steps.push(Step { sigma: f.sigma, t: f.t, seconds: f.seconds, latent: (ch, h, w, data), stages: f.stages, guided: f.guided, attn, grid: (gh, gw), tokens: keep, before: f.before, noise: f.noise.2, clean: f.denoised.2, rule: f.rule });
                }
                Event::Stage(i, st) => self.stage_now = Some((i, st)),
                Event::Done(w, h, px) => self.image = Some((w, h, px)),
                Event::Peak(_) => {}
                Event::Failed(e) => {
                    self.failed = true;
                    ctx.notice = Some((e, 0.0));
                }
            }
        }
        if !open {
            self.stream = None;
            self.stage_now = None;
        }
    }

    fn shown(&self) -> Option<usize> {
        if self.steps.is_empty() {
            return None;
        }
        let p = self.position.unwrap_or(self.steps.len() as f32);
        Some((p.ceil().max(1.0) as usize - 1).min(self.steps.len() - 1))
    }

    /// The main noun of the prompt by default: its longest word.
    fn token(&self) -> usize {
        self.token.unwrap_or_else(|| {
            let n = self.tokens.len();
            (1..n.saturating_sub(1)).max_by_key(|&k| self.tokens[k].trim_end_matches("</w>").chars().filter(|c| c.is_alphabetic()).count()).unwrap_or(1)
        })
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, pipe: Arc<Pipeline>) {
        self.active = true;
        self.pump(ctx);
        let running = self.stream.is_some();
        // One clock with Math, Live and the headset: follow another view's step, publish ours.
        let clk = &ctx.ws.clock;
        if clk.rev != self.clock_rev && clk.source != "live_sd" {
            if let Some(s) = clk.step.filter(|s| *s < self.steps.len()) {
                self.position = Some(s as f32 + 1.0);
            }
        }
        if let Some(k) = self.shown() {
            ctx.ws.tick("live_sd", None, Some(k), running);
        }
        self.clock_rev = ctx.ws.clock.rev;
        let (bar, rest) = r.take_top(46.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let asked = prompt_box(ui, Rect::new(bar.x, bar.y, bar.w, 34.0), ("live-sd", &tr("Generate")), &mut ctx.ws, &mut self.sync, &mut self.prompt, running);
        if asked || (!self.autostarted && self.steps.is_empty() && !running) {
            self.autostarted = true;
            self.start(pipe.clone());
        }
        let (stage, transport) = rest.take_top(rest.h - 46.0);
        ui.canvas.fill_round_rect(stage, 10.0, c(BG));
        self.advance(ui);
        if ctx.settings.equations {
            self.equations(ui, ctx, stage, pipe.family.is_flow());
            self.draw_transport(ui, transport.pad(8.0, 6.0, 8.0, 2.0));
            self.record(ui, ctx, stage);
            return;
        }
        let inner = stage.inset(14.0);
        let (left, right) = inner.take_left(inner.w * 0.40);
        let (mid, right) = right.take_left(right.w * 0.58);
        self.draw_canvas(ui, left);
        if pipe.flow.is_some() {
            self.draw_blocks(ui, mid.pad(12.0, 0.0, 12.0, 0.0), &pipe);
        } else {
            self.draw_unet(ui, mid.pad(12.0, 0.0, 12.0, 0.0), &pipe);
        }
        self.draw_guidance(ui, right);
        self.draw_transport(ui, transport.pad(8.0, 6.0, 8.0, 2.0));
        self.record(ui, ctx, stage);
        if running || self.playing {
            ui.state.animating = true;
        }
    }

    /// The Equations style: the shown step's arithmetic.
    fn equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, flow: bool) {
        use super::eqflow::{families3, Opts};
        let Some(k) = self.shown() else {
            ui.label_center(r, &tr("the first step is on its way"), 11.0, Font::Mono, c(MUTED));
            return;
        };
        let st = &self.steps[k];
        let (_, h, w, latent) = &st.latent;
        let live = self.stream.is_some() || self.playing;
        let o = Opts { view: "Live", knobs: Vec::new(), status: trf("Step {} of {}", &[&(k + 1), &self.total]), live, action: "equations" };
        // The run's first value tells one run from another.
        let key = format!("{k}:{:x}", st.after0().to_bits());
        ctx.eq.show(ui, r, "diffusion", key, &o, || {
            let d = families3::Diffused { index: k, total: self.total, sigma: st.sigma, guidance: self.used_guidance, size: (*h, *w), before: st.before.clone(), output: st.noise.clone(), clean: st.clean.clone(), after: latent[..(h * w).min(latent.len())].to_vec(), pair: st.guided.as_ref().map(|g| (g.cond.clone(), g.uncond.clone())), rule: st.rule, flow };
            Box::new(move || Ok(families3::diffusion(&d)))
        });
        if live {
            ui.state.animating = true;
        }
    }

    fn advance(&mut self, ui: &mut Ui) {
        let now = std::time::Instant::now();
        let dt = self.last.map_or(0.0, |l| now.duration_since(l).as_secs_f32()).min(0.1);
        self.last = Some(now);
        if !self.playing {
            return;
        }
        let len = self.steps.len() as f32;
        let p = self.position.unwrap_or(len) + dt * SPEEDS[self.speed].1;
        if p >= len {
            self.playing = false;
            self.position = None;
        } else {
            self.position = Some(p);
        }
        ui.state.animating = true;
    }

    /// The sample at the shown step, noise → picture, with the token's attention over it.
    fn draw_canvas(&mut self, ui: &mut Ui, r: Rect) {
        ui.label(Rect::new(r.x, r.y, r.w, 14.0), &tr("THE SAMPLE · noise becoming a picture"), 9.5, Font::Bold, c(MUTED));
        let (pic_r, below) = r.pad(0.0, 18.0, 0.0, 0.0).take_top(r.w.min(r.h * 0.62));
        let Some(k) = self.shown() else {
            ui.label_center(pic_r, &tr("the first step is on its way"), 11.0, Font::Mono, c(MUTED));
            return;
        };
        let finished = self.stream.is_none() && self.position.is_none() && self.image.is_some();
        if self.shown_rgb.as_ref().is_none_or(|s| s.0 != k) {
            let (ch, h, w, data) = &self.steps[k].latent;
            let mut m = Map::from_planar(*ch, *h, *w, data);
            let s = self.steps[k].sigma;
            if self.scaled {
                m.data.iter_mut().for_each(|v| *v /= (s * s + 1.0).sqrt());
            }
            let px = super::sd_run::argb(&if m.c == 16 { modeldive_engine::sd_flowpipe::latent_rgb16(&m) } else { modeldive_engine::sd_vae::latent_rgb(&m, false) });
            self.shown_rgb = Some((k, *w, *h, px));
        }
        let pr = fit(pic_r, 1, 1);
        match (&self.image, &self.shown_rgb) {
            (Some((w, h, px)), _) if finished => ui.canvas.draw_image(px, *w, *h, pr, false),
            (_, Some((_, w, h, px))) => ui.canvas.draw_image(px, *w, *h, pr, true),
            _ => {}
        }
        let st = &self.steps[k];
        let tok = self.token().min(st.tokens.saturating_sub(1));
        let (gh, gw) = st.grid;
        if st.tokens > 0 && gh * gw > 0 {
            let plane: Vec<f32> = (0..gh * gw).map(|p| st.attn[p * st.tokens + tok]).collect();
            let top = super::media::ceiling(&plane);
            let over: Vec<u32> = plane.iter().map(|&v| modeldive_ui::canvas::pixel(c(VIOLET).with_alpha(0.7 * (v / top).clamp(0.0, 1.0).powf(0.8)))).collect();
            ui.canvas.draw_image(&over, gw, gh, pr, false);
        }
        ui.canvas.stroke_round_rect(pr, 4.0, 1.0, c(INK).with_alpha(0.15));
        // Token chips: which word's attention lies over the picture.
        let (chips, curve) = below.pad(0.0, 6.0, 0.0, 0.0).take_top(44.0);
        let mut x = chips.x;
        let mut y = chips.y;
        for (i, t) in self.tokens.iter().enumerate().take(st.tokens) {
            let word = t.trim_end_matches("</w>");
            let w = ui.text_width(word, 10.0, Font::Mono) + 12.0;
            if x + w > chips.right() {
                x = chips.x;
                y += 20.0;
            }
            let cr = Rect::new(x, y, w, 18.0);
            let on = i == tok;
            ui.canvas.fill_round_rect(cr, 4.0, if on { c(VIOLET).with_alpha(0.35) } else { c(INK).with_alpha(if ui.hover(cr) { 0.1 } else { 0.04 }) });
            ui.label_center(cr, word, 10.0, Font::Mono, c(INK));
            if ui.clicked(cr) {
                self.token = Some(i);
            }
            x += w + 3.0;
        }
        self.draw_sigmas(ui, curve.pad(0.0, 6.0, 0.0, 0.0), k);
    }

    /// The sigma schedule with the shown step on it.
    fn draw_sigmas(&self, ui: &mut Ui, r: Rect, k: usize) {
        let k_sig = self.steps.get(k).map_or(0.0, |s| s.sigma);
        ui.label(Rect::new(r.x, r.y, r.w, 12.0), &trf("noise level σ = {} · step {} of {}", &[&format!("{k_sig:.2}"), &(k + 1), &self.total]), 9.5, Font::Mono, c(MUTED));
        let g = r.pad(0.0, 16.0, 0.0, 4.0);
        if self.sigmas.len() < 2 || g.h < 10.0 {
            return;
        }
        ui.canvas.fill_round_rect(g, 4.0, c(PANEL));
        let top = self.sigmas.iter().fold(1e-6f32, |m, &v| m.max(v)).sqrt();
        let n = self.sigmas.len();
        let at = |i: usize| (g.x + 6.0 + (g.w - 12.0) * i as f32 / (n - 1) as f32, g.bottom() - 4.0 - (g.h - 8.0) * self.sigmas[i].sqrt() / top);
        for i in 1..n {
            let (a, b) = (at(i - 1), at(i));
            ui.canvas.line(a.0, a.1, b.0, b.1, 1.5, c(if i <= k { TEAL } else { MUTED }).with_alpha(if i <= k { 1.0 } else { 0.4 }));
        }
        let p = at(k.min(n - 1));
        ui.canvas.fill_circle(p.0, p.1, 4.0, c(ORANGE));
    }

    /// Which stage to light: the one running now (live) or a sweep through the shown step.
    fn lit(&self, st: Option<&Step>) -> Option<Stage> {
        if self.position.is_none() && self.stream.is_some() {
            return self.stage_now.map(|(_, s)| s);
        }
        let frac = self.position.map_or(1.0, |p| p - p.floor());
        st.and_then(|s| {
            let total: f32 = s.stages.iter().map(|x| x.seconds).sum::<f32>().max(1e-6);
            let mut acc = 0.0;
            s.stages.iter().find(|x| {
                acc += x.seconds / total;
                acc >= frac
            })
        })
        .map(|x| x.stage)
    }

    /// A diffusion transformer as its stack of blocks: joint (two-stream) blocks drawn as an
    /// image lane and a text lane meeting in attention, then Flux's single-stream blocks; each
    /// lit by its activation magnitude this step.
    fn draw_blocks(&self, ui: &mut Ui, r: Rect, pipe: &Pipeline) {
        let Some(f) = &pipe.flow else { return };
        ui.label(Rect::new(r.x, r.y, r.w, 14.0), &tr("THE TRANSFORMER · each block this step"), 9.5, Font::Bold, c(MUTED));
        let area = r.pad(0.0, 20.0, 0.0, 16.0);
        let st = self.shown().and_then(|k| self.steps.get(k));
        let lit = self.lit(st);
        let (nj, ns) = (f.dit.joint.len(), f.dit.single.len());
        let total = (nj + ns).max(1);
        let rows_fit = ((area.h / 26.0).floor() as usize).max(1);
        let cols = total.div_ceil(rows_fit).max(1);
        let rows = total.div_ceil(cols);
        let cw = area.w / cols as f32;
        let rh = (area.h / rows as f32).min(44.0);
        let top_mag = st.map_or(1.0, |s| s.stages.iter().fold(1e-6f32, |m, x| m.max(x.stat.magnitude)));
        for k in 0..total {
            let stage = if k < nj { Stage::Block(k) } else { Stage::Single(k - nj) };
            let (col, row) = (k / rows, k % rows);
            let rect = Rect::new(area.x + col as f32 * cw, area.y + row as f32 * rh, cw - 6.0, rh - 4.0);
            let info = st.and_then(|s| s.stages.iter().find(|x| x.stage == stage));
            let m = info.map_or(0.0, |i| (i.stat.magnitude / top_mag).clamp(0.0, 1.0));
            let on = lit == Some(stage);
            let colr = c(TEAL).mix(c(ORANGE), m);
            ui.canvas.fill_round_rect(rect, 5.0, colr.with_alpha(0.12 + 0.55 * m));
            ui.canvas.stroke_round_rect(rect, 5.0, if on { 2.5 } else { 1.0 }, if on { c(INK) } else { colr.with_alpha(0.7) });
            if k < nj {
                // Two streams: image (left lane) and text (right lane), one attention between them.
                let mx = rect.x + rect.w * 0.62;
                ui.canvas.line(mx, rect.y + 3.0, mx, rect.bottom() - 3.0, 1.0, c(INK).with_alpha(0.25));
                ui.label(Rect::new(mx + 4.0, rect.y + 2.0, rect.right() - mx - 6.0, 11.0), &tr("text"), 8.5, Font::Mono, c(MUTED));
            }
            let name = if k < nj { trf("joint {}", &[&k]) } else { trf("single {}", &[&(k - nj)]) };
            ui.label(Rect::new(rect.x + 5.0, rect.y + 2.0, rect.w * 0.6, 11.0), &name, 9.0, Font::Medium, c(INK));
            if let (Some(i), true) = (info, rect.h > 26.0) {
                ui.label(Rect::new(rect.x + 5.0, rect.y + 14.0, rect.w * 0.6, 11.0), &format!("|a| {:.2} · {:.0} ms", i.stat.magnitude, i.seconds * 1000.0), 8.5, Font::Mono, c(INK));
            }
            if ui.hover(rect) {
                ui.tip_here(if k < nj {
                    tr("A joint block: image and text keep their own weights and meet in one attention; colour is the image stream's mean |activation|")
                } else {
                    tr("A single-stream block: text and image as one sequence, attention and MLP in parallel")
                });
            }
        }
        if let Some(s) = st {
            let total: f32 = s.stages.iter().map(|x| x.seconds).sum();
            ui.label(Rect::new(area.x, area.bottom() + 2.0, area.w, 12.0), &trf("conditional pass {} s · whole step {} s (both passes and the sampler)", &[&format!("{total:.2}"), &format!("{:.2}", s.seconds)]), 9.0, Font::Mono, c(MUTED));
        }
    }

    /// The UNet as a U: down stages on the left, mid at the bottom, up stages on the right.
    fn draw_unet(&self, ui: &mut Ui, r: Rect, pipe: &Pipeline) {
        ui.label(Rect::new(r.x, r.y, r.w, 14.0), &tr("THE UNET · each stage this step"), 9.5, Font::Bold, c(MUTED));
        let area = r.pad(0.0, 20.0, 0.0, 0.0);
        let k = self.shown();
        let st = k.and_then(|k| self.steps.get(k));
        let downs = pipe.unet.down.len();
        let ups = pipe.unet.up.len();
        let levels = downs.max(ups).max(1);
        let row_h = area.h / (levels + 1) as f32;
        // Which stage is lit: the one running now (live) or a sweep through the shown step.
        let lit: Option<Stage> = if self.position.is_none() && self.stream.is_some() {
            self.stage_now.map(|(_, s)| s)
        } else {
            let frac = self.position.map_or(1.0, |p| p - p.floor());
            st.and_then(|s| {
                let total: f32 = s.stages.iter().map(|x| x.seconds).sum::<f32>().max(1e-6);
                let mut acc = 0.0;
                s.stages.iter().find(|x| {
                    acc += x.seconds / total;
                    acc >= frac
                })
            })
            .map(|x| x.stage)
        };
        let top_mag = st.map_or(1.0, |s| s.stages.iter().fold(1e-6f32, |m, x| m.max(x.stat.magnitude)));
        let node = |ui: &mut Ui, rect: Rect, stage: Stage| {
            let info = st.and_then(|s| s.stages.iter().find(|x| x.stage == stage));
            let k = info.map_or(0.0, |i| (i.stat.magnitude / top_mag).clamp(0.0, 1.0));
            let on = lit == Some(stage);
            let col = c(TEAL).mix(c(ORANGE), k);
            ui.canvas.fill_round_rect(rect, 6.0, col.with_alpha(0.12 + 0.55 * k));
            ui.canvas.stroke_round_rect(rect, 6.0, if on { 2.5 } else { 1.0 }, if on { c(INK) } else { col.with_alpha(0.7) });
            ui.label(Rect::new(rect.x + 6.0, rect.y + 3.0, rect.w - 12.0, 12.0), &stage_name(stage), 10.0, Font::Medium, c(INK));
            if let Some(i) = info {
                ui.label(Rect::new(rect.x + 6.0, rect.y + 16.0, rect.w - 12.0, 11.0), &format!("{}×{}×{}", i.stat.h, i.stat.w, i.stat.c), 9.0, Font::Mono, c(MUTED));
                ui.label(Rect::new(rect.x + 6.0, rect.y + 28.0, rect.w - 12.0, 11.0), &format!("|a| {:.2} · {:.0} ms", i.stat.magnitude, i.seconds * 1000.0), 9.0, Font::Mono, c(INK));
            }
            if ui.hover(rect) {
                ui.tip_here(tr("Mean absolute activation as the stage hands on (colour, against this step's largest) and the time the conditional pass spent in it"));
            }
        };
        let col_w = (area.w * 0.42).min(220.0);
        let mut centres: Vec<(f32, f32)> = Vec::new();
        for i in 0..downs {
            let w = col_w * (1.0 - 0.12 * i as f32);
            let rect = Rect::new(area.x + (col_w - w) / 2.0, area.y + i as f32 * row_h, w, (row_h - 10.0).min(44.0));
            node(ui, rect, Stage::Down(i));
            centres.push((rect.x + rect.w / 2.0, rect.bottom()));
        }
        let mid = Rect::new(area.x + area.w / 2.0 - col_w * 0.32, area.y + levels as f32 * row_h, col_w * 0.64, (row_h - 10.0).min(44.0));
        node(ui, mid, Stage::Mid);
        for i in 0..ups {
            let lvl = ups - 1 - i;
            let w = col_w * (1.0 - 0.12 * lvl as f32);
            let rect = Rect::new(area.right() - col_w + (col_w - w) / 2.0, area.y + lvl as f32 * row_h, w, (row_h - 10.0).min(44.0));
            node(ui, rect, Stage::Up(i));
            // The skip connection across the U at this level.
            if let Some(&(x0, y0)) = centres.get(lvl) {
                ui.canvas.line(x0 + col_w * 0.3, y0 - 20.0, rect.x, rect.y + 20.0, 1.0, c(INK).with_alpha(0.12));
            }
        }
        let path_col = c(INK).with_alpha(0.25);
        ui.canvas.line(area.x + col_w / 2.0, area.y + (levels - 1) as f32 * row_h + 44.0, mid.x, mid.y + 20.0, 1.5, path_col);
        ui.canvas.line(mid.right(), mid.y + 20.0, area.right() - col_w / 2.0, area.y + (levels - 1) as f32 * row_h + 44.0, 1.5, path_col);
        if let Some(s) = st {
            let total: f32 = s.stages.iter().map(|x| x.seconds).sum();
            ui.label(Rect::new(area.x, area.bottom() - 12.0, area.w, 12.0), &trf("conditional pass {} s · whole step {} s (both passes and the sampler)", &[&format!("{total:.2}"), &format!("{:.2}", s.seconds)]), 9.0, Font::Mono, c(MUTED));
        }
    }

    /// The two predictions and where guidance takes them.
    fn draw_guidance(&self, ui: &mut Ui, r: Rect) {
        ui.label(Rect::new(r.x, r.y, r.w, 14.0), &tr("GUIDANCE · two predictions meet"), 9.5, Font::Bold, c(MUTED));
        let Some(g) = self.shown().and_then(|k| self.steps.get(k)).and_then(|s| s.guided.as_ref()) else {
            ui.label_center(r, &tr("no unconditional pass (guidance 1 or a guidance-distilled model)"), 10.0, Font::Mono, c(MUTED));
            return;
        };
        let (_, h, w, _) = &self.steps[0].latent;
        let cell = ((r.w - 16.0) / 2.0).min((r.h - 120.0) / 2.0).max(20.0);
        let guided: Vec<f32> = g.uncond.iter().zip(&g.cond).map(|(u, c)| u + self.guidance * (c - u)).collect();
        let pics = [(format!("c · {}", tr("with the prompt")), &g.cond, TEAL), (format!("u · {}", tr("without it (negative prompt)")), &g.uncond, VIOLET)];
        for (i, (label, v, col)) in pics.iter().enumerate() {
            let x = r.x + i as f32 * (cell + 16.0);
            let pr = Rect::new(x, r.y + 34.0, cell, cell);
            ui.label(Rect::new(x, r.y + 20.0, cell + 14.0, 12.0), label, 9.0, Font::Mono, c(*col));
            ui.canvas.draw_image(&super::gen_draw::signed(v), *w, *h, pr, false);
        }
        let y2 = r.y + 34.0 + cell + 22.0;
        ui.label(Rect::new(r.x, y2 - 14.0, r.w, 12.0), &format!("u + {:.1} × (c − u)", self.guidance), 9.0, Font::Mono, c(ORANGE));
        let gr = Rect::new(r.x + (cell + 16.0) / 2.0, y2, cell, cell);
        ui.canvas.draw_image(&super::gen_draw::signed(&guided), *w, *h, gr, false);
        ui.canvas.line(r.x + cell / 2.0, r.y + 34.0 + cell, gr.x + cell * 0.3, gr.y, 1.5, c(TEAL).with_alpha(0.6));
        ui.canvas.line(r.x + cell * 1.5 + 16.0, r.y + 34.0 + cell, gr.x + cell * 0.7, gr.y, 1.5, c(VIOLET).with_alpha(0.6));
        // Magnitudes: the two predictions and their gap (what guidance multiplies).
        let mut y = gr.bottom() + 10.0;
        let top = g.cond_mag.max(g.uncond_mag).max(g.gap).max(1e-6);
        for (label, v, col) in [("|c|", g.cond_mag, TEAL), ("|u|", g.uncond_mag, VIOLET), ("|c − u|", g.gap, ORANGE)] {
            if y + 14.0 > r.bottom() {
                break;
            }
            ui.label(Rect::new(r.x, y, 70.0, 12.0), label, 9.0, Font::Mono, c(MUTED));
            let bw = (r.w - 130.0).max(10.0) * v / top;
            ui.canvas.fill_round_rect(Rect::new(r.x + 72.0, y + 2.0, bw, 8.0), 3.0, c(col));
            ui.label(Rect::new(r.x + 76.0 + bw, y, 60.0, 12.0), &format!("{v:.3}"), 9.0, Font::Mono, c(INK));
            y += 16.0;
        }
    }

    fn draw_transport(&mut self, ui: &mut Ui, r: Rect) {
        use crate::components::playback::{transport, Event as Ev, Transport};
        let len = self.steps.len();
        if len == 0 {
            return;
        }
        let speeds: Vec<String> = SPEEDS.iter().map(|(n, _)| n.to_string()).collect();
        let full = if self.stream.is_some() { self.total.max(len) } else { len };
        let pos = self.position.unwrap_or(len as f32);
        let mags: Vec<f32> = self.steps.iter().map(|s| s.guided.as_ref().map_or(0.0, |g| g.gap)).collect();
        let top = mags.iter().fold(1e-6f32, |m, &v| m.max(v));
        let ticks = |i: usize| -> Color { mags.get(i).map_or(c(INK).with_alpha(0.0), |&v| c(TEAL).mix(c(ORANGE), v / top)) };
        let tip = |i: usize| self.steps.get(i).map(|s| trf("step {} · σ {} · {} s", &[&(i + 1), &format!("{:.2}", s.sigma), &format!("{:.2}", s.seconds)])).unwrap_or_default();
        let bar = Transport { playing: self.playing, position: pos, len: full, speeds: &speeds, speed: self.speed, start: true, ticks: Some(&ticks), segments: None, tip: Some(&tip), count: format!("{} / {}", pos.ceil() as usize, full), extra_w: 76.0, ink: c(INK), accent: c(VIOLET) };
        let (events, slot) = transport(ui, r, id("live-sd-transport"), &bar);
        for e in events {
            match e {
                Ev::Start => self.position = Some(0.0),
                Ev::Back => {
                    self.playing = false;
                    self.position = Some((pos.ceil() - 1.0).max(1.0));
                }
                Ev::Toggle => {
                    if !self.playing && self.position.is_none() {
                        self.position = Some(0.0);
                    }
                    self.playing = !self.playing;
                }
                Ev::Next => {
                    self.playing = false;
                    let p = (pos.floor() + 1.0).min(len as f32);
                    self.position = if p >= len as f32 { None } else { Some(p) };
                }
                Ev::Speed(k) => {
                    self.speed = k;
                    self.playing = true;
                    if self.position.is_none() {
                        self.position = Some(0.0);
                    }
                }
                Ev::Seek(p) => {
                    self.playing = false;
                    self.position = if p >= len as f32 { None } else { Some(p.max(0.0)) };
                }
            }
        }
        let rec = Rect::new(slot.x, slot.y + (slot.h - 22.0) / 2.0, slot.w, 22.0);
        let on = self.recording();
        ui.canvas.fill_round_rect(rec, 6.0, c(ORANGE).with_alpha(if on { 0.35 } else if ui.hover(rec) { 0.15 } else { 0.05 }));
        ui.label_center(rec, if on { "■ REC" } else { "● REC" }, 10.5, Font::Mono, c(if on { INK } else { ORANGE }));
        if ui.clicked(rec) {
            self.record_request = true;
        }
    }

    /// Record the stage: start/stop on request; a snapshot run (`MODELDIVE_RECORD`) stops by
    /// itself a moment after the picture is finished.
    fn record(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        #[cfg(target_os = "macos")]
        {
            let now = now_s();
            if std::mem::take(&mut self.record_request) {
                if let Some(rec) = self.recorder.take() {
                    match rec.finish() {
                        Ok(p) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Recording saved to {}", &[&p.display()])),
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                } else {
                    let half = ctx.settings.record_scale == 1;
                    let k = if half { 2.0 } else { 1.0 };
                    let (w, h) = ((r.w * ui.canvas.scale / k) as usize, (r.h * ui.canvas.scale / k) as usize);
                    let path = match std::env::var("MODELDIVE_RECORD") {
                        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
                        _ => std::path::PathBuf::from(&ctx.settings.record_folder).join(format!("ModelDive Live diffusion {}.mp4", crate::bench::now_string().replace(':', ".").replace(" UTC", ""))),
                    };
                    match modeldive_ui::mac::video::Recorder::start(&path, w, h, ctx.settings.record_fps, half) {
                        Ok(rec) => self.recorder = Some(rec),
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                }
            }
            if self.stream.is_none() && self.image.is_some() && self.finished_at.is_none() {
                self.finished_at = Some(now);
            }
            if let Some(rec) = self.recorder.as_mut() {
                rec.frame(ui.canvas, r, now);
                ui.state.animating = true;
                if std::env::var_os("MODELDIVE_RECORD").is_some() && self.finished_at.is_some_and(|t| now - t > 1.5) {
                    self.record_request = true;
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ui, ctx, r);
            self.record_request = false;
        }
    }
}

// The headset scene (6k round two): every kept denoising step as a plane of its real latent
// (channel 0, and the channel mean), with the step's sigma, timings and cross-attention.
impl LiveSd {
    pub fn xr_scene(&self, model: &str) -> Option<crate::xr::scene::Scene> {
        use crate::xr::halls::{diffusion, DiffusionHall, DiffusionStep};
        Some(diffusion(&DiffusionHall {
            model: model.into(),
            steps: self.steps.iter().map(|s| DiffusionStep { sigma: s.sigma, t: s.t, seconds: s.seconds, latent: s.latent.clone(), attn: s.attn.clone(), grid: s.grid, tokens: s.tokens }).collect(),
            total: self.total,
            shown: self.shown(),
            words: self.tokens.clone(),
            word: self.token,
            sigmas: self.sigmas.clone(),
            guidance: self.guidance,
            image: self.image.clone(),
        }))
    }
}
