//! The Generate view for Stable Diffusion pipelines: a prompt and negative prompt, steps,
//! guidance, size, seed and sampler; the picture forms step by step (a preview of the clean
//! estimate each step, labelled approximate or VAE), with a step scrubber and playback; and,
//! looking inside, cross-attention per prompt token, the predicted noise against the clean
//! estimate, the latent channels and the noise schedule. Generation runs on worker threads.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::sd_pipe::{Pipeline, Preview, Request};
use modeldive_engine::sd_sched::{Kind, KINDS};
use modeldive_engine::sd_unet::Stage;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::gen_extras::{Extras, MaskFrom};
use super::media::{c, panel, stage, MUTED};
use super::sd_run::{Event, Frame};
use super::View;
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, ModelKind, Runner};

pub struct Generate {
    pub prompt: String,
    pub negative: String,
    steps: f32,
    guidance: f32,
    seed: String,
    size: usize,
    sampler: usize,
    /// Step previews: 0 approximate colours, 1 TAESD, 2 the full VAE.
    preview: usize,
    img2img: bool,
    strength: f32,
    stream: Option<Stream<Event>>,
    pub(super) frames: Vec<Frame>,
    pub(super) tokens: Vec<String>,
    pub(super) image: Option<(usize, usize, Vec<u32>)>,
    pub(super) total: usize,
    /// Shown step (None = follow the newest).
    shown: Option<usize>,
    playing: bool,
    play_t: f64,
    tab: usize,
    pub(super) token: usize,
    stage_now: Option<(usize, Stage)>,
    started: f64,
    autostarted: bool,
    /// `MODELDIVE_FILE` (a starting picture for tests) has been put in the workspace.
    file_env: bool,
    measured: Option<u64>,
    pub(super) extras: Extras,
    /// The adapters of the pipeline in use, and the attention options the shown run used.
    loaded: Vec<(String, f32)>,
    pub(super) ran_head: Option<usize>,
    pub(super) ran_uncond: bool,
    /// Size of the last run (the memory figure compares like with like).
    ran_size: usize,
    /// When the shown picture was finished (a recording ends a moment later).
    finished_at: Option<f64>,
    /// GANs and normalising flows.
    pub(super) gan: super::gen_gan::GanMode,
    /// SD3 / Flux: the model's step and guidance defaults have been applied; the flow
    /// scheduler's shift (None = the model's); T5 left out.
    flow_defaults: bool,
    flow_shift: Option<f32>,
    no_t5: bool,
    /// Queued by `act("generate")` when the pipeline is still loading; triggered once ready in `draw`.
    pending_generate: bool,
}

/// Flow-scheduler shifts the sampler button cycles through (None = the model's own).
const SHIFTS: [Option<f32>; 5] = [None, Some(1.0), Some(2.0), Some(3.0), Some(6.0)];

fn shift_label(s: Option<f32>) -> String {
    match s {
        None => tr("flow Euler · model shift"),
        Some(v) => trf("flow Euler · shift {}", &[&format!("{v:.0}")]),
    }
}

impl Default for Generate {
    fn default() -> Generate {
        Generate {
            prompt: std::env::var("MODELDIVE_GEN_PROMPT").unwrap_or_else(|_| "a lighthouse on a cliff at sunset, oil painting".into()),
            negative: "blurry, low quality".into(),
            steps: std::env::var("MODELDIVE_GEN_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20.0),
            guidance: 7.5,
            seed: "42".into(),
            size: 0,
            sampler: 0,
            preview: match std::env::var("MODELDIVE_GEN_PREVIEW").as_deref() {
                Ok("taesd") => 1,
                Ok("vae") => 2,
                _ => 0,
            },
            img2img: std::env::var_os("MODELDIVE_GEN_MASK").is_some() || std::env::var_os("MODELDIVE_GEN_IMG2IMG").is_some(),
            strength: std::env::var("MODELDIVE_GEN_STRENGTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6),
            stream: None,
            frames: Vec::new(),
            tokens: Vec::new(),
            image: None,
            total: 0,
            shown: None,
            playing: false,
            play_t: 0.0,
            tab: std::env::var("MODELDIVE_GEN_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            token: std::env::var("MODELDIVE_GEN_TOKEN").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            stage_now: None,
            started: 0.0,
            autostarted: false,
            file_env: false,
            measured: None,
            extras: Extras::default(),
            loaded: Vec::new(),
            ran_head: None,
            ran_uncond: false,
            ran_size: 0,
            finished_at: None,
            gan: super::gen_gan::GanMode::default(),
            flow_defaults: false,
            flow_shift: None,
            no_t5: false,
            pending_generate: false,
        }
    }
}

const TABS: [&str; 5] = [mark("Picture"), mark("Attention"), mark("Noise and latents"), mark("Schedule"), mark("LoRA and mask")];

pub(super) fn fit(r: Rect, w: usize, h: usize) -> Rect {
    let aspect = w as f32 / h.max(1) as f32;
    let (mut dw, mut dh) = (r.w, r.w / aspect);
    if dh > r.h {
        dh = r.h;
        dw = dh * aspect;
    }
    Rect::new(r.x + (r.w - dw) / 2.0, r.y + (r.h - dh) / 2.0, dw, dh)
}

impl Generate {
    /// The shared pipeline with this view's LoRA adapters (reloads when they changed).
    fn pipeline(&mut self, ctx: &mut Ctx) -> Option<Result<Arc<Pipeline>, String>> {
        let m = ctx.model.as_mut()?;
        match m.diffusion(&self.extras.loras) {
            Runner::Ready(p) => {
                self.loaded = self.extras.loras.clone();
                Some(Ok(p))
            }
            Runner::Failed(e) => Some(Err(e)),
            Runner::Loading(..) => None,
        }
    }

    /// The adapters of the pipeline in use (they differ from the chosen ones until it reloads).
    fn loaded_loras(&self, ctx: &Ctx) -> Vec<(String, f32)> {
        ctx.model.as_ref().and_then(|m| m.diffusion.as_ref()).map_or_else(|| self.loaded.clone(), |(l, _)| l.clone())
    }

    fn start(&mut self, ctx: &mut Ctx, pipe: Arc<Pipeline>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        let size = if self.size == 0 { pipe.native_size().min(512) } else { self.size };
        let step = pipe.size_step();
        let size = (size / step).max(1) * step;
        if let Some(f) = self.extras.taesd.clone().filter(|f| pipe.taesd_path().as_deref() != Some(std::path::Path::new(f))) {
            if let Err(e) = pipe.set_taesd(std::path::Path::new(&f)) {
                ctx.notify(modeldive_ui::NoticeKind::Warning, trf("TAESD not loaded: {}", &[&e]));
                self.extras.taesd = None;
            }
        }
        let mut req = Request {
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            steps: self.steps.round().max(1.0) as usize,
            guidance: self.guidance,
            width: size,
            height: size,
            seed: self.seed.trim().parse().unwrap_or(0),
            scheduler: Some(KINDS[self.sampler % KINDS.len()]),
            preview: [Preview::Approx, Preview::Taesd, Preview::Vae][self.preview.min(2)],
            maps: true,
            tile: Some(64),
            ..Request::default()
        };
        if KINDS[self.sampler % KINDS.len()] == Kind::DpmPP2M {
            req.karras = Some(true);
        }
        if pipe.family.is_flow() {
            req.scheduler = None;
            req.shift = self.flow_shift;
            req.no_t5 = self.no_t5;
        }
        req.map_head = self.extras.head;
        req.map_uncond = self.extras.uncond;
        req.native_maps = self.extras.native;
        self.ran_head = self.extras.head;
        self.ran_uncond = self.extras.uncond && self.guidance > 1.0;
        self.ran_size = size;
        let picture = picture_of(ctx);
        let inpaint = self.extras.mask != MaskFrom::None;
        if (self.img2img || inpaint) && !picture.is_empty() {
            match modeldive_engine::image::open(std::path::Path::new(&picture)) {
                Ok(img) => {
                    let img = img.resize_with(size, size, modeldive_engine::image::Filter::Lanczos);
                    req.init = Some((size, size, img.rgb.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()));
                    req.strength = self.strength;
                }
                Err(e) => ctx.notice = Some((e.to_string(), 0.0)),
            }
            let mask = match &self.extras.mask {
                MaskFrom::File(f) => Some(modeldive_engine::sd_mask::load(std::path::Path::new(f), false, size, size)),
                MaskFrom::Alpha => Some(modeldive_engine::sd_mask::load(std::path::Path::new(&picture), true, size, size)),
                MaskFrom::None => None,
            };
            match mask {
                Some(Ok(m)) => req.mask = Some(m),
                Some(Err(e)) => ctx.notice = Some((e.to_string(), 0.0)),
                None => {}
            }
        }
        self.frames.clear();
        self.finished_at = None;
        self.measured = None;
        self.image = None;
        self.shown = None;
        self.total = req.steps;
        self.started = ui_now();
        self.stream = Some(super::sd_run::spawn(pipe, req));
        if self.extras.recording() || std::env::var_os("MODELDIVE_GEN_RECORD").is_some() {
            self.extras.record_request = !self.extras.recording();
        }
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                Event::Tokens(t) => self.tokens = t,
                Event::Step(f) => {
                    self.total = self.total.max(self.frames.len() + 1);
                    // Own-resolution maps are kept for the newest step only (bounded memory).
                    if let Some(prev) = self.frames.last_mut() {
                        prev.native = Vec::new();
                    }
                    self.frames.push(*f);
                }
                Event::Stage(i, st) => self.stage_now = Some((i, st)),
                Event::Done(w, h, px) => self.image = Some((w, h, px)),
                Event::Peak(b) => self.measured = (b > 0).then_some(b),
                Event::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
            self.stage_now = None;
        }
    }

    pub(super) fn shown_index(&self) -> Option<usize> {
        if self.frames.is_empty() {
            return None;
        }
        Some(self.shown.unwrap_or(self.frames.len() - 1).min(self.frames.len() - 1))
    }

    fn controls(&mut self, ui: &mut Ui, ctx: &Ctx, r: Rect, pipe: &Arc<Pipeline>) -> bool {
        let (row1, rest) = r.take_top(34.0);
        let row1 = crate::components::header::ask_chip(ui, row1);
        let (row2, rest) = rest.take_top(34.0);
        let (row3, rest) = rest.take_top(30.0);
        let (row4, _) = rest.take_top(30.0);
        let go_w = ui.button_width(&tr("Generate")).max(110.0);
        let (go, field) = row1.take_right(go_w);
        ui.text_field(id("gen-prompt"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.prompt, &tr("What to draw"));
        let mut start = false;
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Generate"), ButtonKind::Primary) {
            start = true;
        }
        let (seed, neg) = row2.take_right(150.0);
        let neg = if pipe.flow.as_ref().is_some_and(|f| f.t5.is_some()) {
            let (t5b, neg) = neg.take_right(96.0);
            let tb = t5b.pad(0.0, 3.0, 8.0, 3.0);
            if ui.button(tb, &tr(if self.no_t5 { mark("T5 off") } else { mark("T5 on") }), ButtonKind::Normal) {
                self.no_t5 = !self.no_t5;
            }
            ui.tooltip(tb, tr("Leave T5 out: zero states, as diffusers does (less memory, weaker prompt following)"));
            neg
        } else {
            neg
        };
        ui.text_field(id("gen-negative"), neg.pad(0.0, 3.0, 8.0, 3.0), &mut self.negative, &tr(if pipe.family == modeldive_engine::sd_pipe::Family::Flux { mark("Flux reads no negative prompt") } else { mark("What to avoid (negative prompt)") }));
        ui.text_field(id("gen-seed"), seed.pad(0.0, 3.0, 0.0, 3.0), &mut self.seed, &tr("seed"));
        // Steps, guidance, size, sampler, preview, image to image.
        let w = row3.w / 6.0;
        let cell = |k: f32| Rect::new(row3.x + k * w, row3.y, w - 8.0, 24.0);
        let lab = |ui: &mut Ui, r: Rect, s: String| ui.label(Rect::new(r.x, r.y - 1.0, r.w, 10.0), &s, 9.0, Font::Mono, c(MUTED));
        lab(ui, cell(0.0), trf("steps {}", &[&(self.steps.round() as usize)]));
        ui.slider(id("gen-steps"), cell(0.0).pad(0.0, 10.0, 0.0, 0.0), &mut self.steps, 1.0, 50.0);
        lab(ui, cell(1.0), trf("guidance {}", &[&format!("{:.1}", self.guidance)]));
        ui.slider(id("gen-guidance"), cell(1.0).pad(0.0, 10.0, 0.0, 0.0), &mut self.guidance, 0.0, 15.0);
        let native = pipe.native_size();
        let sizes = [native.min(512) / 2, native.min(512), native];
        let shown = if self.size == 0 { native.min(512) } else { self.size };
        lab(ui, cell(2.0), trf("size {}", &[&format!("{shown}×{shown}")]));
        let mut si = sizes.iter().position(|&s| s == shown).unwrap_or(1) as f32;
        if ui.slider(id("gen-size"), cell(2.0).pad(0.0, 10.0, 0.0, 0.0), &mut si, 0.0, 2.0) {
            self.size = sizes[(si.round() as usize).min(2)];
        }
        lab(ui, cell(3.0), tr("sampler"));
        if pipe.family.is_flow() {
            let sb = cell(3.0).pad(0.0, 10.0, 0.0, -2.0);
            if ui.button(sb, &shift_label(self.flow_shift), ButtonKind::Normal) {
                let k = SHIFTS.iter().position(|&x| x == self.flow_shift).unwrap_or(0);
                self.flow_shift = SHIFTS[(k + 1) % SHIFTS.len()];
            }
            ui.tooltip(sb, tr("Flow-matching Euler; a larger shift puts more steps at high noise (Flux shifts by size itself)"));
        } else if ui.button(cell(3.0).pad(0.0, 10.0, 0.0, -2.0), KINDS[self.sampler % KINDS.len()].label(), ButtonKind::Normal) {
            self.sampler = (self.sampler + 1) % KINDS.len();
        }
        lab(ui, cell(4.0), tr("preview"));
        let names = [mark("fast (approx.)"), mark("TAESD (near-exact)"), mark("VAE (exact)")];
        let pb = cell(4.0).pad(0.0, 10.0, 0.0, -2.0);
        if ui.button(pb, &tr(names[self.preview.min(2)]), ButtonKind::Normal) {
            self.preview = (self.preview + 1) % 3;
            // TAESD needs a file: one beside the model, or the user picks one.
            if self.preview == 1 && pipe.taesd_path().is_none() && self.extras.taesd.is_none() {
                self.extras.picking = Some(super::gen_extras::Pick::Taesd);
                modeldive_ui::request_open(false);
            }
        }
        ui.tooltip(pb, match (self.preview, pipe.taesd_path()) {
            (1, Some(p)) => trf("TAESD from {} (checked on random weights only)", &[&p.display()]),
            (1, None) => tr("TAESD: pick a TAESD file; without one, approximate colours"),
            _ => tr("How each step is previewed"),
        });
        let has_pic = !picture_of(ctx).is_empty();
        let loaded = self.loaded_loras(ctx);
        self.extras.row(ui, row4.pad(0.0, 6.0, 0.0, 0.0), Some(&loaded), &mut self.strength, has_pic);
        lab(ui, cell(5.0), tr("image to image"));
        if ui.button_enabled(cell(5.0).pad(0.0, 10.0, 0.0, -2.0), &tr(if self.img2img { mark("on") } else { mark("off") }), ButtonKind::Normal, has_pic) {
            self.img2img = !self.img2img;
        }
        start
    }

    fn draw_picture(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let a = panel(ui, r, &tr("THE PICTURE · step by step"));
        let idx = self.shown_index();
        let following = self.shown.is_none() || idx == Some(self.frames.len().saturating_sub(1));
        let (pic, label): (Option<&(usize, usize, Vec<u32>)>, String) = match (&self.image, idx) {
            (Some(img), _) if following && self.stream.is_none() => (Some(img), tr("final picture (VAE decode)")),
            (_, Some(i)) => (self.frames[i].preview.as_ref(), trf("step {} · clean estimate, {}", &[&(i + 1), &tr([mark("approximate colours (latent → RGB map)"), mark("TAESD decode"), mark("VAE decode")][self.preview.min(2)])])),
            _ => (None, String::new()),
        };
        let (top, img_r) = a.take_top(16.0);
        ui.label(top, &label, 9.5, Font::Mono, c(MUTED));
        // The prompt (and the picture, as an image-to-image source) can go on to other views.
        let ow = crate::components::open_in_width(ui);
        let save_label = tr("Save");
        let save_w = if self.image.is_some() { ui.button_width(&save_label).max(60.0) } else { 0.0 };
        let mut gen_target = crate::workspace::Target::new().prompt(&self.prompt);
        gen_target.about = Some(format!("A picture made in Generate ({label}); prompt: {}; {} steps shown so far", self.prompt, self.frames.len()));
        let choices = [(mark("Live"), gen_target)];
        crate::components::open_in_menu(ui, ctx, Rect::new(top.right() - ow, top.y - 3.0, ow, 20.0), Some(img_r), id("gen-open-in"), &choices);
        if self.image.is_some() && ui.button(Rect::new(top.right() - ow - save_w - 6.0, top.y - 3.0, save_w, 20.0), &save_label, ButtonKind::Ghost) {
            modeldive_ui::request_save("generated.png");
        }
        match pic {
            Some((w, h, px)) => ui.canvas.draw_image(px, *w, *h, fit(img_r, *w, *h), *w < 256),
            None => ui.label_center(img_r, &tr("write a prompt and press Generate"), 12.0, Font::Mono, c(MUTED)),
        }
    }

    /// The step scrubber and playback bar.
    fn scrubber(&mut self, ui: &mut Ui, r: Rect) {
        if self.frames.is_empty() {
            return;
        }
        let (play, bar) = r.take_left(70.0);
        if ui.button(play.pad(0.0, 2.0, 6.0, 2.0), &tr(if self.playing { mark("Pause") } else { mark("Replay") }), ButtonKind::Normal) {
            self.playing = !self.playing;
            if self.playing {
                self.shown = Some(0);
                self.play_t = ui_now();
            }
        }
        if self.playing {
            ui.state.animating = true;
            let k = ((ui_now() - self.play_t) * 6.0) as usize;
            if k >= self.frames.len() {
                self.playing = false;
                self.shown = None;
            } else {
                self.shown = Some(k);
            }
        }
        let last = self.frames.len().saturating_sub(1) as f32;
        let mut v = self.shown_index().unwrap_or(0) as f32;
        if ui.slider(id("gen-scrub"), bar.pad(0.0, 6.0, 0.0, 6.0), &mut v, 0.0, last.max(1.0)) {
            let k = v.round() as usize;
            self.shown = if k as f32 >= last { None } else { Some(k) };
            self.playing = false;
        }
    }
}

/// The shared Workspace file, when it is a picture (image to image starts from it).
fn picture_of(ctx: &Ctx) -> String {
    let f = ctx.ws.file.clone().unwrap_or_default();
    let ext = std::path::Path::new(&f).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if crate::workspace::PICTURE.contains(&ext.as_str()) { f } else { String::new() }
}

impl Generate {
    /// Start, feed and finish a video of the picture panel while it forms.
    fn record(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        #[cfg(target_os = "macos")]
        {
            let now = ui_now();
            if std::mem::take(&mut self.extras.record_request) {
                if let Some(rec) = self.extras.recorder.take() {
                    match rec.finish() {
                        Ok(p) => {
                            self.extras.last_recording = Some(p.display().to_string());
                            ctx.notify(modeldive_ui::NoticeKind::Success, trf("Recording saved to {}", &[&p.display()]));
                        }
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                } else {
                    let half = ctx.settings.record_scale == 1;
                    let k = if half { 2.0 } else { 1.0 };
                    let (w, h) = ((r.w * ui.canvas.scale / k) as usize, (r.h * ui.canvas.scale / k) as usize);
                    let path = match std::env::var("MODELDIVE_GEN_RECORD") {
                        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
                        _ => std::path::PathBuf::from(&ctx.settings.record_folder).join(format!("ModelDive Generate {}.mp4", crate::bench::now_string().replace(':', ".").replace(" UTC", ""))),
                    };
                    match modeldive_ui::mac::video::Recorder::start(&path, w, h, ctx.settings.record_fps, half) {
                        Ok(rec) => self.extras.recorder = Some(rec),
                        Err(e) => ctx.notice = Some((e, 0.0)),
                    }
                }
            }
            if let Some(rec) = self.extras.recorder.as_mut() {
                rec.frame(ui.canvas, r, now);
                ui.state.animating = true;
                // The picture is finished: hold the last frame a moment, then stop.
                if self.stream.is_none() && self.image.is_some() && now - self.started > 0.5 && self.finished_at.is_some_and(|t| now - t > 1.0) {
                    self.extras.record_request = true;
                }
            }
            if self.stream.is_none() && self.image.is_some() && self.finished_at.is_none() {
                self.finished_at = Some(now);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (ui, ctx, r);
            self.extras.record_request = false;
        }
    }
}

fn ui_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl View for Generate {
    fn name(&self) -> &'static str {
        mark("Generate")
    }
    fn group(&self) -> &'static str {
        "Run"
    }
    fn hint(&self) -> &'static str {
        mark("Draw a picture from a prompt and watch it form from noise, step by step, with the words each region listened to")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::ImageGeneration || kind == ModelKind::Generative
    }
    fn snapshot_hold(&self) -> bool {
        self.stream.is_some() && super::sd_run::snapshot_ready(self.frames.len())
    }
    fn busy(&self) -> bool {
        self.gan.busy() || self.pending_generate || (self.stream.is_some() && !super::sd_run::snapshot_ready(self.frames.len())) || self.extras.recording()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        *self = Generate { prompt: std::mem::take(&mut self.prompt), negative: std::mem::take(&mut self.negative), ..Generate::default() };
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::Generative) {
            let Some(runner) = ctx.model.as_mut().map(|m| m.generative()) else { return };
            let Some(g) = super::media::loading(ui, r, runner, &tr("Loading the generative model")) else { return };
            return self.gan.draw(ui, ctx, r, g);
        }
        self.pump(ctx);
        let pipe = match self.pipeline(ctx) {
            Some(Ok(p)) => p,
            Some(Err(e)) => {
                self.pending_generate = false;
                super::error(ui, r, &e);
                return;
            }
            None => {
                let (k, m) = ctx.model.as_ref().and_then(|m| m.diffusion.as_ref()).map(|(_, j)| j.progress.get()).unwrap_or((0.0, String::new()));
                super::working(ui, r, &if m.is_empty() { tr("Loading the pipeline") } else { m }, k);
                ui.state.animating = true;
                return;
            }
        };
        if !self.file_env {
            self.file_env = true;
            if let Ok(f) = std::env::var("MODELDIVE_FILE") {
                ctx.ws.file.get_or_insert(f);
            }
        }
        if pipe.family.is_flow() && !self.flow_defaults {
            self.flow_defaults = true;
            let (st, g, _) = modeldive_engine::sd_flowpipe::defaults(&pipe);
            if std::env::var_os("MODELDIVE_GEN_STEPS").is_none() {
                self.steps = st as f32;
            }
            self.guidance = g;
        }
        let (ctl, rest) = r.take_top(136.0);
        let mut start = self.controls(ui, ctx, ctl, &pipe);
        if self.pending_generate {
            self.pending_generate = false;
            start = true;
        }
        if !self.autostarted && std::env::var_os("MODELDIVE_AUTOSTART").is_some() {
            self.autostarted = true;
            start = true;
        }
        if start {
            self.start(ctx, pipe.clone());
        }
        let done = self.frames.len();
        let eta = if self.stream.is_some() && done > 0 {
            let per = self.frames.iter().map(|f| f.seconds).sum::<f32>() / done as f32;
            format!("{:.0} s", per * self.total.saturating_sub(done) as f32)
        } else {
            "—".into()
        };
        let (u, v, t) = pipe.weight_bytes();
        let size = if self.size == 0 { pipe.native_size().min(512) } else { self.size };
        let items = [
            (mark("Model"), pipe.family.label().to_string()),
            (mark("Sampler"), if pipe.family.is_flow() { shift_label(self.flow_shift) } else { KINDS[self.sampler % KINDS.len()].label().to_string() }),
            (mark("Step"), format!("{done} / {}", self.total.max(self.steps.round() as usize))),
            (mark("Speed"), self.frames.last().map_or("—".into(), |f| trf("{} s per step", &[&format!("{:.2}", f.seconds)]))),
            (mark("Time left"), eta),
            (mark("Memory"), {
                // The estimate covers the measured peak (calibrated at 256, 384 and 512 px).
                let est = crate::util::bytes((u + v + t + pipe.work_bytes(size, size, Some(64))) as f64);
                match self.measured {
                    Some(b) if self.ran_size == size => trf("{} est. · {} measured", &[&est, &crate::util::bytes(b as f64)]),
                    _ => trf("{} estimated", &[&est]),
                }
            }),
        ];
        let status = if self.stream.is_some() { mark("● denoising") } else if self.image.is_some() { mark("done") } else { mark("ready") };
        let inner = stage(ui, rest.pad(0.0, 6.0, 0.0, 0.0), &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        let (tabs, inner) = inner.take_top(28.0);
        if let Some(k) = super::segmented(ui, tabs.pad(0.0, 0.0, 0.0, 4.0), &TABS, self.tab) {
            self.tab = k;
        }
        let (body, scrub) = inner.take_top(inner.h - 34.0);
        if let Some(k) = std::env::var("MODELDIVE_GEN_SHOW").ok().and_then(|v| v.parse::<usize>().ok()) {
            if self.frames.len() > k {
                self.shown = Some(k);
            }
        }
        let heads = match &pipe.flow {
            Some(f) => f.dit.heads,
            None => pipe.unet.down.iter().find_map(|b| b.attns.first()).and_then(|a| a.blocks.first()).map_or(8, |b| b.attn2.heads),
        };
        match self.tab {
            1 => self.draw_attention(ui, body, heads, pipe.family.is_flow()),
            2 => self.draw_noise(ui, body),
            3 => self.draw_schedule(ui, body),
            4 => {
                let loaded = self.loaded_loras(ctx);
                self.extras.draw_tab(ui, body, &pipe, &loaded, &picture_of(ctx), size);
            }
            _ => self.draw_picture(ui, ctx, body),
        }
        self.scrubber(ui, scrub);
        self.record(ui, ctx, body);
    }

    fn wants_path(&self) -> bool {
        self.extras.picking.is_some()
    }
    fn cancel_path(&mut self) {
        self.extras.picking = None;
    }

    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.extras.chosen(path);
    }

    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        if let Some((w, h, px)) = &self.image {
            match std::fs::write(path, modeldive_ui::png::encode(px, *w, *h)) {
                Ok(()) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved {}", &[&path])),
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e.to_string()),
            }
        }
    }

    fn output_png(&self) -> Option<Vec<u8>> {
        if self.image.is_none() {
            if let Some(p) = self.gan.output_png() {
                return Some(p);
            }
        }
        self.image.as_ref().map(|(w, h, px)| modeldive_ui::png::encode(px, *w, *h))
    }

    fn context(&self, ctx: &Ctx) -> String {
        if ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::Generative) {
            return self.gan.context();
        }
        format!(
            "Generate view (Stable Diffusion). Prompt: {:?}; negative: {:?}; {} steps, guidance {:.1}, seed {}, sampler {}. {} of {} steps done{}.",
            self.prompt,
            self.negative,
            self.steps.round(),
            self.guidance,
            self.seed,
            KINDS[self.sampler % KINDS.len()].label(),
            self.frames.len(),
            self.total,
            if self.image.is_some() { "; the picture is finished" } else { "" }
        )
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("generate", mark("Generate a picture"), "Generate a picture with the open diffusion model from a text prompt (any argument left out keeps the view's current setting). Takes seconds to minutes; the result includes the picture as PNG.")
                .str("prompt", "What to draw.").str("negative", "What to avoid (negative prompt).").int("steps", "Sampling steps.").range(1.0, 150.0).num("guidance", "Classifier-free guidance scale.").range(0.0, 30.0)
                .int("seed", "Random seed (same seed and settings give the same picture).").range(0.0, 9.0e15).int("size", "Width and height in pixels.").range(64.0, 2048.0)
                .str("scheduler", "Sampler short name: euler, euler_a, heun, dpm2, dpmpp_2m, dpmpp_2m_karras, ddim, pndm, lms, unipc (SD3 / Flux always use the flow-matching Euler sampler).")
                .num("shift", "SD3 / Flux: the flow scheduler's shift (0 = the model's own).").range(0.0, 20.0).bool("t5", "SD3 / Flux: use the T5 text encoder (false leaves it out: zero states).").int("tab", "Tab to show afterwards (0 schedule, 1 attention, 2 steps, 3 latents, 4 extras).").range(0.0, 8.0)
                .any("lora", "As the lora action's arguments.").any("mask", "As the mask action's arguments.").any("strength", "As the strength action's arguments.").any("attention", "As the attention action's arguments.").any("record", "Record the picture forming (any value).")
                .long().returns("image", crate::catalog::spec::t("string", "The picture (PNG, base64) when one was made.")),
            A::new("tab", mark("Schedule"), "Show another tab, sampling step or prompt token of the last picture without generating again.").int("tab", "Tab index (0 schedule, 1 attention, 2 steps, 3 latents, 4 extras).").range(0.0, 8.0).int("step", "Sampling step to show.").range(0.0, 1000.0).int("token", "Prompt token whose cross-attention to show.").range(0.0, 77.0),
            A::new("save", mark("Save the picture"), "Save the current picture as a PNG file at the given path. An existing file is only replaced when overwrite is true.").path("file", "Where to write the PNG.").req().bool("overwrite", "Replace an existing file."),
            A::new("lora", mark("Merge LoRA adapters"), "Merge LoRA adapters into the pipeline; it reloads with them before the next picture.").path("file", "One adapter (.safetensors).").any("files", "Several adapters: paths, or [path, strength] pairs.").num("strength", "Strength for the adapters given (or all, when none are given).").range(-4.0, 4.0).bool("clear", "Remove the adapters merged so far first."),
            A::new("mask", mark("Inpaint inside a mask"), "Inpainting: regenerate only inside a mask over the starting picture (the Workspace file).").path("file", "Mask picture (white = repaint).").bool("alpha", "Use the starting picture's transparent area as the mask.").bool("none", "No mask.").path("picture", "Starting picture (sets the Workspace file).").num("strength", "How much to change inside the mask.").range(0.05, 1.0),
            A::new("strength", mark("Image to image strength"), "Image to image: start from a picture and change it this much (0.05 keeps almost all of it, 1 redraws it).").num("value", "Strength.").req().range(0.05, 1.0).path("picture", "Starting picture (sets the Workspace file).").bool("img2img", "Turn image-to-image on (default) or off."),
            A::new("attention", mark("Cross-attention options"), "Options for the cross-attention maps of the next picture.").int("head", "Head to show (0-based) or -1 for the mean of all heads.").range(-1.0, 64.0).choice("pass", "Which guidance pass.", &["cond", "uncond"]).bool("native", "Show the maps at their native resolution.").int("token", "Prompt token to show.").range(0.0, 77.0),
            A::new("record", mark("Record the picture forming"), "Start or stop recording a video of the picture forming (it also stops when the picture is done)."),
            A::new("sample", mark("Sample from the GAN or flow"), "GAN / normalising flow models: show the picture for a seed (torch.manual_seed(seed); torch.randn(1, nz)) and a grid of the next 15 seeds.").int("seed", "Random seed.").range(0.0, 9.0e15).num("psi", "StyleGAN2 truncation ψ (1 = none).").range(0.0, 1.0).num("temperature", "Flow sampling temperature.").range(0.0, 1.5),
            A::new("latent", mark("Move along latent directions"), "GAN / flow models: move the seed's latent along its first five principal directions (from 256 sampled latents; w space for StyleGAN2), in standard deviations.").any("values", "Up to five numbers, one per direction.").int("direction", "One direction (0-4) to set.").range(0.0, 4.0).num("value", "Its value in standard deviations.").range(-3.0, 3.0),
            A::new("interpolate", mark("Interpolate between two seeds"), "GAN / flow models: interpolate between the latents of two seeds, linearly or spherically, and show the point t.").int("from", "First seed.").range(0.0, 9.0e15).int("to", "Second seed.").range(0.0, 9.0e15).num("t", "Where between them (0-1).").range(0.0, 1.0).choice("mode", "Interpolation.", &["linear", "spherical"]),
            A::new("encode", mark("Encode a picture with the flow"), "Normalising flows: encode the Workspace picture (else a bundled MNIST digit or the model's own sample) to its latent and back, with log p(x), bits per dimension and each layer's log-determinant."),
        ]
    }

    fn apply(&mut self, ctx: &mut Ctx, target: &crate::workspace::Target) {
        // A prompt from Datasets or another view; a picture becomes the image-to-image source.
        if let Some(p) = target.prompt.as_ref().filter(|p| !p.trim().is_empty()) {
            self.prompt = p.clone();
        }
        if let Some(f) = &target.file {
            ctx.ws.file = Some(f.clone());
            self.img2img = true;
        }
    }

    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if matches!(action, "sample" | "latent" | "interpolate" | "encode") || ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::Generative) && action == "generate" {
            if ctx.model.as_ref().is_none_or(|m| m.kind != ModelKind::Generative) {
                return Some("These actions are for GAN and normalising-flow models; the open model is not one.".into());
            }
            return self.gan.act(if action == "generate" { "sample" } else { action }, args);
        }
        match action {
            "generate" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.prompt = p.to_string();
                }
                if let Some(p) = args.get("negative").and_then(Json::as_str) {
                    self.negative = p.to_string();
                }
                if let Some(v) = args.get("steps").and_then(Json::as_f64) {
                    self.steps = v as f32;
                }
                if let Some(v) = args.get("guidance").and_then(Json::as_f64) {
                    self.guidance = v as f32;
                }
                if let Some(v) = args.get("seed").and_then(Json::as_f64) {
                    self.seed = (v as u64).to_string();
                }
                if let Some(v) = args.get("size").and_then(Json::as_f64) {
                    self.size = v as usize;
                }
                if let Some(k) = args.get("scheduler").and_then(Json::as_str).and_then(Kind::from_short) {
                    self.sampler = KINDS.iter().position(|&x| x == k).unwrap_or(0);
                }
                if let Some(t) = args.get("tab").and_then(Json::as_f64) {
                    self.tab = t as usize;
                }
                if let Some(v) = args.get("shift").and_then(Json::as_f64) {
                    self.flow_shift = (v > 0.0).then_some(v as f32);
                }
                if let Some(v) = args.get("t5").and_then(Json::as_bool) {
                    self.no_t5 = !v;
                }
                for k in ["lora", "mask", "strength", "attention", "record"] {
                    if args.get(k).is_some() {
                        self.act(ctx, k, args.get(k).unwrap_or(&Json::Null));
                    }
                }
                // Non-blocking: start immediately if the pipeline is ready, otherwise queue it
                // for `draw()` as soon as the background load `Job` finishes (never sleep on UI thread!).
                match self.pipeline(ctx) {
                    Some(Ok(pipe)) => {
                        self.pending_generate = false;
                        self.start(ctx, pipe);
                        Some(format!("Generating {:?}.", self.prompt))
                    }
                    Some(Err(e)) => {
                        self.pending_generate = false;
                        Some(e)
                    }
                    None => {
                        self.pending_generate = true;
                        Some(format!("Loading the pipeline; queued generation for {:?}.", self.prompt))
                    }
                }
            }
            "tab" => {
                // Look at another tab / step / token without generating again.
                if let Some(t) = args.get("tab").and_then(Json::as_f64) {
                    self.tab = t as usize;
                }
                if let Some(v) = args.get("shift").and_then(Json::as_f64) {
                    self.flow_shift = (v > 0.0).then_some(v as f32);
                }
                if let Some(v) = args.get("t5").and_then(Json::as_bool) {
                    self.no_t5 = !v;
                }
                if let Some(k) = args.get("step").and_then(Json::as_f64) {
                    self.shown = Some(k as usize);
                }
                if let Some(k) = args.get("token").and_then(Json::as_f64) {
                    self.token = k as usize;
                }
                Some(format!("Showing tab {}.", self.tab))
            }
            "save" => {
                let file = args.get("file").and_then(Json::as_str)?.to_string();
                self.save_to(ctx, &file);
                Some(format!("Saved {file}."))
            }
            "lora" => {
                // {"file": f} or {"files": [f, [f, strength]]}, "strength", or {"clear": true}.
                let strength = args.get("strength").and_then(Json::as_f64).map(|v| v as f32);
                if args.get("clear").and_then(Json::as_bool) == Some(true) {
                    self.extras.loras.clear();
                }
                let one = |v: &Json| -> Option<(String, f32)> {
                    if let Some(f) = v.as_str() {
                        return Some((f.to_string(), strength.unwrap_or(1.0)));
                    }
                    let a = v.as_array()?;
                    Some((a.first()?.as_str()?.to_string(), a.get(1).and_then(Json::as_f64).map_or(strength.unwrap_or(1.0), |x| x as f32)))
                };
                let mut add: Vec<(String, f32)> = args.get("file").and_then(one).into_iter().collect();
                add.extend(args.get("files").and_then(Json::as_array).into_iter().flatten().filter_map(one));
                if add.is_empty() {
                    if let Some(s) = strength {
                        self.extras.loras.iter_mut().for_each(|l| l.1 = s);
                    }
                }
                for (f, s) in add {
                    match self.extras.loras.iter_mut().find(|l| l.0 == f) {
                        Some(l) => l.1 = s,
                        None => self.extras.loras.push((f, s)),
                    }
                }
                self.tab = 4;
                Some(format!("{} LoRA adapter(s); the pipeline reloads with them before the next picture.", self.extras.loras.len()))
            }
            "mask" => {
                // {"file": f}, {"alpha": true} or {"none": true}; the starting picture is the
                // Workspace's ("picture": f sets it).
                if let Some(p) = args.get("picture").and_then(Json::as_str) {
                    ctx.ws.file = Some(p.to_string());
                }
                self.extras.mask = if let Some(f) = args.get("file").and_then(Json::as_str) {
                    MaskFrom::File(f.to_string())
                } else if args.get("alpha").and_then(Json::as_bool) == Some(true) {
                    MaskFrom::Alpha
                } else {
                    MaskFrom::None
                };
                if let Some(v) = args.get("strength").and_then(Json::as_f64) {
                    self.strength = (v as f32).clamp(0.05, 1.0);
                }
                self.tab = 4;
                Some(format!("Mask: {:?}.", self.extras.mask))
            }
            "strength" => {
                if let Some(p) = args.get("picture").and_then(Json::as_str) {
                    ctx.ws.file = Some(p.to_string());
                }
                let v = args.get("value").and_then(Json::as_f64).or(args.as_f64())?;
                self.strength = (v as f32).clamp(0.05, 1.0);
                self.img2img = args.get("img2img").and_then(Json::as_bool).unwrap_or(true);
                Some(format!("Image to image at strength {:.2}.", self.strength))
            }
            "attention" => {
                // {"head": n (0-based) | -1 for all, "pass": "cond" | "uncond", "native": bool}
                if let Some(h) = args.get("head").and_then(Json::as_f64) {
                    self.extras.head = (h >= 0.0).then_some(h as usize);
                }
                if let Some(p) = args.get("pass").and_then(Json::as_str) {
                    self.extras.uncond = p.starts_with("un");
                }
                if let Some(n) = args.get("native").and_then(Json::as_bool) {
                    self.extras.native = n;
                }
                if let Some(k) = args.get("token").and_then(Json::as_f64) {
                    self.token = k as usize;
                }
                self.tab = 1;
                Some("Cross-attention options set for the next picture.".into())
            }
            "record" => {
                // Start (or stop) recording; it also stops by itself when the picture is done.
                self.extras.record_request = true;
                Some(if self.extras.recording() { "Recording stops.".into() } else { "Recording starts.".into() })
            }
            _ => None,
        }
    }
}
