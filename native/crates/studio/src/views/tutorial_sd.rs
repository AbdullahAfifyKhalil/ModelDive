//! Real numbers and pictures for the Tutorial's diffusion lessons, from one small background
//! run of the open pipeline (128 px, 6 steps, one model job, memory-guarded): the VAE round
//! trip of the run's own picture with its 4 latent channels, the model's noise schedule, one
//! denoising step's tensors, the UNet's per-stage activation sizes, cross-attention per prompt
//! word, the conditional and unconditional predictions with guidance at two scales, and three
//! samplers' trajectories from the same seed.

use std::sync::Arc;

use modeldive_engine::sd_nn::Map;
use modeldive_engine::sd_pipe::{Pipeline, Preview, Request, StepInfo};
use modeldive_engine::sd_sched::Kind;
use modeldive_engine::sd_vae::{latent_rgb, to_rgb8};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{looped, phase, Ease};
use modeldive_ui::{Font, Ui};

use super::tutorial_data::{Map2, Measured};
use crate::glossary::{c, white, BLUE, GOLD, INK, MUTED, ORANGE, TEAL};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

pub const PROMPT: &str = "a red apple on a wooden table";
const SIZE: usize = 128;
const STEPS: usize = 6;

/// One sampler's run: its name, the clean estimate per step (approximate colours) and the
/// final picture.
#[derive(Clone, Debug, Default)]
pub struct Trajectory {
    pub name: String,
    pub steps: Vec<(usize, usize, Vec<u32>)>,
    pub sigmas: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct SdData {
    pub prompt: String,
    /// The run's picture, its VAE latent (4 channels) and the decoded round trip.
    pub picture: (usize, usize, Vec<u32>),
    pub latents: Vec<Map2>,
    pub decoded: (usize, usize, Vec<u32>),
    pub round_error: f32,
    pub scaling: f32,
    /// σ for every training timestep (from the model's betas) and the run's chosen σs.
    pub train_sigmas: Vec<f32>,
    pub run_sigmas: Vec<f32>,
    pub prediction: String,
    /// One step: noisy latent, predicted noise, clean estimate, next latent (channel 0).
    pub step: usize,
    pub step_maps: Vec<Map2>,
    pub step_sigma: (f32, f32),
    /// UNet stages: name, h, w, channels, mean |activation|, ms.
    pub stages: Vec<(String, usize, usize, usize, f32, f32)>,
    /// Cross-attention: the prompt's words and one map per word (averaged over the stages).
    pub words: Vec<String>,
    pub word_maps: Vec<Map2>,
    /// Guidance: conditional, unconditional and the guided noise at 1 and 7.5 (channel 0).
    pub guidance: Vec<Map2>,
    pub gap: f32,
    pub samplers: Vec<Trajectory>,
    pub seconds: f64,
    /// SD3 / Flux: a rectified-flow transformer (`flux` for Flux), its latent grid, patch size and
    /// σ against the step for three shifts.
    pub flow: bool,
    pub flux: bool,
    pub grid: (usize, usize),
    pub patch: usize,
    pub shift_curves: Vec<(String, Vec<f32>)>,
}

fn rgb_px(rgb: &[u8]) -> Vec<u32> {
    rgb.chunks_exact(3).map(|p| 0xFF00_0000 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32).collect()
}

fn channel(m: &Map, ch: usize) -> Vec<f32> {
    (0..m.pixels()).map(|p| m.data[p * m.c + ch.min(m.c.saturating_sub(1))]).collect()
}

fn request(kind: Kind) -> Request {
    Request { prompt: PROMPT.into(), negative: String::new(), steps: STEPS, guidance: 7.5, width: SIZE, height: SIZE, seed: 7, scheduler: Some(kind), preview: Preview::None, maps: true, tile: Some(64), ..Request::default() }
}

fn stage_label(s: modeldive_engine::sd_unet::Stage) -> String {
    super::sd_run::stage_name(s)
}

/// The measuring run. Fails (and the lessons stay sketches) when memory is short.
pub fn measure(pipe: &Arc<Pipeline>, p: &Progress) -> Result<Measured, String> {
    let started = std::time::Instant::now();
    let step = pipe.size_step();
    let size = (SIZE / step).max(1) * step;
    if let Some(free) = modeldive_ui::sys::memory_available() {
        if (pipe.work_bytes(size, size, Some(64)) as u64) > free {
            return Err(tr("not enough free memory for a small run"));
        }
    }
    let mut d = SdData { prompt: PROMPT.into(), scaling: pipe.vae.scaling, prediction: format!("{:?}", pipe.scheduler.prediction).to_lowercase(), ..Default::default() };
    if let Some(f) = &pipe.flow {
        d.flow = true;
        d.flux = pipe.family == modeldive_engine::sd_pipe::Family::Flux;
        d.prediction = "velocity (noise − clean)".into();
        d.patch = 2;
        // σ over the training range (the shifted line the model was trained on).
        d.train_sigmas = (0..1000).map(|i| {
            let t = 1.0 - i as f32 / 1000.0;
            let sh = f.sched.shift as f32;
            if f.sched.dynamic { t } else { sh * t / (1.0 + (sh - 1.0) * t) }
        }).collect();
        for sh in [1.0f64, 3.0, 6.0] {
            let cfg = modeldive_engine::sd_flow::FlowConfig { shift: sh, dynamic: false, ..f.sched.clone() };
            if let Ok(s) = modeldive_engine::sd_flow::FlowScheduler::new(cfg, 12, None, None) {
                d.shift_curves.push((trf("shift {}", &[&sh]), s.sigmas.clone()));
            }
        }
    } else if let Ok(ac) = modeldive_engine::sd_sched::alphas_cumprod(&pipe.scheduler) {
        d.train_sigmas = ac.iter().map(|a| ((1.0 - a) / a.max(1e-12)).sqrt()).collect();
    }
    // The main run (Euler): every step kept.
    let mut infos: Vec<StepInfo> = Vec::new();
    p.set(0.05, tr("A small run of the model for the lessons"));
    let mut req = request(Kind::Euler);
    req.width = size;
    req.height = size;
    if d.flow {
        let (_, g, _) = modeldive_engine::sd_flowpipe::defaults(pipe);
        req.guidance = g;
        req.scheduler = None;
        req.t5_len = Some(64);
    }
    let out = pipe
        .generate(
            &req,
            &mut |st| {
                p.set(0.05 + 0.4 * (st.index + 1) as f32 / st.total as f32, trf("Step {} of {}", &[&(st.index + 1), &st.total]));
                infos.push(st.clone());
            },
            &mut |_, _| {},
        )
        .map_err(|e| e.to_string())?;
    if p.cancelled() {
        return Err("stopped".into());
    }
    d.picture = (out.width, out.height, rgb_px(&out.rgb));
    d.grid = infos.first().map_or((0, 0), |s| (s.latent.h, s.latent.w));
    d.run_sigmas = infos.iter().map(|s| s.sigma).collect();
    // The VAE round trip of the run's own picture.
    p.set(0.5, tr("Encoding the picture with the VAE"));
    let img = Map { c: 3, h: out.height, w: out.width, data: out.rgb.iter().map(|&v| v as f32 / 127.5 - 1.0).collect() };
    if let Ok((mean, _)) = pipe.vae.encode_raw(&img) {
        d.latents = (0..mean.c).map(|ch| Map2::new(mean.w, mean.h, channel(&mean, ch))).collect();
        if let Ok(dec) = pipe.vae.decode_raw(&mean) {
            let rgb = to_rgb8(&dec);
            d.round_error = rgb.iter().zip(&out.rgb).map(|(a, b)| (*a as f32 - *b as f32).abs()).sum::<f32>() / rgb.len().max(1) as f32;
            d.decoded = (dec.w, dec.h, rgb_px(&rgb));
        }
    }
    // One step in the middle: its tensors, stages, attention and guidance.
    let k = infos.len() / 2;
    if let Some(st) = infos.get(k) {
        d.step = k;
        d.step_sigma = (st.sigma, infos.get(k + 1).map_or(0.0, |n| n.sigma));
        let next = infos.get(k + 1).map(|n| channel(&n.latent, 0)).unwrap_or_else(|| channel(&st.denoised, 0));
        let (w, h) = (st.latent.w, st.latent.h);
        // The latent the step read is the one the step before left.
        let before = if k > 0 { channel(&infos[k - 1].latent, 0) } else { channel(&st.latent, 0) };
        d.step_maps = vec![Map2::new(w, h, before), Map2::new(w, h, channel(&st.noise, 0)), Map2::new(w, h, channel(&st.denoised, 0)), Map2::new(w, h, next)];
        d.stages = st.stages.iter().map(|s| (stage_label(s.stage), s.stat.h, s.stat.w, s.stat.c, s.stat.magnitude, s.seconds * 1000.0)).collect();
        let (gh, gw) = st.grid;
        let cells = gh * gw;
        if cells > 0 && !st.maps.is_empty() {
            let tokens = st.maps[0].maps.len() / cells;
            let words: Vec<String> = out.tokens.iter().take(tokens).cloned().collect();
            // CLIP's first token is the start marker; T5 (Flux) has none.
            for (ti, word) in words.iter().enumerate().skip(if d.flux { 0 } else { 1 }).take(8) {
                let mut v = vec![0f32; cells];
                for m in &st.maps {
                    for (cell, o) in v.iter_mut().enumerate() {
                        *o += m.maps.get(cell * tokens + ti).copied().unwrap_or(0.0) / st.maps.len() as f32;
                    }
                }
                d.words.push(word.trim().to_string());
                d.word_maps.push(super::tutorial_seq::heat(gw, gh, v));
            }
        }
        if let Some(g) = &st.guided {
            let guided = |s: f32| g.uncond.iter().zip(&g.cond).map(|(u, c)| u + s * (c - u)).collect::<Vec<f32>>();
            d.guidance = vec![Map2::new(w, h, g.cond.clone()), Map2::new(w, h, g.uncond.clone()), Map2::new(w, h, guided(1.0)), Map2::new(w, h, guided(7.5))];
            d.gap = g.gap;
        }
    }
    // Rectified flow: one sampler, three shifts from the same seed.
    if d.flow {
        for (i, sh) in [None, Some(1.0f32), Some(6.0)].into_iter().enumerate() {
            if p.cancelled() {
                return Err("stopped".into());
            }
            p.set(0.6 + 0.13 * i as f32, tr("Shifts compared"));
            let mut tr_ = Trajectory { name: sh.map_or_else(|| tr("model shift"), |v| trf("shift {}", &[&v])), ..Default::default() };
            let mut r = req.clone();
            r.maps = false;
            r.shift = sh;
            pipe.generate(
                &r,
                &mut |s| {
                    tr_.steps.push((s.denoised.w, s.denoised.h, rgb_px(&modeldive_engine::sd_flowpipe::latent_rgb16(&s.denoised))));
                    tr_.sigmas.push(s.sigma);
                },
                &mut |_, _| {},
            )
            .map_err(|e| e.to_string())?;
            d.samplers.push(tr_);
        }
        d.seconds = started.elapsed().as_secs_f64();
        return Ok(Measured { sd: Some(Arc::new(d)), seconds: started.elapsed().as_secs_f64(), ..Default::default() });
    }
    // Three samplers from the same seed.
    for (i, kind) in [Kind::Euler, Kind::Ddim, Kind::DpmPP2M].into_iter().enumerate() {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(0.6 + 0.13 * i as f32, trf("Sampler {}", &[&kind.label()]));
        let mut tr_ = Trajectory { name: kind.label().to_string(), ..Default::default() };
        if kind == Kind::Euler {
            tr_.steps = infos.iter().map(|s| (s.denoised.w, s.denoised.h, rgb_px(&latent_rgb(&s.denoised, false)))).collect();
            tr_.sigmas = d.run_sigmas.clone();
        } else {
            let mut r = request(kind);
            r.width = size;
            r.height = size;
            r.maps = false;
            r.karras = (kind == Kind::DpmPP2M).then_some(true);
            pipe.generate(
                &r,
                &mut |s| {
                    tr_.steps.push((s.denoised.w, s.denoised.h, rgb_px(&latent_rgb(&s.denoised, false))));
                    tr_.sigmas.push(s.sigma);
                },
                &mut |_, _| {},
            )
            .map_err(|e| e.to_string())?;
        }
        d.samplers.push(tr_);
    }
    d.seconds = started.elapsed().as_secs_f64();
    Ok(Measured { sd: Some(Arc::new(d)), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

// ---- drawing ----

fn note(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, &super::tutorial::numeric(s), r, size, Font::Mono, color, 0.5);
}

fn say(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, s, r, size, Font::Regular, color, 0.5);
}

fn image(ui: &mut Ui, r: Rect, w: usize, h: usize, px: &[u32], alpha: f32) {
    if w == 0 || h == 0 || px.len() < w * h {
        return;
    }
    let s = (r.w / w as f32).min(r.h / h as f32);
    let b = Rect::new(r.x + (r.w - w as f32 * s) / 2.0, r.y + (r.h - h as f32 * s) / 2.0, w as f32 * s, h as f32 * s);
    if alpha >= 0.999 {
        ui.canvas.draw_image(px, w, h, b, w < 96);
    } else {
        let a = ((alpha.clamp(0.0, 1.0) * 255.0) as u32) << 24;
        let faded: Vec<u32> = px.iter().map(|v| v & 0x00FF_FFFF | a).collect();
        ui.canvas.draw_image(&faded, w, h, b, w < 96);
    }
    ui.canvas.stroke_round_rect(b, 3.0, 1.0, white(0.12));
}

fn map(ui: &mut Ui, r: Rect, m: &Map2, alpha: f32) {
    image(ui, r, m.w, m.h, &m.px, alpha);
}

/// A row of cells with captions underneath, revealed one by one.
type Cell<'a> = (String, Box<dyn Fn(&mut Ui, Rect, f32) + 'a>);

fn row(ui: &mut Ui, r: Rect, t: f32, items: &[Cell]) {
    let n = items.len().max(1);
    let gap = 14.0;
    let cw = ((r.w - gap * (n - 1) as f32) / n as f32).min(r.h - 30.0);
    let total = cw * n as f32 + gap * (n - 1) as f32;
    let x0 = r.x + (r.w - total) / 2.0;
    for (i, (cap, f)) in items.iter().enumerate() {
        let k = phase(looped(t, 9.0) * 9.0, 0.3 + i as f32 * 0.9, 0.6, Ease::OutCubic);
        let cell = Rect::new(x0 + i as f32 * (cw + gap), r.y + (r.h - cw - 26.0) / 2.0, cw, cw);
        f(ui, cell, k);
        say(ui, Rect::new(cell.x - 6.0, cell.bottom() + 4.0, cell.w + 12.0, 18.0), cap, 11.5, c(INK).with_alpha(0.4 + 0.6 * k));
    }
}

pub fn latent(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let (top, bottom) = (Rect::new(r.x, r.y + 6.0, r.w, r.h * 0.55), Rect::new(r.x, r.y + r.h * 0.6, r.w, r.h * 0.4));
    let (pw, ph, px) = &d.picture;
    let (dw, dh, dx) = &d.decoded;
    let lw = d.latents.first().map_or(0, |m| m.w);
    let items: Vec<Cell> = vec![
        (trf("picture {}×{}", &[pw, ph]), Box::new(|ui: &mut Ui, c: Rect, k: f32| image(ui, c, *pw, *ph, px, k))),
        (
            trf("latent {}×{}×{}", &[&lw, &lw, &d.latents.len()]),
            Box::new(|ui: &mut Ui, c: Rect, k: f32| {
                if let Some(m) = d.latents.first() {
                    map(ui, c, m, k)
                }
            }),
        ),
        (trf("decoded · mean error {}", &[&format!("{:.1}", d.round_error)]), Box::new(|ui: &mut Ui, c: Rect, k: f32| image(ui, c, *dw, *dh, dx, k))),
    ];
    row(ui, top, t, &items);
    // The four channels of the latent.
    let n = d.latents.len().max(1);
    let cw = ((bottom.w - 10.0 * n as f32) / n as f32).min(bottom.h - 24.0);
    let x0 = bottom.x + (bottom.w - (cw + 10.0) * n as f32) / 2.0;
    for (i, m) in d.latents.iter().enumerate() {
        let cell = Rect::new(x0 + i as f32 * (cw + 10.0), bottom.y, cw, cw);
        map(ui, cell, m, 1.0);
        note(ui, Rect::new(cell.x, cell.bottom() + 2.0, cell.w, 14.0), &trf("channel {}", &[&(i + 1)]), 10.0, c(MUTED));
    }
    note(ui, Rect::new(r.x, r.y - 8.0, r.w * 0.3, 14.0), &format!("z = {} · Enc(x)", d.scaling), 11.0, c(MUTED));
}

pub fn schedule(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let a = r.pad(46.0, 24.0, 10.0, 30.0);
    let n = d.train_sigmas.len().max(2);
    let top = d.train_sigmas.iter().fold(1e-6f32, |m, v| m.max(*v)).ln();
    let bot = d.train_sigmas.iter().fold(f32::MAX, |m, v| m.min(*v)).max(1e-4).ln();
    let y_of = |s: f32| a.bottom() - (s.max(1e-4).ln() - bot) / (top - bot).max(1e-6) * a.h;
    let k = phase(looped(t, 8.0) * 8.0, 0.2, 2.5, Ease::InOutCubic);
    let shown = ((n as f32) * k) as usize;
    let mut prev: Option<(f32, f32)> = None;
    for (i, s) in d.train_sigmas.iter().enumerate().take(shown) {
        let x = a.x + i as f32 / (n - 1) as f32 * a.w;
        let y = y_of(*s);
        if let Some((px, py)) = prev {
            ui.canvas.line(px, py, x, y, 1.5, c(TEAL));
        }
        prev = Some((x, y));
    }
    // The run's steps: where on the curve each one sits (highest σ first).
    let kk = phase(looped(t, 8.0) * 8.0, 3.0, 2.5, Ease::OutCubic);
    for (i, s) in d.run_sigmas.iter().enumerate() {
        if (i as f32) > kk * d.run_sigmas.len() as f32 {
            break;
        }
        let pos = d.train_sigmas.iter().position(|v| v >= s).unwrap_or(n - 1);
        let x = a.x + pos as f32 / (n - 1) as f32 * a.w;
        let y = y_of(*s);
        ui.canvas.fill_circle(x, y, 5.0, c(ORANGE));
        note(ui, Rect::new(x - 30.0, y - 20.0, 60.0, 14.0), &format!("{s:.2}"), 10.0, c(INK));
    }
    note(ui, Rect::new(a.x, a.bottom() + 6.0, a.w, 14.0), &trf("training timesteps 0 → {} · σ on a log scale · prediction: {}", &[&(n - 1), &d.prediction]), 10.5, c(MUTED));
    note(ui, Rect::new(r.x, a.y - 2.0, 44.0, 14.0), &format!("{:.0}", top.exp()), 10.0, c(MUTED));
    note(ui, Rect::new(r.x, a.bottom() - 12.0, 44.0, 14.0), &format!("{:.3}", bot.exp()), 10.0, c(MUTED));
}

pub fn step(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    if d.flow {
        let names = [tr("noisy latent"), tr("predicted velocity v"), tr("clean estimate"), tr("next latent")];
        let items: Vec<Cell> = d.step_maps.iter().zip(names.iter()).map(|(m, n)| (n.clone(), Box::new(move |ui: &mut Ui, c: Rect, k: f32| map(ui, c, m, k)) as Box<dyn Fn(&mut Ui, Rect, f32)>)).collect();
        row(ui, r.pad(0.0, 0.0, 0.0, 22.0), t, &items);
        note(ui, Rect::new(r.x, r.bottom() - 16.0, r.w, 14.0), &trf("step {} · σ {} → {} · x_t = (1−σ)·x₀ + σ·ε · v ≈ ε − x₀ · x₀ ≈ x − σ·v · x_next = x + (σ_next − σ)·v", &[&(d.step + 1), &format!("{:.2}", d.step_sigma.0), &format!("{:.2}", d.step_sigma.1)]), 11.0, c(MUTED));
        return;
    }
    let names = [tr("noisy latent"), tr("predicted noise ε"), tr("clean estimate"), tr("next latent")];
    let items: Vec<Cell> = d.step_maps.iter().zip(names.iter()).map(|(m, n)| (n.clone(), Box::new(move |ui: &mut Ui, c: Rect, k: f32| map(ui, c, m, k)) as Box<dyn Fn(&mut Ui, Rect, f32)>)).collect();
    row(ui, r.pad(0.0, 0.0, 0.0, 22.0), t, &items);
    note(ui, Rect::new(r.x, r.bottom() - 16.0, r.w, 14.0), &trf("step {} · σ {} → {} · x₀ ≈ x − σ·ε · channel 0", &[&(d.step + 1), &format!("{:.2}", d.step_sigma.0), &format!("{:.2}", d.step_sigma.1)]), 11.0, c(MUTED));
}

pub fn unet(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let n = d.stages.len();
    if n == 0 {
        return;
    }
    let downs = d.stages.iter().filter(|s| s.0.starts_with("down")).count();
    let levels = downs.max(1) + 1;
    let row_h = (r.h - 30.0) / levels as f32;
    let top_c = d.stages.iter().map(|s| s.3).max().unwrap_or(1) as f32;
    let lit = (looped(t, 6.0) * n as f32) as usize;
    let mut centres: Vec<(f32, f32, usize)> = Vec::new();
    for (i, (name, h, w, ch, mag, ms)) in d.stages.iter().enumerate() {
        let level = if name.starts_with("down") {
            i
        } else if name == "mid" {
            downs
        } else if let Some(b) = name.strip_prefix("up ") {
            downs.saturating_sub(1).saturating_sub(b.parse::<usize>().unwrap_or(0))
        } else {
            0
        };
        let x = if name.starts_with("down") {
            r.x + r.w * 0.06
        } else if name == "mid" {
            r.x + r.w * 0.38
        } else if name == "out" {
            r.x + r.w * 0.82
        } else {
            r.x + r.w * 0.64
        };
        let bw = r.w * 0.24 * (0.4 + 0.6 * *ch as f32 / top_c);
        let b = Rect::new(x, r.y + level as f32 * row_h + 4.0, bw, (row_h - 10.0).min(46.0));
        let on = i == lit;
        ui.canvas.fill_round_rect(b, 6.0, c(TEAL).mix(c(ORANGE), (*mag / 3.0).clamp(0.0, 1.0)).with_alpha(if on { 0.6 } else { 0.25 }));
        ui.canvas.stroke_round_rect(b, 6.0, if on { 2.0 } else { 1.0 }, if on { c(INK) } else { white(0.2) });
        note(ui, Rect::new(b.x, b.y + 3.0, b.w, 14.0), name, 10.5, c(INK));
        note(ui, Rect::new(b.x, b.y + 18.0, b.w, 14.0), &format!("{h}×{w}×{ch}"), 10.0, c(INK));
        if b.h > 40.0 {
            note(ui, Rect::new(b.x, b.y + 31.0, b.w, 12.0), &format!("{ms:.0} ms"), 9.0, c(MUTED));
        }
        if name.starts_with("down") {
            centres.push((b.right(), b.y + b.h / 2.0, level));
        } else if name.starts_with("up") {
            if let Some(&(x0, y0, _)) = centres.iter().find(|c| c.2 == level) {
                ui.canvas.line(x0, y0, b.x, b.y + b.h / 2.0, 1.2, c(GOLD).with_alpha(0.55));
            }
        }
    }
    say(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &tr("gold lines: skip connections carry each level's maps across the U"), 11.0, c(MUTED));
}

pub fn cross(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let n = d.word_maps.len();
    if n == 0 {
        return;
    }
    let (pw, ph, px) = &d.picture;
    let cols = n.min(4);
    let rows = n.div_ceil(cols);
    let cw = ((r.w - 12.0 * cols as f32) / cols as f32).min((r.h - 20.0 * rows as f32) / rows as f32 - 6.0);
    let x0 = r.x + (r.w - (cw + 12.0) * cols as f32) / 2.0;
    for (i, (w, m)) in d.words.iter().zip(&d.word_maps).enumerate() {
        let k = phase(looped(t, 9.0) * 9.0, 0.2 + 0.5 * i as f32, 0.5, Ease::OutCubic);
        let cell = Rect::new(x0 + (i % cols) as f32 * (cw + 12.0), r.y + (i / cols) as f32 * (cw + 22.0), cw, cw);
        image(ui, cell, *pw, *ph, px, 0.4);
        let over: Vec<u32> = m.v.iter().map(|&v| {
            let (lo, hi) = m.range();
            let a = ((v - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0).powf(1.5) * 0.95 * k.max(0.3);
            modeldive_ui::canvas::pixel(c(ORANGE).with_alpha(a))
        }).collect();
        image(ui, cell, m.w, m.h, &over, 1.0);
        note(ui, Rect::new(cell.x, cell.bottom() + 2.0, cell.w, 16.0), &format!("“{w}”"), 11.0, c(INK));
    }
}

pub fn guidance(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let names = [tr("with the prompt"), tr("without (empty prompt)"), tr("guided, scale 1"), tr("guided, scale 7.5")];
    let items: Vec<Cell> = d.guidance.iter().zip(names.iter()).map(|(m, n)| (n.clone(), Box::new(move |ui: &mut Ui, c: Rect, k: f32| map(ui, c, m, k)) as Box<dyn Fn(&mut Ui, Rect, f32)>)).collect();
    row(ui, r.pad(0.0, 0.0, 0.0, 22.0), t, &items);
    note(ui, Rect::new(r.x, r.bottom() - 16.0, r.w, 14.0), &trf("ε = ε_uncond + s·(ε_cond − ε_uncond) · mean |cond − uncond| = {} · channel 0", &[&format!("{:.3}", d.gap)]), 11.0, c(MUTED));
}

pub fn samplers(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let n = d.samplers.len().max(1);
    let row_h = (r.h - 18.0) / n as f32;
    let steps = d.samplers.iter().map(|s| s.steps.len()).max().unwrap_or(1).max(1);
    let shown = ((looped(t, 8.0) * 1.3).min(1.0) * steps as f32).ceil() as usize;
    for (i, s) in d.samplers.iter().enumerate() {
        let y = r.y + i as f32 * row_h;
        note(ui, Rect::new(r.x, y + row_h / 2.0 - 8.0, 90.0, 16.0), &s.name, 11.0, c([TEAL, BLUE, GOLD][i % 3]));
        let cw = ((r.w - 100.0) / steps as f32 - 6.0).min(row_h - 18.0);
        for (k, (w, h, px)) in s.steps.iter().enumerate().take(shown) {
            let cell = Rect::new(r.x + 100.0 + k as f32 * (cw + 6.0), y + 2.0, cw, cw);
            image(ui, cell, *w, *h, px, 1.0);
            if let Some(sg) = s.sigmas.get(k) {
                note(ui, Rect::new(cell.x, cell.bottom() + 1.0, cell.w, 12.0), &format!("σ {sg:.2}"), 9.0, c(MUTED));
            }
        }
    }
    note(ui, Rect::new(r.x, r.bottom() - 14.0, r.w, 14.0), &trf("same seed, same prompt, {} steps · clean estimate per step (approximate colours)", &[&steps]), 10.5, c(MUTED));
}

/// Rectified flow's noise levels: σ against the step for three shifts (a straight line from
/// noise at σ = 1 to the picture at σ = 0, walked with more steps near the noise as the shift
/// grows), with this run's steps on its own curve.
pub fn flow_schedule(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let a = r.pad(46.0, 24.0, 10.0, 34.0);
    ui.canvas.line(a.x, a.bottom(), a.right(), a.bottom(), 1.0, white(0.2));
    ui.canvas.line(a.x, a.y, a.x, a.bottom(), 1.0, white(0.2));
    let k = phase(looped(t, 8.0) * 8.0, 0.2, 2.5, Ease::InOutCubic);
    for (ci, (name, s)) in d.shift_curves.iter().enumerate() {
        let n = s.len().max(2);
        let col = c([TEAL, BLUE, GOLD][ci % 3]);
        let mut prev: Option<(f32, f32)> = None;
        for (i, v) in s.iter().enumerate().take(((n as f32) * k).ceil() as usize) {
            let (x, y) = (a.x + i as f32 / (n - 1) as f32 * a.w, a.bottom() - v * a.h);
            if let Some((px, py)) = prev {
                ui.canvas.line(px, py, x, y, 1.5, col);
            }
            prev = Some((x, y));
        }
        note(ui, Rect::new(a.right() - 90.0, a.y + 4.0 + ci as f32 * 16.0, 90.0, 14.0), name, 10.5, col);
    }
    let n = d.run_sigmas.len().max(2);
    for (i, s) in d.run_sigmas.iter().enumerate() {
        let (x, y) = (a.x + i as f32 / (n - 1) as f32 * a.w, a.bottom() - s * a.h);
        ui.canvas.fill_circle(x, y, 5.0, c(ORANGE));
        note(ui, Rect::new(x - 30.0, y - 20.0, 60.0, 14.0), &format!("{s:.2}"), 10.0, c(INK));
    }
    note(ui, Rect::new(a.x, a.bottom() + 6.0, a.w, 14.0), &trf("σ from 1 (noise) to 0 (picture) · orange: this run, {} steps", &[&d.run_sigmas.len()]), 10.5, c(MUTED));
    note(ui, Rect::new(r.x, a.y - 2.0, 44.0, 14.0), "1", 10.0, c(MUTED));
    note(ui, Rect::new(r.x, a.bottom() - 12.0, 44.0, 14.0), "0", 10.0, c(MUTED));
}

/// The transformer's blocks this step: joint blocks then Flux's single blocks, each a bar as
/// long as its image stream's mean activation.
pub fn blocks(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let n = d.stages.len();
    if n == 0 {
        return;
    }
    let top = d.stages.iter().fold(1e-6f32, |m, s| m.max(s.4));
    let cols = n.div_ceil(20).max(1);
    let rows = n.div_ceil(cols);
    let cw = r.w / cols as f32;
    let rh = ((r.h - 24.0) / rows as f32).min(22.0);
    let lit = (looped(t, 6.0) * n as f32) as usize;
    for (i, (name, h, w, ch, mag, ms)) in d.stages.iter().enumerate() {
        let (col, row) = (i / rows, i % rows);
        let x = r.x + col as f32 * cw;
        let y = r.y + row as f32 * rh;
        let single = name.starts_with("single");
        note(ui, Rect::new(x, y + 2.0, 70.0, 14.0), name, 10.0, c(if single { GOLD } else { TEAL }));
        let bw = (cw - 150.0).max(20.0) * mag / top;
        let b = Rect::new(x + 74.0, y + 3.0, bw.max(2.0), rh - 6.0);
        ui.canvas.fill_round_rect(b, 3.0, c(if single { GOLD } else { TEAL }).with_alpha(if i == lit { 0.9 } else { 0.45 }));
        note(ui, Rect::new(x + 78.0 + bw, y + 2.0, 80.0, 14.0), &format!("{mag:.2} · {ms:.0} ms"), 9.0, c(MUTED));
        let _ = (h, w, ch);
    }
    let tokens = d.stages.first().map_or(0, |s| s.1 * s.2);
    say(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} image tokens × {} · teal: joint blocks · gold: single blocks", &[&tokens, &d.stages.first().map_or(0, |s| s.3)]), 11.0, c(MUTED));
}

/// How the latent becomes tokens: 2×2 latent pixels per token (Flux packs them into 64 values;
/// SD3 patches them with a convolution), and the position each token carries (Flux: RoPE ids
/// (0, row, column), text tokens all at 0; SD3: a learned 2-D sin-cos table, centre-cropped).
pub fn pack(ui: &mut Ui, r: Rect, t: f32, d: &SdData) {
    let (lh, lw) = d.grid;
    if lh == 0 || lw == 0 {
        return;
    }
    let (left, right) = (Rect::new(r.x, r.y, r.w * 0.48, r.h - 30.0), Rect::new(r.x + r.w * 0.52, r.y, r.w * 0.48, r.h - 30.0));
    let s = (left.w / lw as f32).min(left.h / lh as f32);
    let g = Rect::new(left.x + (left.w - lw as f32 * s) / 2.0, left.y + (left.h - lh as f32 * s) / 2.0, lw as f32 * s, lh as f32 * s);
    if let Some(m) = d.latents.first() {
        map(ui, g, m, 1.0);
    }
    let k = phase(looped(t, 8.0) * 8.0, 0.5, 2.0, Ease::OutCubic);
    let p = d.patch.max(1);
    for y in (0..=lh).step_by(p) {
        ui.canvas.line(g.x, g.y + y as f32 * s, g.right(), g.y + y as f32 * s, 1.0, white(0.5 * k));
    }
    for x in (0..=lw).step_by(p) {
        ui.canvas.line(g.x + x as f32 * s, g.y, g.x + x as f32 * s, g.bottom(), 1.0, white(0.5 * k));
    }
    note(ui, Rect::new(left.x, g.bottom() + 4.0, left.w, 14.0), &trf("latent {}×{}×16 → {} tokens of {}", &[&lh, &lw, &((lh / p) * (lw / p)), &(16 * p * p)]), 10.5, c(MUTED));
    // The token grid with its ids.
    let (th, tw) = (lh / p, lw / p);
    let cs = (right.w / tw.max(1) as f32).min(right.h / th.max(1) as f32);
    let tg = Rect::new(right.x + (right.w - tw as f32 * cs) / 2.0, right.y + (right.h - th as f32 * cs) / 2.0, tw as f32 * cs, th as f32 * cs);
    let shown = ((th * tw) as f32 * phase(looped(t, 8.0) * 8.0, 2.5, 3.0, Ease::Linear)) as usize;
    for i in 0..(th * tw).min(shown.max(1)) {
        let (y, x) = (i / tw, i % tw);
        let cell = Rect::new(tg.x + x as f32 * cs, tg.y + y as f32 * cs, cs - 2.0, cs - 2.0);
        ui.canvas.fill_round_rect(cell, 2.0, c(TEAL).with_alpha(0.15 + 0.35 * (x + y) as f32 / (tw + th).max(1) as f32));
        if cs > 26.0 {
            note(ui, cell, &format!("{y},{x}"), 9.0, c(INK));
        }
    }
    let how = if d.flux { tr("Flux: RoPE over (0, row, column); text at (0, 0, 0)") } else { tr("SD3: a learned 2-D position table, cropped from the centre") };
    say(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 18.0), &how, 11.5, c(MUTED));
}
