//! Live style for GANs and normalising flows. StyleGAN2: the latent z, the mapping network's
//! layers turning it into w, then the synthesis layers with the picture growing in resolution
//! (each ToRGB sum, 4×4 upwards, next to the features it came from). DCGAN: layer by layer from
//! the 1×1 latent to the picture. Glow: the flow steps carrying the picture to noise, each with
//! its log-determinant. RealNVP: the Gaussian cloud bent into the data, coupling by coupling.
//! The model runs once; only the replay animates (`MODELDIVE_T` freezes it, in seconds).

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::gen::Gen;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::gen_run::{measure, GenRun, Picture};
use super::{error, working};
use crate::glossary::{c, BG, BLUE, GOLD, INK, MUTED, TEAL};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use super::eqflow::{families3, Opts};
use crate::Ctx;

#[derive(Default)]
pub struct LiveGen {
    pub active: bool,
    job: Option<Job<Arc<GenRun>>>,
    started: Option<Instant>,
    pub seed: u64,
}

fn draw_pic(ui: &mut Ui, r: Rect, p: &Picture) {
    if p.w > 0 {
        let f = super::generate::fit(r, p.w, p.h);
        ui.canvas.draw_image(&p.px, p.w, p.h, f, false);
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl LiveGen {
    pub fn new() -> LiveGen {
        LiveGen { seed: std::env::var("MODELDIVE_GAN_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0), ..Default::default() }
    }

    pub fn run(&mut self, seed: Option<u64>) {
        if let Some(s) = seed {
            if s != self.seed {
                self.seed = s;
                self.job = None;
            }
        }
        self.started = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    pub fn context(&self) -> String {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok(r)) => format!("Live view, generative style: {} — seed {}; replaying {} stages{}.", r.summary, r.seed, r.stages.len(), if r.flow { " (flow steps with their log-determinants)" } else { "" }),
            _ => "Live view, generative style: not run yet.".into(),
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, g: Arc<Gen>) {
        ui.canvas.fill_round_rect(r, 10.0, c(BG));
        if self.job.is_none() {
            let (gg, seed) = (g.clone(), self.seed);
            self.job = Some(Job::spawn_model(move |p| {
                p.set(0.3, tr("Sampling"));
                measure(&gg, seed, 1.0, 0, None).map(Arc::new)
            }));
        }
        let run = match self.job.as_mut().and_then(|j| j.done().cloned()) {
            Some(Ok(r)) => r,
            Some(Err(e)) => return error(ui, r, &e),
            None => {
                ui.state.animating = true;
                return working(ui, r, &tr("Sampling"), 0.4);
            }
        };
        let (bar, body) = r.inset(12.0).take_top(40.0);
        ui.label(Rect::new(bar.x, bar.y + 6.0, bar.w * 0.7, 18.0), &format!("{} · {}", run.family, trf("seed {}", &[&run.seed])), 13.0, Font::Bold, c(INK));
        let bw = ui.button_width(&tr("Replay")) + 16.0;
        if ui.button(Rect::new(bar.right() - bw, bar.y + 4.0, bw, 28.0), &tr("Replay"), ButtonKind::Normal) {
            self.started = Some(Instant::now());
        }
        if ctx.settings.equations {
            let o = Opts { view: "Live", knobs: Vec::new(), status: trf("seed {}", &[&run.seed]), live: false, action: "equations" };
            let key = format!("{:p}", Arc::as_ptr(&run));
            ctx.eq.show(ui, body, "generator", key, &o, || {
                let (g, seed, psi) = (g.clone(), run.seed, run.psi);
                Box::new(move || {
                    let z = g.z_from_seed(seed);
                    Ok(families3::generator(&g, &z, psi))
                })
            });
            return;
        }
        let frozen = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok());
        let started = *self.started.get_or_insert_with(Instant::now);
        let t = frozen.unwrap_or_else(|| started.elapsed().as_secs_f32());
        // StyleGAN2: the RGB stages are the growing picture; the feature stages sit beside them.
        let (shown, rgb_only): (Vec<&super::gen_run::Stage>, bool) = if run.mapping.is_some() { (run.stages.iter().filter(|s| s.rgb).collect(), true) } else { (run.stages.iter().collect(), false) };
        let n = shown.len().max(1);
        let pre = if run.mapping.is_some() { 1.5 } else { 0.0 };
        let per = 0.9;
        let span = pre + n as f32 * per + 1.0;
        let p = if frozen.is_some() { t.min(span) } else { t % (span + 0.8) };
        let (head, rest) = body.take_top(if run.mapping.is_some() { 96.0 } else { 0.0 });
        if let Some((z, w, layers)) = &run.mapping {
            // z → mapping layers → w, lit in turn.
            let k = smooth(p / pre.max(1e-3));
            let draw_vec = |ui: &mut Ui, x: f32, v: &[f32], label: &str, a: f32| {
                let top = v.iter().map(|x| x.abs()).fold(1e-6, f32::max);
                let cw = 150.0 / v.len().max(1) as f32;
                for (i, val) in v.iter().enumerate() {
                    let t = (val / top).clamp(-1.0, 1.0);
                    let col = if t >= 0.0 { c(GOLD) } else { c(BLUE) };
                    ui.canvas.fill_rect(Rect::new(x + i as f32 * cw, head.y + 40.0 - t.abs() * 28.0 * t.signum().max(0.0), cw.max(1.0) - 0.5, t.abs() * 28.0), col.with_alpha(a));
                }
                ui.label(Rect::new(x, head.y + 74.0, 160.0, 14.0), label, 9.5, Font::Mono, c(MUTED));
            };
            draw_vec(ui, head.x, z, &tr("latent z"), 1.0);
            let lx = head.x + 180.0;
            for l in 0..*layers {
                let on = k * *layers as f32 > l as f32;
                let rr = Rect::new(lx + l as f32 * 46.0, head.y + 14.0, 38.0, 52.0);
                ui.canvas.fill_round_rect(rr, 4.0, c(INK).with_alpha(if on { 0.16 } else { 0.05 }));
                ui.label(Rect::new(rr.x, rr.y + 18.0, rr.w, 14.0), &format!("fc{}", l + 1), 9.0, Font::Mono, c(if on { GOLD } else { MUTED }));
            }
            ui.label(Rect::new(lx, head.y + 74.0, *layers as f32 * 46.0, 14.0), &tr("mapping network"), 9.5, Font::Mono, c(MUTED));
            draw_vec(ui, lx + *layers as f32 * 46.0 + 20.0, w, &tr("style w"), k);
        }
        let q = ((p - pre) / per).max(0.0);
        let cur = (q.floor() as usize).min(n - 1);
        let (stage_r, side) = rest.pad(0.0, 8.0, 0.0, 0.0).take_left(rest.w * 0.62);
        // The current stage, large, fading from the one before.
        let s = shown[cur];
        let big = stage_r.pad(0.0, 0.0, 10.0, 24.0);
        if cur > 0 && q.fract() < 0.4 && q < n as f32 {
            draw_pic(ui, big, &shown[cur - 1].pic);
        }
        ui.canvas.push_clip(big);
        draw_pic(ui, big, &s.pic);
        ui.canvas.pop_clip();
        let desc = if rgb_only {
            trf("{} — the picture at {}×{}", &[&s.name, &s.shape.1, &s.shape.2])
        } else if let Some(d) = s.logdet {
            trf("{} — {}×{}×{}, log-det {}", &[&s.name, &s.shape.0, &s.shape.1, &s.shape.2, &format!("{d:+.2}")])
        } else {
            trf("{} — {}×{}×{}", &[&s.name, &s.shape.0, &s.shape.1, &s.shape.2])
        };
        ui.label(Rect::new(stage_r.x, stage_r.bottom() - 18.0, stage_r.w, 16.0), &desc, 10.0, Font::Mono, c(INK));
        // Side: every stage as a thumbnail, the current one lit; flows show log-det bars.
        let sp = side.pad(12.0, 0.0, 0.0, 0.0);
        ui.label(Rect::new(sp.x, sp.y, sp.w, 16.0), &if run.flow && !run.tabular { tr("DATA → NOISE, STEP BY STEP") } else if run.tabular { tr("NOISE → DATA, COUPLING BY COUPLING") } else { tr("LATENT → PICTURE, LAYER BY LAYER") }, 10.0, Font::Bold, c(INK));
        let cols = if n > 12 { 4 } else { 3 };
        let cell = (sp.w / cols as f32).min(70.0);
        let top_ld = shown.iter().filter_map(|s| s.logdet).map(f64::abs).fold(1e-9, f64::max);
        for (k, st) in shown.iter().enumerate() {
            let rr = Rect::new(sp.x + (k % cols) as f32 * cell, sp.y + 22.0 + (k / cols) as f32 * (cell + 12.0), cell - 6.0, cell - 6.0);
            if rr.bottom() > sp.bottom() {
                break;
            }
            draw_pic(ui, rr, &st.pic);
            if k == cur {
                ui.canvas.stroke_round_rect(rr, 2.0, 2.0, c(GOLD));
            }
            if let Some(d) = st.logdet {
                let w = (d.abs() / top_ld) as f32 * rr.w;
                ui.canvas.fill_rect(Rect::new(rr.x, rr.bottom() + 2.0, w, 3.0), c(if d >= 0.0 { TEAL } else { super::media::PINK }));
            }
        }
        if let Some(e) = &run.encoding {
            let msg = match e.bpd {
                Some(b) => trf("{}: log p(x) = {} nats, {} bits per dimension", &[&e.source, &format!("{:.1}", e.log_px), &format!("{b:.3}")]),
                None => trf("{}: mean log p(x) = {} nats", &[&e.source, &format!("{:.3}", e.log_px)]),
            };
            ui.label(Rect::new(sp.x, sp.bottom() - 16.0, sp.w, 14.0), &msg, 9.0, Font::Mono, c(MUTED));
        }
        if frozen.is_none() {
            ui.state.animating = true;
        }
    }
}
