//! Live style for reinforcement-learning policies: the built-in environment (Gymnasium's exact
//! dynamics, `rl_env`) animated step by step while the policy acts, with its action
//! probabilities / Q-values / Gaussian action, the actor's hidden layers, the value estimate
//! over time and the episode return. One seeded episode is computed first, then replayed.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::rl_env::{EnvKind, GRID_WALLS};
use modeldive_engine::rl_policy::{episode, Frame, Policy};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::eqflow::{families, Event, Knob, Opts};
use super::{error, working};
use crate::glossary::{c, BG, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, TEAL};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::Ctx;

pub struct Episode {
    pub env: EnvKind,
    pub seed: u64,
    pub frames: Vec<Frame>,
}

#[derive(Default)]
pub struct LiveRl {
    /// Set while the open model is a policy.
    pub active: bool,
    pub env: Option<EnvKind>,
    pub seed: u64,
    /// Steps shown per second.
    pub speed: f32,
    job: Option<Job<Arc<Episode>>>,
    shown: Option<Instant>,
}

impl LiveRl {
    pub fn new() -> LiveRl {
        LiveRl {
            env: std::env::var("MODELDIVE_RL_ENV").ok().and_then(|e| EnvKind::parse(&e)),
            seed: std::env::var("MODELDIVE_RL_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0),
            speed: 50.0,
            ..Default::default()
        }
    }

    /// Start a new episode (act `episode`).
    pub fn run(&mut self, env: Option<EnvKind>, seed: Option<u64>) {
        if env.is_some() {
            self.env = env;
        }
        if let Some(s) = seed {
            self.seed = s;
        }
        self.job = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    pub fn context(&self) -> String {
        let mut s = format!("Live view, RL policy style: environment {}, seed {}. ", self.env.map(EnvKind::id).unwrap_or("?"), self.seed);
        if let Some(Some(Ok(e))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            let ret = e.frames.last().map(|f| f.ret).unwrap_or(0.0);
            s.push_str(&format!("Episode of {} steps, return {:.2}.", e.frames.len(), ret));
        }
        s
    }

    pub fn data(&self) -> modeldive_core::Json {
        let mut o = modeldive_core::obj! {"env" => self.env.map(EnvKind::id).unwrap_or(""), "seed" => self.seed as i64};
        if let Some(Some(Ok(e))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            o.insert("steps", e.frames.len() as i64);
            o.insert("return", e.frames.last().map(|f| f.ret).unwrap_or(0.0));
        }
        o
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, policy: Arc<Policy>) {
        let env = *self.env.get_or_insert_with(|| policy.env.unwrap_or(EnvKind::CartPole));
        ui.canvas.fill_round_rect(r, 10.0, c(BG));
        let (bar, stage) = r.inset(12.0).take_top(40.0);
        // Controls: environment, seed, new episode.
        let mut x = bar.x;
        ui.label(Rect::new(x, bar.y + 6.0, 260.0, 18.0), &format!("{} · {}", policy.algo.title(), env.id()), 13.0, Font::Bold, c(INK));
        x += 270.0;
        if ui.button(Rect::new(x, bar.y + 2.0, 30.0, 28.0), "−", ButtonKind::Normal) && self.seed > 0 {
            self.run(None, Some(self.seed - 1));
        }
        ui.label(Rect::new(x + 36.0, bar.y + 7.0, 90.0, 18.0), &trf("Seed {}", &[&self.seed]), 12.0, Font::Medium, c(INK));
        if ui.button(Rect::new(x + 110.0, bar.y + 2.0, 30.0, 28.0), "+", ButtonKind::Normal) {
            self.run(None, Some(self.seed + 1));
        }
        let label = tr("New episode");
        let w = ui.button_width(&label);
        if ui.button(Rect::new(x + 150.0, bar.y + 2.0, w, 28.0), &label, ButtonKind::Primary) {
            self.run(None, Some(self.seed + 1));
        }
        let mut sx = x + 160.0 + w;
        for e in EnvKind::ALL {
            let fits = e.obs_dim() == policy.obs_dim && (e.actions().unwrap_or(0) == policy.n_actions);
            if !fits {
                continue;
            }
            let bw = ui.button_width(e.id());
            if sx + bw > bar.right() {
                break;
            }
            if ui.button(Rect::new(sx, bar.y + 2.0, bw, 28.0), e.id(), if e == env { ButtonKind::Primary } else { ButtonKind::Normal }) {
                self.run(Some(e), None);
            }
            sx += bw + 6.0;
        }
        let job = self.job.get_or_insert_with(|| {
            let (p, seed) = (policy.clone(), self.seed);
            Job::spawn_model(move |_| episode(&p, env, seed).map(|frames| Arc::new(Episode { env, seed, frames })).map_err(|e| e.to_string())).named(&tr("Running an episode"))
        });
        let ep = match job.done() {
            None => {
                self.shown = None;
                let (k, msg) = job.progress.get();
                return working(ui, stage, &msg, k);
            }
            Some(Err(e)) => return error(ui, stage, &e.clone()),
            Some(Ok(e)) => e.clone(),
        };
        if ctx.settings.equations {
            // One step at a time, chosen by the reader: an episode runs too fast to follow numbers.
            let n = ep.frames.len();
            let every = n.div_ceil(200).max(1);
            let i = ctx.eq.picks[1].min(n.saturating_sub(1)) / every * every;
            let knobs = vec![Knob { name: tr("step"), options: (0..n).step_by(every).map(|k| (k + 1).to_string()).collect(), value: i / every }];
            let o = Opts { view: "Live", knobs, status: trf("Step {} of {} · return {}", &[&(i + 1), &n, &format!("{:.2}", ep.frames.get(i).map_or(0.0, |f| f.ret))]), live: false, action: "equations" };
            let key = format!("{:p}:{i}", Arc::as_ptr(&ep));
            let ev = ctx.eq.show(ui, stage.pad(0.0, 8.0, 0.0, 0.0), "policy", key, &o, || {
                let (p, e) = (policy.clone(), ep.clone());
                Box::new(move || {
                    let words = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
                    if e.frames.is_empty() {
                        return Err(tr("This episode has no steps."));
                    }
                    Ok(families::policy(&p, &e.frames, i, &[], &words(e.env.action_names())))
                })
            });
            for Event::Knob(_, v) in ev {
                ctx.eq.picks[1] = v * every;
            }
            return;
        }
        let start = *self.shown.get_or_insert_with(Instant::now);
        let t = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or_else(|| start.elapsed().as_secs_f32());
        let n = ep.frames.len();
        let i = ((t * self.speed) as usize).min(n.saturating_sub(1));
        if i + 1 < n {
            ui.state.animating = true;
        }
        let f = &ep.frames[i];
        let (left, right) = stage.pad(0.0, 8.0, 0.0, 0.0).take_left(stage.w * 0.58);
        let (scene, plots) = left.take_top(left.h * 0.64);
        ui.canvas.fill_round_rect(scene, 8.0, c(PANEL));
        draw_env(ui, scene.inset(14.0), ep.env, f, &policy);
        ui.label(Rect::new(scene.x + 12.0, scene.y + 8.0, scene.w - 24.0, 16.0), &trf("Step {} of {} · return {}", &[&(i + 1), &n, &format!("{:.2}", f.ret)]), 12.0, Font::Medium, c(INK));
        plot(ui, plots.pad(0.0, 10.0, 0.0, 0.0), &ep.frames, i, &policy);
        let right = right.pad(12.0, 0.0, 0.0, 0.0);
        ui.canvas.fill_round_rect(right, 8.0, c(PANEL));
        let (top, lattice) = right.take_top(right.h * 0.45);
        decision(ui, top.inset(12.0), ep.env, f, &policy);
        hidden(ui, lattice.inset(12.0), f, &policy);
    }
}

fn draw_env(ui: &mut Ui, r: Rect, env: EnvKind, f: &Frame, _p: &Policy) {
    let s = f.state;
    let cv = &mut ui.canvas;
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    match env {
        EnvKind::CartPole => {
            let world = 4.8;
            let scale = r.w / world as f32;
            let ground = r.y + r.h * 0.72;
            cv.line(r.x, ground, r.right(), ground, 2.0, c(MUTED));
            for lim in [-2.4f32, 2.4] {
                let lx = cx + lim * scale;
                cv.line(lx, ground - 8.0, lx, ground + 8.0, 2.0, c(PINK).with_alpha(0.6));
            }
            let x = cx + s[0] as f32 * scale;
            let (cw, ch) = (50.0f32.min(scale * 0.5), 26.0);
            cv.fill_round_rect(Rect::new(x - cw / 2.0, ground - ch, cw, ch), 4.0, c(BLUE));
            let len = scale * 1.0;
            let (th, py) = (s[2] as f32, ground - ch * 0.8);
            cv.line(x, py, x + len * th.sin(), py - len * th.cos(), 7.0, c(GOLD));
            cv.fill_circle(x, py, 4.0, c(INK));
        }
        EnvKind::MountainCar => {
            let (lo, hi) = (-1.2f32, 0.6f32);
            let px = |p: f32| r.x + (p - lo) / (hi - lo) * r.w;
            let py = |p: f32| r.bottom() - ((3.0 * p).sin() * 0.45 + 0.55) * r.h * 0.85;
            let pts: Vec<(f32, f32)> = (0..=80).map(|k| lo + (hi - lo) * k as f32 / 80.0).map(|p| (px(p), py(p))).collect();
            cv.fill_under(&pts, r.bottom(), c(TEAL).with_alpha(0.12));
            cv.polyline(&pts, 2.0, c(TEAL));
            cv.line(px(0.5), py(0.5), px(0.5), py(0.5) - 36.0, 2.0, c(INK));
            cv.fill_triangle([(px(0.5), py(0.5) - 36.0), (px(0.5) + 18.0, py(0.5) - 30.0), (px(0.5), py(0.5) - 24.0)], c(GOLD));
            let p = s[0] as f32;
            cv.fill_circle(px(p), py(p) - 9.0, 9.0, c(ORANGE));
        }
        EnvKind::Pendulum => {
            let len = r.h.min(r.w) * 0.38;
            let th = s[0] as f32;
            let (ex, ey) = (cx + len * th.sin(), cy - len * th.cos());
            cv.stroke_circle(cx, cy, len, 1.0, c(MUTED).with_alpha(0.4));
            cv.line(cx, cy, ex, ey, 10.0, c(PINK));
            cv.fill_circle(cx, cy, 6.0, c(INK));
            let u = f.decision.action.first().copied().unwrap_or(0.0);
            let arc: Vec<(f32, f32)> = (0..=20).map(|k| {
                let a = -std::f32::consts::FRAC_PI_2 + u / 2.0 * std::f32::consts::PI * k as f32 / 20.0;
                (cx + 26.0 * a.cos(), cy + 26.0 * a.sin())
            }).collect();
            cv.polyline(&arc, 3.0, c(GOLD));
        }
        EnvKind::Acrobot => {
            let l = r.h.min(r.w) * 0.22;
            let (t1, t2) = (s[0] as f32, s[1] as f32);
            let p1 = (cx + l * t1.sin(), cy + l * t1.cos());
            let p2 = (p1.0 + l * (t1 + t2).sin(), p1.1 + l * (t1 + t2).cos());
            cv.line(r.x, cy - l, r.right(), cy - l, 1.0, c(GOLD).with_alpha(0.6));
            cv.line(cx, cy, p1.0, p1.1, 8.0, c(BLUE));
            cv.line(p1.0, p1.1, p2.0, p2.1, 8.0, c(TEAL));
            cv.fill_circle(cx, cy, 5.0, c(INK));
            cv.fill_circle(p1.0, p1.1, 4.0, c(INK));
        }
        EnvKind::GridWorld => {
            let cell = (r.w.min(r.h) / 5.0).floor();
            let ox = cx - cell * 2.5;
            let oy = cy - cell * 2.5;
            for gy in 0..5 {
                for gx in 0..5 {
                    let rc = Rect::new(ox + gx as f32 * cell + 2.0, oy + gy as f32 * cell + 2.0, cell - 4.0, cell - 4.0);
                    let col = if GRID_WALLS.contains(&(gx, gy)) { c(MUTED) } else if (gx, gy) == (4, 4) { c(GOLD).with_alpha(0.7) } else { c(BG) };
                    cv.fill_round_rect(rc, 4.0, col);
                }
            }
            cv.fill_circle(ox + (s[0] as f32 + 0.5) * cell, oy + (s[1] as f32 + 0.5) * cell, cell * 0.3, c(ORANGE));
        }
    }
}

fn decision(ui: &mut Ui, r: Rect, env: EnvKind, f: &Frame, p: &Policy) {
    let d = &f.decision;
    let names = env.action_names();
    let (head, body) = r.take_top(20.0);
    let (title, vals): (String, Vec<f32>) = if !d.probs.is_empty() {
        (tr("ACTION PROBABILITIES"), d.probs.clone())
    } else if !d.q.is_empty() {
        (tr("Q-VALUES · the policy takes the largest"), d.q.clone())
    } else {
        (tr("ACTION · Gaussian mean, squashed into the bounds"), d.action.clone())
    };
    ui.label(head, &title, 9.5, Font::Bold, c(MUTED));
    let chosen = d.action.first().copied().unwrap_or(0.0) as usize;
    if p.discrete() {
        let lo = vals.iter().cloned().fold(f32::MAX, f32::min).min(0.0);
        let hi = vals.iter().cloned().fold(f32::MIN, f32::max).max(1e-6);
        let body = Rect::new(body.x, body.y + 6.0, body.w, body.h.min(vals.len() as f32 * 40.0));
        let rows = body.rows(vals.len().max(1), 6.0);
        for (k, (row, v)) in rows.iter().zip(&vals).enumerate() {
            let (lab, bar) = row.take_left(96.0);
            ui.label(Rect::new(lab.x, lab.y + row.h / 2.0 - 8.0, lab.w, 16.0), names.get(k).copied().unwrap_or("?"), 11.0, Font::Medium, c(INK));
            let frac = (v - lo) / (hi - lo).max(1e-6);
            let col = if k == chosen { c(ORANGE) } else { c(BLUE).with_alpha(0.6) };
            let bh = row.h.min(22.0);
            ui.canvas.fill_round_rect(Rect::new(bar.x, row.y + (row.h - bh) / 2.0, (bar.w - 60.0).max(1.0) * frac.clamp(0.0, 1.0) + 2.0, bh), 3.0, col);
            ui.label(Rect::new(bar.right() - 56.0, row.y + row.h / 2.0 - 8.0, 56.0, 16.0), &format!("{v:.3}"), 11.0, Font::Mono, c(INK));
        }
    } else {
        let (lo, hi) = p.bounds;
        let a = d.action.first().copied().unwrap_or(0.0);
        let axis = body.y + body.h * 0.45;
        let px = |v: f32| body.x + (v - lo) / (hi - lo) * body.w;
        ui.canvas.line(body.x, axis, body.right(), axis, 2.0, c(MUTED));
        if let (Some(m), Some(s)) = (d.mean.first(), d.std.first()) {
            // PPO: mean ± std in action units (SAC's spread is before the tanh squash: shown as text).
            if !p.squash {
                ui.canvas.fill_round_rect(Rect::new(px((m - s).max(lo)), axis - 8.0, (px((m + s).min(hi)) - px((m - s).max(lo))).max(2.0), 16.0), 4.0, c(BLUE).with_alpha(0.35));
            }
        }
        ui.canvas.fill_circle(px(a), axis, 8.0, c(ORANGE));
        ui.label(Rect::new(body.x, axis + 16.0, body.w, 16.0), &trf("{} = {}", &[&names[0], &format!("{a:.3}")]), 12.0, Font::Mono, c(INK));
    }
}

fn hidden(ui: &mut Ui, r: Rect, f: &Frame, p: &Policy) {
    let (head, body) = r.take_top(20.0);
    ui.label(head, &tr("ACTOR LAYERS · observation → hidden → output"), 9.5, Font::Bold, c(MUTED));
    let mut cols: Vec<Vec<f32>> = vec![f.obs.clone()];
    cols.extend(f.decision.hidden.iter().cloned());
    if cols.len() < 2 {
        return;
    }
    let colw = body.w / cols.len() as f32;
    for (k, col) in cols.iter().enumerate() {
        let shown = col.len().min(32);
        let scale = col.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        let x = body.x + colw * (k as f32 + 0.5);
        let step = body.h / shown.max(1) as f32;
        for (j, v) in col.iter().take(shown).enumerate() {
            let y = body.y + step * (j as f32 + 0.5);
            let a = (v / scale).clamp(-1.0, 1.0);
            let col = if a >= 0.0 { c(TEAL) } else { c(PINK) };
            ui.canvas.fill_circle(x, y, (step * 0.42).clamp(1.5, 7.0), col.with_alpha(0.2 + 0.8 * a.abs()));
        }
        if col.len() > shown {
            ui.label(Rect::new(x - 30.0, body.bottom() - 2.0, 60.0, 14.0), &format!("{}/{}", shown, col.len()), 9.0, Font::Regular, c(MUTED));
        }
    }
    let _ = p;
}

fn plot(ui: &mut Ui, r: Rect, frames: &[Frame], i: usize, p: &Policy) {
    ui.canvas.fill_round_rect(r, 8.0, c(PANEL));
    let inner = r.inset(10.0);
    let (head, body) = inner.take_top(18.0);
    let values: Vec<f32> = frames.iter().map(|f| f.decision.value.or_else(|| f.decision.q.iter().cloned().reduce(f32::max)).unwrap_or(f.ret as f32)).collect();
    let what = if frames.first().is_some_and(|f| f.decision.value.is_some()) {
        tr("VALUE ESTIMATE V(s) per step")
    } else if p.discrete() && frames.first().is_some_and(|f| !f.decision.q.is_empty()) {
        tr("MAX Q per step")
    } else {
        tr("RETURN so far")
    };
    ui.label(head, &what, 9.5, Font::Bold, c(MUTED));
    let n = frames.len().max(2);
    let (lo, hi) = modeldive_ui::charts::sane_range(values.iter().cloned().fold(f32::MAX, f32::min), values.iter().cloned().fold(f32::MIN, f32::max));
    let pts: Vec<(f32, f32)> = values.iter().take(i + 1).enumerate().map(|(k, v)| (body.x + body.w * k as f32 / (n - 1) as f32, body.bottom() - (v - lo) / (hi - lo) * body.h)).collect();
    ui.canvas.polyline(&pts, 2.0, c(GOLD));
    ui.label(Rect::new(body.right() - 120.0, body.y, 120.0, 14.0), &modeldive_ui::charts::fmt(hi), 9.0, Font::Mono, c(MUTED));
    ui.label(Rect::new(body.right() - 120.0, body.bottom() - 14.0, 120.0, 14.0), &modeldive_ui::charts::fmt(lo), 9.0, Font::Mono, c(MUTED));
}
