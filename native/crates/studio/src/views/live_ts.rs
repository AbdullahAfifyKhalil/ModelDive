//! Live style for time-series forecasters: the series with the model's context window sweeping
//! over the pieces it reads (patches, value tokens or steps), then the forecast fan growing step
//! by step — for sampling models every sample path is drawn as it was generated — with arcs from
//! the current step back to the pieces that mattered, and that step's distribution beside it.
//! The forecast is computed once (recording every step), then replayed.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::ts::{Forecast, Forecaster};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use super::forecast::Series;
use super::ts_draw::{fan, short, step_card, Fan};
use super::eqflow::{families3, Event, Knob, Opts};
use super::{error, working};
use crate::glossary::{c, BG, BLUE, GOLD, INK, MUTED, PANEL, PINK};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::Ctx;

pub struct Run {
    pub series: Series,
    pub forecast: Forecast,
    pub seed: u64,
}

pub struct LiveTs {
    pub active: bool,
    pub seed: u64,
    pub samples: usize,
    /// Forecast steps shown per second.
    pub speed: f32,
    job: Option<Job<Arc<Run>>>,
    shown: Option<Instant>,
    series: Option<Series>,
}

impl Default for LiveTs {
    fn default() -> Self {
        LiveTs { active: false, seed: 0, samples: 40, speed: 6.0, job: None, shown: None, series: None }
    }
}

impl LiveTs {
    pub fn new() -> LiveTs {
        LiveTs { seed: std::env::var("MODELDIVE_TS_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0), ..Default::default() }
    }

    pub fn run(&mut self, seed: Option<u64>, file: Option<&str>) {
        if let Some(s) = seed {
            self.seed = s;
        }
        if let Some(f) = file {
            if let Ok(s) = Series::load(f) {
                self.series = Some(s);
            }
        }
        self.job = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    pub fn context(&self) -> String {
        let mut s = format!("Live view, forecaster style: seed {}, {} sample paths. ", self.seed, self.samples);
        if let Some(Some(Ok(r))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            let m = r.forecast.median();
            s.push_str(&format!("Series {} ({} values); forecast of {} steps, median {:.4} → {:.4}.", r.series.label, r.series.table.rows(), r.forecast.horizon, m.first().unwrap_or(&0.0), m.last().unwrap_or(&0.0)));
        }
        s
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Forecaster>) {
        ui.canvas.fill_round_rect(r, 10.0, c(BG));
        let (bar, stage) = r.inset(12.0).take_top(40.0);
        ui.label(Rect::new(bar.x, bar.y + 6.0, 360.0, 18.0), &format!("{} · {}", model.arch.title(), self.series.as_ref().map(|s| s.label.clone()).unwrap_or_default()), 13.0, Font::Bold, c(INK));
        let x = bar.x + 370.0;
        ui.label(Rect::new(x, bar.y + 7.0, 90.0, 18.0), &trf("Seed {}", &[&self.seed]), 12.0, Font::Medium, c(INK));
        let label = tr("New forecast");
        let w = ui.button_width(&label);
        if ui.button(Rect::new(x + 90.0, bar.y + 2.0, w, 28.0), &label, ButtonKind::Primary) {
            self.run(Some(self.seed + 1), None);
        }
        let monthly = matches!(model.arch, modeldive_engine::ts::Arch::Tst | modeldive_engine::ts::Arch::Informer | modeldive_engine::ts::Arch::Autoformer);
        let series = self.series.get_or_insert_with(|| std::env::var("MODELDIVE_FILE").ok().and_then(|f| Series::load(&f).ok()).unwrap_or_else(|| Series::example(monthly))).clone();
        let job = self.job.get_or_insert_with(|| {
            let (m, seed, n) = (model.clone(), self.seed, self.samples);
            let s = series.clone();
            Job::spawn_model(move |p| {
                p.set(0.1, tr("Forecasting"));
                let h = m.prediction_length().min(m.max_horizon()).min(64);
                let f = super::forecast::run(&m, &s, h, n, seed, None, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
                Ok(Arc::new(Run { series: s, forecast: f, seed }))
            })
            .named(&tr("Forecasting"))
        });
        let run = match job.done() {
            None => {
                self.shown = None;
                let (k, msg) = job.progress.get();
                return working(ui, stage, &msg, k);
            }
            Some(Err(e)) => return error(ui, stage, &e.clone()),
            Some(Ok(r)) => r.clone(),
        };
        if ctx.settings.equations {
            let n = run.forecast.horizon.max(1);
            let step = ctx.eq.picks[1].min(n - 1);
            let knobs = vec![Knob { name: tr("future step"), options: (1..=n).map(|k| k.to_string()).collect(), value: step }];
            let o = Opts { view: "Live", knobs, status: run.series.label.clone(), live: false, action: "equations" };
            let key = format!("{:p}:{step}", Arc::as_ptr(&run));
            let ev = ctx.eq.show(ui, stage.pad(0.0, 8.0, 0.0, 0.0), "forecast", key, &o, || {
                let run = run.clone();
                Box::new(move || Ok(families3::forecast(&run.forecast, &run.series.values(), step)))
            });
            for Event::Knob(_, v) in ev {
                ctx.eq.picks[1] = v;
            }
            return;
        }
        let start = *self.shown.get_or_insert_with(Instant::now);
        let t = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or_else(|| start.elapsed().as_secs_f32());
        let f = &run.forecast;
        let hist = run.series.values();
        // Phase 1 (2 s): the window sweeps over the pieces the model reads.
        let read_secs = 2.0;
        let pieces = f.spans.len().max(1);
        let read_k = ((t / read_secs).clamp(0.0, 1.0) * pieces as f32) as usize;
        let steps = (((t - read_secs).max(0.0)) * self.speed) as usize;
        let step = steps.min(f.horizon.saturating_sub(1));
        let reading = t < read_secs;
        if reading || steps < f.horizon {
            ui.state.animating = true;
        }
        let (left, right) = stage.pad(0.0, 8.0, 0.0, 0.0).take_left(stage.w * 0.70);
        let (chart_r, strip_r) = left.take_top(left.h * 0.72);
        let from = hist.len().saturating_sub((hist.len() - f.context_start).min(360) + 8);
        let window = f.spans.get(read_k.min(pieces - 1)).map(|s| (f.context_start, s.end));
        let weights = if reading { None } else { f.step_attention.get(step).map(|w| w.as_slice()) };
        let shown = if reading { 0 } else { step + 1 };
        let mut partial = f.clone();
        if reading {
            partial.samples.iter_mut().for_each(|s| s.clear());
        }
        fan(ui, chart_r, &Fan { history: &hist, forecast: Some(&partial), from, upto: Some(shown), paths: if f.point { 0 } else { 16 }, weights, step: (!reading).then_some(step), arcs: !reading, window, inner_only: true, ..Default::default() });
        // The strip under the chart: the pieces, lit as they are read, then by the current step's weight.
        ui.canvas.fill_round_rect(strip_r.pad(0.0, 6.0, 0.0, 0.0), 6.0, c(PANEL));
        let s = strip_r.pad(10.0, 14.0, 10.0, 8.0);
        let note = if reading { trf("reading the context: piece {} of {}", &[&read_k.min(pieces), &pieces]) } else { trf("step {}: {}", &[&(step + 1), &f.attention_note]) };
        ui.label(Rect::new(s.x, s.y - 4.0, s.w, 14.0), &note, 10.0, Font::Mono, c(if reading { BLUE } else { PINK }));
        let cells = Rect::new(s.x, s.y + 14.0, s.w, (s.h - 16.0).max(8.0));
        let w = cells.w / pieces as f32;
        let wts = f.step_attention.get(step);
        let mx = wts.map(|w| w.iter().copied().fold(0f32, f32::max)).unwrap_or(1.0).max(1e-9);
        for k in 0..pieces {
            let a = if reading { if k <= read_k { 0.55 } else { 0.06 } } else { 0.06 + 0.8 * wts.and_then(|w| w.get(k)).copied().unwrap_or(0.0) / mx };
            let col = if reading { BLUE } else { PINK };
            let hh = (cells.h * a.min(1.0)).max(2.0);
            ui.canvas.fill_rect(Rect::new(cells.x + k as f32 * w, cells.bottom() - hh, (w - 1.0).max(1.0), hh), c(col).with_alpha(0.7));
        }
        // Right: the current step's distribution and (Chronos) the next-token probabilities.
        let (card, tok) = right.pad(8.0, 0.0, 0.0, 0.0).take_top(right.h * 0.5);
        if reading {
            ui.canvas.fill_round_rect(card, 8.0, c(PANEL));
            ui.label_center(card, &tr("reading the context…"), 11.0, Font::Mono, c(MUTED));
        } else {
            step_card(ui, card, f, step, &run.series.when(hist.len() + step));
        }
        let tok = tok.pad(0.0, 8.0, 0.0, 0.0);
        ui.canvas.fill_round_rect(tok, 8.0, c(PANEL));
        let tk = tok.inset(10.0);
        if let (false, Some(top)) = (reading, f.token_probs.get(step)) {
            ui.label(Rect::new(tk.x, tk.y, tk.w, 14.0), &tr("next value token (sample 0)"), 10.5, Font::Bold, c(INK));
            let mxp = top.first().map(|x| x.1).unwrap_or(1.0).max(1e-9);
            for (i, (id, p, v)) in top.iter().take(8).enumerate() {
                let y = tk.y + 20.0 + i as f32 * 18.0;
                ui.label(Rect::new(tk.x, y, 110.0, 16.0), &format!("#{id} ≈ {}", short(*v)), 9.5, Font::Mono, c(INK));
                ui.canvas.fill_rect(Rect::new(tk.x + 112.0, y + 3.0, (tk.w - 170.0).max(4.0) * p / mxp, 10.0), c(GOLD).with_alpha(0.7));
                ui.label(Rect::new(tk.right() - 52.0, y, 52.0, 16.0), &format!("{:.1}%", p * 100.0), 9.5, Font::Mono, c(MUTED));
            }
        } else {
            let lines = [trf("{} pieces read", &[&pieces]), trf("horizon {} steps", &[&f.horizon]), trf("{} sample paths", &[&f.samples.len()]), trf("made in {} ms", &[&format!("{:.0}", f.seconds * 1000.0)])];
            for (i, l) in lines.iter().enumerate() {
                ui.label(Rect::new(tk.x, tk.y + i as f32 * 18.0, tk.w, 16.0), l, 10.0, Font::Mono, c(MUTED));
            }
        }
    }
}
