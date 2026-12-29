//! Live style for recommenders: the user (or the history) flowing through the model stage by
//! stage — each stage's vector a strip of cells lighting up in turn (embeddings, tower or MLP
//! layers, cross layers, the history vector) — then the scores filling the item list, best
//! first. The model is run once per user; only the replay animates. `MODELDIVE_T` freezes it.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::rec::Stage;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::media::{panel, stage};
use super::rec_run::{Answer, RecRun};
use super::{error, working};
use crate::glossary::{c, BG, GOLD, INK, MUTED, PINK, TEAL};
use crate::jobs::Job;
use super::eqflow::{families2, Event, Knob, Opts};
use crate::lang::{mark, tr, trf};
use crate::Ctx;

#[derive(Default)]
pub struct LiveRec {
    pub active: bool,
    job: Option<(usize, Job<(Answer, Vec<Stage>)>)>,
    user: usize,
    started: Option<Instant>,
}

impl LiveRec {
    pub fn new() -> LiveRec {
        LiveRec::default()
    }

    /// Replay with the next user.
    pub fn run(&mut self) {
        self.user += 1;
        self.started = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|(_, j)| j.result.is_none())
    }

    pub fn context(&self) -> String {
        let Some((_, j)) = &self.job else { return String::new() };
        match j.result.as_ref() {
            Some(Ok((a, st))) => format!("Live recommender: {} stages, top items {:?}", st.len(), a.top.iter().take(5).map(|t| t.0).collect::<Vec<_>>()),
            _ => String::new(),
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, run: Arc<RecRun>) {
        if run.users.is_empty() {
            return error(ui, r, &tr("This model has no dataset to evaluate on."));
        }
        let user = run.users[self.user % run.users.len()];
        if self.job.as_ref().is_none_or(|(u, _)| *u != user) {
            let r2 = run.clone();
            self.started = None;
            self.job = Some((user, Job::spawn_model(move |_| {
                let q = r2.user_query(user);
                let a = r2.answer(&q, 15, None)?;
                let item = a.top.first().map_or(r2.model.first_item, |t| t.0);
                let st = r2.model.trace(&q, item, r2.data.as_ref()).map_err(|e| e.to_string())?;
                Ok((a, st))
            }).named(&tr("Recommend"))));
        }
        let (a, stages) = match self.job.as_mut().and_then(|(_, j)| j.done().cloned()) {
            Some(Ok(x)) => x,
            Some(Err(e)) => return error(ui, r, &e),
            None => {
                ui.state.animating = true;
                return working(ui, r, &tr("Recommend"), 0.4);
            }
        };
        let t = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or_else(|| self.started.get_or_insert_with(Instant::now).elapsed().as_secs_f32());
        let who = if run.model.arch.sequential() { trf("{} items of history", &[&a.query.history.len()]) } else { trf("user {}", &[&user]) };
        let items = [(mark("Model"), run.model.summary()), (mark("User"), who), (mark("Took"), format!("{:.1} ms", a.seconds * 1000.0))];
        let inner = stage(ui, r, &items, &tr("ready"), true);
        if ctx.settings.equations {
            let k = ctx.eq.picks[1].min(a.top.len().saturating_sub(1));
            let item = a.top.get(k).map_or(run.model.first_item, |t| t.0);
            let knobs = vec![Knob { name: tr("item"), options: a.top.iter().map(|t| super::eqflow::build::cut(&run.title(t.0), 28)).collect(), value: k }];
            let o = Opts { view: "Live", knobs, status: a.top.get(k).map_or(String::new(), |t| trf("score {}", &[&format!("{:.3}", t.1)])), live: false, action: "equations" };
            let key = format!("{:p}:{user}:{item}", Arc::as_ptr(&run));
            let ev = ctx.eq.show(ui, inner, "recommender", key, &o, || {
                let (run, q) = (run.clone(), a.query.clone());
                Box::new(move || Ok(families2::recommend(&run.model, &q, item, run.data.as_ref(), &run.title(item))))
            });
            for Event::Knob(_, v) in ev {
                ctx.eq.picks[1] = v;
            }
            return;
        }
        let (left, right) = inner.take_left(inner.w * 0.55);
        // Stages: one strip each, revealed one per 0.5 s.
        let p = panel(ui, left, &tr("THROUGH THE MODEL"));
        let per = 0.5;
        let rows = stages.len().max(1);
        let rh = ((p.h - 10.0) / rows as f32).min(44.0);
        for (k, s) in stages.iter().enumerate() {
            let y = p.y + k as f32 * rh;
            let shown = ((t - k as f32 * per) / per).clamp(0.0, 1.0);
            ui.label(Rect::new(p.x, y, 150.0, rh * 0.5), &s.name, 9.5, Font::Mono, c(if shown > 0.0 { INK } else { MUTED }));
            let n = s.values.len().clamp(1, 96);
            let top = s.values.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let cw = (p.w - 160.0) / n as f32;
            let lit = (shown * n as f32) as usize;
            for (i, v) in s.values.iter().take(n).enumerate() {
                let col = if i < lit { c(BG).mix(if *v >= 0.0 { c(TEAL) } else { c(PINK) }, (v.abs() / top).sqrt()) } else { c(BG) };
                ui.canvas.fill_rect(Rect::new(p.x + 155.0 + i as f32 * cw, y + 2.0, (cw - 1.0).max(1.0), rh - 6.0), col);
            }
            if k + 1 < stages.len() && shown >= 1.0 {
                ui.canvas.line(p.x + 70.0, y + rh - 3.0, p.x + 70.0, y + rh + 2.0, 1.5, c(GOLD));
            }
        }
        // Scores fill the list after the last stage.
        let after = (t - stages.len() as f32 * per).max(0.0);
        let p = panel(ui, right.pad(10.0, 0.0, 0.0, 0.0), &trf("TOP {} · {}", &[&a.top.len(), &run.model.arch.name()]));
        let topv = a.top.first().map_or(1.0, |x| x.1);
        let low = a.top.last().map_or(0.0, |x| x.1);
        let span = (topv - low).abs().max(1e-6);
        for (k, (i, s)) in a.top.iter().enumerate() {
            let f = ((after - k as f32 * 0.12) / 0.4).clamp(0.0, 1.0);
            if f <= 0.0 {
                break;
            }
            let y = p.y + k as f32 * 18.0;
            if y + 18.0 > p.bottom() {
                break;
            }
            ui.label(Rect::new(p.x, y, p.w * 0.6, 17.0), &format!("{}. {}", k + 1, run.title(*i)), 10.0, Font::Mono, c(INK).with_alpha(f));
            let bw = p.w * 0.28 * (0.15 + 0.85 * (s - low) / span) * f;
            ui.canvas.fill_rect(Rect::new(p.x + p.w * 0.62, y + 4.0, bw, 9.0), c(GOLD).with_alpha(0.85));
            ui.label(Rect::new(p.right() - 56.0, y, 56.0, 17.0), &format!("{s:.3}"), 9.5, Font::Mono, c(MUTED).with_alpha(f));
        }
        if after < a.top.len() as f32 * 0.12 + 0.4 {
            ui.state.animating = true;
        }
    }
}
