//! Live's Equations style for language models: the token on stage, worked out in a small pass of
//! its own beside the generation (`math::token::Follow`), and shown as `eqflow` cards.

use std::sync::{Arc, Mutex};

use modeldive_engine::inspect::Sampling;
use modeldive_engine::math::token::Follow;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::{c, LiveView, Mode, MUTED};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::views::eqflow::{self, lm, Stage};
use crate::{Ctx, Engine};

type Reader = Arc<Mutex<Option<(usize, Follow)>>>;

pub(super) struct Equations {
    /// The cards on screen are of this run (they live in `Ctx::eq`).
    pub ready: bool,
    /// The layer and head shown (None: a layer a third of the way in, head 0).
    pub layer: Option<usize>,
    pub head: usize,
    /// The interventions and sampling of the run on screen.
    pub controls: modeldive_engine::model::Controls,
    pub sampling: Sampling,
    reader: Reader,
    job: Option<(String, Job<Arc<Vec<Stage>>>)>,
    failed: Option<(String, String)>,
    built: f64,
}

impl Default for Equations {
    fn default() -> Self {
        let n = |k: &str| std::env::var(k).ok().and_then(|v| v.parse().ok());
        Equations { ready: false, layer: n("MODELDIVE_EQ_LAYER"), head: n("MODELDIVE_EQ_HEAD").unwrap_or(0), controls: Default::default(), sampling: Sampling::default(), reader: Default::default(), job: None, failed: None, built: -10.0 }
    }
}

impl LiveView {
    pub(super) fn equations_busy(&self) -> bool {
        self.mode == Mode::Equations && (self.eq.job.is_some() || (!self.tokens.is_empty() && !self.eq.ready && self.eq.failed.is_none()))
    }

    /// The token being read, the one that followed it, and how many were drawn before.
    fn reading(&self) -> Option<(usize, Option<(u32, bool)>, usize)> {
        let h = self.head()?;
        // A prompt token scrubbed to is the one being read; a written one shows the step that wrote it.
        let pos = if h >= self.prompt_len { h - 1 } else { h };
        let next = self.tokens.get(pos + 1).map(|t| (t.id, !t.prompt));
        Some((pos, next, (pos + 1).saturating_sub(self.prompt_len)))
    }

    pub(super) fn draw_equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, engine: &Arc<Engine>) {
        if ctx.eq.take("lm") || !self.eq.ready && !ctx.eq.flow.stages.is_empty() {
            self.eq.ready = false;
            ctx.eq.flow.set(String::new(), Default::default(), true);
        }
        let layers = engine.model.blocks.len();
        // A layer picked in another view is the layer here.
        if let Some(l) = ctx.ws.layer.filter(|l| *l < layers && Some(*l) != self.eq.layer && self.eq_layer_seen != ctx.ws.layer) {
            self.eq.layer = Some(l);
        }
        self.eq_layer_seen = ctx.ws.layer;
        let layer = self.eq.layer.unwrap_or(layers / 3).min(layers.saturating_sub(1));
        let heads = if engine.model.blocks[layer].attention_free() { 0 } else { engine.model.blocks[layer].attention.heads };
        let head = self.eq.head.min(heads.saturating_sub(1));
        let Some((pos, next, drawn)) = self.reading() else {
            let text = if self.stream.is_some() { tr("Reading the prompt") } else { tr("Write a prompt and press Go: every step of the calculation appears here with its real numbers.") };
            ui.label_center(r, &text, 13.0, Font::Regular, c(MUTED));
            return;
        };
        let want = format!("{}:{pos}:{next:?}:{layer}:{head}:{}", Arc::as_ptr(engine) as usize, self.run_no);
        if let Some((key, job)) = self.eq.job.as_mut() {
            match job.done() {
                Some(Ok(stages)) => {
                    let restart = !self.eq.ready;
                    ctx.eq.flow.set(key.clone(), stages.clone(), restart);
                    self.eq.ready = true;
                    self.eq.built = self.t;
                    self.eq.job = None;
                }
                Some(Err(e)) => {
                    self.eq.failed = Some((key.clone(), e.clone()));
                    self.eq.job = None;
                }
                None => ui.state.animating = true,
            }
        }
        // While tokens stream in, the numbers refresh about twice a second and the cards walk on.
        let due = self.stream.is_none() || self.t - self.eq.built > 0.5 || !self.eq.ready;
        if ctx.eq.flow.key() != want && self.eq.job.is_none() && due && self.eq.failed.as_ref().is_none_or(|f| f.0 != want) {
            let ids: Vec<u32> = self.tokens[..=pos].iter().map(|t| t.id).collect();
            let texts: Vec<String> = self.tokens[..=pos].iter().map(|t| t.text.clone()).collect();
            let (e, reader, controls, sampling) = (engine.clone(), self.eq.reader.clone(), self.eq.controls.clone(), self.eq.sampling.clone());
            let run = self.run_no;
            // Not on the model queue: a generation holds that until it is done.
            self.eq.job = Some((want, Job::spawn(move |_| {
                let mut g = reader.lock().unwrap_or_else(|e| e.into_inner());
                if g.as_ref().is_none_or(|x| x.0 != run) {
                    *g = Some((run, Follow::new(&e.model, controls)));
                }
                let f = &mut g.as_mut().unwrap().1;
                let made = f.at(&e.model, &ids).and_then(|_| f.detail(&e.model, layer, head)).map_err(|e| e.to_string());
                match made {
                    Ok(d) => Ok(Arc::new(lm::stages(&e, f, &d, &lm::Now { texts: &texts, next, drawn, sampling: &sampling }))),
                    Err(e) => {
                        *g = None;
                        Err(e)
                    }
                }
            }).named(&tr("Working out the equations"))));
            ui.state.animating = true;
        }
        if !self.eq.ready {
            let text = self.eq.failed.as_ref().map(|f| f.1.clone()).unwrap_or_else(|| tr("Working out the equations"));
            ui.label_center(r, &text, 13.0, Font::Regular, c(MUTED));
            return;
        }
        let mut knobs = vec![eqflow::Knob { name: tr("layer"), options: (0..layers).map(|i| i.to_string()).collect(), value: layer }];
        if heads > 0 {
            knobs.push(eqflow::Knob { name: tr("head"), options: (0..heads).map(|i| i.to_string()).collect(), value: head });
        }
        let quote = |i: usize| self.tokens.get(i).map(|t| t.text.clone()).unwrap_or_default();
        let status = match next {
            Some(_) => trf("read “{}”, then “{}”", &[&quote(pos), &quote(pos + 1)]),
            None => trf("reading “{}”", &[&quote(pos)]),
        };
        let opts = eqflow::Opts { view: "Live", knobs, status, live: self.stream.is_some(), action: "equations" };
        for e in ctx.eq.flow.draw(ui, r, &opts) {
            match e {
                eqflow::Event::Knob(0, v) => {
                    self.eq.layer = Some(v);
                    ctx.ws.layer = Some(v);
                    self.eq_layer_seen = Some(v);
                }
                eqflow::Event::Knob(_, v) => self.eq.head = v,
            }
        }
    }

    /// The `equations` action: show the style, choose layer, head, step, number.
    pub(super) fn act_equations(&mut self, ctx: &mut Ctx, args: &modeldive_core::Json) -> String {
        use modeldive_core::Json;
        let on = args.get("on").and_then(Json::as_bool).unwrap_or(true);
        self.eq_synced = true;
        self.eq_on = on;
        if on {
            self.mode = Mode::Equations;
        } else if self.mode == Mode::Equations {
            self.mode = if self.recurrent { Mode::Conveyor } else { Mode::Galaxy };
        }
        if let Some(l) = args.get("layer").and_then(Json::as_i64) {
            self.eq.layer = Some(l.max(0) as usize);
        }
        if let Some(h) = args.get("head").and_then(Json::as_i64) {
            self.eq.head = h.max(0) as usize;
        }
        ctx.eq.act(&mut ctx.settings, args)
    }
}
