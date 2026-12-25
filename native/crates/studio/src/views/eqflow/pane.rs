//! The Equations style as every view uses it: one switch (Picture / Equations, remembered per
//! user), one flow, and the cards worked out on a worker thread when what they show changes.
//! It lives in `Ctx`, so the choice and the camera follow the person from view to view.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::{EqFlow, Event, Opts, Stage};
use crate::catalog::spec::ActionSpec;
use crate::components::act;
use crate::jobs::Job;
use crate::lang::{mark, tr};
use crate::settings::Settings;

/// Where a flow shows a run: its picture, or its equations.
pub const STYLES: [&str; 2] = [mark("Picture"), mark("Equations")];
const ACTION: &str = "equations";

#[derive(Default)]
pub struct Pane {
    pub flow: EqFlow,
    job: Option<(String, Job<Arc<Vec<Stage>>>)>,
    failed: Option<(String, String)>,
    seeded: bool,
    built: f64,
    /// Lists a view offers beside the cards (part, unit, column…), as last chosen.
    pub picks: [usize; 3],
    host: String,
}

impl Pane {
    /// Whether the style is on. Snapshots turn it on with MODELDIVE_LIVE_MODE=equations.
    pub fn on(&mut self, s: &mut Settings) -> bool {
        if !self.seeded {
            self.seeded = true;
            if std::env::var("MODELDIVE_LIVE_MODE").is_ok_and(|v| v == "equations") {
                s.equations = true;
            }
        }
        s.equations
    }

    /// Take the flow for `host`; true when another view had it.
    pub fn take(&mut self, host: &str) -> bool {
        let new = self.host != host;
        if new {
            self.host = host.to_string();
            self.job = None;
        }
        new
    }

    /// The width the switch wants.
    pub fn switch_width(ui: &mut Ui) -> f32 {
        crate::components::segmented_width(ui, &STYLES)
    }

    /// The switch, at the trailing end of `r`; says whether the equations are on.
    pub fn switch(&mut self, ui: &mut Ui, r: Rect, s: &mut Settings) -> bool {
        let on = self.on(s);
        let w = Self::switch_width(ui).min(r.w);
        let at = if ui.state.rtl { Rect::new(r.x, r.y, w, r.h) } else { Rect::new(r.right() - w, r.y, w, r.h) };
        let words: Vec<String> = STYLES.iter().map(|o| tr(o)).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        if let Some(k) = act::tabs(ui, ACTION, at, &words, on as usize) {
            s.equations = k == 1;
        }
        s.equations
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Show the cards for `key`; `make` hands over the work of building them when the key is new.
    /// While `o.live`, they are rebuilt at most twice a second.
    pub fn show(&mut self, ui: &mut Ui, r: Rect, host: &str, key: String, o: &Opts, make: impl FnOnce() -> Box<dyn FnOnce() -> Result<Vec<Stage>, String> + Send>) -> Vec<Event> {
        let key = format!("{host}|{key}");
        if self.take(host) {
            // Another view: its own cards, from the first.
            self.flow.set(String::new(), Default::default(), true);
        }
        if let Some((k, job)) = self.job.as_mut() {
            match job.done() {
                Some(Ok(s)) => {
                    let restart = self.flow.stages.is_empty();
                    self.flow.set(k.clone(), s.clone(), restart);
                    self.built = ui.input.time;
                    self.job = None;
                }
                Some(Err(e)) => {
                    self.failed = Some((k.clone(), e.clone()));
                    self.flow.set(k.clone(), Default::default(), true);
                    self.job = None;
                }
                None => ui.state.animating = true,
            }
        }
        let due = !o.live || self.flow.stages.is_empty() || ui.input.time - self.built > 0.5;
        if self.flow.key() != key && self.job.is_none() && due && self.failed.as_ref().is_none_or(|f| f.0 != key) {
            let work = make();
            self.failed = None;
            self.job = Some((key, Job::spawn(move |_| work().map(Arc::new)).named(&tr("Working out the equations"))));
            ui.state.animating = true;
        }
        if self.flow.stages.is_empty() {
            let text = match &self.failed {
                Some((_, e)) => e.clone(),
                None if self.job.is_some() => tr("Working out the equations"),
                None => tr("Nothing to work out yet: run something first."),
            };
            let col = ui.theme.muted;
            let w = r.w.min(460.0);
            ui.paragraph(Rect::new(r.x + (r.w - w) / 2.0, r.y + r.h * 0.4, w, 80.0), &text, 13.0, Font::Regular, col);
            return Vec::new();
        }
        self.flow.draw(ui, r, o)
    }

    /// The action behind the switch and the cards.
    pub fn act(&mut self, s: &mut Settings, args: &Json) -> String {
        self.seeded = true;
        s.equations = args.get("on").and_then(Json::as_bool).unwrap_or(true);
        for (i, k) in ["part", "unit", "column"].iter().enumerate() {
            if let Some(v) = args.get(k).and_then(Json::as_i64) {
                self.picks[i] = v.max(0) as usize;
            }
        }
        self.flow.act(args).to_compact()
    }

    pub fn context(&self, s: &Settings) -> String {
        if s.equations {
            self.flow.context()
        } else {
            String::new()
        }
    }
}

/// The action every view with the switch declares.
pub fn action() -> ActionSpec {
    ActionSpec::new(ACTION, mark("Show the running equations"), "The Equations style: what is being worked out now as formulas with the real numbers on screen, one card per operation. Choose the card (step: its number, id, next or back), the camera (zoom: pipeline, step or number), trace one result back to its terms (trace: its index), play or pause. on=false returns to the picture. Returns every card with its formula and values.")
        .bool("on", "Show the equations (default) or the picture.")
        .str("step", "Card number from 1, card id, next or back.")
        .choice("zoom", "The camera.", &["pipeline", "step", "number"])
        .int("trace", "Index of the result to trace back.")
        .bool("playing", "Play or pause.")
        .num("speed", "0.5, 1, 2 or 4.")
        .int("part", "Long networks: which part of the layers, from 0.")
        .int("unit", "Which row, tree, unit or pair is worked out, where the view offers it.")
        .int("column", "Datasets: which column.")
}
