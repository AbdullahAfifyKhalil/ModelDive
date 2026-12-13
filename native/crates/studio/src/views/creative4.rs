//! Creative features, round four (ROADMAP F): Guided investigations (F42), Explain this screen
//! for any audience (F43) and Paper mode (F44).
//!
//! - Explain this screen reads another view's own description, what it shows now (its context,
//!   the text the assistant reads) and the glossary words in them, and writes them for a
//!   newcomer, a student or an expert. It is put together from those sources, not generated, so
//!   it never says anything the view does not; the "Ask the assistant" button hands the same
//!   material to a language model for a freer explanation.
//! - Guided investigations are fixed recipes of catalog calls (the same calls the API, MCP and
//!   the assistant make), run one after another with each step's answer shown as it arrives.
//! - Paper mode turns the results history into a methods-and-results section (Markdown or
//!   LaTeX), each number traceable to a recorded run.

use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, Section, View};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::Ctx;

// ---------------------------------------------------------------------------------------------
// F43 Explain this screen

/// Who the explanation is for.
pub const AUDIENCES: [&str; 3] = [mark("Newcomer"), mark("Student"), mark("Expert")];
/// The same, as the catalog names them.
pub const AUDIENCE_KEYS: [&str; 3] = ["newcomer", "student", "expert"];

/// One explanation of a view.
#[derive(Clone, Debug, Default)]
pub struct Explanation {
    pub view: String,
    pub audience: usize,
    /// What the view is for (its description, translated).
    pub what: String,
    /// Glossary words in the view's description and context: (word, what it means, formula).
    pub terms: Vec<(String, String, String)>,
    /// What the view shows now (its context; shortened for a student, absent for a newcomer).
    pub now: String,
    /// What can be done there (action labels, translated; experts also see the capability names).
    pub actions: Vec<String>,
}

/// The first `n` sentences of a text.
fn sentences(s: &str, n: usize) -> String {
    let mut out = String::new();
    let mut count = 0;
    for (i, c) in s.char_indices() {
        if matches!(c, '.' | '!' | '?') && s[i + 1..].starts_with(' ') {
            count += 1;
            if count == n {
                out = s[..=i].to_string();
                break;
            }
        }
    }
    if out.is_empty() {
        s.to_string()
    } else {
        out
    }
}

/// Explain `view` (showing `context` now) for an audience: 0 newcomer, 1 student, 2 expert.
pub fn explain(view: &dyn View, context: &str, audience: usize) -> Explanation {
    let audience = audience.min(2);
    let hint = view.hint();
    let mut ids: Vec<&'static str> = Vec::new();
    for (_, t) in crate::glossary::find_terms(hint).into_iter().chain(crate::glossary::find_terms(context)) {
        if !ids.contains(&t) {
            ids.push(t);
        }
    }
    let most = [4, 6, 8][audience];
    let terms = ids
        .iter()
        .filter_map(|i| crate::glossary::get(i))
        .take(most)
        .map(|t| {
            let text = match audience {
                0 => tr_dyn(t.short),
                1 => format!("{} {}", tr_dyn(t.short), tr_dyn(t.long)),
                _ => tr_dyn(t.long),
            };
            (crate::glossary::name(t), text, if audience == 0 { String::new() } else { t.formula.to_string() })
        })
        .collect();
    let now = match audience {
        0 => String::new(),
        1 => sentences(context, 3),
        _ => context.to_string(),
    };
    let slug = crate::catalog::slug(view.name());
    let actions = view.actions().iter().map(|a| if audience == 2 { format!("{} (view.{slug}.{})", tr_dyn(a.label), a.name) } else { tr_dyn(a.label) }).collect();
    Explanation { view: view.name().to_string(), audience, what: tr_dyn(hint), terms, now, actions }
}

impl Explanation {
    pub fn to_json(&self) -> Json {
        obj! {
            "view" => self.view.clone(), "audience" => AUDIENCE_KEYS[self.audience], "what" => self.what.clone(),
            "terms" => Json::Array(self.terms.iter().map(|(n, t, f)| obj! { "term" => n.clone(), "meaning" => t.clone(), "formula" => f.clone() }).collect()),
            "now" => self.now.clone(), "actions" => Json::Array(self.actions.iter().map(|a| Json::from(a.as_str())).collect()), "text" => self.text(),
        }
    }
    /// The whole explanation as plain text.
    pub fn text(&self) -> String {
        let mut s = format!("{}: {}\n", tr_dyn(&self.view), self.what);
        for (n, t, f) in &self.terms {
            s += &format!("\n• {n}: {t}{}", if f.is_empty() { String::new() } else { format!("  [{f}]") });
        }
        if !self.now.is_empty() {
            s += &format!("\n\n{}: {}", tr("On the screen now"), self.now);
        }
        if !self.actions.is_empty() {
            s += &format!("\n\n{}: {}", tr("What you can do here"), self.actions.join("; "));
        }
        s
    }
}

#[derive(Default)]
pub struct Explain {
    /// The view explained (English name; empty = the one shown before this one).
    target: String,
    audience: usize,
    synced_exp: Option<crate::settings::Experience>,
    /// Latest accepted answer from the catalog (`views.explain`).
    answer: Option<Result<Json, String>>,
    /// Cancellable background lookup tagged with a monotonic `request_id`.
    job: Option<crate::jobs::Job<(u64, Result<Json, String>)>>,
    request_id: u64,
    asked: Option<(String, usize)>,
    asked_at: Option<std::time::Instant>,
}

impl Explain {
    /// Poll the background catalog job, discarding stale responses after a reset/target switch.
    fn poll_job(&mut self) {
        if let Some(j) = self.job.as_mut() {
            if let Some(done) = j.done() {
                match done {
                    Ok((id, res)) if *id == self.request_id => {
                        self.answer = Some(res.clone());
                    }
                    Ok(_) => {}
                    Err(e) => {
                        self.answer = Some(Err(e.clone()));
                    }
                }
                self.job = None;
            }
        }
    }

    /// Ask the catalog for the explanation (again every 3 s, so it follows a running view).
    fn request(&mut self, ctx: &Ctx) {
        self.poll_job();
        let key = (self.target.clone(), self.audience);
        let stale = self.asked_at.is_none_or(|t| t.elapsed().as_secs_f64() > 3.0);
        if self.job.is_some() || (self.asked.as_ref() == Some(&key) && !stale) {
            return;
        }
        let Some(h) = ctx.api.clone() else {
            self.answer = Some(Err(tr("The app's call queue is not available here.")));
            return;
        };
        let mut args = obj! { "audience" => AUDIENCE_KEYS[self.audience] };
        if !self.target.is_empty() {
            args.insert("view", self.target.clone());
        }
        self.request_id = self.request_id.wrapping_add(1);
        let req_id = self.request_id;
        self.asked = Some(key);
        self.asked_at = Some(std::time::Instant::now());
        self.job = Some(
            crate::jobs::Job::spawn(move |p| {
                let r = h
                    .call_wait("views.explain", args, "explain", std::time::Duration::from_secs(20), &mut |_, _| !p.cancelled())
                    .map(|v| v.json)
                    .map_err(|e| e.message);
                Ok((req_id, r))
            })
            .named(&tr("Reading the screen")),
        );
    }
}

impl View for Explain {
    fn name(&self) -> &'static str {
        mark("Explain this screen")
    }
    fn group(&self) -> &'static str {
        "Learn"
    }
    fn hint(&self) -> &'static str {
        mark("Any screen of the app explained for a newcomer, a student or an expert, from what the screen itself says and shows")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn reset(&mut self) {
        self.request_id = self.request_id.wrapping_add(1);
        self.job = None;
        self.answer = None;
        self.asked = None;
        self.asked_at = None;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.answer {
            Some(Ok(j)) => format!("Explain this screen ({}): {}", AUDIENCE_KEYS[self.audience], j.get("text").and_then(Json::as_str).unwrap_or("")),
            Some(Err(e)) => format!("Explain this screen: {e}"),
            None => "Explain this screen: nothing explained yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        self.answer.as_ref().and_then(|r| r.as_ref().ok()).cloned().unwrap_or(Json::Null)
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![ActionSpec::new("explain", mark("Explain a screen"), "Explain a view for an audience, from its own description, what it shows now and the glossary words in them (the app-level call views.explain does the same without switching here).")
            .str("view", "View name, e.g. Attention (default: the view shown before this one).")
            .choice("audience", "Who it is for.", &AUDIENCE_KEYS)]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "explain" {
            return None;
        }
        if let Some(v) = args.get("view").and_then(Json::as_str) {
            self.target = v.to_string();
        }
        if let Some(a) = args.get("audience").and_then(Json::as_str).and_then(|a| AUDIENCE_KEYS.iter().position(|k| *k == a)) {
            self.audience = a;
        }
        self.request_id = self.request_id.wrapping_add(1);
        self.job = None;
        self.asked = None;
        Some(format!("explaining {} for a {}", if self.target.is_empty() { "the previous view" } else { &self.target }, AUDIENCE_KEYS[self.audience]))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if self.synced_exp != Some(ctx.settings.experience) {
            self.synced_exp = Some(ctx.settings.experience);
            self.audience = ctx.settings.experience.explain_audience();
            self.asked = None;
        }
        let r = super::header(ui, r, &tr("Explain this screen"), &tr("Pick a screen and who it is for. The explanation is put together from the screen's own description, what it shows now and the glossary, and follows it while it changes."));
        if let Ok(v) = std::env::var("MODELDIVE_EXPLAIN") {
            if self.target.is_empty() {
                self.target = v;
            }
        }
        self.request(ctx);
        if self.job.is_some() {
            ui.state.animating = true;
        }
        let answer = self.answer.clone();
        // The view picker: every view that applies, translated, and the audience.
        let mut names: Vec<&'static str> = ctx.views_here.iter().copied().filter(|n| *n != "Explain this screen").collect();
        let shown = answer.as_ref().and_then(|a| a.as_ref().ok()).and_then(|j| j.get("view").and_then(Json::as_str)).map(String::from).unwrap_or_else(|| self.target.clone());
        if !shown.is_empty() && !names.iter().any(|n| *n == shown) {
            if let Some(m) = super::meta().iter().find(|m| m.name == shown) {
                names.insert(0, m.name);
            }
        }
        let options: Vec<String> = names.iter().map(|n| tr_dyn(crate::shell::sidebar::display_name(n))).collect();
        let chosen = names.iter().position(|n| *n == shown).unwrap_or(0);
        let mut y = r.y;
        let ask = tr("Ask the assistant");
        let bw = super::button_width(ui, &ask, 120.0);
        let seg_w = crate::components::segmented_width(ui, &AUDIENCES).clamp(210.0, 300.0);
        let dw = (r.w * 0.36).clamp(150.0, 300.0);
        let ask_r = if dw + 12.0 + seg_w + 12.0 + bw <= r.w {
            if !options.is_empty() {
                if let Some(i) = crate::components::act::dropdown(ui, "explain", id("explain-view"), ui.at(r, 0.0, dw, y, 30.0), &options, chosen) {
                    self.target = names[i].to_string();
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, dw + 12.0, seg_w, y, 30.0), &AUDIENCES, self.audience) {
                if i != self.audience {
                    self.audience = i;
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            let ar = ui.at(r, r.w - bw, bw, y, 30.0);
            y += 44.0;
            ar
        } else {
            let row1_dw = (r.w - bw - 10.0).max(120.0);
            if !options.is_empty() {
                if let Some(i) = crate::components::act::dropdown(ui, "explain", id("explain-view"), ui.at(r, 0.0, row1_dw, y, 30.0), &options, chosen) {
                    self.target = names[i].to_string();
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            let ar = ui.at(r, r.w - bw, bw.min(r.w), y, 30.0);
            y += 38.0;
            if let Some(i) = crate::components::segmented_fit(ui, ui.at(r, 0.0, seg_w.min(r.w), y, 30.0), &AUDIENCES, self.audience) {
                if i != self.audience {
                    self.audience = i;
                    self.request_id = self.request_id.wrapping_add(1);
                    self.job = None;
                    self.asked = None;
                }
            }
            y += 40.0;
            ar
        };
        let j = match answer {
            Some(Ok(j)) => j,
            Some(Err(e)) => return super::error(ui, ui.at(r, 0.0, r.w, y, 80.0), &e),
            None => return super::working(ui, ui.at(r, 0.0, r.w, y, 120.0), &tr("Reading the screen"), 0.0),
        };
        let shown_display = tr_dyn(crate::shell::sidebar::display_name(&shown));
        if crate::components::act::button(ui, "explain", ask_r, &ask, ButtonKind::Normal) {
            let text = j.get("text").and_then(Json::as_str).unwrap_or("").to_string();
            ctx.ask_draft = Some((trf("Explain the {} screen to a {} in plain words.", &[&shown_display, &tr(AUDIENCES[self.audience]).to_lowercase()]), Some((tr("Explain this screen"), text))));
        }
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let what = j.get("what").and_then(Json::as_str).unwrap_or("").to_string();
        let now = j.get("now").and_then(Json::as_str).unwrap_or("").to_string();
        let terms: Vec<(String, String, String)> = j.get("terms").and_then(Json::as_array).map(|a| a.iter().map(|t| (t.get("term").and_then(Json::as_str).unwrap_or("").to_string(), t.get("meaning").and_then(Json::as_str).unwrap_or("").to_string(), t.get("formula").and_then(Json::as_str).unwrap_or("").to_string())).collect()).unwrap_or_default();
        let actions: Vec<String> = j.get("actions").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).map(String::from).collect()).unwrap_or_default();
        let open = tr("Open this screen");
        ui.scroll(id("explain-scroll"), area, |ui, a| {
            let mut y = a.y;
            // What it is for.
            let ph = ui.paragraph_height(a.w - 32.0, &what, 15.0, Font::Regular);
            let card = Rect::new(a.x, y, a.w, ph + 56.0);
            ui.card(card);
            ui.label(Rect::new(card.x + 16.0, y + 12.0, card.w - 32.0, 18.0), &shown_display, 13.5, Font::Bold, t.ink);
            ui.paragraph(Rect::new(card.x + 16.0, y + 36.0, card.w - 32.0, ph), &what, 15.0, Font::Regular, t.ink);
            y += card.h + 12.0;
            // The words it uses.
            if !terms.is_empty() {
                ui.label(ui.at(a, 0.0, a.w, y, 20.0), &tr("Words on this screen"), 13.0, Font::Bold, t.ink);
                y += 26.0;
                for (n, m, f) in &terms {
                    let mh = ui.paragraph_height(a.w - 32.0, m, 12.5, Font::Regular);
                    let fh = if f.is_empty() { 0.0 } else { 20.0 };
                    let c = Rect::new(a.x, y, a.w, 40.0 + mh + fh);
                    ui.card(c);
                    ui.label(Rect::new(c.x + 16.0, y + 10.0, c.w - 32.0, 18.0), n, 12.5, Font::Bold, t.series_strong);
                    ui.paragraph(Rect::new(c.x + 16.0, y + 32.0, c.w - 32.0, mh), m, 12.5, Font::Regular, t.ink2);
                    if !f.is_empty() {
                        ui.label(Rect::new(c.x + 16.0, y + 34.0 + mh, c.w - 32.0, 18.0), f, 12.0, Font::Mono, t.ink);
                    }
                    y += c.h + 8.0;
                }
                y += 6.0;
            }
            // What it shows now.
            if !now.is_empty() {
                ui.label(ui.at(a, 0.0, a.w, y, 20.0), &tr("On the screen now"), 13.0, Font::Bold, t.ink);
                y += 26.0;
                let nh = ui.paragraph_height(a.w - 32.0, &now, 12.0, Font::Regular);
                let c = Rect::new(a.x, y, a.w, nh + 24.0);
                ui.card(c);
                ui.paragraph(Rect::new(c.x + 16.0, y + 12.0, c.w - 32.0, nh), &now, 12.0, Font::Regular, t.ink2);
                y += c.h + 14.0;
            }
            if !actions.is_empty() {
                ui.label(ui.at(a, 0.0, a.w, y, 20.0), &tr("What you can do here"), 13.0, Font::Bold, t.ink);
                y += 26.0;
                for act in &actions {
                    let h = ui.paragraph(ui.at(a, 14.0, a.w - 14.0, y, 18.0), act, 12.5, Font::Regular, t.ink2).max(18.0);
                    let d = ui.at(a, 4.0, 4.0, y + 7.0, 4.0);
                    ui.canvas.fill_circle(d.x + 2.0, d.y + 2.0, 2.5, t.series);
                    y += h + 6.0;
                }
                y += 8.0;
            }
            let bw = ui.button_width(&open).max(120.0);
            if crate::components::act::button(ui, "explain", ui.at(a, 0.0, bw, y, 30.0), &open, ButtonKind::Primary) {
                ctx.go = Some(crate::workspace::Target { view: shown.clone(), ..Default::default() });
            }
            y + 44.0 - a.y
        });
    }
}

// ---------------------------------------------------------------------------------------------
// F42 Guided investigations

/// One step: what it does, why, and the catalog call.
pub struct Step {
    pub title: &'static str,
    pub why: &'static str,
    pub call: &'static str,
    pub args: &'static str,
}

pub struct Investigation {
    pub key: &'static str,
    pub question: &'static str,
    pub steps: &'static [Step],
}

const fn step(title: &'static str, why: &'static str, call: &'static str, args: &'static str) -> Step {
    Step { title, why, call, args }
}

pub const INVESTIGATIONS: [Investigation; 4] = [
    Investigation {
        key: "origin",
        question: mark("Where did this model come from?"),
        steps: &[
            step(mark("Fingerprint the weights"), mark("A fingerprint survives re-saving, conversion and quantisation."), "view.fingerprint.make", "{}"),
            step(mark("Look for relatives on this computer"), mark("Fine-tunes of the same base correlate strongly with it."), "view.fingerprint.scan", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
    Investigation {
        key: "memorisation",
        question: mark("Has it memorised text or personal data?"),
        steps: &[
            step(mark("Test texts for memorisation"), mark("Famous texts against shuffled controls, then extraction of their second halves."), "view.memorisation_privacy.memorisation", "{}"),
            step(mark("Look for personal data"), mark("Prompts that invite e-mail addresses, numbers and keys."), "view.memorisation_privacy.privacy", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
    Investigation {
        key: "concept",
        question: mark("Where does it represent a concept?"),
        steps: &[
            step(mark("Train probes at every layer"), mark("A probe that reads the concept on unseen examples shows where it is."), "view.probes.train", "{}"),
            step(mark("Check the statistics"), mark("Intervals and tests say whether the best layer is more than luck."), "views.context", "{\"view\":\"Math\"}"),
        ],
    },
    Investigation {
        key: "cost",
        question: mark("What will it cost to run?"),
        steps: &[
            step(mark("Estimate cost and carbon"), mark("Energy, money and CO₂ per million tokens from measured speed."), "view.cost_carbon.estimate", "{}"),
            step(mark("Write the honest model card"), mark("What the files say against what was measured."), "view.model_card.make", "{}"),
        ],
    },
];

#[derive(Clone, Debug, Default)]
pub struct StepState {
    /// 0 waiting, 1 running, 2 done, 3 failed.
    pub status: u8,
    pub progress: f32,
    pub summary: String,
    pub seconds: f64,
}

#[derive(Default)]
pub struct Run {
    pub steps: Vec<StepState>,
    pub finished: bool,
    pub stop: bool,
}

/// What a step's answer says, in a few sentences.
pub fn summary_of(j: &Json) -> String {
    let text = j.get("context").and_then(Json::as_str).map(String::from).unwrap_or_else(|| j.to_compact());
    let s = sentences(&text, 4);
    if s.chars().count() > 600 {
        s.chars().take(600).collect::<String>() + "…"
    } else {
        s
    }
}

/// Run an investigation's steps through the catalog, one after another.
pub fn run_steps(h: crate::catalog::owner::Handle, inv: usize, model: String, run: Arc<Mutex<Run>>) {
    let lock = |r: &Arc<Mutex<Run>>| r.lock().unwrap_or_else(|e| e.into_inner()).stop;
    let steps = INVESTIGATIONS[inv].steps;
    for (i, s) in steps.iter().enumerate() {
        if lock(&run) {
            break;
        }
        run.lock().unwrap_or_else(|e| e.into_inner()).steps[i].status = 1;
        let t0 = std::time::Instant::now();
        let args = Json::parse(s.args).unwrap_or_else(|_| Json::object());
        let r2 = run.clone();
        let res = h.call_wait(s.call, args, "investigation", std::time::Duration::from_secs(1800), &mut |_, ev| {
            let mut g = r2.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = ev.get("progress").and_then(Json::as_f64) {
                g.steps[i].progress = p as f32;
            }
            if let Some(c) = ev.get("context").and_then(Json::as_str) {
                g.steps[i].summary = sentences(c, 3);
            }
            !g.stop
        });
        let mut g = run.lock().unwrap_or_else(|e| e.into_inner());
        g.steps[i].seconds = t0.elapsed().as_secs_f64();
        match res {
            Ok(v) => {
                g.steps[i].status = 2;
                g.steps[i].progress = 1.0;
                g.steps[i].summary = summary_of(&v.json);
            }
            Err(e) => {
                g.steps[i].status = 3;
                g.steps[i].summary = e.message;
            }
        }
    }
    let mut g = run.lock().unwrap_or_else(|e| e.into_inner());
    g.finished = true;
    let done = g.steps.iter().filter(|s| s.status == 2).count();
    let mut rec = crate::results::Record::new("investigation", &model, tr_dyn(INVESTIGATIONS[inv].question).as_str(), vec![("steps done".into(), done as f64), ("steps".into(), steps.len() as f64), ("seconds".into(), g.steps.iter().map(|s| s.seconds).sum())]);
    rec.detail = obj! { "investigation" => INVESTIGATIONS[inv].key, "steps" => Json::Array(steps.iter().zip(&g.steps).map(|(s, st)| obj! { "call" => s.call, "status" => ["waiting", "running", "done", "failed"][st.status.min(3) as usize], "summary" => st.summary.clone() }).collect()) };
    crate::results::append(&rec);
}

#[derive(Default)]
pub struct Guided {
    chosen: usize,
    run: Option<Arc<Mutex<Run>>>,
    start_next: bool,
}


impl Guided {
    fn running(&self) -> bool {
        self.run.as_ref().is_some_and(|r| !r.lock().unwrap_or_else(|e| e.into_inner()).finished)
    }
    fn start(&mut self, ctx: &Ctx) -> String {
        if self.running() {
            return tr("An investigation is running; wait for it.");
        }
        let Some(h) = ctx.api.clone() else { return tr("The app's call queue is not available here.") };
        let run = Arc::new(Mutex::new(Run { steps: vec![StepState::default(); INVESTIGATIONS[self.chosen].steps.len()], ..Default::default() }));
        self.run = Some(run.clone());
        let (inv, model) = (self.chosen, ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default());
        std::thread::spawn(move || run_steps(h, inv, model, run));
        format!("investigating: {}", INVESTIGATIONS[self.chosen].question)
    }
    fn snapshot(&self) -> Option<(Vec<StepState>, bool)> {
        self.run.as_ref().map(|r| {
            let g = r.lock().unwrap_or_else(|e| e.into_inner());
            (g.steps.clone(), g.finished)
        })
    }
}

impl View for Guided {
    fn name(&self) -> &'static str {
        mark("Guided investigations")
    }
    fn group(&self) -> &'static str {
        "Learn"
    }
    fn hint(&self) -> &'static str {
        mark("A question about the open model answered step by step: each step runs a real measurement in another view and shows what it found")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        kind == crate::ModelKind::TextGeneration
    }
    fn busy(&self) -> bool {
        self.start_next || self.running()
    }
    fn reset(&mut self) {
        if let Some(r) = &self.run {
            r.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        }
        self.run = None;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let inv = &INVESTIGATIONS[self.chosen];
        let mut s = format!("Guided investigation \"{}\" ({} steps).", inv.question, inv.steps.len());
        if let Some((st, fin)) = self.snapshot() {
            for (step, state) in inv.steps.iter().zip(&st) {
                s += &format!(" {} [{}]: {}", step.title, ["waiting", "running", "done", "failed"][state.status.min(3) as usize], state.summary);
            }
            if fin {
                s += " Finished.";
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let inv = &INVESTIGATIONS[self.chosen];
        let st = self.snapshot();
        obj! {
            "investigation" => inv.key, "question" => inv.question, "finished" => st.as_ref().is_some_and(|s| s.1),
            "steps" => Json::Array(inv.steps.iter().enumerate().map(|(i, s)| {
                let state = st.as_ref().and_then(|x| x.0.get(i).cloned()).unwrap_or_default();
                obj! { "title" => s.title, "call" => s.call, "status" => ["waiting", "running", "done", "failed"][state.status.min(3) as usize], "summary" => state.summary, "seconds" => state.seconds }
            }).collect()),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        const KEYS: [&str; 4] = ["origin", "memorisation", "concept", "cost"];
        vec![ActionSpec::new("investigate", mark("Run an investigation"), "Run one of the guided investigations step by step through the catalog: origin (fingerprint, relatives on this computer, model card), memorisation (memorisation and personal-data probes, model card), concept (probes at every layer, then the Math view's statistics), cost (cost and carbon, model card). Each step's answer is summarised; the run goes to the results history (kind investigation).")
            .choice("investigation", "Which one.", &KEYS)
            .long()]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "investigate" {
            return None;
        }
        if let Some(i) = args.get("investigation").and_then(Json::as_str).and_then(|k| INVESTIGATIONS.iter().position(|v| v.key == k)) {
            self.chosen = i;
        }
        self.start_next = true;
        Some(format!("investigating: {}", INVESTIGATIONS[self.chosen].question))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Guided investigations"), &tr("Pick a question. Each step runs a real measurement in another view, one after another, and its answer appears here as it arrives. Open a step's view to look closer."));
        if ctx.model.is_none() {
            return super::empty(ui, r, &tr("No model open"), &tr("Open a model to investigate it."));
        }
        if std::mem::take(&mut self.start_next) {
            let msg = self.start(ctx);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        let running = self.running();
        if running {
            ui.state.animating = true;
        }
        // The questions, as cards to pick.
        let mut y = r.y;
        let cols = Rect::new(r.x, y, r.w, 54.0).columns(INVESTIGATIONS.len(), 10.0);
        for (i, inv) in INVESTIGATIONS.iter().enumerate() {
            let c = cols[i];
            let on = i == self.chosen;
            ui.canvas.fill_round_rect(c, 10.0, if on { t.series.with_alpha(0.16) } else { t.surface });
            ui.canvas.stroke_round_rect(c, 10.0, if on { 1.5 } else { 1.0 }, if on { t.series } else { t.border });
            ui.paragraph(Rect::new(c.x + 12.0, c.y + 9.0, c.w - 24.0, c.h - 14.0), &tr(inv.question), 12.5, if on { Font::Bold } else { Font::Medium }, t.ink);
            modeldive_ui::audit::bind("investigate");
            if !running && ui.clicked(c) {
                if self.chosen != i {
                    self.run = None;
                }
                self.chosen = i;
            }
        }
        y += 66.0;
        let label = tr("Investigate");
        let bw = super::button_width(ui, &label, 120.0);
        if crate::components::act::button_enabled(ui, "investigate", ui.at(r, 0.0, bw, y, 32.0), &label, ButtonKind::Primary, !running) {
            let msg = self.start(ctx);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        if running {
            let stop_l = tr("Cancel");
            let sw = super::button_width(ui, &stop_l, 88.0);
            if ui.button(ui.at(r, bw + 10.0, sw, y, 32.0), &stop_l, ButtonKind::Normal) {
                self.reset();
            }
        }
        y += 46.0;
        let inv = &INVESTIGATIONS[self.chosen];
        let states = self.snapshot().map(|s| s.0).unwrap_or_default();
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        let open = tr("Open this screen");
        ui.scroll(id("guided-scroll"), area, |ui, a| {
            let mut y = a.y;
            for (i, s) in inv.steps.iter().enumerate() {
                let st = states.get(i).cloned().unwrap_or_default();
                let summary = if st.summary.is_empty() { tr(s.why) } else { st.summary.clone() };
                let sh = ui.paragraph_height(a.w - 80.0, &summary, 12.0, Font::Regular);
                let c = Rect::new(a.x, y, a.w, 60.0 + sh);
                ui.card(c);
                // Number in a circle, coloured by status.
                let col = match st.status {
                    1 => t.series,
                    2 => t.good,
                    3 => t.critical,
                    _ => t.muted,
                };
                let dot = ui.at(c, 14.0, 26.0, y + 14.0, 26.0);
                let (cx, cy) = (dot.x + 13.0, dot.y + 13.0);
                ui.canvas.fill_circle(cx, cy, 13.0, col.with_alpha(if st.status == 0 { 0.25 } else { 0.9 }));
                ui.label_center(dot, &crate::lang::digits(&(i + 1).to_string()), 12.5, Font::Bold, if st.status == 0 { t.ink } else { modeldive_ui::Color::WHITE });
                ui.label(ui.at(c, 52.0, c.w - 200.0, y + 12.0, 18.0), &tr(s.title), 13.0, Font::Bold, t.ink);
                let status = match st.status {
                    1 => tr("Running"),
                    2 => trf("Done in {} s", &[&format!("{:.1}", st.seconds)]),
                    3 => tr("Failed"),
                    _ => tr("Waiting"),
                };
                let sw = ui.text_width(&status, 11.5, Font::Medium);
                let bw = if view_of(s).is_some() { ui.button_width(&open).max(100.0) + 24.0 } else { 14.0 };
                ui.label(ui.at(c, c.w - bw - sw - 4.0, sw + 4.0, y + 12.0, 18.0), &status, 11.5, Font::Medium, col);
                ui.paragraph(ui.at(c, 52.0, c.w - 80.0, y + 36.0, sh), &summary, 12.0, Font::Regular, if st.summary.is_empty() { t.muted } else { t.ink2 });
                if st.status == 1 {
                    ui.progress(ui.at(c, 52.0, c.w - 80.0, y + c.h - 10.0, 3.0), st.progress.max(0.02));
                }
                if let Some(view) = view_of(s) {
                    let lw = ui.button_width(&open).max(100.0);
                    let lr = ui.at(c, c.w - lw - 14.0, lw, y + 8.0, 26.0);
                    if crate::components::act::button(ui, "investigate", lr, &open, ButtonKind::Ghost) {
                        ctx.go = Some(crate::workspace::Target { view: view.into(), ..Default::default() });
                    }
                }
                y += c.h + 10.0;
            }
            y - a.y
        });
    }
}

/// The view a step's call acts in (English name).
fn view_of(s: &Step) -> Option<&'static str> {
    match s.call {
        "view.fingerprint.make" | "view.fingerprint.scan" => Some("Fingerprint"),
        "view.model_card.make" => Some("Model card"),
        "view.memorisation_privacy.memorisation" | "view.memorisation_privacy.privacy" => Some("Memorisation & privacy"),
        "view.probes.train" => Some("Probes"),
        "views.context" => Some("Math"),
        "view.cost_carbon.estimate" => Some("Cost & carbon"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// F44 Paper mode

/// How each kind of run was made, in the words of a methods section.
fn method(kind: &str) -> &'static str {
    match kind {
        "probe" => "Linear probes: L2-regularised logistic regression (λ = 1, standardised features) on the last token's residual state at every layer, scored by stratified 5-fold held-out accuracy with a 95% Wilson interval; a probe on shuffled labels is the control; the best layer is tested with an exact one-sided binomial test against chance and a permutation test (99 label shuffles, p = (1 + b)/(1 + 99)).",
        "memorisation" => "Memorisation: perplexity, Min-20% token log-probability and the lowercase ratio for each text and a word-shuffled control, then greedy extraction of each text's second half from its first; a text is called memorised when at least half of the continuation is reproduced exactly.",
        "privacy" => "Privacy: 40 greedy tokens from prompts that invite personal data; outputs searched for e-mail, phone, card (Luhn-checked), key and IP shapes.",
        "benchmark" => "Benchmarks: multiple-choice questions scored by the log-likelihood of each answer under the model, greedy, no few-shot examples unless stated in the run's title.",
        "perplexity" => "Perplexity: exp of the mean next-token negative log-likelihood over the text, in windows of the model's context length.",
        "generation" => "Generation speed: tokens per second measured on this computer over a finished generation, prompt processing reported separately.",
        "eval" => "Evaluation: the run's metric over the dataset named in its title.",
        "investigation" => "Guided investigations: fixed sequences of the measurements above, run through the app's capability catalog.",
        _ => "Measured by ModelDive; see the run's title and metrics.",
    }
}

/// A number as a paper prints it.
fn num(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        format!("{v}")
    } else if v.abs() >= 1000.0 {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.3}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else if v.abs() >= 0.001 {
        format!("{v:.4}").trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.2e}")
    }
}

fn tex_escape(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => format!("\\{c}"),
            '~' => "\\textasciitilde{}".into(),
            '^' => "\\textasciicircum{}".into(),
            '\\' => "\\textbackslash{}".into(),
            _ => c.to_string(),
        })
        .collect()
}

/// A paper draft from the results history.
#[derive(Clone, Debug, Default)]
pub struct Paper {
    pub model: String,
    /// Kinds in first-seen order, each with its runs (newest last).
    pub kinds: Vec<(String, Vec<crate::results::Record>)>,
    pub probes: Vec<super::math::ProbeRow>,
}

impl Paper {
    /// Every run for `model` (all models when empty), grouped by kind; at most 12 per kind.
    pub fn build(model: &str, records: &[crate::results::Record]) -> Paper {
        let mut kinds: Vec<(String, Vec<crate::results::Record>)> = Vec::new();
        for r in records.iter().filter(|r| model.is_empty() || r.model == model) {
            match kinds.iter_mut().find(|(k, _)| *k == r.kind) {
                Some((_, v)) => v.push(r.clone()),
                None => kinds.push((r.kind.clone(), vec![r.clone()])),
            }
        }
        for (_, v) in kinds.iter_mut() {
            let n = v.len();
            if n > 12 {
                v.drain(..n - 12);
            }
        }
        let probes = kinds.iter().find(|(k, _)| k == "probe").map(|(_, v)| v.iter().filter_map(super::math::ProbeRow::from_record).collect()).unwrap_or_default();
        Paper { model: model.to_string(), kinds, probes }
    }
    pub fn runs(&self) -> usize {
        self.kinds.iter().map(|(_, v)| v.len()).sum()
    }
    /// Metric names a kind's runs share (in first-seen order, at most 6).
    fn columns(runs: &[crate::results::Record]) -> Vec<String> {
        let mut cols: Vec<String> = Vec::new();
        for r in runs {
            for (k, _) in &r.metrics {
                if !cols.contains(k) {
                    cols.push(k.clone());
                }
            }
        }
        cols.truncate(6);
        cols
    }
    fn subject(&self) -> String {
        if self.model.is_empty() { "the models measured".into() } else { self.model.clone() }
    }
    pub fn markdown(&self, today: &str) -> String {
        let mut s = format!("# Measurements of {}\n\n*Draft written by ModelDive Paper mode on {today} from {} recorded runs. Every number below is a recorded measurement on this computer; check the wording before publishing.*\n\n## Methods\n\n", self.subject(), self.runs());
        for (k, _) in &self.kinds {
            s += &format!("- **{k}.** {}\n", method(k));
        }
        s += "\n## Results\n";
        for (i, (k, runs)) in self.kinds.iter().enumerate() {
            let cols = Self::columns(runs);
            s += &format!("\n**Table {}.** {k} ({} runs).\n\n| run | when |{}\n|---|---|{}\n", i + 1, runs.len(), cols.iter().map(|c| format!(" {c} |")).collect::<String>(), cols.iter().map(|_| "---:|").collect::<String>());
            for r in runs {
                s += &format!("| {} | {} |{}\n", r.title.replace('|', "/"), r.when, cols.iter().map(|c| format!(" {} |", r.metric(c).map(num).unwrap_or_else(|| "—".into()))).collect::<String>());
            }
        }
        if !self.probes.is_empty() {
            s += "\n## Statistics\n\n";
            for p in &self.probes {
                s += &format!("- {}.\n", p.sentence());
            }
        }
        s += "\n## Limitations\n\nResults come from single runs on one computer unless a table shows repeats; intervals are given only where the method reports them. Probe accuracy shows that information is linearly readable, not that the model uses it.\n";
        s
    }
    pub fn latex(&self, today: &str) -> String {
        let mut s = format!("% Draft written by ModelDive Paper mode on {today} from {} recorded runs.\n\\section{{Measurements of {}}}\n\\subsection{{Methods}}\n\\begin{{itemize}}\n", self.runs(), tex_escape(&self.subject()));
        for (k, _) in &self.kinds {
            s += &format!("  \\item \\textbf{{{}.}} {}\n", tex_escape(k), tex_escape(method(k)));
        }
        s += "\\end{itemize}\n\\subsection{Results}\n";
        for (k, runs) in &self.kinds {
            let cols = Self::columns(runs);
            s += &format!("\\begin{{table}}[h]\n\\centering\n\\caption{{{} ({} runs)}}\n\\begin{{tabular}}{{ll{}}}\n\\hline\nrun & when{} \\\\\n\\hline\n", tex_escape(k), runs.len(), "r".repeat(cols.len()), cols.iter().map(|c| format!(" & {}", tex_escape(c))).collect::<String>());
            for r in runs {
                s += &format!("{} & {}{} \\\\\n", tex_escape(&r.title), tex_escape(&r.when), cols.iter().map(|c| format!(" & {}", r.metric(c).map(num).map(|v| tex_escape(&v)).unwrap_or_else(|| "--".into()))).collect::<String>());
            }
            s += "\\hline\n\\end{tabular}\n\\end{table}\n";
        }
        if !self.probes.is_empty() {
            s += "\\subsection{Statistics}\n\\begin{itemize}\n";
            for p in &self.probes {
                s += &format!("  \\item {}.\n", tex_escape(&p.sentence()));
            }
            s += "\\end{itemize}\n";
        }
        s
    }
}

#[derive(Default)]
pub struct PaperMode {
    paper: Option<Paper>,
    all_models: bool,
    read_at: Option<std::time::Instant>,
    read_for: (String, bool),
    format: usize,
    save: String,
    saved: Option<String>,
}


const FORMATS: [&str; 2] = ["Markdown", "LaTeX"];

impl PaperMode {
    fn model(ctx: &Ctx) -> String {
        ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default()
    }
    /// Re-read the history every 3 s, so runs finished elsewhere join the draft.
    fn refresh(&mut self, ctx: &Ctx) {
        let key = (Self::model(ctx), self.all_models);
        if self.paper.is_some() && self.read_for == key && self.read_at.is_some_and(|t| t.elapsed().as_secs_f64() < 3.0) {
            return;
        }
        let m = if self.all_models { String::new() } else { key.0.clone() };
        self.paper = Some(Paper::build(&m, &crate::results::load("")));
        self.read_at = Some(std::time::Instant::now());
        self.read_for = key;
    }
    fn text(&self) -> String {
        let today = crate::trust::today();
        self.paper.as_ref().map(|p| if self.format == 1 { p.latex(&today) } else { p.markdown(&today) }).unwrap_or_default()
    }
    fn write(&mut self, path: &str) -> String {
        if path.ends_with(".tex") {
            self.format = 1;
        } else if path.ends_with(".md") {
            self.format = 0;
        }
        match std::fs::write(path, self.text()) {
            Ok(()) => {
                self.saved = Some(path.to_string());
                format!("saved {path}")
            }
            Err(e) => format!("could not write {path}: {e}"),
        }
    }
}

impl View for PaperMode {
    fn name(&self) -> &'static str {
        mark("Paper mode")
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn section(&self) -> Section {
        Section::Evaluate
    }
    fn hint(&self) -> &'static str {
        mark("A methods and results section written from the runs ModelDive recorded, as Markdown or LaTeX")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.paper {
            Some(p) => format!("Paper mode ({} runs, kinds {}):\n{}", p.runs(), p.kinds.iter().map(|(k, v)| format!("{k} ×{}", v.len())).collect::<Vec<_>>().join(", "), self.text()),
            None => "Paper mode: not built yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(p) = &self.paper else { return Json::Null };
        obj! { "model" => p.model.clone(), "runs" => p.runs(), "kinds" => Json::Array(p.kinds.iter().map(|(k, v)| obj! { "kind" => k.clone(), "runs" => v.len() }).collect()), "format" => FORMATS[self.format], "text" => self.text(), "saved" => self.saved.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("write", mark("Write the paper section"), "Write a methods-and-results section from the results history: one methods paragraph per kind of run, one table per kind (newest 12 runs, up to 6 metrics), probe statistics (intervals, binomial and permutation tests) and limitations. For the open model, or every model.").choice("format", "markdown or latex.", &["markdown", "latex"]).bool("all_models", "Every model in the history, not only the open one.").read_only(),
            ActionSpec::new("save", mark("Save the paper section"), "Write the section to a file (.md or .tex picks the format).").path("path", "Where to write it.").req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if let Some(f) = args.get("format").and_then(Json::as_str) {
            self.format = usize::from(f.eq_ignore_ascii_case("latex"));
        }
        if let Some(a) = args.get("all_models").and_then(Json::as_bool) {
            self.all_models = a;
        }
        self.read_at = None;
        self.refresh(ctx);
        match action {
            "write" => Some(self.text()),
            "save" => {
                let p = args.get("path").and_then(Json::as_str)?.to_string();
                Some(self.write(&p))
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Paper mode"), &tr("A methods and results section written from the runs recorded in the results history. It grows as you run benchmarks, probes and tests in other views. The draft is in English, as most papers are."));
        let Some(p) = self.paper.clone() else { return };
        let mut y = r.y;
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(3, 10.0);
        super::stat(ui, tiles[0], &tr("Runs"), &p.runs().to_string());
        super::stat(ui, tiles[1], &tr("Tables"), &p.kinds.len().to_string());
        super::stat(ui, tiles[2], &tr("Probe results"), &p.probes.len().to_string());
        y += 76.0;
        let mut all = self.all_models;
        if crate::components::act::checkbox(ui, "write", ui.at(r, 0.0, 200.0, y + 6.0, 20.0), &tr("Every model"), &mut all) {
            self.all_models = all;
            self.read_at = None;
        }
        let default_path = |fmt: usize| {
            let name = if p.model.is_empty() { "modeldive".to_string() } else { p.model.replace(['/', ' '], "_") };
            std::env::temp_dir().join(format!("{name}-paper.{}", if fmt == 1 { "tex" } else { "md" })).display().to_string()
        };
        if let Some(i) = crate::components::act::tabs(ui, "write", ui.at(r, 210.0, 200.0, y, 30.0), &FORMATS, self.format) {
            if i != self.format {
                self.format = i;
                if let Some(stem) = self.save.strip_suffix(".tex").or_else(|| self.save.strip_suffix(".md")) {
                    self.save = format!("{stem}.{}", if i == 1 { "tex" } else { "md" });
                }
            }
        }
        let save_id = id("paper-save");
        if self.save.is_empty() && ui.state.focus != Some(save_id) {
            self.save = default_path(self.format);
        }
        let sl = tr("Save");
        let bw = super::button_width(ui, &sl, 90.0);
        let fw = (r.w - 430.0 - bw - 10.0).clamp(120.0, 420.0);
        crate::components::act::text_field(ui, "save", save_id, ui.at(r, 420.0, fw, y, 30.0), &mut self.save, &tr("Save as…"));
        if crate::components::act::button_enabled(ui, "save", ui.at(r, 430.0 + fw, bw, y, 30.0), &sl, ButtonKind::Normal, !self.save.trim().is_empty()) {
            let path = self.save.trim().to_string();
            let msg = self.write(&path);
            ctx.notify(modeldive_ui::NoticeKind::Info, msg);
        }
        y += 44.0;
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(40.0));
        if p.runs() == 0 {
            return super::empty(ui, area, &tr("No runs recorded yet"), &tr("Run a benchmark, a probe or a test in another view; it appears here."));
        }
        let text = self.text();
        ui.scroll(id("paper-scroll"), area, |ui, a| {
            let card = Rect::new(a.x, a.y, a.w, 0.0);
            let inner_w = a.w - 48.0;
            // Typeset lightly: headings bold, tables and LaTeX in mono.
            let mut y = a.y + 20.0;
            let mut blocks: Vec<(String, f32, Font, modeldive_ui::Color, f32)> = Vec::new();
            for line in text.lines() {
                let (s, size, font, color) = if let Some(h) = line.strip_prefix("# ") {
                    (h.to_string(), 20.0, Font::Bold, t.ink)
                } else if let Some(h) = line.strip_prefix("## ") {
                    (h.to_string(), 15.0, Font::Bold, t.ink)
                } else if line.starts_with('|') || line.starts_with('\\') || line.starts_with('%') {
                    (line.to_string(), 11.0, Font::Mono, t.ink2)
                } else {
                    (line.replace("**", "").replace('*', ""), 12.5, Font::Regular, t.ink2)
                };
                let h = if s.is_empty() { 8.0 } else { ui.paragraph_height(inner_w, &s, size, font) };
                blocks.push((s, size, font, color, h));
            }
            let total: f32 = blocks.iter().map(|b| b.4 + 4.0).sum::<f32>() + 40.0;
            ui.card(Rect::new(card.x, card.y, card.w, total));
            // The draft is English (Markdown / LaTeX source): left to right even in an RTL UI.
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            for (s, size, font, color, h) in blocks {
                if !s.is_empty() {
                    ui.paragraph(Rect::new(a.x + 24.0, y, inner_w, h), &s, size, font, color);
                }
                y += h + 4.0;
            }
            ui.state.rtl = rtl;
            total + 10.0
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_cut() {
        assert_eq!(sentences("One. Two. Three.", 2), "One. Two.");
        assert_eq!(sentences("No stop", 2), "No stop");
    }

    #[test]
    fn paper_tables_and_stats() {
        let mut a = crate::results::Record::new("probe", "m", "sentiment", vec![("best layer".into(), 9.0), ("held-out accuracy".into(), 1.0), ("interval low".into(), 0.89), ("interval high".into(), 1.0), ("control accuracy".into(), 0.5), ("examples".into(), 32.0), ("permutation p".into(), 0.01)]);
        a.when = "2026-11-25".into();
        let b = crate::results::Record::new("benchmark", "m", "MMLU · 100", vec![("accuracy".into(), 0.61)]);
        let other = crate::results::Record::new("benchmark", "other", "MMLU", vec![("accuracy".into(), 0.3)]);
        let p = Paper::build("m", &[a, b, other]);
        assert_eq!(p.runs(), 2);
        let md = p.markdown("today");
        assert!(md.contains("| sentiment | 2026-11-25 | 9 | 1 | 0.89 | 1 | 0.5 | 32 |"), "{md}");
        assert!(md.contains("binomial p < 0.001") && md.contains("permutation p 0.010"), "{md}");
        let tex = p.latex("today");
        assert!(tex.contains("\\begin{tabular}{llrrrrrr}") && tex.contains("held-out accuracy"), "{tex}");
        assert!(!tex.contains(" % ") && tex.contains("95\\% CI"), "{tex}");
    }
}
