//! Creative features, round six (ROADMAP F35): model surgery by conversation.
//!
//! The user writes what they want done to the open model in plain words ("keep the first
//! layer and quantise the copy to Q8_0"). The assistant plans it as a list of tool calls over
//! the existing Edit / Convert / Franken-model / LoRA actions (`plan`), the plan is shown
//! here, then the assistant runs each step: every step that writes a file goes through the
//! assistant's existing write confirmation (Allow once / Always / Deny). When the last file is
//! written, `check` runs the parity check (the Convert view's `parity` op) between the original
//! and the result and shows before / after. Nothing here writes a model by itself: the views
//! that own the changes do, through the catalog, exactly as when the user drives them.

use std::sync::Mutex;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{ActionSpec, View};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

/// Where a planned step stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Planned,
    Done,
    Declined,
    Failed,
}

impl Status {
    pub fn slug(self) -> &'static str {
        match self {
            Status::Planned => "planned",
            Status::Done => "done",
            Status::Declined => "declined",
            Status::Failed => "failed",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Step {
    /// Capability name, dot form (`view.convert.quantize`).
    pub tool: String,
    pub args: Json,
    pub why: String,
    pub status: Status,
    pub result: String,
    pub seconds: f64,
}

/// `view_convert_quantize` / `view.convert.quantize` → `view.convert.quantize`.
pub fn normal(tool: &str) -> String {
    let t = tool.trim();
    if t.contains('.') {
        return t.to_string();
    }
    // Tool names replace every dot with `_`; view slugs themselves use `_` too, so match the
    // known prefixes and keep the rest.
    for p in ["view_", "model_", "tensors_", "runner_", "app_", "assistant_"] {
        if let Some(rest) = t.strip_prefix(p) {
            let head = p.trim_end_matches('_');
            if head == "view" {
                // view_<slug>_<action>: the action is the last word that is a known action of a
                // view with that slug; fall back to the last `_` split.
                for v in super::all() {
                    let slug = crate::catalog::slug(v.name());
                    if let Some(a) = rest.strip_prefix(&format!("{slug}_")) {
                        if v.actions().iter().any(|x| x.name == a) {
                            return format!("view.{slug}.{a}");
                        }
                    }
                }
                if let Some((s, a)) = rest.rsplit_once('_') {
                    return format!("view.{s}.{a}");
                }
            }
            return format!("{head}.{rest}");
        }
    }
    t.to_string()
}

/// Parse a plan: a JSON list (or a JSON string holding one) of {tool, args, why}.
pub fn parse_plan(steps: &Json) -> Result<Vec<Step>, String> {
    let owned;
    let steps = match steps {
        Json::Str(s) => {
            owned = Json::parse(s).map_err(|e| format!("steps is not JSON: {e}"))?;
            &owned
        }
        j => j,
    };
    let list = steps.as_array().ok_or("steps must be a list of {tool, args, why}")?;
    if list.is_empty() {
        return Err("the plan has no steps".into());
    }
    if list.len() > 20 {
        return Err("a plan has at most 20 steps".into());
    }
    let mut out = Vec::new();
    for (i, s) in list.iter().enumerate() {
        let tool = s.get("tool").or_else(|| s.get("name")).and_then(Json::as_str).ok_or_else(|| format!("step {} has no tool", i + 1))?;
        let args = match s.get("args").or_else(|| s.get("arguments")) {
            Some(Json::Str(t)) => Json::parse(t).unwrap_or_else(|_| Json::object()),
            Some(j @ Json::Object(_)) => j.clone(),
            _ => Json::object(),
        };
        let why = s.get("why").or_else(|| s.get("reason")).and_then(Json::as_str).unwrap_or("").to_string();
        out.push(Step { tool: normal(tool), args, why, status: Status::Planned, result: String::new(), seconds: 0.0 });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// What the assistant ran: `assistant::run_calls` reports every call here (also declined ones),
// the view matches them to the plan in order.

static SEEN: Mutex<Vec<(String, Status, String, f64)>> = Mutex::new(Vec::new());
static WATCHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called by the assistant for each tool call it ran or the user declined.
pub fn observe(name: &str, declined: bool, result: &str, seconds: f64) {
    if !WATCHING.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let status = if declined {
        Status::Declined
    } else if result.starts_with("error") || result.contains("\"error\"") && !result.contains("\"error\":null") {
        Status::Failed
    } else {
        Status::Done
    };
    if let Ok(mut g) = SEEN.lock() {
        g.push((name.to_string(), status, result.chars().take(400).collect(), seconds));
    }
}

/// Match observed calls to the first planned step with the same tool (steps are run in order;
/// a step's tool called again later matches the next planned one).
pub fn apply_seen(steps: &mut [Step], seen: Vec<(String, Status, String, f64)>) {
    for (name, status, result, secs) in seen {
        let n = normal(&name);
        if let Some(s) = steps.iter_mut().find(|s| s.status == Status::Planned && s.tool == n) {
            s.status = status;
            s.result = result;
            s.seconds = secs;
        }
    }
}

/// The question the view sends to the assistant.
pub fn question(request: &str, model: &str, out_dir: &str) -> String {
    format!(
        "Model surgery request: \"{request}\"\n\
         The open model is {model}. Work as a careful model surgeon, using only the app's tools:\n\
         1. Plan first: call view_model_surgery_plan once with `steps`, a list of {{tool, args, why}} giving the exact tool names and arguments you will call, in order (Franken-model: view_franken_model_build; Convert: view_convert_paths, view_convert_preset, view_convert_quantize, view_convert_cast, view_convert_merge, view_convert_lora; Edit: view_edit_recipe, view_edit_apply). Put every output under {out_dir}. Change nothing before the plan is shown.\n\
         2. Then call each planned tool in order, with the planned arguments. Each change that writes a file asks the user first; if they decline, stop and say so.\n\
         3. After the last file is written, call view_model_surgery_check with converted = the final output path (base defaults to the original). It runs the parity check and returns before / after.\n\
         4. End with a short report: what changed, the before / after numbers, and the parity verdict with KL and top-1 agreement."
    )
}

/// Size facts of a model on disk, for before / after.
pub fn facts(path: &std::path::Path) -> Result<Json, String> {
    let src = modeldive_core::open(path).map_err(|e| e.to_string())?;
    let t = src.tensors();
    let params: u64 = t.iter().map(|x| x.numel()).sum();
    let bytes: u64 = t.iter().map(|x| x.nbytes).sum();
    let mut dtypes: Vec<String> = t.iter().map(|x| x.dtype.clone()).collect();
    dtypes.sort();
    dtypes.dedup();
    Ok(obj! { "path" => path.display().to_string(), "format" => src.format(), "tensors" => t.len() as i64, "layers" => modeldive_engine::weights::franken::layer_count(src.as_ref()) as i64, "parameters" => params as i64, "bytes" => bytes as i64, "dtypes" => dtypes.join(", ") })
}

pub struct Surgery {
    request: String,
    steps: Vec<Step>,
    base: String,
    converted: String,
    before: Option<Json>,
    after: Option<Json>,
    parity: Option<Json>,
    job: Option<Job<(Json, Json)>>,
    error: Option<String>,
    asked: bool,
}

impl Default for Surgery {
    fn default() -> Self {
        Surgery { request: "Keep only the first layer of this model, then quantise the copy to Q8_0, and check how much it changed.".into(), steps: Vec::new(), base: String::new(), converted: String::new(), before: None, after: None, parity: None, job: None, error: None, asked: false }
    }
}

fn out_dir() -> std::path::PathBuf {
    crate::settings::dir().join("surgery")
}

fn n(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN)
}

/// Requests to start from, each with the page that does its main step without the assistant.
const EXAMPLES: &[(&str, &str, &str)] = &[
    (mark("Make a copy that takes less memory: quantise it to 4 bits, and check how much its answers changed."), mark("The usual reason to operate: a model that is too big for this computer."), "Convert"),
    (mark("Keep only the first half of the layers, and check how much the answers changed."), mark("A shorter model is faster. How much it loses says how much the late layers did."), "Franken-model"),
    (mark("Find the layers that matter least and make a copy without them."), mark("Each layer is left out in turn, and the loss is measured."), "What-if lab"),
    (mark("Merge my LoRA adapter into this model and save one file."), mark("After fine-tuning, the small file of changes is added to the weights for good."), "Convert"),
    (mark("Set one tensor to zero in a copy, and check what that breaks."), mark("The cleanest way to see what a part is for."), "Edit"),
];

impl Surgery {
    fn examples(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let (mut request, mut open) = (None, None);
        ui.scroll(id("surgery-examples"), area, |ui, a| {
            let mut y = a.y;
            ui.label(Rect::new(a.x, y, a.w, 20.0), &tr("What can be asked"), 14.0, Font::Bold, t.ink);
            y += 24.0;
            y += ui.paragraph(Rect::new(a.x, y, a.w.min(760.0), 40.0), &tr("Choose one to put it in the box above, or do its main step yourself on its page. The model you opened is never changed: every step writes a copy."), 12.5, Font::Regular, t.ink2) + 12.0;
            for &(ask, why, view) in EXAMPLES {
                let (ask, why) = (crate::lang::tr_dyn(ask), crate::lang::tr_dyn(why));
                let label = trf("Open {}", &[&crate::lang::tr_dyn(crate::shell::sidebar::display_name(view))]);
                let bw = ui.button_width(&label).max(120.0);
                let tw = (a.w - bw - 44.0).max(120.0);
                let (h1, h2) = (ui.paragraph_height(tw, &ask, 13.0, Font::Medium), ui.paragraph_height(tw, &why, 12.0, Font::Regular));
                let row = Rect::new(a.x, y, a.w, h1 + h2 + 24.0);
                let text = ui.at(row, 0.0, a.w - bw - 28.0, row.y, row.h);
                let hov = ui.hover(text);
                ui.canvas.fill_round_rect(row, 10.0, if hov { t.wash } else { t.surface });
                if hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                ui.paragraph(ui.at(row, 14.0, tw, y + 10.0, h1), &ask, 13.0, Font::Medium, t.ink);
                ui.paragraph(ui.at(row, 14.0, tw, y + 13.0 + h1, h2), &why, 12.0, Font::Regular, t.muted);
                if ui.clicked(text) | ui.a11y_control(modeldive_ui::a11y::Role::Button, text, &ask, false) {
                    request = Some(ask.clone());
                }
                if ui.button(ui.at(row, a.w - bw - 14.0, bw, y + (row.h - 30.0) / 2.0, 30.0), &label, ButtonKind::Normal) {
                    open = Some(view);
                }
                y += row.h + 8.0;
            }
            y - a.y
        });
        if let Some(r) = request {
            self.request = r;
        }
        if let Some(v) = open {
            ctx.open_in(v, crate::workspace::Target::new());
        }
    }
    fn pump(&mut self) {
        let seen = SEEN.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
        if !seen.is_empty() {
            apply_seen(&mut self.steps, seen);
        }
        let Some(j) = self.job.as_mut() else { return };
        let Some(res) = j.done() else { return };
        match res.clone() {
            Ok((after, parity)) => {
                if let Some(s) = self.steps.iter_mut().find(|s| s.status == Status::Planned && s.tool == "view.model_surgery.check") {
                    s.status = if parity.get("error").is_some() { Status::Failed } else { Status::Done };
                    s.result = parity.get("verdict").and_then(Json::as_str).unwrap_or("").to_string();
                }
                self.after = Some(after);
                self.parity = Some(parity);
                self.record();
            }
            Err(e) => self.error = Some(e),
        }
        self.job = None;
    }
    fn record(&self) {
        let p = self.parity.clone().unwrap_or(Json::Null);
        let done = self.steps.iter().filter(|s| s.status == Status::Done).count();
        let mut rec = crate::results::Record::new("surgery", &modeldive_core::source::display_name(std::path::Path::new(&self.base)), &self.request.chars().take(80).collect::<String>(), vec![("steps done".into(), done as f64), ("steps".into(), self.steps.len() as f64), ("kld_mean".into(), n(&p, "kld_mean")), ("top1_agreement".into(), n(&p, "top1_agreement"))]);
        rec.detail = obj! {
            "request" => self.request.clone(), "base" => self.base.clone(), "converted" => self.converted.clone(),
            "steps" => Json::Array(self.steps.iter().map(|s| obj! { "call" => s.tool.clone(), "args" => s.args.clone(), "why" => s.why.clone(), "status" => s.status.slug(), "summary" => s.result.clone(), "seconds" => s.seconds }).collect()),
            "before" => self.before.clone().unwrap_or(Json::Null), "after" => self.after.clone().unwrap_or(Json::Null), "parity" => p,
        };
        crate::results::append(&rec);
    }
    fn start_check(&mut self, base: String, converted: String, kl_tol: f64, top1_min: f64) -> String {
        if self.job.is_some() {
            return "a check is already running".into();
        }
        if converted.trim().is_empty() || !std::path::Path::new(&converted).exists() {
            return format!("error: nothing at {converted}");
        }
        self.error = None;
        self.base = base.clone();
        self.converted = converted.clone();
        if self.before.is_none() {
            self.before = facts(std::path::Path::new(&base)).ok();
        }
        self.job = Some(
            Job::spawn(move |p| {
                p.set(0.05, tr("Reading the result"));
                let after = facts(std::path::Path::new(&converted))?;
                p.set(0.15, tr("Checking parity with the original"));
                let args = obj! { "base" => base, "converted" => converted, "kl_tol" => kl_tol, "top1_min" => top1_min };
                let prog = |k: f64, m: &str| p.set(0.15 + 0.85 * k as f32, m.to_string());
                // A parity check that cannot run is part of the report, not a lost result: the
                // sizes before / after still stand.
                let parity = modeldive_engine::weights::ops::run("parity", &args, &prog).unwrap_or_else(|e| obj! { "verdict" => "not checked", "error" => e.to_string() });
                Ok((after, parity))
            })
            .named(&tr("Model surgery")),
        );
        format!("checking {} against {}", self.converted, self.base)
    }
    fn summary(&self) -> String {
        let mut s = format!("Model surgery. Request: {:?}\n", self.request);
        if self.steps.is_empty() {
            s += "No plan yet.\n";
        }
        for (i, st) in self.steps.iter().enumerate() {
            s += &format!("{}. {} {} [{}] {}\n", i + 1, st.tool, st.args.to_compact(), st.status.slug(), st.why);
        }
        let line = |j: &Json| format!("{} tensors, {} layers, {} parameters, {} bytes ({})", n(j, "tensors"), n(j, "layers"), n(j, "parameters"), n(j, "bytes"), j.get("dtypes").and_then(Json::as_str).unwrap_or(""));
        if let Some(b) = &self.before {
            s += &format!("Before: {}\n", line(b));
        }
        if let Some(a) = &self.after {
            s += &format!("After: {}\n", line(a));
        }
        if let Some(p) = &self.parity {
            match p.get("error").and_then(Json::as_str) {
                Some(e) => s += &format!("Parity: not checked ({e}).\n"),
                None => s += &format!("Parity: {} (KL mean {:.5}, top-1 agreement {:.3}, largest logit difference {:.4}).\n", p.get("verdict").and_then(Json::as_str).unwrap_or("?"), n(p, "kld_mean"), n(p, "top1_agreement"), n(p, "logit_max_diff")),
            }
        }
        if self.job.is_some() {
            s += "Parity check running.\n";
        }
        s
    }
}

impl View for Surgery {
    fn name(&self) -> &'static str {
        mark("Model surgery")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn section(&self) -> super::Section {
        super::Section::Build
    }
    fn hint(&self) -> &'static str {
        mark("Say what to change in plain words; the assistant plans and runs Edit, Convert, Franken-model and LoRA steps, asking before each change")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn reset(&mut self) {
        self.steps.clear();
        self.base.clear();
        self.converted.clear();
        self.before = None;
        self.after = None;
        self.parity = None;
        self.job = None;
        self.error = None;
        self.asked = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! {
            "request" => self.request.clone(),
            "steps" => Json::Array(self.steps.iter().map(|s| obj! { "tool" => s.tool.clone(), "args" => s.args.clone(), "why" => s.why.clone(), "status" => s.status.slug(), "result" => s.result.clone() }).collect()),
            "base" => self.base.clone(), "converted" => self.converted.clone(),
            "before" => self.before.clone().unwrap_or(Json::Null), "after" => self.after.clone().unwrap_or(Json::Null), "parity" => self.parity.clone().unwrap_or(Json::Null),
            "checking" => self.job.is_some(), "error" => self.error.clone(),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("ask", mark("Plan with the assistant"), "Send a plain-language surgery request to the assistant, which plans it (plan), runs each step through the Edit / Convert / Franken-model / LoRA actions with a confirmation before every change, then checks parity (check).").str("request", "What to do to the open model, in plain words."),
            ActionSpec::new("plan", mark("Show a surgery plan"), "Show the plan before anything runs: steps is a list of {tool, args, why} — the exact tool (capability) names and arguments that will be called in order, e.g. view_franken_model_build, view_convert_paths, view_convert_preset, view_convert_quantize, view_convert_cast, view_convert_merge, view_convert_lora, view_edit_recipe, view_edit_apply. Writes nothing; each step's status then follows the calls as they run.").any("steps", "The steps, [{tool, args, why}].").req().str("request", "The request being planned."),
            ActionSpec::new("check", mark("Check the result against the original"), "Run the parity check (same tokens through both models: KL mean, top-1 agreement, largest logit difference, verdict identical / pass / fail) between the original and the surgery's result, with before / after sizes (tensors, layers, parameters, bytes, dtypes); stored in the results history (kind surgery) with the plan.").path("converted", "The final output.").req().path("base", "The original (default: the open model).").num("kl_tol", "Largest mean KL that passes (default 0.1).").num("top1_min", "Smallest top-1 agreement that passes (default 0.85).").long(),
            ActionSpec::new("clear", mark("Clear the plan"), "Forget the plan and the last check."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.pump();
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let model = ctx.model.as_ref().map(|m| m.path.display().to_string()).unwrap_or_default();
        match action {
            "ask" => {
                if let Some(r) = s("request") {
                    self.request = r;
                }
                WATCHING.store(true, std::sync::atomic::Ordering::Relaxed);
                ctx.settings.assistant_open = true;
                // The user's words as the question; the working instructions ride along as an
                // attachment (shown as a chip, not as a wall of text in the conversation).
                ctx.ask = Some(format!("{}{}{}]\n{}", self.request.trim(), crate::assistant::ATTACHED, tr("Model surgery"), question(&self.request, &model, &out_dir().display().to_string())));
                self.asked = true;
                Some("asked the assistant to plan the surgery".into())
            }
            "plan" => {
                if let Some(r) = s("request") {
                    self.request = r;
                }
                match parse_plan(args.get("steps").unwrap_or(&Json::Null)) {
                    Ok(steps) => {
                        WATCHING.store(true, std::sync::atomic::Ordering::Relaxed);
                        let _ = SEEN.lock().map(|mut g| g.clear());
                        self.steps = steps;
                        self.base = model.clone();
                        self.before = facts(std::path::Path::new(&model)).ok();
                        self.after = None;
                        self.parity = None;
                        self.error = None;
                        let _ = std::fs::create_dir_all(out_dir());
                        Some(format!("plan of {} steps shown to the user; now call each step's tool in order (changes ask the user first), then view_model_surgery_check", self.steps.len()))
                    }
                    Err(e) => Some(format!("error: {e}")),
                }
            }
            "check" => {
                let base = s("base").filter(|b| !b.is_empty()).unwrap_or_else(|| if self.base.is_empty() { model.clone() } else { self.base.clone() });
                let conv = s("converted").unwrap_or_default();
                Some(self.start_check(base, conv, args.get("kl_tol").and_then(Json::as_f64).unwrap_or(0.1), args.get("top1_min").and_then(Json::as_f64).unwrap_or(0.85)))
            }
            "clear" => {
                *self = Surgery { request: std::mem::take(&mut self.request), ..Default::default() };
                Some("cleared".into())
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme.clone();
        let body = super::header(ui, r, &tr("Model surgery"), &tr("Say what you want done to the model. The assistant writes a plan from the Edit, Convert, Franken-model and LoRA tools, shows it here, asks before every change, then checks the result against the original."));
        let checking = self.job.is_some();
        if checking {
            ui.state.animating = true;
        }
        let mut y = body.y;
        let label = tr("Plan with the assistant");
        let bw = super::button_width(ui, &label, 170.0);
        crate::components::act::text_area(ui, "ask", id("surgery-request"), ui.at(body, 0.0, body.w - bw - 12.0, y, 56.0), &mut self.request, &tr("What should change? e.g. keep layers 0–11, then quantise to Q4_K_M"));
        if crate::components::act::button_enabled(ui, "ask", ui.at(body, body.w - bw, bw, y + 12.0, 32.0), &label, ButtonKind::Primary, ctx.model.is_some() && !self.request.trim().is_empty()) {
            if let Some(m) = self.act(ctx, "ask", &Json::object()) {
                let kind = if m.starts_with("error") { modeldive_ui::NoticeKind::Error } else { modeldive_ui::NoticeKind::Info };
                ctx.notify(kind, m);
            }
        }
        y += 68.0;
        if let Some(e) = &self.error {
            super::error(ui, ui.at(body, 0.0, body.w, y, 60.0), e);
            y += 70.0;
        }
        // Before / after tiles.
        if self.before.is_none() && self.error.is_none() {
            if let Some(m) = &ctx.model {
                self.before = Some(facts(&m.path).unwrap_or(Json::Null));
            }
        }
        if !self.steps.is_empty() || self.job.is_some() || self.after.is_some() {
        let tiles = Rect::new(body.x, y, body.w, 64.0).columns(4, 10.0);
        let size = |j: &Option<Json>| j.as_ref().map(|j| format!("{} · {}", crate::util::bytes(n(j, "bytes")), trf("{} layers", &[&(n(j, "layers") as i64)]))).unwrap_or_else(|| "—".into());
        super::stat(ui, tiles[0], &tr("Before"), &size(&self.before));
        super::stat(ui, tiles[1], &tr("After"), &if checking { "…".into() } else { size(&self.after) });
        let p = self.parity.clone();
        super::stat(ui, tiles[2], &tr("Parity"), &p.as_ref().and_then(|p| p.get("verdict").and_then(Json::as_str).map(tr_verdict)).unwrap_or_else(|| if checking { "…".into() } else { "—".into() }));
        super::stat(ui, tiles[3], &tr("KL · top-1"), &p.as_ref().filter(|p| p.get("error").is_none()).map(|p| crate::lang::number_digits(&format!("{:.4} · {:.0}%", n(p, "kld_mean"), 100.0 * n(p, "top1_agreement")))).unwrap_or_else(|| "—".into()));
        y += 76.0;
        }
        if let Some(j) = &mut self.job {
            let (k, msg) = j.progress.get();
            ui.label(ui.at(body, 0.0, body.w, y, 18.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(body, 0.0, body.w, y + 20.0, 4.0), k);
            y += 34.0;
        }
        let area = Rect::new(body.x, y, body.w, (body.bottom() - y).max(40.0));
        if self.steps.is_empty() {
            if self.asked {
                return super::empty(ui, area, &tr("No plan yet"), &tr("The assistant is writing the plan. It appears here before anything changes."));
            }
            return self.examples(ui, ctx, area);
        }
        let steps = self.steps.clone();
        ui.scroll(id("surgery-steps"), area, |ui, a| {
            let mut yy = a.y;
            for (i, s) in steps.iter().enumerate() {
                let w = a.w - 150.0;
                let args = s.args.to_compact();
                let detail = if s.result.is_empty() { args.clone() } else { format!("{args}\n→ {}", s.result.chars().take(220).collect::<String>()) };
                let h = 34.0 + ui.paragraph_height(w, &s.why, 12.0, Font::Regular).max(0.0) + ui.paragraph_height(w, &detail, 11.0, Font::Mono).min(80.0) + 16.0;
                let card = Rect::new(a.x, yy, a.w, h);
                ui.card(card);
                let (txt, col) = match s.status {
                    Status::Planned => (tr("planned"), t.muted),
                    Status::Done => (tr("done"), t.good),
                    Status::Declined => (tr("declined"), t.warning),
                    Status::Failed => (tr("failed"), t.critical),
                };
                let chip = ui.at(card, card.w - 124.0, 110.0, yy + 10.0, 22.0);
                ui.canvas.fill_round_rect(chip, 11.0, col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                ui.label_center(chip, &txt, 11.5, Font::Bold, if s.status == Status::Planned { t.ink2 } else { col });
                let title = format!("{}. {}", i + 1, step_title(&s.tool));
                ui.label(ui.at(card, 14.0, w, yy + 10.0, 18.0), &title, 12.5, Font::Bold, t.ink);
                let mut ty = yy + 32.0;
                if !s.why.is_empty() {
                    ty += ui.paragraph(ui.at(card, 14.0, w, ty, 60.0), &s.why, 12.0, Font::Regular, t.ink2) + 4.0;
                }
                let dh = (card.bottom() - ty - 8.0).max(12.0);
                ui.paragraph(ui.at(card, 14.0, w, ty, dh), &ui_ltr(ui.state.rtl, &detail), 11.0, Font::Mono, t.muted);
                yy += h + 8.0;
            }
            yy - a.y
        });
    }
}

/// "Convert · Quantise" for `view.convert.quantize` (the view's name and the action's label).
pub fn step_title(tool: &str) -> String {
    let mut parts = tool.splitn(3, '.');
    if let (Some("view"), Some(slug), Some(a)) = (parts.next(), parts.next(), parts.next()) {
        if let Some(m) = super::meta().iter().find(|m| m.slug == slug) {
            let label = m.actions.iter().find(|(an, _)| *an == a).map(|(_, l)| crate::lang::tr_dyn(l)).unwrap_or_else(|| a.to_string());
            return format!("{} · {label}", crate::lang::tr_dyn(m.name));
        }
    }
    tool.to_string()
}

/// Keep a run of English / code left-to-right inside a right-to-left line (an LRI…PDI isolate),
/// so its punctuation stays where it was typed.
pub fn ui_ltr(rtl: bool, s: &str) -> String {
    if rtl && !s.is_empty() {
        s.lines().map(|l| format!("\u{2066}{l}\u{2069}")).collect::<Vec<_>>().join("\n")
    } else {
        s.to_string()
    }
}

fn tr_verdict(v: &str) -> String {
    match v {
        "identical" => tr("identical"),
        "pass" => tr("pass"),
        "fail" => tr("fail"),
        "not checked" => tr("not checked"),
        o => o.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_names_become_capabilities() {
        assert_eq!(normal("view_convert_quantize"), "view.convert.quantize");
        assert_eq!(normal("view_franken_model_build"), "view.franken_model.build");
        assert_eq!(normal("view.edit.apply"), "view.edit.apply");
        assert_eq!(normal("view_model_surgery_check"), "view.model_surgery.check");
    }

    #[test]
    fn plans_parse_and_follow_calls() {
        let plan = Json::parse(r#"[{"tool":"view_franken_model_build","args":{"slices":"/m:0-1","output":"/o"},"why":"keep layer 0"},{"tool":"view_convert_quantize","args":"{}","why":"Q8_0"},{"tool":"view_convert_quantize","why":"again"}]"#).unwrap();
        let mut steps = parse_plan(&plan).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].args.get("slices").and_then(Json::as_str), Some("/m:0-1"));
        apply_seen(&mut steps, vec![("view.franken_model.build".into(), Status::Done, "ok".into(), 1.0), ("view.convert.quantize".into(), Status::Declined, String::new(), 0.0), ("view.convert.quantize".into(), Status::Done, String::new(), 0.0)]);
        assert_eq!(steps.iter().map(|s| s.status).collect::<Vec<_>>(), vec![Status::Done, Status::Declined, Status::Done]);
        assert!(parse_plan(&Json::parse("[]").unwrap()).is_err());
        assert!(parse_plan(&Json::from("[{\"why\":\"x\"}]")).is_err());
    }

    #[test]
    fn the_question_asks_to_plan_first() {
        let q = question("make it smaller", "/m", "/s/surgery");
        assert!(q.contains("view_model_surgery_plan") && q.contains("view_model_surgery_check") && q.contains("/s/surgery"));
    }

    #[test]
    fn ltr_runs_are_isolated_only_in_rtl() {
        assert_eq!(ui_ltr(false, "a?"), "a?");
        assert_eq!(ui_ltr(true, "a?"), "\u{2066}a?\u{2069}");
    }
}
