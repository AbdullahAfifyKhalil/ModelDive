//! Notes (ROADMAP E27, sessions and annotations): save and restore the whole working session
//! under a name, and keep notes, highlights and pins on tensors, layers, heads, tokens, recording
//! frames and results. The work is in `crate::notes`; this view shows it, and `badge` shows the
//! notes of whatever is selected over every other view.

use crate::lang::{mark, tr, tr_dyn, trf};
use crate::notes::{self, Note, SessionFile};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};
use std::path::Path;
use std::sync::Mutex;

use super::{Section, View};
use crate::catalog::spec::t;
use crate::components::act;
use crate::jobs::Job;
use crate::Ctx;

type A = super::ActionSpec;

const KIND_WORDS: [&str; 3] = [mark("note"), mark("highlight"), mark("pin")];
const COLOR_WORDS: [&str; 5] = [mark("yellow"), mark("green"), mark("blue"), mark("red"), mark("purple")];
const FORMATS: [&str; 3] = ["markdown", "json", "html"];

pub fn color_of(c: &str) -> Color {
    match c {
        "green" => Color::hex(0x1f9a5a),
        "blue" => Color::hex(0x2f6fd6),
        "red" => Color::hex(0xc2372d),
        "purple" => Color::hex(0x8a4fd0),
        _ => Color::hex(0xe0b000),
    }
}

fn short(s: &str, n: usize) -> String {
    let s = s.replace('\n', " ");
    if s.chars().count() <= n {
        s
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

fn model_of(ctx: &Ctx) -> String {
    ctx.model.as_ref().map(|m| m.path.display().to_string()).unwrap_or_default()
}

/// The comparison model a restored session opens (polled by the shell).
static OTHER: Mutex<Option<Job<crate::Opened>>> = Mutex::new(None);

/// Called by the shell every frame: a comparison model a session restore opened.
pub fn poll(ctx: &mut Ctx) {
    let Ok(mut o) = OTHER.lock() else { return };
    if let Some(j) = o.as_mut() {
        if !j.running() {
            match o.take().and_then(|mut j| j.result.take()) {
                Some(Ok(m)) => ctx.other = Some(m),
                Some(Err(e)) => ctx.notice = Some((e, 0.0)),
                None => {}
            }
        }
    }
}

/// The session as it is now.
pub fn capture(ctx: &Ctx, name: &str) -> SessionFile {
    let model = ctx.model.as_ref().map(|m| m.path.display().to_string());
    let mname = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
    let recordings = crate::recordings::all().into_iter().filter(|r| !mname.is_empty() && r.model == mname).map(|r| r.id).collect();
    let notes = model.as_deref().map(notes::for_model).unwrap_or_default().into_iter().map(|n| n.id).collect();
    SessionFile {
        name: name.trim().to_string(),
        saved: crate::trust::today(),
        model,
        other: ctx.other.as_ref().map(|m| m.path.display().to_string()),
        extra: ctx.sessions.list.iter().map(|s| s.path.display().to_string()).collect(),
        view: notes::here(),
        workspace: notes::workspace_json(&ctx.ws),
        assistant_open: ctx.settings.assistant_open,
        recordings,
        notes,
    }
}

/// Put a saved session back: open its models, then its view with its selection.
pub fn restore(ctx: &mut Ctx, s: &SessionFile) -> String {
    ctx.settings.assistant_open = s.assistant_open;
    let ws = s.workspace();
    let mut said = Vec::new();
    // Files that moved since the session was saved are looked for by name among recent files
    // and their folders; a model that cannot be found is skipped with a note, not an error.
    let mut near: Vec<std::path::PathBuf> = ctx.recent.iter().map(std::path::PathBuf::from).collect();
    near.extend(ctx.recent.iter().filter_map(|r| Path::new(r).parent().map(Path::to_path_buf)));
    let find = |p: &str, said: &mut Vec<String>| match notes::locate_model(p, &near) {
        Ok(found) => Some(found),
        Err(gone) => {
            said.push(gone);
            None
        }
    };
    let mut s = s.clone();
    s.extra = s.extra.iter().filter_map(|e| find(e, &mut said)).collect();
    s.other = s.other.as_deref().and_then(|o| find(o, &mut said));
    s.model = s.model.as_deref().and_then(|m| find(m, &mut said));
    let s = &s;
    for e in &s.extra {
        if !ctx.sessions.list.iter().any(|x| x.path.display().to_string() == *e) {
            match ctx.sessions.add(Path::new(e)) {
                Ok(_) => said.push(trf("loading {}", &[&e])),
                Err(why) => said.push(why),
            }
        }
    }
    if let Some(o) = &s.other {
        if ctx.other.as_ref().map(|m| m.path.display().to_string()).as_deref() != Some(o.as_str()) {
            if let Ok(mut slot) = OTHER.lock() {
                *slot = Some(crate::open(o.into()));
            }
        }
    }
    let view = s.view.clone();
    match &s.model {
        Some(m) if model_of(ctx) != *m => {
            notes::set_after_open(m, &view, ws);
            ctx.opening = Some(crate::open(m.into()));
            said.insert(0, trf("Opening {}", &[&m]));
        }
        _ => {
            ctx.ws = ws;
            if !view.is_empty() {
                let target = ctx.ws.target(&view);
                ctx.open_in(&view, target);
            }
        }
    }
    let mut out = trf("Restored the session {}", &[&s.name]);
    if !said.is_empty() {
        out = format!("{out} ({})", said.join("; "));
    }
    out
}

pub struct Notes {
    session_name: String,
    text: String,
    kind: usize,
    color: usize,
    /// Which target of the selection the new note is for (index into `targets`).
    target: usize,
    query: String,
    all_models: bool,
    /// Cached list (notes revision, model, query, all) → notes.
    seen: (u64, String, String, bool),
    list: Vec<Note>,
    sessions: Vec<SessionFile>,
    sessions_read: std::time::Instant,
    last: Option<String>,
}

impl Default for Notes {
    fn default() -> Self {
        Notes { session_name: String::new(), text: String::new(), kind: 0, color: 0, target: 0, query: String::new(), all_models: false, seen: (0, String::new(), String::new(), false), list: Vec::new(), sessions: notes::list_sessions(), sessions_read: std::time::Instant::now(), last: None }
    }
}

/// What the selection offers to attach a note to: (target, key, about).
fn targets(ctx: &Ctx) -> Vec<(&'static str, String, String)> {
    let ws = &ctx.ws;
    let mut v = Vec::new();
    if let Some(t) = &ws.tensor {
        v.push(("tensor", t.clone(), String::new()));
    }
    if let Some(l) = ws.layer {
        v.push(("layer", l.to_string(), String::new()));
        if let Some(h) = ws.head {
            v.push(("head", format!("{l}.{h}"), String::new()));
        }
    }
    if let Some(t) = ws.token {
        v.push(("token", t.to_string(), String::new()));
    }
    if let Some((k, id)) = &ws.last_result {
        v.push(("result", format!("{k}/{id}"), String::new()));
    }
    if let Some(r) = crate::recordings::all().into_iter().next() {
        let at = ws.clock.step.or(ws.clock.token).unwrap_or(r.frames.len().saturating_sub(1)).min(r.frames.len().saturating_sub(1));
        v.push(("frame", format!("{}#{at}", r.id), r.title.clone()));
    }
    v
}

impl Notes {
    fn refresh(&mut self, ctx: &Ctx) {
        let model = if self.all_models { String::new() } else { model_of(ctx) };
        let key = (notes::rev(), model.clone(), self.query.clone(), self.all_models);
        if key != self.seen {
            self.list = if self.query.trim().is_empty() { notes::for_model(&model) } else { notes::search(&model, &self.query) };
            if !self.all_models && model.is_empty() {
                self.list.clear();
            }
            self.seen = key;
        }
        if self.sessions_read.elapsed().as_secs_f32() > 3.0 {
            self.sessions = notes::list_sessions();
            self.sessions_read = std::time::Instant::now();
        }
    }

    fn add_note(&mut self, ctx: &mut Ctx, args: &Json) -> String {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let model = s("model").unwrap_or_else(|| model_of(ctx));
        if model.is_empty() {
            return tr("Open a model first.");
        }
        let (target, key, about) = match (s("target"), s("key")) {
            (Some(t), Some(k)) => (t, k, s("about").unwrap_or_default()),
            (Some(t), None) => match targets(ctx).into_iter().find(|x| x.0 == t) {
                Some((t, k, a)) => (t.to_string(), k, s("about").unwrap_or(a)),
                None => return trf("Nothing of that kind is selected: {}", &[&t]),
            },
            _ => match targets(ctx).into_iter().next() {
                Some((t, k, a)) => (t.to_string(), k, a),
                None => return tr("Select a layer, head, tensor, token, result or recording first, or name a target."),
            },
        };
        let kind = s("kind").unwrap_or_else(|| "note".into());
        match notes::add(&model, &target, &key, &kind, &s("text").unwrap_or_default(), &s("color").unwrap_or_default(), &about) {
            Ok(n) => {
                self.last = Some(n.id.clone());
                trf("Added {} on {}", &[&n.id, &n.label_tr()])
            }
            Err(e) => e,
        }
    }
}

impl View for Notes {
    fn name(&self) -> &'static str {
        mark("Annotations")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn section(&self) -> Section {
        Section::App
    }
    fn hint(&self) -> &'static str {
        mark("Sessions and annotations: save the whole working session under a name and restore it; notes, highlights and pins on tensors, layers, heads, tokens, recording frames and results, shown wherever they appear")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let m = model_of(ctx);
        let n = notes::for_model(&m);
        let l: Vec<String> = n.iter().take(40).map(|n| format!("{} [{}] {}: {}", n.id, n.kind, n.label(), short(&n.text, 120))).collect();
        format!("Annotations view: {} notes on this model{}; {} saved sessions ({}).", n.len(), if l.is_empty() { String::new() } else { format!(": {}", l.join("; ")) }, self.sessions.len(), self.sessions.iter().take(10).map(|s| s.name.clone()).collect::<Vec<_>>().join(", "))
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let m = model_of(ctx);
        obj! {
            "model" => m.as_str(),
            "notes" => Json::Array(self.list.iter().map(Note::to_json).collect()),
            "selected" => Json::Array(notes::for_workspace(&m, &ctx.ws).iter().map(Note::to_json).collect()),
            "sessions" => Json::Array(self.sessions.iter().map(|s| obj! { "name" => s.name.as_str(), "saved" => s.saved.as_str(), "model" => s.model.clone().map(Json::from).unwrap_or(Json::Null), "view" => s.view.as_str() }).collect()),
            "folder" => notes::sessions_dir().display().to_string(),
            "file" => notes::path().display().to_string(),
            "last" => self.last.clone().map(Json::from).unwrap_or(Json::Null),
        }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "model, notes [{id, model, target, key, kind, text, color, about, created, label}], selected (notes on what is selected now), sessions [{name, saved, model, view}], folder, file, last (the id or path the last action made).");
        vec![
            A::new("add", mark("Add a note"), "Attach a note, highlight or pin to a tensor, layer, head, token, recording frame or result of the open model. Without target, the first thing selected (tensor, layer, head, token, result, then the newest recording's frame); with target but no key, that kind of thing as selected.").choice("target", "What it is attached to.", &notes::TARGETS).str("key", "Which one: tensor name; layer number; layer.head (12.3); token position; recording_id#frame; result kind/id.").choice("kind", "note (default), highlight or pin.", &notes::KINDS).str("text", "The note (a highlight may have none).").choice("color", "Highlight colour (default yellow).", &notes::COLORS).str("about", "Extra words about the target (token text, recording title).").path("model", "Model the note is for (default: the open model).").returns("data", d.clone()),
            A::new("edit", mark("Change a note"), "Change a note's text, kind or colour.").str("id", "Note id (n1, n2…).").req().str("text", "New text.").choice("kind", "New kind.", &notes::KINDS).choice("color", "New colour.", &notes::COLORS).returns("data", d.clone()),
            A::new("remove", mark("Remove a note"), "Remove a note for good (it is kept nowhere else).").str("id", "Note id.").req().returns("data", d.clone()),
            A::new("search", mark("Search the notes"), "Notes whose text, target or kind contain every word of the query (any case), on the open model or on every model.").str("query", "Words to find (empty lists all).").bool("all", "Every model, not just the open one.").read_only().returns("data", d.clone()),
            A::new("on", mark("Notes on a target"), "The notes on one target (or on what is selected now when no target is given).").choice("target", "Target kind.", &notes::TARGETS).str("key", "Which one.").read_only().returns("data", d.clone()),
            A::new("export", mark("Export the notes"), "Write the open model's notes as Markdown (a model-card section, \"## Annotations\"), JSON or HTML; they are also a section of the Trust report.").choice("format", "markdown (default), json or html.", &FORMATS).path("output", "File to write (default: <settings>/exports/<model>-annotations.<ext>).").returns("data", d.clone()),
            A::new("session_save", mark("Save the session"), "Save the whole working session under a name: the open model, the comparison model, the models running beside it, the view, the selection and input with the clock, the assistant panel, and links to this model's recordings and notes. A session of the same name is replaced.").str("name", "Session name.").req().returns("data", d.clone()),
            A::new("session_restore", mark("Restore a session"), "Open a saved session: its models open, then its view comes back with its selection, input and clock.").str("name", "Session name (or a session .json path).").req().returns("data", d.clone()),
            A::new("session_list", mark("List the sessions"), "Saved sessions, newest first.").read_only().returns("data", d.clone()),
            A::new("read", mark("Read the notes"), "The notes, the notes on the selection and the saved sessions, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let r = match action {
            "add" => {
                let r = self.add_note(ctx, args);
                self.seen.0 = 0;
                r
            }
            "edit" => match notes::edit(&s("id")?, s("text").as_deref(), s("kind").as_deref(), s("color").as_deref()) {
                Ok(n) => trf("Changed {}", &[&n.id]),
                Err(e) => e,
            },
            "remove" => notes::remove(&s("id")?).unwrap_or_else(|e| e),
            "search" => {
                self.query = s("query").unwrap_or_default();
                self.all_models = args.get("all").and_then(Json::as_bool).unwrap_or(false);
                self.seen.0 = 0;
                self.refresh(ctx);
                trf("{} notes", &[&self.list.len()])
            }
            "on" => {
                let m = model_of(ctx);
                self.list = match (s("target"), s("key")) {
                    (Some(t), Some(k)) => notes::for_target(&m, &t, &k),
                    _ => notes::for_workspace(&m, &ctx.ws),
                };
                self.seen = (notes::rev(), "\u{0}on".into(), String::new(), false);
                trf("{} notes", &[&self.list.len()])
            }
            "export" => {
                let m = model_of(ctx);
                match notes::export(&m, &s("format").unwrap_or_default(), s("output").as_deref().map(Path::new)) {
                    Ok(p) => {
                        self.last = Some(p.display().to_string());
                        trf("Notes written to {}", &[&p.display().to_string()])
                    }
                    Err(e) => e,
                }
            }
            "session_save" => {
                let name = s("name").filter(|n| !n.trim().is_empty())?;
                match notes::save_session(&capture(ctx, &name)) {
                    Ok(p) => {
                        self.sessions = notes::list_sessions();
                        self.last = Some(p.display().to_string());
                        trf("Session saved: {}", &[&name])
                    }
                    Err(e) => e,
                }
            }
            "session_restore" => match notes::load_session(&s("name")?) {
                Ok(sf) => restore(ctx, &sf),
                Err(e) => e,
            },
            "session_list" => {
                self.sessions = notes::list_sessions();
                trf("{} sessions", &[&self.sessions.len()])
            }
            "read" => "read".into(),
            _ => return None,
        };
        Some(r)
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.refresh(ctx);
        let th = ui.theme.clone();
        let r = crate::components::header::header(ui, r, &tr("Annotations"), &tr("Save the whole working session and come back to it later. Notes, highlights and pins stay on the tensor, layer, head, token, recording frame or result they are about, and show wherever it is selected."));
        let (lr, rr) = r.take_left((r.w * 0.42).clamp(260.0, 520.0).min(r.w * 0.48));
        let lr = Rect::new(lr.x, lr.y, (lr.w - 14.0).max(160.0), lr.h);
        // Sessions.
        let sh = 92.0 + if self.sessions.is_empty() { 26.0 } else { (self.sessions.len().min(5) as f32) * 34.0 };
        let sp = ui.panel(Rect::new(lr.x, lr.y, lr.w, sh), &tr("Sessions"));
        let save_w = ui.button_width(&tr("Save")).clamp(72.0, 100.0);
        let mut name = self.session_name.clone();
        let enter = act::text_field(ui, "session_save", id("notes-session-name"), ui.at(sp, 0.0, (sp.w - save_w - 10.0).max(80.0), sp.y, 30.0), &mut name, &tr("Session name"));
        self.session_name = name;
        let save = act::button_enabled(ui, "session_save", ui.at(sp, sp.w - save_w, save_w, sp.y, 30.0), &tr("Save"), ButtonKind::Primary, !self.session_name.trim().is_empty());
        if (save || enter) && !self.session_name.trim().is_empty() {
            let n = self.session_name.clone();
            if let Some(s) = self.act(ctx, "session_save", &obj! { "name" => n.as_str() }) {
                ctx.notify(modeldive_ui::NoticeKind::Success, s);
            }
        }
        let mut y = sp.y + 40.0;
        if self.sessions.is_empty() {
            ui.label(Rect::new(sp.x, y, sp.w, 20.0), &tr("No saved sessions yet."), 12.0, Font::Regular, th.muted);
        }
        let mut restore_it = None;
        for s in self.sessions.iter().take(5) {
            let row = Rect::new(sp.x, y, sp.w, 30.0);
            let model = s.model.as_deref().map(|m| Path::new(m).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default()).unwrap_or_else(|| tr("no model"));
            ui.label(ui.at(row, 0.0, row.w - 110.0, y, 16.0), &s.name, 12.5, Font::Medium, th.ink);
            ui.label(ui.at(row, 0.0, row.w - 110.0, y + 15.0, 14.0), &format!("{} · {} · {}", model, tr_dyn(&s.view), s.saved), 10.5, Font::Regular, th.muted);
            if act::button(ui, "session_restore", ui.at(row, row.w - 100.0, 100.0, y, 28.0), &tr("Restore"), ButtonKind::Normal) {
                restore_it = Some(s.clone());
            }
            y += 34.0;
        }
        if let Some(s) = restore_it {
            let said = restore(ctx, &s);
            ctx.notify(modeldive_ui::NoticeKind::Success, said);
        }
        // A new note on the selection.
        let ny = lr.y + sh + 12.0;
        let np = ui.panel(Rect::new(lr.x, ny, lr.w, (lr.bottom() - ny).max(120.0)), &tr("Add a note"));
        let tg = targets(ctx);
        let mut y = np.y;
        if ctx.model.is_none() {
            ui.paragraph(Rect::new(np.x, y, np.w, 30.0), &tr("Open a model first."), 12.0, Font::Regular, th.muted);
        } else if tg.is_empty() {
            ui.paragraph(Rect::new(np.x, y, np.w, 40.0), &tr("Select a layer, head, tensor, token, result or recording in any view; it can then be noted here."), 12.0, Font::Regular, th.muted);
        } else {
            self.target = self.target.min(tg.len() - 1);
            let opts: Vec<String> = tg.iter().map(|(t, k, a)| notes::target_label(t, k, a, true)).collect();
            if let Some(k) = act::dropdown(ui, "add", id("notes-target"), Rect::new(np.x, y, np.w, 30.0), &opts, self.target) {
                self.target = k;
            }
            y += 38.0;
            let kinds: Vec<String> = KIND_WORDS.iter().map(|k| tr_dyn(k)).collect();
            let kr: Vec<&str> = kinds.iter().map(String::as_str).collect();
            if let Some(k) = act::tabs(ui, "add", Rect::new(np.x, y, np.w.min(300.0), 28.0), &kr, self.kind) {
                self.kind = k;
            }
            y += 36.0;
            if self.kind == 1 {
                for (i, c) in COLOR_WORDS.iter().enumerate() {
                    let cr = Rect::new(np.x + i as f32 * 34.0, y, 26.0, 26.0);
                    ui.canvas.fill_round_rect(cr, 13.0, color_of(notes::COLORS[i]));
                    if i == self.color {
                        ui.canvas.stroke_round_rect(cr.pad(-3.0, -3.0, -3.0, -3.0), 16.0, 2.0, th.ink);
                    }
                    if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, &tr_dyn(c), i == self.color) {
                        self.color = i;
                    }
                }
                y += 34.0;
            }
            let mut text = self.text.clone();
            act::text_area(ui, "add", id("notes-text"), Rect::new(np.x, y, np.w, 76.0), &mut text, &tr("Write a note…"));
            self.text = text;
            y += 84.0;
            let ok = self.kind == 1 || !self.text.trim().is_empty();
            if act::button_enabled(ui, "add", Rect::new(np.x, y, 140.0, 30.0), &tr("Add the note"), ButtonKind::Primary, ok) {
                let (t, k, a) = tg[self.target].clone();
                let args = obj! { "target" => t, "key" => k.as_str(), "about" => a.as_str(), "kind" => notes::KINDS[self.kind], "text" => self.text.as_str(), "color" => if self.kind == 1 { notes::COLORS[self.color] } else { "" } };
                let said = self.act(ctx, "add", &args);
                if said.as_deref().is_some_and(|s| s.starts_with(&tr("Added").chars().take(3).collect::<String>())) || self.last.is_some() {
                    self.text.clear();
                }
                if let Some(s) = said {
                    ctx.notify(modeldive_ui::NoticeKind::Success, s);
                }
            }
        }
        // The notes.
        let lp = ui.panel(rr, &trf("{} notes", &[&self.list.len()]));
        let mut q = self.query.clone();
        let all_lbl = tr("Every model");
        let all_w = (ui.text_width(&all_lbl, 12.5, Font::Regular) + 32.0).clamp(108.0, 180.0);
        let exports = [("Markdown", "markdown"), ("JSON", "json"), ("HTML", "html")];
        let exp_ws: Vec<f32> = exports.iter().map(|(f, _)| ui.button_width(f).max(64.0)).collect();
        let exp_total: f32 = exp_ws.iter().sum::<f32>() + 4.0 * (exports.len().saturating_sub(1) as f32);
        let mut all = self.all_models;
        let mut export = None;
        let bar_h = if lp.w >= 140.0 + 12.0 + all_w + 12.0 + exp_total {
            let search_w = (lp.w - all_w - exp_total - 24.0).max(120.0);
            act::text_field(ui, "search", id("notes-search"), ui.at(lp, 0.0, search_w, lp.y, 30.0), &mut q, &tr("Search the notes"));
            act::checkbox(ui, "search", ui.at(lp, search_w + 12.0, all_w, lp.y + 4.0, 22.0), &all_lbl, &mut all);
            let mut x = lp.w - exp_total;
            for ((f, w), &bw) in exports.iter().zip(&exp_ws) {
                if act::button(ui, "export", ui.at(lp, x, bw, lp.y, 30.0), f, ButtonKind::Ghost) {
                    export = Some(*w);
                }
                x += bw + 4.0;
            }
            42.0
        } else {
            let search_w = (lp.w - all_w - 10.0).max(80.0);
            act::text_field(ui, "search", id("notes-search"), ui.at(lp, 0.0, search_w, lp.y, 30.0), &mut q, &tr("Search the notes"));
            act::checkbox(ui, "search", ui.at(lp, lp.w - all_w, all_w, lp.y + 4.0, 22.0), &all_lbl, &mut all);
            let mut x = 0.0;
            for ((f, w), &bw) in exports.iter().zip(&exp_ws) {
                let bw = bw.min((lp.w - x).max(40.0));
                if act::button(ui, "export", ui.at(lp, x, bw, lp.y + 36.0, 28.0), f, ButtonKind::Ghost) {
                    export = Some(*w);
                }
                x += bw + 4.0;
            }
            74.0
        };
        if q != self.query {
            self.query = q;
        }
        self.all_models = all;
        if let Some(f) = export {
            if let Some(s) = self.act(ctx, "export", &obj! { "format" => f }) {
                ctx.notify(modeldive_ui::NoticeKind::Success, s);
            }
        }
        let area = Rect::new(lp.x, lp.y + bar_h, lp.w, (lp.h - bar_h).max(0.0));
        if self.list.is_empty() {
            ui.label(Rect::new(area.x, area.y + 8.0, area.w, 22.0), &tr("No notes yet."), 14.0, Font::Bold, th.ink2);
            ui.paragraph(Rect::new(area.x, area.y + 34.0, area.w.min(480.0), 48.0), &tr("Select a thing in any view, then add a note on it here, or ask the assistant to note it."), 12.5, Font::Regular, th.muted);
            let pinned = tg.get(self.target).map(|(t, k, a)| notes::target_label(t, k, a, true));
            let color = if self.kind == 1 { color_of(notes::COLORS[self.color]) } else if self.kind == 2 { th.critical } else { th.series };
            pinned_note(ui, area.pad(0.0, 92.0, 0.0, 8.0), pinned.as_deref(), &self.text, color);
            return;
        }
        let list = self.list.clone();
        let mut go = None;
        let mut remove = None;
        ui.scroll(id("notes-list"), area, |ui, a| {
            let mut y = a.y;
            for n in &list {
                let h = 46.0 + (n.text.chars().count() as f32 / (a.w / 7.0).max(10.0)).ceil().min(6.0) * 16.0;
                let card = Rect::new(a.x, y, a.w, h);
                ui.card(card);
                let mark = if n.kind == "highlight" { color_of(&n.color) } else if n.kind == "pin" { th.critical } else { th.series };
                ui.canvas.fill_round_rect(ui.at(card, 0.0, 4.0, y + 6.0, h - 12.0), 2.0, mark);
                let head = format!("{} · {} · {}", tr_dyn(&n.kind), n.label_tr(), n.created);
                ui.label(ui.at(card, 14.0, card.w - 150.0, y + 6.0, 18.0), &head, 11.5, Font::Medium, th.ink2);
                ui.paragraph(ui.at(card, 14.0, card.w - 28.0, y + 26.0, h - 30.0), &n.text, 12.5, Font::Regular, th.ink);
                if ui.button(ui.at(card, card.w - 132.0, 58.0, y + 4.0, 24.0), &tr("Show"), ButtonKind::Link) {
                    go = Some(n.clone());
                }
                if ui.button(ui.at(card, card.w - 70.0, 64.0, y + 4.0, 24.0), &tr("Remove"), ButtonKind::Link) {
                    remove = Some(n.id.clone());
                }
                y += h + 8.0;
            }
            y - a.y
        });
        if let Some(id) = remove {
            if let Some(s) = self.act(ctx, "remove", &obj! { "id" => id.as_str() }) {
                ctx.notify(modeldive_ui::NoticeKind::Info, s);
            }
        }
        if let Some(n) = go {
            show(ctx, &n);
        }
    }
}

/// Where a note would hang: the model as slabs, and the note being written pinned to one of them.
fn pinned_note(ui: &mut Ui, r: Rect, target: Option<&str>, text: &str, color: Color) {
    use super::build_parts::{clock, link, slab};
    if r.h < 120.0 || r.w < 220.0 {
        return;
    }
    let t = ui.theme.clone();
    let time = clock(ui);
    let n = 6;
    let w = (r.w * 0.36).min(210.0);
    let step = (r.h / n as f32).min(74.0);
    let top = r.y + (r.h - step * n as f32) / 2.0;
    let stack = ui.at(r, 14.0, w, top, step * n as f32);
    for k in 0..n {
        let on = k == 2;
        let b = Rect::new(stack.x, top + k as f32 * step + step * 0.34, w - 26.0, step * 0.46);
        slab(ui.canvas, b, 20.0, if on { color } else { t.series }, t.surface, if on { 0.85 } else { 0.22 });
    }
    // The note sways a little on its pin.
    let sway = (time * 1.3).sin() * 2.0;
    let nw = r.w - w - 74.0;
    let nh = (step * 2.2).clamp(84.0, 150.0);
    let card = ui.at(r, w + 60.0, nw, top + step * 1.4 + sway, nh);
    let from = if ui.state.rtl { stack.x - 2.0 } else { stack.right() };
    let to = if ui.state.rtl { card.right() } else { card.x };
    link(ui.canvas, super::build_parts::curve((from, top + step * 2.5), (to, card.y + 26.0)), time, color.with_alpha(0.6), color, 1);
    ui.canvas.fill_round_rect(card, 12.0, t.surface.mix(color, if t.dark { 0.24 } else { 0.10 }));
    ui.canvas.stroke_round_rect(card, 12.0, 1.6, color);
    ui.canvas.fill_circle(to, card.y + 26.0, 6.0, color);
    if let Some(s) = target {
        ui.label(ui.at(card, 18.0, card.w - 30.0, card.y + 15.0, 22.0), s, 14.0, Font::Bold, t.ink);
    }
    let inner = ui.at(card, 18.0, card.w - 30.0, card.y + 44.0, card.h - 52.0);
    if text.trim().is_empty() {
        // Nothing written yet: lines where the words will stand.
        for (k, u) in [0.92f32, 0.74, 0.5].iter().enumerate() {
            let y = inner.y + 4.0 + k as f32 * 16.0;
            if y + 6.0 < card.bottom() {
                ui.canvas.fill_round_rect(ui.at(inner, 0.0, inner.w * u, y, 6.0), 3.0, color.with_alpha(0.28));
            }
        }
    } else {
        ui.canvas.push_clip(inner);
        ui.paragraph(inner, text, 13.0, Font::Regular, t.ink);
        ui.canvas.pop_clip();
    }
}

/// Go to where a note's target is shown.
pub fn show(ctx: &mut Ctx, n: &Note) {
    use crate::workspace::Target;
    let num = |s: &str| s.parse::<usize>().ok();
    let back = notes::here();
    let back = if back.is_empty() { "Tensors".to_string() } else { back };
    match n.target.as_str() {
        "tensor" => ctx.open_in("Tensors", Target::new().tensor(&n.key)),
        "layer" => {
            let mut t = Target::new();
            t.layer = num(&n.key);
            ctx.open_in(&back, t)
        }
        "head" => {
            let (l, h) = n.key.split_once('.').unwrap_or((&n.key, ""));
            let mut t = Target::new();
            t.layer = num(l);
            t.head = num(h);
            ctx.open_in("Attention", t)
        }
        "token" => {
            let mut t = Target::new();
            t.token = num(&n.key);
            ctx.open_in(&back, t)
        }
        "frame" => {
            let rec = n.key.rsplit_once('#').map(|x| x.0).unwrap_or(&n.key);
            let mut t = Target::new();
            t.action = Some(("open".into(), obj! { "id" => rec }));
            ctx.open_in("Recordings", t)
        }
        _ => ctx.open_in(&back, Target::new()),
    }
}

thread_local! {
    /// The badge's notes: (notes revision, model, selection) → notes.
    static BADGE: std::cell::RefCell<((u64, String, String), Vec<Note>)> = Default::default();
}

/// Over every view: the notes on what is selected (layer, head, tensor, token, result), as a pill
/// at the bottom trailing corner of the view; a click opens the Notes view.
pub fn badge(ui: &mut Ui, ctx: &mut Ctx, r: Rect, view: &str) {
    if view == notes::NOTES_VIEW || ctx.model.is_none() {
        return;
    }
    let model = model_of(ctx);
    let ws = &ctx.ws;
    let sel = format!("{:?}{:?}{:?}{:?}{:?}", ws.tensor, ws.layer, ws.head, ws.token, ws.last_result);
    let key = (notes::rev(), model.clone(), sel);
    let list = BADGE.with(|b| {
        let mut b = b.borrow_mut();
        if b.0 != key {
            *b = (key, notes::for_workspace(&model, ws));
        }
        b.1.clone()
    });
    let Some(first) = list.first() else { return };
    let th = ui.theme.clone();
    let text = if list.len() == 1 { format!("✎ {}: {}", first.label_tr(), short(if first.text.is_empty() { &first.kind } else { &first.text }, 60)) } else { trf("✎ {} notes here · {}", &[&list.len(), &short(&first.text, 40)]) };
    let w = (ui.text_width(&text, 11.5, Font::Medium) + 24.0).min(r.w * 0.6);
    let pr = ui.at(r, r.w - w - 8.0, w, r.bottom() - 34.0, 26.0);
    let hover = ui.hover(pr);
    let mark = if first.kind == "highlight" { color_of(&first.color) } else { th.series };
    ui.canvas.fill_round_rect(pr, 13.0, if hover { th.wash } else { th.surface });
    ui.canvas.stroke_round_rect(pr, 13.0, 1.5, mark);
    ui.label_center(pr, &text, 11.5, Font::Medium, th.ink);
    if hover {
        ui.set_cursor(modeldive_ui::Cursor::Hand);
    }
    if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, &text, false) {
        ctx.open_in(notes::NOTES_VIEW, crate::workspace::Target::new());
    }
}
