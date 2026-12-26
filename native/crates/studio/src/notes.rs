//! Sessions and annotations (ROADMAP E27).
//!
//! **Annotations** are notes, highlights and pins the user attaches to one thing of a model: a
//! tensor, a layer, a head, a token, a frame of a recording or a stored result. They are kept in
//! `<settings>/annotations.json` (one list for every model, each note naming its model), shown
//! wherever that thing is selected (the badge over the view, `views::notes::badge`), searchable,
//! and exported as Markdown, JSON or HTML, into the Trust report and as a model-card section.
//!
//! **Session files** are the whole working session under a name: the open model, the comparison
//! model, the extra models running beside it (`sessions.rs`), the view showing, the shared
//! selection and input (`Workspace`) with its clock, the assistant panel, and links to the
//! recordings and notes of that model. Kept in `<settings>/session_files/<name>.json`; restoring
//! one opens the models and puts the view and the selection back (`views::notes`).

use crate::workspace::Workspace;
use modeldive_core::{obj, Json};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// What a note is attached to.
pub const TARGETS: [&str; 6] = ["tensor", "layer", "head", "token", "frame", "result"];
/// How a note shows: a note (text), a highlight (a coloured mark) or a pin (kept at the top).
pub const KINDS: [&str; 3] = ["note", "highlight", "pin"];
/// Highlight colours.
pub const COLORS: [&str; 5] = ["yellow", "green", "blue", "red", "purple"];

#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub id: String,
    /// The model's path as it was opened.
    pub model: String,
    /// One of [`TARGETS`].
    pub target: String,
    /// What within the target: the tensor name, "12" for a layer, "12.3" for head 3 of layer 12,
    /// "5" for a token position, "<recording id>#<frame>" for a frame, "<kind>/<id>" for a result.
    pub key: String,
    /// One of [`KINDS`].
    pub kind: String,
    pub text: String,
    /// One of [`COLORS`] for highlights (empty otherwise).
    pub color: String,
    /// Extra words about the target when it was made (the token's text, the recording's title).
    pub about: String,
    pub created: String,
}

impl Note {
    pub fn to_json(&self) -> Json {
        obj! {
            "id" => self.id.as_str(), "model" => self.model.as_str(), "target" => self.target.as_str(), "key" => self.key.as_str(),
            "kind" => self.kind.as_str(), "text" => self.text.as_str(), "color" => self.color.as_str(), "about" => self.about.as_str(),
            "created" => self.created.as_str(), "label" => self.label(),
        }
    }

    pub fn from_json(j: &Json) -> Option<Note> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let n = Note { id: s("id"), model: s("model"), target: s("target"), key: s("key"), kind: s("kind"), text: s("text"), color: s("color"), about: s("about"), created: s("created") };
        (!n.id.is_empty() && TARGETS.contains(&n.target.as_str())).then_some(n)
    }

    /// The target in words (English; `label_tr` for the interface).
    pub fn label(&self) -> String {
        target_label(&self.target, &self.key, &self.about, false)
    }

    pub fn label_tr(&self) -> String {
        target_label(&self.target, &self.key, &self.about, true)
    }
}

/// "Layer 12", "Head 3 of layer 12", "Tensor blk.0.attn_q.weight"…
pub fn target_label(target: &str, key: &str, about: &str, translate: bool) -> String {
    use crate::lang::trf;
    let f = |en: &'static str, vals: &[&dyn std::fmt::Display]| -> String {
        if translate {
            trf(en, vals)
        } else {
            let mut out = en.to_string();
            for v in vals {
                out = out.replacen("{}", &v.to_string(), 1);
            }
            out
        }
    };
    let base = match target {
        "tensor" => f("Tensor {}", &[&key]),
        "layer" => f("Layer {}", &[&key]),
        "head" => match key.split_once('.') {
            Some((l, h)) => f("Head {} of layer {}", &[&h, &l]),
            None => f("Head {}", &[&key]),
        },
        "token" => f("Token {}", &[&key]),
        "frame" => match key.rsplit_once('#') {
            Some((r, i)) => f("Frame {} of recording {}", &[&i, &r]),
            None => f("Recording {}", &[&key]),
        },
        "result" => f("Result {}", &[&key]),
        _ => key.to_string(),
    };
    if about.is_empty() {
        base
    } else {
        format!("{base} · {about}")
    }
}

/// Where the notes are kept.
pub fn path() -> PathBuf {
    crate::settings::dir().join("annotations.json")
}

/// Notes are read and written by the window, the API and the CLI; one at a time in a process.
static LOCK: Mutex<()> = Mutex::new(());

/// The file as this version understands it: a list whose every note is one.
fn whole(j: &Json) -> bool {
    j.get("notes").and_then(Json::as_array).is_some_and(|a| a.iter().all(|n| Note::from_json(n).is_some()))
}

fn notes_in(j: &Json) -> Vec<Note> {
    j.get("notes").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Note::from_json).collect()
}

/// To read only: whatever notes can be read (a damaged file is left as it is).
fn load_from(p: &Path) -> Vec<Note> {
    crate::util::read_kept(p, |_| true).ok().flatten().map(|j| notes_in(&j)).unwrap_or_default()
}

/// To change and save: a file that is damaged, or holds a note this version does not know, is
/// copied aside first. An error means it could not be, and nothing may be saved over it.
fn load_to_change(p: &Path) -> Result<Vec<Note>, String> {
    if crate::util::read_kept(p, whole).is_err() {
        crate::util::keep_damaged(p)?;
    }
    Ok(load_from(p))
}

fn save_to(p: &Path, notes: &[Note]) -> Result<(), String> {
    let j = obj! { "version" => 1, "notes" => Json::Array(notes.iter().map(Note::to_json).collect()) };
    modeldive_core::map::atomic_write(p, j.to_pretty().as_bytes()).map_err(|e| e.to_string())
}

/// Every note of every model.
pub fn all() -> Vec<Note> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    load_from(&path())
}

/// Merge imported notes non-destructively (skipping duplicates by `id` or identical content).
/// Preserves text-less highlights. Returns the number of newly added notes.
pub fn import_notes(incoming: &[Note]) -> Result<usize, String> {
    if incoming.is_empty() {
        return Ok(0);
    }
    let mut added = 0usize;
    change(|notes| {
        for n in incoming {
            let kind = if n.kind.trim().is_empty() { "note" } else { n.kind.trim() };
            if !TARGETS.contains(&n.target.as_str()) || n.key.trim().is_empty() {
                continue;
            }
            if kind != "highlight" && n.text.trim().is_empty() {
                continue;
            }
            let dup = notes.iter().any(|e| {
                (!n.id.is_empty() && e.id == n.id)
                    || (e.model == n.model
                        && e.target == n.target
                        && e.key == n.key
                        && e.kind == kind
                        && e.text == n.text
                        && e.color == n.color)
            });
            if !dup {
                let mut copy = n.clone();
                copy.kind = kind.to_string();
                if copy.kind == "highlight" && copy.color.is_empty() {
                    copy.color = "yellow".into();
                }
                if copy.id.is_empty() {
                    copy.id = format!(
                        "imp-{}-{:x}",
                        notes.len() + 1,
                        modeldive_ui::id(&format!("{}:{}:{}:{}", copy.model, copy.key, copy.kind, copy.text)) & 0xffff_ffff
                    );
                }
                notes.push(copy);
                added += 1;
            }
        }
        Ok(String::new())
    })?;
    Ok(added)
}

/// Bumped on every change, so views showing notes re-read them.
static REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn rev() -> u64 {
    REV.load(std::sync::atomic::Ordering::Relaxed)
}

fn change(f: impl FnOnce(&mut Vec<Note>) -> Result<String, String>) -> Result<String, String> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    change_in(&path(), f)
}

fn change_in(p: &Path, f: impl FnOnce(&mut Vec<Note>) -> Result<String, String>) -> Result<String, String> {
    let _other = crate::util::lock_file(p, std::time::Duration::from_secs(5))?;
    let mut notes = load_to_change(p)?;
    let r = f(&mut notes)?;
    save_to(p, &notes)?;
    REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::catalog::events::bump();
    Ok(r)
}

fn generic_model_filename(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "model.safetensors"
            | "pytorch_model.bin"
            | "model.bin"
            | "model.onnx"
            | "model.pt"
            | "model.pth"
            | "model.ckpt"
            | "weights.safetensors"
            | "weights.bin"
            | "weights.pt"
            | "adapter_model.safetensors"
            | "adapter_model.bin"
            | "tf_model.h5"
            | "flax_model.msgpack"
            | "model.safetensors.index.json"
            | "pytorch_model.bin.index.json"
            | "config.json"
    ) || low.starts_with("model-00")
        || low.starts_with("pytorch_model-00")
        || low.starts_with("consolidated.")
}

/// Is this note about this model? The same path, or the same file name (a model moved, or named
/// by the CLI from another folder), excluding generic weight filenames shared by unrelated models.
pub fn same_model(note: &str, model: &str) -> bool {
    let nt = note.trim_end_matches(['/', '\\']);
    let mt = model.trim_end_matches(['/', '\\']);
    if nt == mt {
        return true;
    }
    let name = |s: &str| Path::new(s).file_name().map(|n| n.to_string_lossy().to_string());
    if mt.is_empty() {
        return false;
    }
    match (name(nt), name(mt)) {
        (Some(a), Some(b)) if a == b => !generic_model_filename(&a),
        _ => false,
    }
}

/// Check a target and normalise its key ("L12" → "12", "12/3" → "12.3").
pub fn check_target(target: &str, key: &str) -> Result<String, String> {
    let key = key.trim();
    if !TARGETS.contains(&target) {
        return Err(format!("unknown target {target:?}: one of {}", TARGETS.join(", ")));
    }
    if key.is_empty() {
        return Err("the target needs a key (tensor name, layer, layer.head, token, recording#frame or kind/id)".into());
    }
    let num = |s: &str| s.trim().trim_start_matches(['L', 'l', 'H', 'h']).parse::<usize>().ok();
    Ok(match target {
        "layer" | "token" => num(key).ok_or_else(|| format!("{target} must be a number, not {key:?}"))?.to_string(),
        "head" => {
            let (l, h) = key.split_once(['.', '/', ':']).ok_or_else(|| format!("a head is layer.head (e.g. 12.3), not {key:?}"))?;
            format!("{}.{}", num(l).ok_or("bad layer")?, num(h).ok_or("bad head")?)
        }
        _ => key.to_string(),
    })
}

/// Add a note. Returns it.
#[allow(clippy::too_many_arguments)]
pub fn add(model: &str, target: &str, key: &str, kind: &str, text: &str, color: &str, about: &str) -> Result<Note, String> {
    let key = check_target(target, key)?;
    let kind = if kind.is_empty() { "note" } else { kind };
    if !KINDS.contains(&kind) {
        return Err(format!("unknown kind {kind:?}: one of {}", KINDS.join(", ")));
    }
    let color = if kind == "highlight" && color.is_empty() { "yellow" } else { color };
    if !color.is_empty() && !COLORS.contains(&color) {
        return Err(format!("unknown colour {color:?}: one of {}", COLORS.join(", ")));
    }
    if kind != "highlight" && text.trim().is_empty() {
        return Err("a note or pin needs some text".into());
    }
    let mut made = None;
    change(|notes| {
        let next = notes.iter().filter_map(|n| n.id.trim_start_matches('n').parse::<u64>().ok()).max().unwrap_or(0) + 1;
        let n = Note { id: format!("n{next}"), model: model.to_string(), target: target.to_string(), key, kind: kind.to_string(), text: text.trim().to_string(), color: color.to_string(), about: about.to_string(), created: crate::trust::today() };
        made = Some(n.clone());
        notes.push(n);
        Ok(String::new())
    })?;
    made.ok_or_else(|| "not added".into())
}

/// Change a note's text, kind or colour (None leaves it).
pub fn edit(id: &str, text: Option<&str>, kind: Option<&str>, color: Option<&str>) -> Result<Note, String> {
    if let Some(k) = kind.filter(|k| !KINDS.contains(k)) {
        return Err(format!("unknown kind {k:?}"));
    }
    if let Some(c) = color.filter(|c| !c.is_empty() && !COLORS.contains(c)) {
        return Err(format!("unknown colour {c:?}"));
    }
    let mut out = None;
    change(|notes| {
        let n = notes.iter_mut().find(|n| n.id == id).ok_or_else(|| format!("no note {id}"))?;
        if let Some(t) = text {
            n.text = t.trim().to_string();
        }
        if let Some(k) = kind {
            n.kind = k.to_string();
        }
        if let Some(c) = color {
            n.color = c.to_string();
        }
        out = Some(n.clone());
        Ok(String::new())
    })?;
    out.ok_or_else(|| "not changed".into())
}

/// Remove a note (the user asked to; it is not kept anywhere else).
pub fn remove(id: &str) -> Result<String, String> {
    change(|notes| {
        let before = notes.len();
        notes.retain(|n| n.id != id);
        if notes.len() == before {
            return Err(format!("no note {id}"));
        }
        Ok(format!("removed {id}"))
    })
}

/// The notes of a model (all models when `model` is empty), pins first, then oldest first.
pub fn for_model(model: &str) -> Vec<Note> {
    let mut v: Vec<Note> = all().into_iter().filter(|n| model.is_empty() || same_model(&n.model, model)).collect();
    v.sort_by_key(|n| (n.kind != "pin", n.id.trim_start_matches('n').parse::<u64>().unwrap_or(0)));
    v
}

/// The notes on one target of a model.
pub fn for_target(model: &str, target: &str, key: &str) -> Vec<Note> {
    let key = check_target(target, key).unwrap_or_else(|_| key.to_string());
    for_model(model).into_iter().filter(|n| n.target == target && n.key == key).collect()
}

/// The notes on what the workspace has selected: its tensor, layer, head (of its layer), token,
/// and last result. A frame note shows on the recording's own page and in the Notes view.
pub fn for_workspace(model: &str, ws: &Workspace) -> Vec<Note> {
    let mut want: Vec<(&str, String)> = Vec::new();
    if let Some(t) = &ws.tensor {
        want.push(("tensor", t.clone()));
    }
    if let Some(l) = ws.layer {
        want.push(("layer", l.to_string()));
        if let Some(h) = ws.head {
            want.push(("head", format!("{l}.{h}")));
        }
    }
    if let Some(t) = ws.token {
        want.push(("token", t.to_string()));
    }
    if let Some((k, id)) = &ws.last_result {
        want.push(("result", format!("{k}/{id}")));
    }
    if want.is_empty() {
        return Vec::new();
    }
    for_model(model).into_iter().filter(|n| want.iter().any(|(t, k)| n.target == *t && &n.key == k)).collect()
}

/// The notes of one recording (its frames).
pub fn for_recording(rec: &str) -> Vec<Note> {
    let pre = format!("{rec}#");
    for_model("").into_iter().filter(|n| n.target == "frame" && (n.key == rec || n.key.starts_with(&pre))).collect()
}

/// Notes whose text, target, key, kind or model contain every word of `query` (any case).
pub fn search(model: &str, query: &str) -> Vec<Note> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    for_model(model)
        .into_iter()
        .filter(|n| {
            let hay = format!("{} {} {} {} {} {} {}", n.text, n.label(), n.label_tr(), n.key, n.kind, n.about, n.model).to_lowercase();
            words.iter().all(|w| hay.contains(w))
        })
        .collect()
}

fn model_name(model: &str) -> String {
    Path::new(model.trim_end_matches(['/', '\\'])).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| model.to_string())
}

/// The notes as a Markdown section, for a model card ("## Annotations").
pub fn markdown(model: &str, notes: &[Note]) -> String {
    let mut s = format!("## {}\n\n", crate::lang::tr("Annotations"));
    if !model.is_empty() {
        s.push_str(&format!("{}: `{}`\n\n", crate::lang::tr("Model"), model_name(model)));
    }
    if notes.is_empty() {
        s.push_str(&crate::lang::tr("No notes yet."));
        s.push('\n');
        return s;
    }
    s.push_str(&format!("| {} | {} | {} | {} |\n|---|---|---|---|\n", crate::lang::tr("Where"), crate::lang::tr("Kind"), crate::lang::tr("Note"), crate::lang::tr("Date")));
    for n in notes {
        let cell = |t: &str| t.replace('|', "\\|").replace('\n', "<br>");
        let kind = if n.color.is_empty() { crate::lang::tr_dyn(&n.kind) } else { format!("{} ({})", crate::lang::tr_dyn(&n.kind), crate::lang::tr_dyn(&n.color)) };
        s.push_str(&format!("| {} | {} | {} | {} |\n", cell(&n.label_tr()), cell(&kind), cell(&n.text), n.created));
    }
    s
}

/// The notes as a section of the Trust report (HTML, inside its `<main>`).
pub fn html_section(notes: &[Note]) -> String {
    use crate::trust::report::esc;
    let mut h = format!("<h2>{}</h2><div class=\"card\">", esc(&crate::lang::tr("Annotations")));
    if notes.is_empty() {
        h.push_str(&format!("<p class=\"note\">{}</p></div>", esc(&crate::lang::tr("No notes yet."))));
        return h;
    }
    h.push_str(&format!("<table><tr><th>{}</th><th>{}</th><th>{}</th><th>{}</th></tr>", esc(&crate::lang::tr("Where")), esc(&crate::lang::tr("Kind")), esc(&crate::lang::tr("Note")), esc(&crate::lang::tr("Date"))));
    for n in notes {
        let mark = match n.color.as_str() {
            "yellow" => "#e0b000",
            "green" => "#1f9a5a",
            "blue" => "#2f6fd6",
            "red" => "#c2372d",
            "purple" => "#8a4fd0",
            _ => "",
        };
        let kind = if mark.is_empty() { esc(&crate::lang::tr_dyn(&n.kind)) } else { format!("<span class=\"pill\" style=\"color:{mark}\">{}</span>", esc(&crate::lang::tr_dyn(&n.kind))) };
        h.push_str(&format!("<tr><td class=\"mono\">{}</td><td>{kind}</td><td>{}</td><td class=\"note\">{}</td></tr>", esc(&n.label_tr()), esc(&n.text).replace('\n', "<br>"), esc(&n.created)));
    }
    h.push_str("</table></div>");
    h
}

/// Where exports go.
pub fn export_dir() -> PathBuf {
    crate::settings::dir().join("exports")
}

/// Write a model's notes as `markdown`, `json` or `html` (to `out`, or the exports folder).
pub fn export(model: &str, format: &str, out: Option<&Path>) -> Result<PathBuf, String> {
    let notes = for_model(model);
    let (ext, body) = match format {
        "" | "md" | "markdown" => ("md", markdown(model, &notes)),
        "json" => ("json", obj! { "model" => model, "notes" => Json::Array(notes.iter().map(Note::to_json).collect()) }.to_pretty()),
        "html" => {
            let lang = crate::lang::language();
            let dir = if lang.rtl { "rtl" } else { "ltr" };
            const CSS: &str = ":root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--ink:#16181d;--muted:#6b7280;--border:#d9dde3}@media(prefers-color-scheme:dark){:root{--bg:#121418;--card:#1b1e24;--ink:#eceef2;--muted:#8a909c;--border:#323742}}body{margin:0 auto;max-width:920px;padding:24px 16px;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,\"Segoe UI\",system-ui,sans-serif}h2{margin:0 0 12px}.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 16px}table{width:100%;border-collapse:collapse}th,td{text-align:start;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}tr:last-child td{border-bottom:0}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}.note{color:var(--muted);font-size:12.5px}.pill{font-weight:600}";
            ("html", format!("<!doctype html><html lang=\"{}\" dir=\"{dir}\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{}</title><style>{CSS}</style></head><body>{}</body></html>", lang.code, crate::trust::report::esc(&model_name(model)), html_section(&notes)))
        }
        f => return Err(format!("unknown format {f:?}: markdown, json or html")),
    };
    let p = match out {
        Some(p) => p.to_path_buf(),
        None => export_dir().join(format!("{}-annotations.{ext}", slug(&model_name(model)))),
    };
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&p, body).map_err(|e| e.to_string())?;
    Ok(p)
}

/// A file name from a name: letters, digits, `-` and `_` (other characters become `-`).
pub fn slug(name: &str) -> String {
    let s: String = name.trim().chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "session".into()
    } else {
        s.chars().take(80).collect()
    }
}

// ---- session files -------------------------------------------------------------------------

/// Where session files are kept.
pub fn sessions_dir() -> PathBuf {
    crate::settings::dir().join("session_files")
}

/// A working session as saved.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionFile {
    pub name: String,
    pub saved: String,
    pub model: Option<String>,
    pub other: Option<String>,
    /// Extra models running beside the open one (the Models view, `sessions.rs`).
    pub extra: Vec<String>,
    pub view: String,
    pub workspace: Json,
    pub assistant_open: bool,
    /// Recordings of this model when it was saved (ids).
    pub recordings: Vec<String>,
    /// Notes of this model when it was saved (ids; the notes themselves stay in annotations.json).
    pub notes: Vec<String>,
}

impl SessionFile {
    pub fn to_json(&self) -> Json {
        let opt = |v: &Option<String>| v.clone().map(Json::from).unwrap_or(Json::Null);
        let list = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        obj! {
            "version" => 1, "name" => self.name.as_str(), "saved" => self.saved.as_str(), "model" => opt(&self.model), "other" => opt(&self.other),
            "extra" => list(&self.extra), "view" => self.view.as_str(), "workspace" => self.workspace.clone(),
            "panels" => obj! { "assistant" => self.assistant_open }, "recordings" => list(&self.recordings), "notes" => list(&self.notes),
        }
    }

    pub fn from_json(j: &Json) -> SessionFile {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let list = |k: &str| j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(String::from).collect();
        SessionFile {
            name: s("name").unwrap_or_default(),
            saved: s("saved").unwrap_or_default(),
            model: s("model"),
            other: s("other"),
            extra: list("extra"),
            view: s("view").unwrap_or_default(),
            workspace: j.get("workspace").cloned().unwrap_or(Json::Null),
            assistant_open: j.get("panels").and_then(|p| p.get("assistant")).and_then(Json::as_bool).unwrap_or(false),
            recordings: list("recordings"),
            notes: list("notes"),
        }
    }

    /// The workspace with its clock (Workspace::from_json leaves the clock out).
    pub fn workspace(&self) -> Workspace {
        let mut ws = Workspace::from_json(&self.workspace);
        if let Some(c) = self.workspace.get("clock") {
            let n = |k: &str| c.get(k).and_then(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize);
            ws.clock = crate::workspace::Clock { token: n("token"), step: n("step"), source: c.get("source").and_then(Json::as_str).unwrap_or("session").to_string(), rev: 1, live: false };
        }
        if let Some(r) = self.workspace.get("last_result").and_then(Json::as_str).and_then(|s| s.split_once('/')) {
            ws.last_result = Some((r.0.to_string(), r.1.to_string()));
        }
        ws
    }
}

/// The workspace as a session file keeps it (with its last result).
pub fn workspace_json(ws: &Workspace) -> Json {
    let mut j = ws.to_json();
    if let Some((k, id)) = &ws.last_result {
        j.insert("last_result", format!("{k}/{id}"));
    }
    j
}

pub fn session_path(name: &str) -> PathBuf {
    sessions_dir().join(format!("{}.json", slug(name)))
}

/// A model reference as a session file keeps it: an existing local path made absolute and
/// canonical against `base` (the working directory at save time), anything else (a hub or
/// Ollama reference, a path that is already gone) unchanged.
pub fn absolute_model_path(p: &str, base: &Path) -> String {
    if p.is_empty() || p.contains("://") {
        return p.to_string();
    }
    let path = Path::new(p);
    let full = if path.is_absolute() { path.to_path_buf() } else { base.join(path) };
    match std::fs::canonicalize(&full) {
        Ok(c) => c.display().to_string(),
        Err(_) => p.to_string(),
    }
}

/// Where a saved model reference points now. A path that still exists is used as is; a missing
/// absolute or relative path is looked for by file name among `candidates` (recent files, the
/// session file's folder); a reference that is not a local path (no file name, a URL) is kept.
/// Err says what is gone, for the restore notice.
pub fn locate_model(p: &str, candidates: &[PathBuf]) -> Result<String, String> {
    if p.is_empty() || p.contains("://") || Path::new(p).exists() {
        return Ok(p.to_string());
    }
    let looks_local = Path::new(p).is_absolute() || p.starts_with('.') || p.contains(std::path::MAIN_SEPARATOR) || p.contains('/');
    if !looks_local {
        return Ok(p.to_string());
    }
    let Some(file) = Path::new(p).file_name() else { return Err(crate::lang::trf("{} is no longer there; skipped", &[&p])) };
    for c in candidates {
        let hit = if c.is_dir() { c.join(file) } else { c.clone() };
        if hit.file_name() == Some(file) && hit.exists() {
            return Ok(std::fs::canonicalize(&hit).unwrap_or(hit).display().to_string());
        }
    }
    Err(crate::lang::trf("{} is no longer there; skipped", &[&p]))
}

/// Save a session under its name (replacing a session of the same name). Local model paths
/// are stored absolute, so the session restores from any working directory.
pub fn save_session(s: &SessionFile) -> Result<PathBuf, String> {
    let base = std::env::current_dir().unwrap_or_default();
    let mut s = s.clone();
    s.model = s.model.map(|m| absolute_model_path(&m, &base));
    s.other = s.other.map(|m| absolute_model_path(&m, &base));
    s.extra = s.extra.iter().map(|m| absolute_model_path(m, &base)).collect();
    let s = &s;
    let p = session_path(&s.name);
    modeldive_core::map::atomic_write(&p, s.to_json().to_pretty().as_bytes()).map_err(|e| e.to_string())?;
    crate::catalog::events::bump();
    Ok(p)
}

/// A session by name, or from a file path.
pub fn load_session(name_or_path: &str) -> Result<SessionFile, String> {
    let direct = Path::new(name_or_path);
    let p = if name_or_path.ends_with(".json") && direct.exists() { direct.to_path_buf() } else { session_path(name_or_path) };
    let t = std::fs::read_to_string(&p).map_err(|_| format!("no session {name_or_path:?}"))?;
    let j = Json::parse(&t).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut s = SessionFile::from_json(&j);
    if s.name.is_empty() {
        s.name = p.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    }
    Ok(s)
}

/// Every saved session, newest first.
pub fn list_sessions() -> Vec<SessionFile> {
    let mut v: Vec<(std::time::SystemTime, SessionFile)> = std::fs::read_dir(sessions_dir())
        .map(|d| {
            d.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .filter_map(|e| {
                    let when = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                    load_session(&e.path().display().to_string()).ok().map(|s| (when, s))
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    v.into_iter().map(|x| x.1).collect()
}

// ---- the shell's side ----------------------------------------------------------------------

/// The view the user is working in (the shell sets it every frame; the Notes view itself is not
/// recorded, so saving from it keeps the view the user came from).
static HERE: Mutex<String> = Mutex::new(String::new());

pub fn set_here(view: &str) {
    if view != NOTES_VIEW && !view.is_empty() {
        if let Ok(mut h) = HERE.lock() {
            if *h != view {
                *h = view.to_string();
            }
        }
    }
}

pub fn here() -> String {
    HERE.lock().map(|h| h.clone()).unwrap_or_default()
}

/// The Notes view's name (English).
pub const NOTES_VIEW: &str = "Annotations";

/// A restore waiting for its model to open: (model path, view, workspace).
static AFTER_OPEN: Mutex<Option<(String, String, Workspace)>> = Mutex::new(None);

pub fn set_after_open(model: &str, view: &str, ws: Workspace) {
    if let Ok(mut a) = AFTER_OPEN.lock() {
        *a = Some((model.to_string(), view.to_string(), ws));
    }
}

/// Called by the shell when a model has opened: the view and workspace of a restored session, if
/// it was for this model.
pub fn take_after_open(model: &Path) -> Option<(String, Workspace)> {
    let mut a = AFTER_OPEN.lock().ok()?;
    let m = model.display().to_string();
    if a.as_ref().is_some_and(|(p, _, _)| *p == m || same_model(p, &m)) {
        return a.take().map(|(_, v, w)| (v, w));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_dir(f: impl FnOnce()) {
        static ONE: Mutex<()> = Mutex::new(());
        // The unit-test settings folder is per process (`settings::test_dir`); the two tests
        // here share annotations.json, so they take turns.
        let _g = ONE.lock();
        f();
    }

    #[test]
    fn a_damaged_notes_file_is_kept_and_never_lost() {
        let dir = std::env::temp_dir().join(format!("modeldive-notes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("annotations.json");
        let note = |id: &str| Note { id: id.into(), model: "/m".into(), target: "layer".into(), key: "1".into(), kind: "note".into(), text: "t".into(), color: String::new(), about: String::new(), created: String::new() };
        let kept = || std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".bad-")).map(|e| std::fs::read_to_string(e.path()).unwrap()).collect::<Vec<_>>();
        let add = |id: &'static str| change_in(&p, |n| { n.push(note(id)); Ok(String::new()) });
        add("n1").unwrap();
        assert!(kept().is_empty());
        // Cut off in the middle.
        std::fs::write(&p, r#"{"version":1,"notes":[{"id":"n1","#).unwrap();
        assert!(load_from(&p).is_empty());
        add("n2").unwrap();
        assert_eq!((load_from(&p).len(), kept().len()), (1, 1));
        assert!(kept()[0].ends_with(r#"{"id":"n1","#));
        // A note of a newer version is kept aside too, and the others stay.
        let mut j = obj! { "notes" => Json::Array(vec![note("n3").to_json(), obj! { "id" => "n4", "target" => "planet" }]) };
        std::fs::write(&p, j.to_compact()).unwrap();
        add("n5").unwrap();
        assert_eq!((load_from(&p).len(), kept().len()), (2, 2));
        // Where no copy can be made, nothing is written.
        j.insert("notes", 3);
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        assert!(add("n6").is_err() && p.is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn targets_normalise() {
        assert_eq!(check_target("layer", "L12").unwrap(), "12");
        assert_eq!(check_target("head", "12/3").unwrap(), "12.3");
        assert!(check_target("head", "12").is_err());
        assert!(check_target("planet", "x").is_err());
        assert_eq!(target_label("head", "12.3", "", false), "Head 3 of layer 12");
        assert_eq!(target_label("frame", "r7#4", "Train", false), "Frame 4 of recording r7 · Train");
    }

    #[test]
    fn notes_add_find_search_export_remove() {
        with_dir(|| {
            let m = "/models/tiny.gguf";
            let a = add(m, "layer", "3", "note", "Induction heads start here", "", "").unwrap();
            let b = add(m, "head", "3.1", "highlight", "", "", "").unwrap();
            let c = add("/other/x.gguf", "tensor", "w", "pin", "other model", "", "").unwrap();
            assert_eq!(b.color, "yellow");
            assert!(add(m, "layer", "3", "note", "  ", "", "").is_err());
            let ws = Workspace { layer: Some(3), head: Some(1), ..Default::default() };
            let ids: Vec<String> = for_workspace(m, &ws).into_iter().map(|n| n.id).collect();
            assert!(ids.contains(&a.id) && ids.contains(&b.id) && !ids.contains(&c.id));
            assert_eq!(search(m, "INDUCTION here").len(), 1);
            assert_eq!(search("", "other").len(), 1);
            assert!(same_model("/a/b/tiny.gguf", "/c/tiny.gguf"));
            let e = edit(&a.id, Some("changed"), Some("pin"), None).unwrap();
            assert_eq!((e.text.as_str(), e.kind.as_str()), ("changed", "pin"));
            assert_eq!(for_model(m)[0].id, a.id, "pins first");
            let md = markdown(m, &for_model(m));
            assert!(md.contains("changed") && md.contains("Head 1 of layer 3"), "{md}");
            let p = export(m, "json", None).unwrap();
            assert!(std::fs::read_to_string(p).unwrap().contains("\"changed\""));
            assert!(html_section(&for_model(m)).contains("<table>"));
            remove(&a.id).unwrap();
            assert!(remove(&a.id).is_err());
            remove(&b.id).unwrap();
            remove(&c.id).unwrap();
        });
    }

    #[test]
    fn session_round_trip() {
        with_dir(|| {
            let mut ws = Workspace { layer: Some(5), tensor: Some("blk.5.attn_q.weight".into()), last_result: Some(("bench".into(), "r9".into())), ..Default::default() };
            ws.set_prompt("hello");
            ws.tick("live", Some(7), None, true);
            let s = SessionFile { name: "My study / 1".into(), saved: "2026-11-25".into(), model: Some("/m/a.gguf".into()), other: Some("/m/b.gguf".into()), extra: vec!["/m/c.gguf".into()], view: "Attention".into(), workspace: workspace_json(&ws), assistant_open: true, recordings: vec!["r1".into()], notes: vec!["n1".into()] };
            let p = save_session(&s).unwrap();
            assert!(p.ends_with("My-study---1.json"), "{}", p.display());
            let back = load_session("My study / 1").unwrap();
            assert_eq!(back, s);
            let w = back.workspace();
            assert_eq!((w.layer, w.clock.token, w.clock.live, w.prompt.as_str()), (Some(5), Some(7), false, "hello"));
            assert_eq!(w.last_result, Some(("bench".into(), "r9".into())));
            assert!(list_sessions().iter().any(|x| x.name == "My study / 1"));
            set_after_open("/m/a.gguf", "Attention", w);
            assert!(take_after_open(Path::new("/elsewhere/b.gguf")).is_none());
            assert_eq!(take_after_open(Path::new("/m/a.gguf")).map(|x| x.0), Some("Attention".into()));
        });
    }

    #[test]
    fn import_preserves_textless_highlights() {
        with_dir(|| {
            let hl = Note {
                id: "hl-test-1".into(),
                model: "/models/hl.gguf".into(),
                target: "head".into(),
                key: "4.2".into(),
                kind: "highlight".into(),
                text: String::new(),
                color: "blue".into(),
                about: String::new(),
                created: "2026-12-07".into(),
            };
            let added = import_notes(std::slice::from_ref(&hl)).unwrap();
            assert_eq!(added, 1);
            assert!(for_model("/models/hl.gguf").iter().any(|n| n.id == "hl-test-1" && n.kind == "highlight" && n.color == "blue"));
            // Second import deduplicates cleanly.
            assert_eq!(import_notes(&[hl]).unwrap(), 0);
            let _ = remove("hl-test-1");
        });
    }
}
