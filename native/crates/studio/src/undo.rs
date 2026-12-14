//! Unified application-wide and view-level Undo / Redo manager with JSON persistence.
//!
//! Captures both:
//! 1. **App / Workspace changes** (layout Simple↔Advanced, theme, hover explanations, learning
//!    guides, sidebar focus, split-pane companion, language, onboarding customisation, and shared
//!    workspace selection/prompt) — persisted to `<settings_dir>/history.json` across restarts.
//! 2. **View-local edits** (`Data Prep` recipe steps, `Node Pipeline` graph edits, `Architecture
//!    Designer` block edits, `Weight Editor` recipe edits, 3-D scene selection/visibility edits) —
//!    unified chronologically so `⌘Z` / `⇧⌘Z` and the Topbar Undo/Redo controls always revert the
//!    exact most-recent change.

use std::collections::HashMap;
use std::time::Instant;

use modeldive_core::{obj, Json};

use crate::lang::{tr, tr_dyn, tr_s, trf};
use crate::settings::{Experience, Settings, UserGoal, WorkspaceModule};
use crate::shell::sidebar::{display_name, FocusMode};
use crate::workspace::Workspace;

/// Maximum undo / redo entries kept in memory and persisted to disk.
pub const MAX_UNDO: usize = 80;

/// Serializable subset of `Workspace` representing user-editable selections (excludes ephemeral clock ticks).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WorkspaceSnap {
    pub layer: Option<usize>,
    pub head: Option<usize>,
    pub unit: Option<usize>,
    pub token: Option<usize>,
    pub tensor: Option<String>,
    pub prompt: String,
    pub file: Option<String>,
    pub dataset: Option<String>,
    pub row: Option<usize>,
}

impl WorkspaceSnap {
    pub fn from_ws(ws: &Workspace) -> Self {
        Self {
            layer: ws.layer,
            head: ws.head,
            unit: ws.unit,
            token: ws.token,
            tensor: ws.tensor.clone(),
            prompt: ws.prompt.clone(),
            file: ws.file.clone(),
            dataset: ws.dataset.clone(),
            row: ws.row,
        }
    }

    pub fn apply_to(&self, ws: &mut Workspace) {
        ws.layer = self.layer;
        ws.head = self.head;
        ws.unit = self.unit;
        ws.token = self.token;
        ws.tensor = self.tensor.clone();
        ws.set_prompt(&self.prompt);
        ws.file = self.file.clone();
        ws.dataset = self.dataset.clone();
        ws.row = self.row;
    }

    pub fn to_json(&self) -> Json {
        let n = |v: Option<usize>| v.map(|v| Json::from(v as i64)).unwrap_or(Json::Null);
        let s = |v: &Option<String>| v.clone().map(Json::from).unwrap_or(Json::Null);
        obj! {
            "layer" => n(self.layer),
            "head" => n(self.head),
            "unit" => n(self.unit),
            "token" => n(self.token),
            "tensor" => s(&self.tensor),
            "prompt" => self.prompt.clone(),
            "file" => s(&self.file),
            "dataset" => s(&self.dataset),
            "row" => n(self.row),
        }
    }

    pub fn from_json(j: &Json) -> Self {
        let n = |k: &str| j.get(k).and_then(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize);
        let s = |k: &str| j.get(k).and_then(Json::as_str).filter(|s| !s.is_empty()).map(String::from);
        Self {
            layer: n("layer"),
            head: n("head"),
            unit: n("unit"),
            token: n("token"),
            tensor: s("tensor"),
            prompt: j.get("prompt").and_then(Json::as_str).unwrap_or("").to_string(),
            file: s("file"),
            dataset: s("dataset"),
            row: n("row"),
        }
    }
}

/// Reversible studio-wide snapshot (settings + layout + split pane + workspace coordinates).
#[derive(Debug, Clone, PartialEq)]
pub struct AppSnapshot {
    pub appearance: usize,
    pub advanced_controls: bool,
    pub hover_explanations: bool,
    pub learning_hints: bool,
    pub experience: Experience,
    pub goal: UserGoal,
    pub workspace_modules: Vec<WorkspaceModule>,
    pub assistant_open: bool,
    pub live_pace: usize,
    pub language: String,
    pub western_digits: bool,
    pub auto_update_check: bool,
    pub start_view: String,
    pub sidebar_focus: u8,
    pub split_view: Option<String>,
    pub ws: WorkspaceSnap,
}

impl Default for AppSnapshot {
    fn default() -> Self {
        Self::capture(&Settings::default(), &Workspace::default(), FocusMode::Simple, None)
    }
}

fn focus_to_u8(f: FocusMode) -> u8 {
    match f {
        FocusMode::Simple => 0,
        FocusMode::All => 1,
        FocusMode::Interp => 2,
        FocusMode::Bio => 3,
    }
}

pub fn focus_from_u8(v: u8) -> FocusMode {
    match v {
        1 => FocusMode::All,
        2 => FocusMode::Interp,
        3 => FocusMode::Bio,
        _ => FocusMode::Simple,
    }
}

impl AppSnapshot {
    pub fn capture(settings: &Settings, ws: &Workspace, focus: FocusMode, split_view: Option<&str>) -> Self {
        Self {
            appearance: settings.appearance,
            advanced_controls: settings.advanced_controls,
            hover_explanations: settings.hover_explanations,
            learning_hints: settings.learning_hints,
            experience: settings.experience,
            goal: settings.goal,
            workspace_modules: settings.workspace_modules.clone(),
            assistant_open: settings.assistant_open,
            live_pace: settings.live_pace,
            language: settings.language.clone(),
            western_digits: settings.western_digits,
            auto_update_check: settings.auto_update_check,
            start_view: settings.start_view.clone(),
            sidebar_focus: focus_to_u8(focus),
            split_view: split_view.map(String::from),
            ws: WorkspaceSnap::from_ws(ws),
        }
    }

    pub fn apply_to_settings(&self, settings: &mut Settings) {
        settings.appearance = self.appearance;
        settings.advanced_controls = self.advanced_controls;
        settings.hover_explanations = self.hover_explanations;
        settings.learning_hints = self.learning_hints;
        settings.experience = self.experience;
        settings.goal = self.goal;
        settings.workspace_modules = self.workspace_modules.clone();
        settings.assistant_open = self.assistant_open;
        settings.live_pace = self.live_pace;
        settings.language = self.language.clone();
        settings.western_digits = self.western_digits;
        settings.auto_update_check = self.auto_update_check;
        settings.start_view = self.start_view.clone();
    }

    pub fn to_json(&self) -> Json {
        obj! {
            "appearance" => self.appearance as i64,
            "advanced_controls" => self.advanced_controls,
            "hover_explanations" => self.hover_explanations,
            "learning_hints" => self.learning_hints,
            "experience" => self.experience.code(),
            "goal" => self.goal.code(),
            "workspace_modules" => Json::Array(self.workspace_modules.iter().map(|m| Json::from(m.code())).collect()),
            "assistant_open" => self.assistant_open,
            "live_pace" => self.live_pace as i64,
            "language" => self.language.clone(),
            "western_digits" => self.western_digits,
            "auto_update_check" => self.auto_update_check,
            "start_view" => self.start_view.clone(),
            "sidebar_focus" => self.sidebar_focus as i64,
            "split_view" => self.split_view.clone().map(Json::from).unwrap_or(Json::Null),
            "ws" => self.ws.to_json(),
        }
    }

    pub fn from_json(j: &Json) -> Option<Self> {
        let _ = j.get("appearance")?;
        let modules = j
            .get("workspace_modules")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().and_then(WorkspaceModule::parse)).collect())
            .unwrap_or_default();
        Some(Self {
            appearance: j.get("appearance").and_then(Json::as_i64).unwrap_or(0).clamp(0, 2) as usize,
            advanced_controls: j.get("advanced_controls").and_then(Json::as_bool).unwrap_or(false),
            hover_explanations: j.get("hover_explanations").and_then(Json::as_bool).unwrap_or(true),
            learning_hints: j.get("learning_hints").and_then(Json::as_bool).unwrap_or(true),
            experience: Experience::parse(j.get("experience").and_then(Json::as_str).unwrap_or("beginner")),
            goal: UserGoal::parse(j.get("goal").and_then(Json::as_str).unwrap_or("learn_ai")),
            workspace_modules: modules,
            assistant_open: j.get("assistant_open").and_then(Json::as_bool).unwrap_or(false),
            live_pace: j.get("live_pace").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            language: j.get("language").and_then(Json::as_str).unwrap_or("").to_string(),
            western_digits: j.get("western_digits").and_then(Json::as_bool).unwrap_or(true),
            auto_update_check: j.get("auto_update_check").and_then(Json::as_bool).unwrap_or(true),
            start_view: j.get("start_view").and_then(Json::as_str).unwrap_or("").to_string(),
            sidebar_focus: j.get("sidebar_focus").and_then(Json::as_i64).unwrap_or(0).clamp(0, 3) as u8,
            split_view: j.get("split_view").and_then(Json::as_str).filter(|s| !s.is_empty()).map(String::from),
            ws: j.get("ws").map(WorkspaceSnap::from_json).unwrap_or_default(),
        })
    }

    /// Generate a clear human-readable description of what changed between `before` and `after`.
    pub fn diff_label(before: &AppSnapshot, after: &AppSnapshot) -> String {
        let mut changes: Vec<String> = Vec::new();
        if before.advanced_controls != after.advanced_controls {
            changes.push(if after.advanced_controls {
                tr("Layout → Advanced")
            } else {
                tr("Layout → Simple")
            });
        }
        if before.appearance != after.appearance {
            let name = match after.appearance {
                1 => tr_s("Light"),
                2 => tr_s("Dark"),
                _ => tr_s("System"),
            };
            changes.push(trf("Theme → {}", &[&name]));
        }
        if before.hover_explanations != after.hover_explanations {
            changes.push(if after.hover_explanations {
                tr("Hover explanations → On")
            } else {
                tr("Hover explanations → Off")
            });
        }
        if before.learning_hints != after.learning_hints {
            changes.push(if after.learning_hints {
                tr("Learning guides → On")
            } else {
                tr("Learning guides → Off")
            });
        }
        if before.assistant_open != after.assistant_open {
            changes.push(if after.assistant_open {
                tr("Open Ask AI panel")
            } else {
                tr("Close Ask AI panel")
            });
        }
        if before.split_view != after.split_view {
            match &after.split_view {
                Some(v) => changes.push(trf("Split view → {}", &[&tr_dyn(display_name(v))])),
                None => changes.push(tr("Close split view")),
            }
        }
        if before.sidebar_focus != after.sidebar_focus && before.advanced_controls == after.advanced_controls {
            let lbl = match focus_from_u8(after.sidebar_focus) {
                FocusMode::Simple => tr_s("Simple"),
                FocusMode::All => tr_s("All"),
                FocusMode::Interp => tr_s("Inside"),
                FocusMode::Bio => tr_s("Bio"),
            };
            changes.push(trf("Sidebar filter → {}", &[&lbl]));
        }
        if before.language != after.language {
            changes.push(trf("Language → {}", &[&after.language]));
        }
        if before.experience != after.experience || before.goal != after.goal || before.workspace_modules != after.workspace_modules {
            changes.push(tr("Workspace personalisation"));
        }
        if before.live_pace != after.live_pace {
            changes.push(tr("Live pace changed"));
        }
        if before.start_view != after.start_view {
            changes.push(tr("Start screen changed"));
        }
        if before.ws.layer != after.ws.layer {
            if let Some(l) = after.ws.layer {
                changes.push(trf("Layer → {}", &[&l]));
            } else {
                changes.push(tr("Clear layer selection"));
            }
        }
        if before.ws.head != after.ws.head {
            if let Some(h) = after.ws.head {
                changes.push(trf("Head → {}", &[&h]));
            } else {
                changes.push(tr("Clear head selection"));
            }
        }
        if before.ws.token != after.ws.token {
            if let Some(t) = after.ws.token {
                changes.push(trf("Token → #{}", &[&t]));
            }
        }
        if before.ws.prompt != after.ws.prompt {
            changes.push(tr("Prompt updated"));
        }
        if before.ws.tensor != after.ws.tensor {
            if let Some(t) = &after.ws.tensor {
                changes.push(trf("Tensor → {}", &[t]));
            }
        }
        if before.ws.dataset != after.ws.dataset || before.ws.row != after.ws.row {
            changes.push(tr("Dataset selection changed"));
        }
        if changes.is_empty() {
            tr("Workspace settings updated")
        } else if changes.len() == 1 {
            changes.remove(0)
        } else if changes.len() == 2 {
            format!("{} · {}", changes[0], changes[1])
        } else {
            tr("Workspace personalisation")
        }
    }
}

/// Kind of undoable operation on the unified Studio timeline.
#[derive(Debug, Clone)]
pub enum UndoOp {
    /// Reversible Studio/Settings/Workspace state change (persisted across restarts).
    App { before: Box<AppSnapshot>, after: Box<AppSnapshot> },
    /// View-internal edit delegated to `View::undo` / `View::redo` (runtime session).
    View { view: String },
}

/// One entry in the Studio undo/redo stack.
#[derive(Debug, Clone)]
pub struct UndoEntry {
    pub label: String,
    pub view: String,
    pub when: String,
    pub model: String,
    pub op: UndoOp,
}

impl UndoEntry {
    pub fn to_json(&self) -> Option<Json> {
        let UndoOp::App { before, after } = &self.op else {
            return None;
        };
        Some(obj! {
            "label" => self.label.clone(),
            "view" => self.view.clone(),
            "when" => self.when.clone(),
            "model" => self.model.clone(),
            "before" => before.to_json(),
            "after" => after.to_json(),
        })
    }

    pub fn from_json(j: &Json) -> Option<Self> {
        let label = j.get("label").and_then(Json::as_str)?.trim();
        if label.is_empty() {
            return None;
        }
        let before = AppSnapshot::from_json(j.get("before")?)?;
        let after = AppSnapshot::from_json(j.get("after")?)?;
        Some(Self {
            label: label.to_string(),
            view: j.get("view").and_then(Json::as_str).unwrap_or("").to_string(),
            when: j.get("when").and_then(Json::as_str).unwrap_or("").to_string(),
            model: j.get("model").and_then(Json::as_str).unwrap_or("").to_string(),
            op: UndoOp::App { before: Box::new(before), after: Box::new(after) },
        })
    }
}

/// Manages the chronological undo/redo stacks across both app-wide settings/workspace state
/// and view-internal undo stacks.
#[derive(Default)]
pub struct UndoManager {
    pub undo: Vec<UndoEntry>,
    pub redo: Vec<UndoEntry>,
    pub baseline: AppSnapshot,
    pub pending_since: Option<Instant>,
    pub view_depths: HashMap<&'static str, usize>,
}

impl UndoManager {
    pub fn new(baseline: AppSnapshot) -> Self {
        Self { undo: Vec::new(), redo: Vec::new(), baseline, pending_since: None, view_depths: HashMap::new() }
    }

    pub fn push_app(&mut self, before: AppSnapshot, after: AppSnapshot, label: String, view: &str, model: &str) {
        if before == after {
            return;
        }
        self.undo.push(UndoEntry {
            label,
            view: view.to_string(),
            when: crate::bench::now_string(),
            model: model.to_string(),
            op: UndoOp::App { before: Box::new(before), after: Box::new(after.clone()) },
        });
        if self.undo.len() > MAX_UNDO {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.baseline = after;
        self.pending_since = None;
    }

    pub fn push_view(&mut self, label: String, view: &str, model: &str) {
        self.undo.push(UndoEntry {
            label,
            view: view.to_string(),
            when: crate::bench::now_string(),
            model: model.to_string(),
            op: UndoOp::View { view: view.to_string() },
        });
        if self.undo.len() > MAX_UNDO {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.pending_since = None;
    }

    pub fn to_json(&self) -> Json {
        let u: Vec<Json> = self.undo.iter().filter_map(UndoEntry::to_json).collect();
        let r: Vec<Json> = self.redo.iter().filter_map(UndoEntry::to_json).collect();
        obj! {
            "undo" => Json::Array(u),
            "redo" => Json::Array(r),
        }
    }

    pub fn load_json(&mut self, j: &Json) {
        if let Some(arr) = j.get("undo").and_then(Json::as_array) {
            self.undo = arr.iter().filter_map(UndoEntry::from_json).take(MAX_UNDO).collect();
        }
        if let Some(arr) = j.get("redo").and_then(Json::as_array) {
            self.redo = arr.iter().filter_map(UndoEntry::from_json).take(MAX_UNDO).collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_snapshot_json_roundtrip_and_diff_labels() {
        let mut s1 = Settings::default();
        let mut s2 = s1.clone();
        s2.advanced_controls = true;
        s2.appearance = 2;
        let ws1 = Workspace::default();
        let mut ws2 = Workspace { layer: Some(7), ..Default::default() };
        ws2.set_prompt("Hello AI");

        let a = AppSnapshot::capture(&s1, &ws1, FocusMode::Simple, None);
        let b = AppSnapshot::capture(&s2, &ws2, FocusMode::All, Some("Logit lens"));
        let b_rt = AppSnapshot::from_json(&b.to_json()).expect("roundtrip snapshot");
        assert_eq!(b, b_rt);

        let mut s_layout = s1.clone();
        s_layout.advanced_controls = true;
        let c = AppSnapshot::capture(&s_layout, &ws1, FocusMode::All, None);
        assert!(AppSnapshot::diff_label(&a, &c).contains("Advanced"));

        s1.hover_explanations = false;
        let d = AppSnapshot::capture(&s1, &ws1, FocusMode::Simple, None);
        assert!(AppSnapshot::diff_label(&a, &d).contains("Hover"));

        let mut mgr = UndoManager::new(a.clone());
        mgr.push_app(a.clone(), c.clone(), AppSnapshot::diff_label(&a, &c), "Home", "");
        assert_eq!(mgr.undo.len(), 1);
        let saved = mgr.to_json();
        let mut mgr2 = UndoManager::new(c);
        mgr2.load_json(&saved);
        assert_eq!(mgr2.undo.len(), 1);
        assert_eq!(mgr2.undo[0].label, mgr.undo[0].label);
    }
}
