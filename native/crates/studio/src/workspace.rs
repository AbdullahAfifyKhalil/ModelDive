//! What the user is looking at, shared by every view: the chosen layer, head, unit, token and
//! tensor, the prompt (or input file), the dataset row, and the last result. Choosing layer 12 in
//! one view means every view that has layers is on layer 12; a prompt typed in one view is the
//! prompt in the others. Kept per model in the settings folder, so reopening a model restores it.
//!
//! Views hand work to each other with a [`Target`]: `ctx.open_in(view, target)` writes the target
//! into the workspace, switches view and lets that view react (`View::apply`).

use modeldive_core::{obj, Json};

/// The shared selection and input. Every field is optional: a view that has no such thing ignores
/// it, a view that has one shows the shared value.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Workspace {
    pub layer: Option<usize>,
    pub head: Option<usize>,
    /// A neuron, channel, expert or other unit inside the layer.
    pub unit: Option<usize>,
    /// A position in the prompt.
    pub token: Option<usize>,
    pub tensor: Option<String>,
    /// The prompt; empty means each view keeps its own example.
    pub prompt: String,
    /// Bumped on every prompt change, so views notice a prompt set elsewhere.
    pub prompt_rev: u64,
    /// A media or network input file.
    pub file: Option<String>,
    pub dataset: Option<String>,
    pub row: Option<usize>,
    /// The last result: (kind, id) in the results store.
    pub last_result: Option<(String, String)>,
    /// The shared clock every live view can follow: the generation token or training step being
    /// shown, who set it ("live", "train", "math"…) and a revision bumped on every change. The
    /// Math view's scrubber writes it; Live / Train jobs advance it; other views read it.
    pub clock: Clock,
}

/// One app-wide clock (see [`Workspace::clock`]). Not saved: it describes a running session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Clock {
    /// Generation position (token index) being shown.
    pub token: Option<usize>,
    /// Training / edit step being shown.
    pub step: Option<usize>,
    pub source: String,
    pub rev: u64,
    /// True while a source is producing new ticks (follow mode); scrubbing sets it false.
    pub live: bool,
}

impl Workspace {
    /// Move the shared clock (and the shared token, so views that only know `token` follow too).
    pub fn tick(&mut self, source: &str, token: Option<usize>, step: Option<usize>, live: bool) {
        let c = Clock { token: token.or(self.clock.token), step: step.or(self.clock.step), source: source.to_string(), rev: self.clock.rev, live };
        if c != self.clock {
            self.clock = Clock { rev: self.clock.rev + 1, ..c };
            if token.is_some() {
                self.token = token;
            }
        }
    }

    pub fn set_prompt(&mut self, text: &str) {
        if self.prompt != text {
            self.prompt = text.to_string();
            self.prompt_rev += 1;
        }
    }

    /// Write what a target names; fields it leaves out stay as they are.
    pub fn apply(&mut self, t: &Target) {
        let set = |dst: &mut Option<usize>, v: Option<usize>| {
            if v.is_some() {
                *dst = v;
            }
        };
        set(&mut self.layer, t.layer);
        set(&mut self.head, t.head);
        set(&mut self.unit, t.unit);
        set(&mut self.token, t.token);
        set(&mut self.row, t.row);
        if t.tensor.is_some() {
            self.tensor = t.tensor.clone();
        }
        if let Some(p) = &t.prompt {
            self.set_prompt(p);
        }
        if t.file.is_some() {
            self.file = t.file.clone();
        }
        if t.dataset.is_some() {
            self.dataset = t.dataset.clone();
        }
    }

    /// Put the selection back exactly as a history entry had it (unset fields become unset).
    pub fn restore(&mut self, t: &Target) {
        self.layer = t.layer;
        self.head = t.head;
        self.unit = t.unit;
        self.token = t.token;
        self.tensor = t.tensor.clone();
        self.row = t.row;
        if let Some(p) = &t.prompt {
            self.set_prompt(p);
        }
    }

    /// The selection as a target (for history and "open in").
    pub fn target(&self, view: &str) -> Target {
        Target { view: view.to_string(), layer: self.layer, head: self.head, unit: self.unit, token: self.token, tensor: self.tensor.clone(), prompt: (!self.prompt.is_empty()).then(|| self.prompt.clone()), file: self.file.clone(), dataset: self.dataset.clone(), row: self.row, term: None, run: false, action: None, about: None }
    }

    /// Shared layer, clamped to a view's layer count.
    pub fn layer_in(&self, count: usize) -> Option<usize> {
        self.layer.filter(|_| count > 0).map(|l| l.min(count - 1))
    }

    pub fn to_json(&self) -> Json {
        let n = |v: Option<usize>| v.map(|v| Json::from(v as i64)).unwrap_or(Json::Null);
        let s = |v: &Option<String>| v.clone().map(Json::from).unwrap_or(Json::Null);
        obj! {
            "layer" => n(self.layer), "head" => n(self.head), "unit" => n(self.unit), "token" => n(self.token),
            "tensor" => s(&self.tensor), "prompt" => self.prompt.clone(), "file" => s(&self.file),
            "dataset" => s(&self.dataset), "row" => n(self.row),
            "clock" => obj! { "token" => n(self.clock.token), "step" => n(self.clock.step), "source" => self.clock.source.clone(), "rev" => self.clock.rev as i64, "live" => self.clock.live },
        }
    }

    pub fn from_json(j: &Json) -> Workspace {
        let n = |k: &str| j.get(k).and_then(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize);
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let prompt = s("prompt").unwrap_or_default();
        Workspace { layer: n("layer"), head: n("head"), unit: n("unit"), token: n("token"), tensor: s("tensor"), prompt_rev: if prompt.is_empty() { 0 } else { 1 }, prompt, file: s("file"), dataset: s("dataset"), row: n("row"), last_result: None, clock: Clock::default() }
    }

    /// Where the workspace of a model is kept.
    pub fn path_for(model: &std::path::Path) -> std::path::PathBuf {
        crate::settings::dir().join("workspaces").join(format!("{:016x}.json", modeldive_ui::id(&model.display().to_string())))
    }

    pub fn load(model: &std::path::Path) -> Workspace {
        std::fs::read_to_string(Self::path_for(model)).ok().and_then(|t| Json::parse(&t).ok()).map(|j| Workspace::from_json(&j)).unwrap_or_default()
    }

    pub fn save(&self, model: &std::path::Path) {
        let p = Self::path_for(model);
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(p, self.to_json().to_pretty());
    }
}

/// Where to go and what to show there: a view (by its English name) and the selection to carry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Target {
    pub view: String,
    pub layer: Option<usize>,
    pub head: Option<usize>,
    pub unit: Option<usize>,
    pub token: Option<usize>,
    pub tensor: Option<String>,
    pub prompt: Option<String>,
    pub file: Option<String>,
    pub dataset: Option<String>,
    pub row: Option<usize>,
    /// A glossary term to show (the Tutorial's glossary).
    pub term: Option<String>,
    /// Run the view's main action at once with this input.
    pub run: bool,
    /// An action of the target view to do on arrival (one of its `View::actions`), with arguments.
    pub action: Option<(String, Json)>,
    /// What the assistant is told about the item ("Ask the assistant"), beyond the fields above.
    pub about: Option<String>,
}

impl Target {
    pub fn new() -> Target {
        Target::default()
    }
    pub fn layer(mut self, l: usize) -> Self {
        self.layer = Some(l);
        self
    }
    pub fn head(mut self, h: usize) -> Self {
        self.head = Some(h);
        self
    }
    pub fn token(mut self, t: usize) -> Self {
        self.token = Some(t);
        self
    }
    pub fn tensor(mut self, name: &str) -> Self {
        self.tensor = Some(name.to_string());
        self
    }
    pub fn prompt(mut self, p: &str) -> Self {
        self.prompt = Some(p.to_string());
        self
    }
    pub fn term(mut self, id: &str) -> Self {
        self.term = Some(id.to_string());
        self
    }
    pub fn row(mut self, dataset: &str, row: usize) -> Self {
        self.dataset = Some(dataset.to_string());
        self.row = Some(row);
        self
    }
    pub fn run(mut self) -> Self {
        self.run = true;
        self
    }
    pub fn about(mut self, s: &str) -> Self {
        self.about = Some(s.to_string());
        self
    }
    pub fn action(mut self, name: &str, args: Json) -> Self {
        self.action = Some((name.to_string(), args));
        self
    }
}

/// Back and forward through the views visited, each with the selection it had.
#[derive(Default)]
pub struct History {
    back: Vec<Target>,
    forward: Vec<Target>,
}

impl History {
    /// Leaving `here` for somewhere else.
    pub fn push(&mut self, here: Target) {
        if self.back.last() != Some(&here) {
            self.back.push(here);
            if self.back.len() > 100 {
                self.back.remove(0);
            }
        }
        self.forward.clear();
    }
    pub fn back(&mut self, here: Target) -> Option<Target> {
        let t = self.back.pop()?;
        self.forward.push(here);
        Some(t)
    }
    pub fn forward(&mut self, here: Target) -> Option<Target> {
        let t = self.forward.pop()?;
        self.back.push(here);
        Some(t)
    }
    /// Where we were before here (the last place left), if anywhere.
    pub fn last(&self) -> Option<&Target> {
        self.back.last()
    }
    pub fn can_back(&self) -> bool {
        !self.back.is_empty()
    }
    pub fn can_forward(&self) -> bool {
        !self.forward.is_empty()
    }
}

/// Keeps a view's own prompt field in step with the shared prompt. Call `pull` before drawing the
/// field (true when the prompt was changed elsewhere: run again) and `push` after.
#[derive(Default)]
pub struct PromptSync {
    rev: u64,
    last: String,
    /// The view's own example is not a prompt the user chose: it is never pushed.
    seen: bool,
}

impl PromptSync {
    pub fn pull(&mut self, ws: &Workspace, text: &mut String) -> bool {
        if !self.seen {
            self.seen = true;
            self.last = text.clone();
        }
        if ws.prompt_rev != self.rev {
            self.rev = ws.prompt_rev;
            if !ws.prompt.is_empty() && ws.prompt != *text {
                *text = ws.prompt.clone();
                self.last = text.clone();
                return true;
            }
            self.last = text.clone();
        }
        false
    }
    pub fn push(&mut self, ws: &mut Workspace, text: &str) {
        if text != self.last {
            self.last = text.to_string();
            ws.set_prompt(text);
            self.rev = ws.prompt_rev;
        }
    }
}

/// Keeps a view's file field and the shared input file in step, for files of the kinds the view
/// takes (by extension; an empty list takes any file).
#[derive(Default)]
pub struct FileSync {
    seen: Option<String>,
    last: String,
}

impl FileSync {
    pub fn pull(&mut self, ws: &Workspace, path: &mut String, exts: &[&str]) {
        if ws.file != self.seen {
            self.seen = ws.file.clone();
            if let Some(f) = &ws.file {
                let ext = std::path::Path::new(f).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if exts.is_empty() || exts.contains(&ext.as_str()) {
                    *path = f.clone();
                    self.last = f.clone();
                }
            }
        }
    }
    pub fn push(&mut self, ws: &mut Workspace, path: &str) {
        if path != self.last {
            self.last = path.to_string();
            if !path.trim().is_empty() {
                ws.file = Some(path.to_string());
                self.seen = ws.file.clone();
            }
        }
    }
}

pub const AUDIO: &[&str] = &["wav", "mp3", "m4a", "aiff", "aif", "flac", "ogg", "caf", "aac"];
pub const PICTURE: &[&str] = &["png", "jpg", "jpeg", "heic", "gif", "bmp", "tiff", "tif", "webp"];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_ticks_and_drives_token() {
        let mut ws = Workspace::default();
        ws.tick("live", Some(4), None, true);
        assert_eq!((ws.clock.token, ws.token, ws.clock.rev, ws.clock.live), (Some(4), Some(4), 1, true));
        ws.tick("live", Some(4), None, true);
        assert_eq!(ws.clock.rev, 1, "no change, no bump");
        ws.tick("math", None, Some(7), false);
        assert_eq!((ws.clock.token, ws.clock.step, ws.clock.source.as_str(), ws.clock.rev), (Some(4), Some(7), "math", 2));
    }

    #[test]
    fn files_go_only_to_views_that_take_them() {
        let mut ws = Workspace::default();
        let (mut audio, mut pic) = (FileSync::default(), FileSync::default());
        let (mut a, mut p) = (String::new(), String::new());
        audio.pull(&ws, &mut a, AUDIO);
        a = "/x/talk.wav".into();
        audio.push(&mut ws, &a);
        pic.pull(&ws, &mut p, PICTURE);
        assert!(p.is_empty());
        p = "/x/cat.png".into();
        pic.push(&mut ws, &p);
        audio.pull(&ws, &mut a, AUDIO);
        assert_eq!(a, "/x/talk.wav");
        assert_eq!(ws.file.as_deref(), Some("/x/cat.png"));
    }

    #[test]
    fn prompt_travels_between_views() {
        let mut ws = Workspace::default();
        let (mut a, mut b) = (PromptSync::default(), PromptSync::default());
        let (mut ta, mut tb) = ("example a".to_string(), "example b".to_string());
        // Nothing shared yet: each view keeps its example.
        assert!(!a.pull(&ws, &mut ta));
        assert!(!b.pull(&ws, &mut tb));
        assert_eq!(tb, "example b");
        ta = "typed in a".into();
        a.push(&mut ws, &ta);
        assert!(b.pull(&ws, &mut tb));
        assert_eq!(tb, "typed in a");
        // Pulling again is quiet; a's own change does not bounce back as "changed elsewhere".
        assert_eq!(ws.prompt_rev, 1, "the views' own examples were never shared");
        assert!(!b.pull(&ws, &mut tb));
        assert!(!a.pull(&ws, &mut ta));
    }

    #[test]
    fn targets_fill_only_what_they_name() {
        let mut ws = Workspace { layer: Some(3), head: Some(1), ..Default::default() };
        ws.apply(&Target::new().head(5).prompt("hi"));
        assert_eq!((ws.layer, ws.head, ws.prompt.as_str()), (Some(3), Some(5), "hi"));
        let back = Workspace::from_json(&ws.to_json());
        assert_eq!((back.layer, back.head, back.prompt.as_str()), (Some(3), Some(5), "hi"));
    }

    #[test]
    fn history_back_and_forward() {
        let mut h = History::default();
        let at = |v: &str| Target { view: v.into(), ..Default::default() };
        h.push(at("Attention"));
        h.push(at("Heads"));
        assert_eq!(h.back(at("Lens")).map(|t| t.view), Some("Heads".into()));
        assert_eq!(h.back(at("Heads")).map(|t| t.view), Some("Attention".into()));
        assert!(!h.can_back());
        assert_eq!(h.forward(at("Attention")).map(|t| t.view), Some("Heads".into()));
    }
}
