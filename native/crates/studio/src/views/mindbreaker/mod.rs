//! Mindbreaker: any model on the table, in pieces. The page opens on the ordinary open model.
//! Blocks and layers are dragged off, moved, doubled, swapped, turned down or taken from another
//! model; single weights are painted over; behaviours of a language model are taken out or pushed
//! in; the model is taught with data. After every change the same question goes to the model as it
//! was and as it is now, and both are measured. The file of the model is never written to.

pub(crate) mod inside;
mod panel;
mod tries;
pub mod run;
mod stage;
#[cfg(test)]
mod tests;
pub mod texts;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use modeldive_core::edited::{recipe, Change, Edits};
use modeldive_core::{obj, Json, Source, TensorInfo};
use modeldive_engine::edit::room::{Cut, Tool};
use modeldive_engine::edit::table::{Piece, Refused, Spot, Table};
use modeldive_engine::kind::ModelKind;
use modeldive_ui::canvas::Rect;
use modeldive_ui::Ui;

use super::f3d::Stage;
use super::relies_draw::Pixels;
use super::{ActionSpec, View};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::opened::Opened;
use crate::workspace::Target;
use crate::Ctx;

use run::{Body, Found, Got, Lessons, Measured, Question, Reading, Report};

pub const LOOKS: [&str; 4] = [mark("Solid"), mark("X-ray"), mark("Heat"), mark("Directions")];
const LOOK_KEYS: [&str; 4] = ["solid", "xray", "heat", "directions"];
pub const TABS: [&str; 6] = [mark("Shape"), mark("Weights"), mark("Behaviour"), mark("Teach"), mark("Measure"), mark("Save and more")];
const TAB_KEYS: [&str; 6] = ["shape", "weights", "behaviour", "teach", "measure", "more"];
/// Steps that can be undone.
const HISTORY: usize = 60;
pub const SOURCE: &str = "mindbreaker";

/// What one step of undo brings back.
#[derive(Clone)]
struct Snap {
    table: Table,
    cut: Cut,
    /// What was done to get here.
    what: String,
}

/// The file a dialog is open for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Choosing {
    Question,
    Data,
    Measure,
    Donor,
    Save { file: bool },
}

/// The numbers of the tensor under the magnifying glass.
struct Numbers {
    key: (u32, String, u64),
    job: Job<(Vec<f32>, usize)>,
}

type Donor = (Arc<dyn Source>, String);

#[derive(Default)]
pub struct Mindbreaker {
    path: PathBuf,
    base: Option<Arc<Edits>>,
    own: Vec<TensorInfo>,
    config: Option<Json>,
    /// How the layers follow each other, when the file says (ONNX).
    graph: Option<Json>,
    table: Table,
    cut: Cut,
    /// The random push of the same size that shows whether the behaviour's direction matters.
    control: bool,
    donors: Vec<Arc<dyn Source>>,
    donor: Option<Job<Donor>>,
    donor_path: String,
    donor_block: usize,
    done: Vec<Snap>,
    undone: Vec<Snap>,
    last: Option<Snap>,
    /// A slider is being moved: this becomes a step when it is let go.
    dirty: Option<String>,
    /// Counts the steps, and the steps that changed weights.
    rev: u64,
    weights_rev: u64,

    chosen: Option<u32>,
    tab: usize,
    look: usize,
    explode: f32,
    stage: Stage,
    inside: inside::Inside,
    held: Option<(String, [f32; 3])>,
    list_drag: Option<(u32, f32, bool)>,

    // Asking both.
    question: String,
    /// The second text, for the kinds that read two.
    beside: String,
    which: Option<usize>,
    long: f32,
    asked: Option<Question>,
    ask_now: bool,
    was_model: Option<Body>,
    was: Option<(Question, Job<Reading>)>,
    now: Option<((u64, Question), Job<Reading>)>,
    other: Option<((u64, Question), Job<Reading>)>,
    writing: [Arc<Mutex<String>>; 3],
    changed: Option<(u64, Job<Opened>)>,
    waiting: Option<(f32, String)>,
    pixels: [Pixels; 2],
    player: Option<(usize, modeldive_ui::audio::Player)>,

    // Weights.
    part: String,
    numbers: Option<Numbers>,
    corner: (usize, usize),
    cell: Option<(usize, usize)>,
    paint: usize,
    painted: BTreeMap<usize, f32>,
    typed: String,
    rows: String,
    times: f32,

    // Behaviour.
    preset: usize,
    with: String,
    without: String,
    found: Option<Found>,
    /// Which layer that was heard each piece is, for models whose layers are not one row of blocks.
    homes: std::collections::HashMap<u32, usize>,
    /// The examples were chosen for the kind of model that is open.
    fitted: bool,
    finding: Option<Job<Found>>,

    // Teaching.
    data: String,
    steps: f32,
    teaching: Option<(Table, Job<Lessons>)>,
    taught: Option<Lessons>,

    // Measuring.
    exam: String,
    measuring: Option<(u64, Job<Report>)>,
    report: Option<(u64, Report)>,

    // Keeping.
    choosing: Option<Choosing>,
    saving: Option<(Option<&'static str>, Job<Json>)>,
    saved: Option<Json>,
    error: Option<String>,
}

pub fn why(r: Refused) -> String {
    match r {
        Refused::LastOne => tr("A model needs at least one block here."),
        Refused::Shapes => tr("These two have other shapes, so one cannot take the place of the other."),
        Refused::Silent => tr("This piece is turned down to nothing, so nothing written into it comes out. Turn it up first."),
        Refused::Nowhere => tr("It cannot stand there."),
        Refused::Same => tr("It is there already."),
    }
}

/// "0-15, 20" as places.
pub fn places(s: &str, below: usize) -> Result<Vec<usize>, String> {
    let bad = || trf("Write numbers from 0 to {}, such as 0-15, 20.", &[&below.saturating_sub(1)]);
    let mut v = Vec::new();
    for part in s.split([',', ' ']).map(str::trim).filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b) = (a.trim().parse::<usize>().map_err(|_| bad())?, b.trim().parse::<usize>().map_err(|_| bad())?);
        if a > b || b >= below {
            return Err(bad());
        }
        v.extend(a..=b);
    }
    if v.is_empty() { Err(bad()) } else { Ok(v) }
}

impl Mindbreaker {
    /// Lay the open model out, once.
    fn lay(&mut self, ctx: &Ctx) {
        let Some(m) = &ctx.model else { return };
        if self.path == m.path && !self.own.is_empty() {
            return;
        }
        self.path = m.path.clone();
        self.base = m.edits.clone();
        self.own = m.source.tensors().to_vec();
        self.config = Some(m.source.config());
        self.inside = inside::Inside::default();
        self.table = Table::new(&self.own);
        self.graph = m.source.graph();
        if let Some(g) = &self.graph {
            self.table.follow(g);
        }
        self.cut = Cut { strength: 0.0, radius: 3.0, attention: true, mlp: true, keep_norm: true, ..Default::default() };
        self.last = Some(Snap { table: self.table.clone(), cut: self.cut.clone(), what: String::new() });
        self.long = if m.kind == ModelKind::ImageGeneration { 12.0 } else { 48.0 };
        self.steps = if m.kind == ModelKind::TextGeneration { 40.0 } else if by_last_layer(m) { 300.0 } else { 60.0 };
        self.times = 1.0;
        (self.with, self.without) = (texts::READY[0].1.into(), texts::READY[0].2.into());
        self.question = match m.kind {
            ModelKind::TextGeneration => tr("How do you feel about rainy days?"),
            ModelKind::ImageGeneration => "a red apple on a wooden table".into(),
            ModelKind::TextToSpeech => "Hello. This is how I sound.".into(),
            _ => String::new(),
        };
        self.chosen = self.table.pieces.iter().find(|p| p.stack.is_some()).or(self.table.pieces.first()).map(|p| p.id);
        // Small models answer at once; painting a picture waits to be asked for.
        self.ask_now = m.kind != ModelKind::ImageGeneration;
    }

    /// What is done to the weights, as changes that any part of the app can open the model with.
    fn edits(&self) -> Arc<Edits> {
        let mut e = self.table.edits(&self.path, &self.own, &self.donors);
        e.base = self.base.clone();
        Arc::new(e)
    }

    fn touched(&self) -> bool {
        self.table.touched() || self.cut.touches()
    }

    /// Whether what was heard is the first part's blocks in order, so that it follows them around.
    fn in_row(&self) -> bool {
        self.found.as_ref().is_none_or(|f| f.taps.is_empty() || f.owners.is_empty() && self.table.stacks.first().is_some_and(|s| s.blocks == f.taps.len()))
    }

    /// Which of the layers that were heard this piece is.
    fn floor_of(&self, p: &Piece) -> Option<usize> {
        if self.in_row() { (p.stack == Some(0) && p.block.model.is_none()).then_some(p.block.index) } else { self.homes.get(&p.id).copied() }
    }

    /// Where each layer that was heard stands on the table.
    fn settle_homes(&mut self) {
        self.homes.clear();
        let Some(f) = self.found.clone() else { return };
        for (k, name) in f.owners.iter().enumerate() {
            if let Some((id, _)) = self.table.locate(name) {
                self.homes.insert(id, k);
            }
        }
        let all: usize = self.table.stacks.iter().map(|s| s.blocks).sum();
        if f.owners.is_empty() && all == f.taps.len() {
            let mut order: Vec<usize> = (0..self.table.stacks.len()).collect();
            order.sort_by_key(|s| self.table.stacks[*s].prefix.contains("dec"));
            let mut from = 0;
            for s in order {
                for p in self.table.pieces.iter().filter(|p| p.stack == Some(s) && p.block.model.is_none()) {
                    self.homes.insert(p.id, from + p.block.index);
                }
                from += self.table.stacks[s].blocks;
            }
        }
    }

    /// What this brush does inside the model that is open.
    fn touch(&self, cut: &Cut) -> run::Touch {
        let guide = match &self.was_model {
            Some(Body::Any(super::relies_input::Held::Policy(m))) => Some(m.clone()),
            _ => None,
        };
        run::Touch { guide, ..run::Touch::new(cut, self.found.as_ref().map_or(&[], |f| f.taps.as_slice())) }
    }

    /// The behaviour's brush for the blocks as they stand now.
    fn cut_now(&self) -> Cut {
        let mut c = self.cut.clone();
        if c.dirs.is_empty() || self.table.stacks.is_empty() || !self.in_row() {
            return c;
        }
        let order = self.table.arrangement(0);
        let at = |i: usize| c.dirs.get(i).cloned().unwrap_or_default();
        let dirs: Vec<Vec<f32>> = order.iter().map(|b| at(b.index)).collect();
        c.from = order.iter().enumerate().min_by_key(|(_, b)| b.index.abs_diff(self.cut.from)).map_or(0, |(i, _)| i);
        c.dirs = dirs;
        c
    }

    /// Everything since the last step becomes one step.
    fn commit(&mut self, what: String) {
        self.dirty = None;
        let Some(last) = self.last.clone() else { return };
        let weights = last.table != self.table;
        if !weights && format!("{:?}", Bare(&last.cut)) == format!("{:?}", Bare(&self.cut)) {
            return;
        }
        self.done.push(last);
        if self.done.len() > HISTORY {
            self.done.remove(0);
        }
        self.undone.clear();
        self.last = Some(Snap { table: self.table.clone(), cut: self.cut.clone(), what });
        self.stepped(weights);
    }

    fn stepped(&mut self, weights: bool) {
        self.rev += 1;
        self.weights_rev += u64::from(weights);
        self.saved = None;
        self.error = None;
        if self.chosen.is_some_and(|c| self.table.get(c).is_none()) {
            self.chosen = self.table.pieces.first().map(|p| p.id);
        }
    }

    fn step_back(&mut self, back: bool) -> Option<String> {
        let snap = if back { self.done.pop() } else { self.undone.pop() }?;
        let now = self.last.replace(snap.clone())?;
        let what = if back { now.what.clone() } else { snap.what.clone() };
        if back { self.undone.push(now) } else { self.done.push(now) }
        let weights = self.table != snap.table;
        (self.table, self.cut) = (snap.table, snap.cut);
        self.stepped(weights);
        Some(what)
    }

    /// Back to the model as it was opened (which can be undone).
    fn put_back(&mut self) {
        self.table = Table::new(&self.own);
        if let Some(g) = &self.graph {
            self.table.follow(g);
        }
        self.cut.strength = 0.0;
        self.cut.off.clear();
        self.commit(tr("Everything put back"));
    }

    /// What a piece is called on the screen.
    fn title(&self, p: &Piece) -> String {
        match p.stack {
            Some(s) if p.block.model.is_some() => trf("Block {} of another model", &[&(p.block.index + 1)]) + &self.of_stack(s),
            Some(s) => trf("Block {}", &[&(p.block.index + 1)]) + &self.of_stack(s),
            None if p.name.contains(' ') => p.name.clone(),
            None => {
                let mut v: Vec<&str> = p.name.rsplit(['.', '/']).take(2).collect();
                v.reverse();
                v.join(".")
            }
        }
    }

    /// Which part a block belongs to, when there are several.
    fn of_stack(&self, s: usize) -> String {
        if self.table.stacks.len() < 2 {
            return String::new();
        }
        format!(" · {}", self.table.stacks[s].prefix.trim_end_matches(['.', '/']))
    }

    /// The tensors of a piece: (what follows its root, the tensor).
    fn tensors(&self, p: &Piece) -> Vec<(String, TensorInfo)> {
        let from = p.block.model.and_then(|d| self.donors.get(d)).map_or(&self.own[..], |s| s.tensors());
        self.table.tensors(p, from).into_iter().filter(|(_, t)| t.readable && t.numel() > 0).map(|(r, t)| (r.to_string(), t.clone())).collect()
    }

    fn put(&mut self, id: u32, spot: Spot) -> Result<(), String> {
        let name = self.table.get(id).map(|p| self.title(p)).unwrap_or_default();
        self.table.put(&self.own, id, spot).map_err(why)?;
        self.chosen = Some(id);
        self.commit(match spot {
            Spot::Bin => trf("{} taken out", &[&name]),
            Spot::With(_) => trf("{} changed places", &[&name]),
            _ => trf("{} moved", &[&name]),
        });
        Ok(())
    }

    fn double(&mut self, id: u32) -> Result<(), String> {
        let name = self.table.get(id).map(|p| self.title(p)).unwrap_or_default();
        let new = self.table.double(id).map_err(why)?;
        self.chosen = Some(new);
        self.commit(trf("{} doubled", &[&name]));
        Ok(())
    }

    /// Off and on again, where it stands.
    fn toggle(&mut self, id: u32) -> Result<(), String> {
        let spot = if self.table.get(id).is_some_and(|p| p.off) { Spot::Before(id) } else { Spot::Bin };
        self.put(id, spot)
    }

    /// The model a piece comes from: another one, or this one's tensors.
    fn own_of(&self, id: u32) -> (Option<Arc<dyn Source>>, Vec<TensorInfo>) {
        match self.table.get(id).and_then(|p| p.block.model).and_then(|d| self.donors.get(d)) {
            Some(d) => (Some(d.clone()), Vec::new()),
            None => (None, self.own.clone()),
        }
    }

    /// Add a change to one tensor of a piece.
    fn fine(&mut self, id: u32, rest: &str, c: Change, what: String) {
        let own = self.own_of(id);
        match self.table.fine(id, rest, c, own.0.as_deref().map_or(&own.1, |s| s.tensors())) {
            Ok(()) => self.commit(what),
            Err(e) => self.error = Some(why(e)),
        }
    }

    /// Where a new block of another model would go: before the chosen block.
    fn graft(&mut self, before: Option<u32>) -> Result<(), String> {
        let Some(Ok((src, _))) = self.donor.as_mut().and_then(Job::done).cloned() else { return Err(tr("Open the other model first.")) };
        let stack = before.or(self.chosen).and_then(|c| self.table.get(c)).and_then(|p| p.stack).unwrap_or(0);
        let donor = match self.donors.iter().position(|d| d.path() == src.path()) {
            Some(d) => d,
            None => {
                self.donors.push(src.clone());
                self.donors.len() - 1
            }
        };
        let before = before.or(self.chosen.filter(|c| self.table.get(*c).is_some_and(|p| p.stack.is_some())));
        let id = self.table.graft(&self.own, src.tensors(), donor, self.donor_block, before, stack).map_err(|r| if r == Refused::Shapes { tr("The blocks of that model have other shapes, so they do not fit in this one.") } else { why(r) })?;
        self.chosen = Some(id);
        self.commit(trf("Block {} of another model put in", &[&(self.donor_block + 1)]));
        Ok(())
    }

    fn open_donor(&mut self) {
        let p = PathBuf::from(self.donor_path.trim());
        self.donor = Some(
            Job::spawn(move |_| {
                let s = modeldive_core::edited::with(None, || modeldive_core::open(&p)).map_err(|e| e.to_string())?;
                let name = modeldive_core::source::display_name(&p);
                Ok((Arc::from(s), name))
            })
            .named(&tr("Opening the other model")),
        );
    }

    fn find(&mut self) {
        let Some(b) = self.was_model.clone() else {
            self.error = Some(tr("The model is still waking up. Try again in a moment."));
            return;
        };
        self.error = None;
        let (x, y) = (texts::lines(&self.with), texts::lines(&self.without));
        self.finding = Some(Job::spawn_model(move |p| run::find(&b, &x, &y, p)).named(&tr("Looking for the behaviour")));
    }

    /// The first examples offered are ones this kind of model can read.
    fn fit_examples(&mut self) {
        if self.fitted {
            return;
        }
        let Some(b) = &self.was_model else { return };
        self.fitted = true;
        // Texts given by hand or by the assistant meanwhile stay.
        if self.found.is_none() && self.finding.is_none() && self.with == texts::READY[0].1 {
            if let Some(p) = texts::ready(b).first() {
                (self.with, self.without) = (p.1.into(), p.2.into());
            } else {
                (self.with, self.without) = (String::new(), String::new());
            }
        }
    }

    fn teach(&mut self, ctx: &Ctx) {
        let (edits, data, steps) = (self.edits(), self.data.trim().to_string(), self.steps as usize);
        (self.taught, self.error) = (None, None);
        let kind = ctx.model.as_ref().map_or(ModelKind::Unknown, |m| m.kind);
        let text = kind == ModelKind::TextGeneration;
        if text && data.is_empty() {
            self.error = Some(tr("Choose the data to teach with first."));
            return;
        }
        let body = self.now_model();
        let dir = out_dir().join(format!("taught-{}", stamp()));
        let job = Job::spawn_model(move |p| {
            if text {
                return run::teach_text(&edits, &data, steps, &dir, p);
            }
            // It learns from where it stands now, not from the model as it was.
            let b = body.map_or_else(|| tries::wake(edits.clone(), p), Ok)?;
            run::teach_last(kind, &b, &edits, &data, steps, p)
        })
        .named(&tr("Teaching the model"));
        self.teaching = Some((self.table.clone(), job));
    }

    /// The running changed model, when it is awake.
    fn now_model(&mut self) -> Option<Body> {
        if !self.table.touched() {
            return self.was_model.clone();
        }
        let rev = self.weights_rev;
        match self.changed.as_mut().filter(|c| c.0 == rev)?.1.result.as_mut()? {
            Ok(m) => match run::body(m) {
                Got::Ready(b) => Some(b),
                _ => None,
            },
            Err(_) => None,
        }
    }

    fn measure(&mut self) {
        self.error = None;
        if self.was_model.is_some() && self.now_model().is_none() {
            self.ask_now = true;
            self.error = Some(tr("The changed model is still waking up. Try again in a moment."));
            return;
        }
        let pair = run::Pair { was: self.was_model.clone(), now: self.now_model(), edits: self.edits(), cut: self.touch(&self.cut_now()), table: self.table.clone(), data: self.exam.clone() };
        self.measuring = Some((self.rev, Job::spawn_model(move |p| run::measure(&pair, p)).named(&tr("Measuring both models"))));
    }

    /// Write the model as it stands; with `then`, open the copy and go to that page.
    fn keep(&mut self, out: &Path, then: Option<&'static str>) {
        let (edits, cut, out) = (self.edits(), self.cut_now(), out.to_path_buf());
        self.saved = None;
        // In a model that is not a language model the written weights are checked against the try.
        let turned = if self.found.as_ref().is_some_and(|f| !f.taps.is_empty()) && cut.touches() {
            let Some(now) = self.now_model() else {
                self.error = Some(tr("The model is still waking up. Try again in a moment."));
                return;
            };
            let question = self.asked.clone().unwrap_or_else(|| Question { text: self.question.trim().to_string(), other: self.beside.trim().to_string(), which: self.which, long: self.long as usize });
            Some(run::Turned { touch: self.touch(&cut), now, question, layers: cut.dirs.len() })
        } else {
            None
        };
        self.saving = Some((then, Job::spawn_model(move |p| run::keep(&edits, &cut, turned.as_ref(), &out, p)).named(&tr("Saving the changed model"))));
    }

    /// A name for the changed model beside the original's.
    fn copy_name(&self) -> String {
        let stem = self.path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
        let single = self.path.is_file() && self.path.extension().is_some_and(|e| e != "safetensors");
        match self.path.extension().filter(|_| single) {
            Some(e) => format!("{stem}-mindbreaker.{}", e.to_string_lossy()),
            None => format!("{}-mindbreaker", self.path.file_name().map(|s| s.to_string_lossy().trim_end_matches(".safetensors").to_string()).unwrap_or(stem)),
        }
    }

    /// Take the model as it stands to another page of the app: a changed one is written to a
    /// working copy first, which becomes the open model.
    fn go_on(&mut self, ctx: &mut Ctx, view: &'static str) {
        if !self.touched() && self.base.is_none() {
            ctx.go = Some(Target { view: view.into(), ..Default::default() });
            return;
        }
        let out = out_dir().join(format!("work-{}", stamp())).join(self.copy_name());
        self.keep(&out, Some(view));
    }

    /// Every page of the app runs the model as it stands, without a copy.
    fn use_it(&mut self, ctx: &mut Ctx) -> Result<(), String> {
        if self.cut.touches() {
            return Err(tr("A behaviour is changed too, and that lives in the weights only after saving. Save a copy and open it."));
        }
        if !self.table.touched() {
            return Err(tr("Nothing is changed yet."));
        }
        ctx.opening = Some(crate::opened::open_edited(self.edits()));
        Ok(())
    }

    /// Everything that runs beside the page: called once a frame.
    fn tick(&mut self, ctx: &mut Ctx, resting: bool) {
        if resting {
            if let Some(w) = self.dirty.take() {
                self.commit(w);
            }
        }
        self.waiting = None;
        // The model as it was.
        let needed = self.ask_now || self.asked.is_some() || self.finding.is_some();
        if self.was_model.is_none() && needed {
            match ctx.model.as_mut().map(run::body) {
                Some(Got::Ready(b)) => self.was_model = Some(b),
                Some(Got::Loading(k, m)) => self.waiting = Some((k, m)),
                Some(Got::Failed(e)) => {
                    self.error = Some(e);
                    (self.ask_now, self.asked) = (false, None);
                }
                None => return,
            }
        }
        // The model as it is now, woken when it is needed.
        if !self.table.touched() {
            self.changed = None;
        } else if self.asked.is_some() || self.ask_now {
            if resting && self.changed.as_ref().is_none_or(|c| c.0 != self.weights_rev) {
                // The one before goes first: two copies of a large model may not fit.
                self.now = None;
                self.changed = None;
                self.changed = Some((self.weights_rev, crate::opened::open_edited(self.edits())));
            }
            if let Some((_, j)) = self.changed.as_mut() {
                match j.done() {
                    None => self.waiting = Some(j.progress.get()),
                    Some(Err(e)) => {
                        self.error = Some(e.clone());
                        self.now = None;
                    }
                    Some(Ok(_)) => {
                        if let Some(Ok(m)) = j.result.as_mut() {
                            let edits = m.edits.clone();
                            match run::body(m) {
                                Got::Loading(k, s) => self.waiting = Some((k, s)),
                                Got::Failed(e) => self.error = Some(e),
                                // Weights were changed and the running model read none of them.
                                Got::Ready(_) if edits.is_some_and(|e| e.order.is_empty() && e.donors.is_empty() && !e.changes.is_empty() && e.used.load(std::sync::atomic::Ordering::Relaxed) == 0) => {
                                    self.error = Some(tr("What was changed does not reach the answers of this kind of model: it computes them from other numbers in its file."));
                                }
                                Got::Ready(_) => {}
                            }
                        }
                    }
                }
            }
        }
        for j in [self.was.as_mut().map(|w| &mut w.1), self.now.as_mut().map(|w| &mut w.1), self.other.as_mut().map(|w| &mut w.1)].into_iter().flatten() {
            j.done();
        }
        self.fit_examples();
        self.ask(resting);
        // What was found in the texts.
        if let Some(r) = self.finding.as_mut().and_then(Job::done).cloned() {
            self.finding = None;
            match r {
                Ok(f) => {
                    // The old behaviour goes back to nothing first, as a step of its own.
                    self.cut.strength = 0.0;
                    self.commit(tr("Behaviour changed"));
                    // Every step in time gets the new directions: none is about the old one any more.
                    let dirs: Vec<Vec<f32>> = f.floors.iter().map(|f| f.dir.clone()).collect();
                    for c in [&mut self.cut].into_iter().chain(self.last.iter_mut().chain(&mut self.done).chain(&mut self.undone).map(|s| &mut s.cut)) {
                        (c.dirs, c.from, c.centre, c.strength) = (dirs.clone(), f.best, f.best as f32, 0.0);
                    }
                    self.found = Some(f);
                    self.settle_homes();
                    self.look = if self.look == 0 { 2 } else { self.look };
                    // The answers are read against the new behaviour.
                    (self.was, self.now, self.other) = (None, None, None);
                }
                Err(e) => self.error = Some(e),
            }
        }
        let taught = self.teaching.as_mut().and_then(|t| t.1.done().cloned());
        if let (Some(r), Some((table, _))) = (taught, taught_table(&mut self.teaching)) {
            match r {
                Ok(l) => {
                    for (name, c) in &l.changes {
                        if let Some((id, rest)) = table.locate(name) {
                            let own = self.own_of(id);
                            if let Err(e) = self.table.fine(id, &rest, c.clone(), own.0.as_deref().map_or(&own.1, |s| s.tensors())) {
                                self.error = Some(why(e));
                            }
                        }
                    }
                    if !l.changes.is_empty() {
                        self.commit(tr("Taught with your data"));
                    }
                    self.taught = Some(l);
                }
                Err(e) => self.error = Some(e),
            }
        }
        if let Some((rev, r)) = self.measuring.as_mut().and_then(|(rev, j)| j.done().cloned().map(|r| (*rev, r))) {
            self.measuring = None;
            match r {
                Ok(r) => self.report = Some((rev, r)),
                Err(e) => self.error = Some(e),
            }
        }
        if let Some((then, r)) = self.saving.as_mut().and_then(|(t, j)| j.done().cloned().map(|r| (*t, r))) {
            self.saving = None;
            match r {
                Ok(j) => {
                    if let (Some(view), Some(f)) = (then, j.get("file").and_then(Json::as_str)) {
                        ctx.opening = Some(crate::open(f.into()));
                        ctx.go = Some(Target { view: view.into(), ..Default::default() });
                    }
                    self.saved = Some(j);
                }
                Err(e) => self.error = Some(e),
            }
        }
    }

    /// Ask what is to be asked, of every model whose answer is not there yet.
    fn ask(&mut self, resting: bool) {
        let Some(was) = self.was_model.clone() else { return };
        if self.ask_now {
            self.ask_now = false;
            self.asked = Some(Question { text: self.question.trim().to_string(), other: self.beside.trim().to_string(), which: self.which, long: self.long as usize });
        }
        let Some(q) = self.asked.clone() else { return };
        let reader: run::Reader = match (&was, &self.found) {
            (Body::Text(e), Some(f)) => Some((e.clone(), f.scale.clone(), f.best)),
            _ => None,
        };
        let go = |b: Body, c: run::Touch, k: usize, writing: &[Arc<Mutex<String>>; 3], name: String| {
            let (q, reader, out) = (q.clone(), reader.clone(), writing[k].clone());
            if let Ok(mut o) = out.lock() {
                o.clear();
            }
            Job::spawn_model(move |p| {
                run::read(&b, &q, &c, &reader, p, &|t| {
                    if let Ok(mut o) = out.lock() {
                        *o = t.to_string();
                    }
                    true
                })
            })
            .named(&name)
        };
        if self.was.as_ref().is_none_or(|w| w.0 != q) {
            self.was = Some((q.clone(), go(was, run::Touch::default(), 0, &self.writing, tr("Asking the model as it was"))));
        }
        if !self.touched() {
            (self.now, self.other) = (None, None);
            return;
        }
        if !resting {
            return;
        }
        let key = (self.rev, q.clone());
        let Some(now) = self.now_model() else { return };
        if self.now.as_ref().is_none_or(|n| n.0 != key) {
            self.now = Some((key.clone(), go(now.clone(), self.touch(&self.cut_now()), 1, &self.writing, tr("Asking the changed model"))));
        }
        let random = self.control && self.cut.strength != 0.0 && !self.cut.dirs.is_empty();
        if !random {
            self.other = None;
        } else if self.other.as_ref().is_none_or(|n| n.0 != key) {
            self.other = Some((key, go(now, self.touch(&self.cut_now().at_random(11)), 2, &self.writing, tr("Asking with a random push"))));
        }
    }

    fn reading(&self, k: usize) -> Option<&Result<Reading, String>> {
        match k {
            0 => self.was.as_ref().and_then(|w| w.1.result.as_ref()),
            1 => self.now.as_ref().filter(|n| n.0 .0 == self.rev).and_then(|w| w.1.result.as_ref()),
            _ => self.other.as_ref().filter(|n| n.0 .0 == self.rev).and_then(|w| w.1.result.as_ref()),
        }
    }

    /// A piece by what the assistant, the headset or a script calls it: its number in the list
    /// (from 1), or its name.
    fn piece_named(&self, j: Option<&Json>) -> Result<u32, String> {
        let j = j.ok_or("say which piece")?;
        let word = j.as_str().map(str::to_string).or_else(|| j.as_i64().map(|n| n.to_string())).unwrap_or_default();
        let byid = word.strip_prefix("id:").and_then(|w| w.parse::<u32>().ok()).filter(|i| self.table.get(*i).is_some());
        byid.or_else(|| word.parse::<usize>().ok().and_then(|n| self.table.pieces.get(n.wrapping_sub(1))).map(|p| p.id))
            .or_else(|| self.table.pieces.iter().find(|p| p.name == word || self.title(p).eq_ignore_ascii_case(&word)).map(|p| p.id))
            .ok_or_else(|| format!("there is no piece {word:?}; pieces are numbered 1 to {} from the way in to the way out", self.table.pieces.len()))
    }

    fn measured_json(m: &Measured) -> Json {
        obj! {
            "values" => m.values as i64, "zeros" => m.zeros as i64, "seconds" => m.seconds,
            "perplexity" => m.harm.map(|h| h.perplexity), "kl" => m.harm.map(|h| h.kl), "same_word" => m.harm.map(|h| h.same),
            "score" => m.score.map(|s| f64::from(s.0)), "examples" => m.score.map(|s| s.1 as i64)
        }
    }

    fn do_action(&mut self, ctx: &mut Ctx, action: &str, a: &Json) -> Result<String, String> {
        let num = |k: &str| a.get(k).and_then(Json::as_f64).map(|v| v as f32).filter(|v| v.is_finite());
        let word = |k: &str| a.get(k).and_then(Json::as_str).map(str::to_string);
        let on = |k: &str| a.get(k).and_then(Json::as_bool);
        match action {
            "select" => {
                let id = self.piece_named(a.get("piece"))?;
                self.choose(id);
                Ok(format!("{} is chosen", self.table.get(id).map(|p| self.title(p)).unwrap_or_default()))
            }
            "piece" => {
                let id = self.piece_named(a.get("piece"))?;
                let Some(p) = self.table.get_mut(id) else { return Err("no such piece".into()) };
                if let Some(v) = num("level") {
                    p.level = v.clamp(-2.0, 4.0);
                }
                if let Some(v) = num("times") {
                    p.level = (p.level * v).clamp(-2.0, 4.0);
                }
                if let Some(v) = num("noise") {
                    p.noise = v.clamp(0.0, 2.0);
                }
                if let Some(v) = num("prune") {
                    p.prune = v.clamp(0.0, 1.0);
                }
                let off = p.off;
                self.chosen = Some(id);
                if on("out").is_some_and(|o| o != off) {
                    if let Err(e) = self.toggle(id) {
                        // Refused as a whole: nothing of it stays.
                        if let Some(l) = &self.last {
                            self.table = l.table.clone();
                        }
                        return Err(e);
                    }
                }
                let name = self.table.get(id).map(|p| self.title(p)).unwrap_or_default();
                self.commit(trf("{} changed", &[&name]));
                Ok("changed".into())
            }
            "move" => {
                let id = self.piece_named(a.get("piece"))?;
                let spot = match (a.get("before"), a.get("with")) {
                    (_, Some(w)) => Spot::With(self.piece_named(Some(w))?),
                    (Some(b), _) => Spot::Before(self.piece_named(Some(b))?),
                    _ => Spot::End(self.table.get(id).and_then(|p| p.stack).ok_or("only blocks can move")?),
                };
                self.put(id, spot)?;
                Ok("moved".into())
            }
            "drop" => {
                let id = self.piece_named(a.get("piece"))?;
                let all = self.places();
                let from = all.iter().find(|p| p.id == id).ok_or("no such piece")?.p;
                let at = [from[0] + num("x").unwrap_or(0.0), from[1] + num("y").unwrap_or(0.0), from[2] + num("z").unwrap_or(0.0)];
                let l = self.letgo(&all, id, at);
                let words = self.says(id, l).0;
                if on("ask") != Some(true) {
                    if let stage::Letgo::Put(s) = l {
                        self.put(id, s)?;
                        self.ask_now = true;
                    }
                }
                Ok(words)
            }
            "double" => {
                let id = self.piece_named(a.get("piece"))?;
                self.double(id)?;
                Ok("doubled".into())
            }
            "graft" => {
                if let Some(m) = word("model") {
                    self.donor_path = m;
                    self.open_donor();
                    let started = std::time::Instant::now();
                    while self.donor.as_mut().is_some_and(Job::running) && started.elapsed().as_secs() < 5 {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                }
                self.donor_block = (a.get("block").and_then(Json::as_i64).unwrap_or(1).max(1) - 1) as usize;
                let before = a.get("before").map(|b| self.piece_named(Some(b))).transpose()?;
                self.graft(before)?;
                Ok("put in".into())
            }
            "weights" => {
                let id = self.piece_named(a.get("piece"))?;
                let p = self.table.get(id).ok_or("no such piece")?;
                let part = word("tensor").unwrap_or_default();
                let all = self.tensors(p);
                let (rest, t) = all.iter().find(|(r, t)| *r == part || t.name == part || r.trim_start_matches('.') == part).ok_or_else(|| format!("choose a tensor: {}", all.iter().map(|(r, _)| r.trim_start_matches('.')).collect::<Vec<_>>().join(", ")))?.clone();
                let (rows, cols) = shape(&t);
                let vector = t.shape.len() < 2;
                let place = |k: &str| a.get(k).and_then(Json::as_i64);
                let Some(by) = num("by").or(num("value")) else { return Err("say what to do: `by` (times this much), or `value` with `row` and `column`".into()) };
                let c = if let (Some(v), Some(r)) = (num("value"), place("row").or(place("column").filter(|_| vector))) {
                    let c = if vector { 0 } else { place("column").ok_or("give the `column` too")? };
                    let (h, w) = if vector { (rows * cols, 1) } else { (rows, cols) };
                    if r < 0 || c < 0 || r as usize >= h || c as usize >= w {
                        return Err(format!("the tensor is {h} × {w}, counted from 0"));
                    }
                    Change::Set(vec![(r as usize * w + c as usize, v)])
                } else if num("by").is_none() {
                    return Err("a `value` needs a `row`".into());
                } else if let (true, Some(r)) = (vector, word("rows").or(word("columns"))) {
                    Change::Rows { rows: places(&r, rows * cols)?, by }
                } else if let Some(r) = word("rows") {
                    Change::Rows { rows: places(&r, rows)?, by }
                } else if let Some(c) = word("columns") {
                    Change::Cols { cols: places(&c, cols)?, by }
                } else {
                    Change::Scale(by)
                };
                (self.chosen, self.part, self.tab) = (Some(id), rest.clone(), 1);
                self.error = None;
                self.fine(id, &rest, c, trf("{} changed", &[&t.name]));
                self.error.clone().map_or(Ok("changed".into()), Err)
            }
            "find" => {
                if let Some(i) = a.get("ready").and_then(Json::as_i64) {
                    let ready = self.was_model.as_ref().map_or(&texts::READY[..], texts::ready);
                    if ready.is_empty() {
                        return Err("this kind of model has no ready examples: give files in `with` and `without`".into());
                    }
                    self.preset = (i.max(1) as usize - 1).min(ready.len() - 1);
                    (self.with, self.without) = (ready[self.preset].1.into(), ready[self.preset].2.into());
                }
                if let (Some(x), Some(y)) = (word("with"), word("without")) {
                    self.preset = texts::READY.len();
                    (self.with, self.without) = (x, y);
                }
                self.tab = 2;
                self.find();
                self.error.clone().map_or(Ok("reading the examples".into()), Err)
            }
            "behaviour" => {
                if self.found.is_none() {
                    return Err("find a behaviour first".into());
                }
                match word("tool").as_deref() {
                    Some("remove") => self.cut.tool = Tool::Remove,
                    Some("push") => self.cut.tool = Tool::Push,
                    _ => {}
                }
                if let Some(v) = num("strength") {
                    self.cut.strength = if self.cut.tool == Tool::Push { v.clamp(-3.0, 3.0) } else { v.clamp(0.0, 2.0) };
                }
                if let Some(v) = num("centre") {
                    self.cut.centre = (v - 1.0).clamp(0.0, self.cut.dirs.len().max(1) as f32 - 1.0);
                }
                if let Some(v) = num("radius") {
                    self.cut.radius = v.clamp(0.1, 64.0);
                }
                for (k, slot) in [("attention", &mut self.cut.attention), ("mlp", &mut self.cut.mlp), ("keep_norm", &mut self.cut.keep_norm), ("control", &mut self.control)] {
                    if let Some(v) = on(k) {
                        *slot = v;
                    }
                }
                self.tab = 2;
                self.commit(tr("Behaviour changed"));
                Ok(format!("strength {:.2}", self.cut.strength))
            }
            "try" => {
                if let Some(q) = word("input") {
                    self.question = q;
                }
                if let Some(q) = word("other") {
                    self.beside = q;
                }
                if let Some(w) = a.get("which").and_then(Json::as_i64) {
                    self.which = Some(w.max(1) as usize - 1);
                }
                self.ask_now = true;
                Ok("asking both".into())
            }
            "teach" => {
                if let Some(d) = word("data") {
                    self.data = d;
                }
                if let Some(s) = num("steps") {
                    self.steps = s.clamp(5.0, 5000.0);
                }
                self.tab = 3;
                self.teach(ctx);
                self.error.clone().map_or(Ok("teaching".into()), Err)
            }
            "measure" => {
                if let Some(d) = word("data") {
                    self.exam = d;
                }
                self.tab = 4;
                self.measure();
                self.error.clone().map_or(Ok("measuring both".into()), Err)
            }
            "save" => {
                let out = word("path").map(PathBuf::from).unwrap_or_else(|| out_dir().join(format!("kept-{}", stamp())).join(self.copy_name()));
                if !self.touched() && self.base.is_none() {
                    return Err(tr("Nothing is changed yet."));
                }
                if out.extension().is_some_and(|e| e == recipe::EXTENSION) {
                    if self.cut.touches() {
                        return Err(tr("A behaviour is changed too, and that lives in the weights only after saving. Save a copy and open it."));
                    }
                    let j = modeldive_engine::edit::keep::save_recipe(&self.edits(), &out).map_err(|e| e.to_string())?;
                    self.saved = Some(j);
                } else {
                    self.keep(&out, None);
                }
                self.tab = 5;
                Ok(format!("saving to {}", out.display()))
            }
            "use" => self.use_it(ctx).map(|()| "opening the changed model everywhere".into()),
            "undo" => self.step_back(true).ok_or_else(|| "nothing to undo".into()),
            "redo" => self.step_back(false).ok_or_else(|| "nothing to redo".into()),
            "reset" => {
                self.put_back();
                Ok("the model is as it was opened".into())
            }
            "look" => {
                if let Some(i) = word("look").and_then(|w| LOOK_KEYS.iter().position(|k| *k == w)) {
                    self.look = i;
                }
                if let Some(v) = num("explode") {
                    self.explode = v.clamp(0.0, 1.0);
                }
                if let Some(i) = word("tab").and_then(|w| TAB_KEYS.iter().position(|k| *k == w)) {
                    self.tab = i;
                }
                Ok(format!("{}, explode {:.2}", LOOK_KEYS[self.look], self.explode))
            }
            "scene" => self.stage.op(a).ok_or_else(|| "no scene".into()),
            _ => Err(format!("unknown action {action}")),
        }
    }

    fn choose(&mut self, id: u32) {
        if self.chosen != Some(id) {
            self.chosen = Some(id);
            self.part.clear();
        }
    }
}

/// The cut without its directions, to tell whether a slider changed it.
struct Bare<'a>(&'a Cut);
impl std::fmt::Debug for Bare<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = self.0;
        // Without strength nothing else of it does anything.
        if !c.touches() {
            return write!(f, "nothing");
        }
        write!(f, "{:?} {} {} {} {} {} {} {} {:?}", c.tool, c.from, c.centre, c.radius, c.strength, c.attention, c.mlp, c.keep_norm, c.off)
    }
}

fn taught_table(t: &mut Option<(Table, Job<Lessons>)>) -> Option<(Table, Job<Lessons>)> {
    if t.as_ref().is_some_and(|t| t.1.result.is_some()) { t.take() } else { None }
}

/// A tensor as rows × columns: a vector is one row.
pub fn shape(t: &TensorInfo) -> (usize, usize) {
    if t.shape.len() < 2 {
        return (1, t.numel() as usize);
    }
    let r = t.shape[0].max(1) as usize;
    (r, t.numel() as usize / r)
}

fn out_dir() -> PathBuf {
    crate::settings::dir().join("mindbreaker")
}

/// Kinds whose last layer learns from examples in one go; the others learn by trying.
fn by_last_layer(m: &Opened) -> bool {
    matches!(m.kind, ModelKind::Network(_) | ModelKind::Encoder) || m.image_classifier
}

fn stamp() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl View for Mindbreaker {
    fn name(&self) -> &'static str {
        mark("Mindbreaker")
    }
    fn group(&self) -> &'static str {
        "Model"
    }
    fn section(&self) -> super::Section {
        super::Section::Run
    }
    fn hint(&self) -> &'static str {
        mark("Take any model apart by hand: drag blocks, paint weights, change behaviours, teach it, and compare it with the original")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        fn runs<T>(j: Option<&Job<T>>) -> bool {
            j.is_some_and(|j| j.result.is_none())
        }
        self.looking_inside()
            || self.ask_now && !self.own.is_empty()
            || self.waiting.is_some()
            || runs(self.was.as_ref().map(|w| &w.1))
            || runs(self.now.as_ref().map(|w| &w.1))
            || runs(self.other.as_ref().map(|w| &w.1))
            || self.finding.is_some()
            || self.teaching.is_some()
            || self.measuring.is_some()
            || self.saving.is_some()
            || runs(self.donor.as_ref())
            || runs(self.numbers.as_ref().map(|n| &n.job))
    }
    fn reset(&mut self) {
        let (tab, look, explode, control) = (self.tab, self.look, self.explode, self.control);
        *self = Mindbreaker { tab, look, explode, control, ..Default::default() };
    }
    fn context(&self, _ctx: &Ctx) -> String {
        if self.own.is_empty() {
            return "Mindbreaker: the model is not laid out yet.".into();
        }
        let mut s = format!("Mindbreaker: {} pieces, from the way in to the way out. The original file is never changed.\n", self.table.pieces.len());
        for (i, p) in self.table.pieces.iter().enumerate().take(120) {
            s += &format!("{}. {} ({} weights)", i + 1, p.name, p.numel);
            if p.off {
                s += " OUT";
            }
            for (k, v, plain) in [("level", p.level, 1.0), ("noise", p.noise, 0.0), ("prune", p.prune, 0.0)] {
                if v != plain {
                    s += &format!(" {k} {v:.2}");
                }
            }
            if !p.fine.is_empty() {
                s += &format!(" {} tensors edited", p.fine.len());
            }
            s.push('\n');
        }
        if let Some(f) = &self.found {
            s += &format!("Behaviour found in {} examples, clearest after layer {}; strength {:.2}\n", f.texts, f.best + 1, self.cut.strength);
        }
        for (k, n) in [(0, "As it was"), (1, "As it is now"), (2, "Random push")] {
            if let Some(Ok(r)) = self.reading(k) {
                s += &format!("{n}: {}\n", r.to_json().to_compact());
            }
        }
        if let Some((_, r)) = &self.report {
            s += &format!("Measured: was {} now {}\n", Self::measured_json(&r.was).to_compact(), Self::measured_json(&r.now).to_compact());
        }
        if let Some(e) = &self.error {
            s += &format!("Problem: {e}\n");
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let ok = |k: usize| self.reading(k).and_then(|r| r.as_ref().ok()).map(Reading::to_json);
        let alike = match (self.reading(0), self.reading(1)) {
            (Some(Ok(a)), Some(Ok(b))) => a.alike(b).map(f64::from),
            _ => None,
        };
        obj! {
            "pieces" => Json::Array(self.table.pieces.iter().enumerate().map(|(i, p)| obj! {
                "number" => i + 1, "id" => format!("id:{}", p.id), "name" => p.name.clone(), "title" => self.title(p), "block" => p.stack.is_some(), "weights" => p.numel as i64,
                "level" => f64::from(p.level), "noise" => f64::from(p.noise), "prune" => f64::from(p.prune), "out" => p.off, "edited" => p.fine.len()
            }).collect()),
            "chosen" => self.chosen.map(|c| format!("id:{c}")),
            "changed" => self.touched(),
            "can_undo" => self.done.len(), "can_redo" => self.undone.len(),
            "behaviour" => self.found.as_ref().map(|f| obj! { "best" => f.best + 1, "separation" => Json::Array(f.floors.iter().map(|x| Json::from(f64::from(x.fisher))).collect()), "strength" => f64::from(self.cut.strength) }),
            "was" => ok(0), "now" => ok(1), "random" => ok(2), "alike" => alike,
            "measured" => self.report.as_ref().map(|(rev, r)| obj! { "current" => *rev == self.rev, "was" => Self::measured_json(&r.was), "now" => Self::measured_json(&r.now), "moved" => Json::Array(r.moved.iter().map(|m| obj! { "piece" => m.name.clone(), "by" => f64::from(m.by) }).collect()) }),
            "taught" => self.taught.as_ref().map(|t| obj! { "before" => f64::from(t.before), "after" => f64::from(t.after), "examples" => t.taught, "kept_back" => t.kept_back }),
            "saved" => self.saved.clone(),
            "problem" => self.error.clone(),
            "busy" => self.busy()
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let piece = "The piece: its number in the list from 1, its name, or id:N from the page's data.";
        vec![
            A::new("select", mark("Choose a piece"), "Choose a block or layer of the model on the table.").any("piece", piece).req(),
            A::new("piece", mark("Turn a piece up, down or out"), "Change one block or layer: `level` (1 as it is, 0 silent), `noise` (random numbers added, as a share of the weights' spread), `prune` (share of the smallest weights set to zero), `out` (true takes it out of the model, false puts it back). The original file is never changed.").any("piece", piece).req().num("level", "From -2 to 4; 1 is as it is.").num("times", "How loud it is now, times this.").num("noise", "From 0 to 2.").num("prune", "From 0 to 1.").bool("out", "Take it out, or put it back."),
            A::new("move", mark("Move a piece"), "Put a block before another block, at the end, or let two pieces change places.").any("piece", piece).req().any("before", "The block it goes before.").any("with", "The piece it changes places with."),
            A::new("drop", mark("Let a piece go"), "Carry a piece by so much in the scene and let it go, as a hand or the mouse does: along the model it moves, away from the model it is taken out, back at its place it is put in again. With `ask` it only says what would happen.").any("piece", piece).req().num("x", "How far to the side.").num("y", "How far up.").num("z", "How far to the front.").bool("ask", "Only say what letting go here does."),
            A::new("double", mark("Double a block"), "Put a second copy of a block right after it.").any("piece", piece).req(),
            A::new("graft", mark("Bring a block from another model"), "Put a block of another model of the same shape into this one.").path("model", "The other model's file or folder (blank = the one already open for this).").int("block", "Which block of it, from 1.").any("before", "The block it goes before."),
            A::new("weights", mark("Change weights"), "Change the numbers of one tensor: whole (`by`), some rows or columns times `by`, or one number (`row`, `column`, `value`). Rows are units, channels or words.").any("piece", piece).req().str("tensor", "The tensor's name inside the piece.").req().str("rows", "Rows from 0, such as 0-15, 20.").str("columns", "Columns from 0.").num("by", "What they are multiplied by; 0 silences them.").int("row", "One number: its row, from 0.").int("column", "Its column, from 0.").num("value", "Its new value."),
            A::new("find", mark("Find a behaviour"), "Read examples that have a behaviour and examples that do not, and find where in the model the difference lives. Works for every kind of model with layers. An example is what the model reads: a text, the path of a picture, sound or table, a folder of them, or #3 for the third of the model's own examples.").int("ready", "One of the ready behaviours, from 1: cheerful or gloomy, formal or casual, sure or careful, polite or rude, story or facts.").str("with", "Own texts with it, one on each line.").str("without", "Own texts without it, one on each line.").long(),
            A::new("behaviour", mark("Take out or push a behaviour"), "Change the behaviour that was found: `remove` takes its direction out of what the blocks write, `push` adds it. The brush covers blocks around `centre`, as wide as `radius`.").choice("tool", "remove or push.", &["remove", "push"]).num("strength", "0 is nothing, 1 all of it.").num("centre", "The block in the middle of the brush, from 1.").num("radius", "How many blocks it reaches.").bool("attention", "Remove it from attention.").bool("mlp", "Remove it from the feed-forward part.").bool("keep_norm", "Keep the length of the weights as it was.").bool("control", "Also answer with a random direction of the same size."),
            A::new("try", mark("Ask both models"), "Give the same input to the model as it was and as it is now.").str("input", "A text, or a file for models that read pictures, sound or tables; blank is the model's own example.").str("other", "A second text for the models that read two: descriptions with commas, the text that holds the answer, or what to compare with.").int("which", "Which row, digit, node or moment of the example, from 1.").long(),
            A::new("teach", mark("Teach with data"), "Teach the model as it stands with data. Language models: texts or conversations. Every other kind: a table with what is asked and the answer in the last column, or a folder with one folder of pictures or sounds for each answer. Forecasters take a table of numbers over time; policies play their own game, recommenders and graph models use the data they came with, so theirs may be blank.").path("data", "The file or folder.").num("steps", "How long to teach.").long(),
            A::new("measure", mark("Measure both"), "Measure the model as it was and as it is now: weights, zeros, how far each piece moved, how well plain text is foreseen or how often answers are right on your data, and time.").path("data", "Data to test with (blank: ordinary text for language models).").long(),
            A::new("save", mark("Save the changed model"), "Write the changed model as a copy, or a small .mindbreaker file that opens it changed. The original stays as it is.").path("path", "Where to (blank: the app's own folder).").long(),
            A::new("use", mark("Use it in the whole app"), "Every page then runs the changed model."),
            A::new("undo", mark("Undo"), "Undo the last change of the model."),
            A::new("redo", mark("Redo"), "Do the last undone change again."),
            A::new("reset", mark("Put everything back"), "The model as it was opened."),
            A::new("look", mark("Change the picture"), "How the model is drawn and which tools show.").choice("look", "How it is drawn.", &LOOK_KEYS).num("explode", "0 together, 1 far apart.").choice("tab", "Which tools show.", &TAB_KEYS),
            super::f3d::scene_spec("The model on the table: one slab for each block and layer. Select, isolate, orbit, spin, walk, stats."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if !self.actions().iter().any(|a| a.name == action) {
            return None;
        }
        self.lay(ctx);
        if self.own.is_empty() {
            return Some(tr("Open a model first."));
        }
        Some(self.do_action(ctx, action, args).unwrap_or_else(|e| format!("error: {e}")))
    }
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        let mut s = self.stage.scene()?;
        // In a headset the two answers stand beside the model.
        let mut text = String::new();
        for (k, name) in [(0, tr("As it was")), (1, tr("As it is now"))] {
            if let Some(Ok(r)) = self.reading(k) {
                let said = if !r.text.is_empty() { r.text.clone() } else { r.says.iter().take(3).map(|(n, v)| format!("{n} {}", crate::util::num(f64::from(*v)))).collect::<Vec<_>>().join(" · ") };
                if !said.is_empty() {
                    text.push_str(&format!("{name}: {said}\n"));
                }
            }
        }
        if !text.is_empty() {
            let top = s.nodes.iter().map(|n| n.p[1]).fold(0.0, f32::max);
            s.nodes.push(crate::xr::scene::Node::panel("P.text", [0.0, top + 0.3, 0.0], 0.9, 0.16).label(tr("Both answers")).info(text.trim().to_string()));
        }
        Some(s)
    }
    fn wants_path(&self) -> bool {
        self.choosing.is_some()
    }
    fn cancel_path(&mut self) {
        self.choosing = None;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        match self.choosing.take() {
            Some(Choosing::Question) => {
                self.question = path.into();
                self.ask_now = true;
            }
            Some(Choosing::Data) => self.data = path.into(),
            Some(Choosing::Measure) => self.exam = path.into(),
            Some(Choosing::Donor) => {
                self.donor_path = path.into();
                self.open_donor();
            }
            Some(Choosing::Save { .. }) | None => {}
        }
    }
    fn save_to(&mut self, _ctx: &mut Ctx, path: &str) {
        let Some(Choosing::Save { file }) = self.choosing.take() else { return };
        let mut out = PathBuf::from(path);
        if file {
            out = modeldive_engine::edit::keep::recipe_path(&out);
            match modeldive_engine::edit::keep::save_recipe(&self.edits(), &out) {
                Ok(j) => self.saved = Some(j),
                Err(e) => self.error = Some(e.to_string()),
            }
        } else {
            self.keep(&out, None);
        }
    }
    fn undo_depth(&self) -> usize {
        self.done.len()
    }
    fn redo_depth(&self) -> usize {
        self.undone.len()
    }
    fn undo_label(&self) -> Option<String> {
        self.last.as_ref().filter(|_| !self.done.is_empty()).map(|l| l.what.clone())
    }
    fn redo_label(&self) -> Option<String> {
        self.undone.last().map(|l| l.what.clone())
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.step_back(true).map(|w| trf("Undone: {}", &[&w]))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.step_back(false).map(|w| trf("Done again: {}", &[&w]))
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.lay(ctx);
        self.page(ui, ctx, r);
    }
}
