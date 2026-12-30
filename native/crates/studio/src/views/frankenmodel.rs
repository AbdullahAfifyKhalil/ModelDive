//! Franken-model: stack slices of layers from models of the same width into a new model. The
//! recipe is checked before anything is written (does every slice fit, and if not, why), and the
//! result is tried after: how well it reads a text and what it writes, beside the models it was
//! made from. The writing is in `engine::weights::franken`.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json, Source};
use modeldive_engine::weights::franken::{self, Slice};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, NoticeKind, Ui};

use super::super::creative5::depth_parts::{self as parts, short, Trial};
use super::super::{ActionSpec, Section, View};
use crate::catalog::spec::{object, t as ty};
use crate::components::{act, stagecraft};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::util;
use crate::Ctx;

/// Ready-made recipes over the first model.
const RECIPES: [&str; 5] = [mark("The model as it is"), mark("Drop the middle third"), mark("Every second layer out"), mark("Repeat the middle third"), mark("The first half only")];
const RECIPE_KEYS: [&str; 5] = ["same", "drop_middle", "every_second", "repeat_middle", "first_half"];

fn recipe(k: usize, n: usize) -> Vec<(usize, usize)> {
    let (a, b) = (n / 3, n - n / 3);
    let v = match k {
        1 => vec![(0, a.max(1)), (b.max(1), n)],
        2 => (0..n).step_by(2).map(|l| (l, l + 1)).collect(),
        3 => vec![(0, b), (a, n)],
        4 => vec![(0, n.div_ceil(2))],
        _ => vec![(0, n)],
    };
    v.into_iter().filter(|s| s.1 > s.0 && s.1 <= n).collect()
}

struct Row {
    path: String,
    start: f32,
    end: f32,
    layers: usize,
    counted: String,
}

impl Row {
    fn new(path: &str) -> Row {
        let mut s = Row { path: path.to_string(), start: 0.0, end: 0.0, layers: 0, counted: String::new() };
        s.count();
        s.end = s.layers as f32;
        s
    }
    /// The model's layer count, reread when its path changes.
    fn count(&mut self) {
        if self.counted == self.path {
            return;
        }
        self.counted = self.path.clone();
        self.layers = modeldive_engine::gguf::open(Path::new(self.path.trim())).map(|s| franken::layer_count(&*s)).unwrap_or(0);
        self.end = self.end.min(self.layers as f32);
    }
    fn slice(&self) -> Slice {
        Slice { model: PathBuf::from(self.path.trim()), start: self.start.round() as usize, end: self.end.round() as usize }
    }
}

/// What the plan says before anything is written.
#[derive(Clone, Debug, Default)]
struct Fit {
    tensors: usize,
    params: f64,
    /// Settings that differ between the models although the shapes agree.
    doubts: Vec<String>,
}

/// Settings that change what the same weights compute.
const SETTINGS: [&str; 7] = ["model_type", "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act", "rope_theta", "rms_norm_eps"];

fn check(slices: &[Slice]) -> Result<Fit, String> {
    let sources: Vec<Box<dyn Source>> = slices.iter().map(|s| modeldive_engine::gguf::open(&s.model)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
    let picks = franken::plan(slices, &sources).map_err(|e| e.to_string())?;
    let first = sources[0].config();
    let mut doubts = Vec::new();
    for (s, src) in slices.iter().zip(&sources).skip(1) {
        let c = src.config();
        for k in SETTINGS {
            if let (Some(a), Some(b)) = (first.get(k), c.get(k)) {
                let line = trf("{}: {} is {}, and {} in the first model.", &[&modeldive_core::source::display_name(&s.model), &k, &b.to_compact(), &a.to_compact()]);
                if a != b && !doubts.contains(&line) {
                    doubts.push(line);
                }
            }
        }
    }
    Ok(Fit { tensors: picks.len(), params: picks.iter().map(|p| p.shape.iter().product::<u64>() as f64).sum(), doubts })
}

enum Event {
    Wrote(Option<usize>),
    Done(Json),
    Tried(String, Result<Trial, String>),
    Failed(String),
}

pub struct Franken {
    rows: Vec<Row>,
    out: String,
    prompt: String,
    text: String,
    stream: Option<Stream<Event>>,
    written: Vec<usize>,
    result: Option<Json>,
    /// (name, trial): the models it was made from, then the new one.
    trials: Vec<(String, Result<Trial, String>)>,
    error: Option<String>,
    fit: Option<Result<Fit, String>>,
    checking: Option<Job<Fit>>,
    /// The recipe `fit` speaks of.
    checked: String,
}

impl Default for Franken {
    fn default() -> Self {
        Franken { rows: Vec::new(), out: String::new(), prompt: "The old captain".into(), text: parts::PLAIN_TEXT.into(), stream: None, written: Vec::new(), result: None, trials: Vec::new(), error: None, fit: None, checking: None, checked: String::new() }
    }
}

/// How the new model compares with the best of its sources, from their bits per character.
fn judge(trials: &[(String, Result<Trial, String>)]) -> Option<(String, bool)> {
    let (new, old) = trials.split_last()?;
    let new = new.1.as_ref().ok()?;
    let best = old.iter().filter_map(|t| t.1.as_ref().ok()).map(|t| t.bits).fold(f64::INFINITY, f64::min);
    if !best.is_finite() {
        return None;
    }
    let (n, b) = (format!("{:.2}", new.bits), format!("{best:.2}"));
    Some(if !new.bits.is_finite() {
        (tr("The new model's answers are not numbers: this stack does not work."), false)
    } else if new.bits <= best * 1.02 {
        (trf("The new model reads the text as well as before: {} bits per character, against {}.", &[&n, &b]), true)
    } else if new.bits <= best * 1.3 {
        (trf("The new model lost some of its skill: {} bits per character, against {}. Fine-tuning may bring it back.", &[&n, &b]), true)
    } else {
        (trf("The new model lost most of its skill: {} bits per character, against {}. Without training it is of little use.", &[&n, &b]), false)
    })
}

impl Franken {
    fn slices(&self) -> Vec<Slice> {
        self.rows.iter().map(Row::slice).filter(|s| s.end > s.start).collect()
    }
    fn layers(&self) -> usize {
        self.slices().iter().map(|s| s.end - s.start).sum()
    }
    fn spec(&self) -> String {
        self.slices().iter().map(|s| format!("{}:{}-{}", s.model.display(), s.start, s.end)).collect::<Vec<_>>().join(",")
    }
    /// Each source once, in order.
    fn sources(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = Vec::new();
        for s in self.slices() {
            if !v.contains(&s.model) {
                v.push(s.model);
            }
        }
        v
    }
    fn use_recipe(&mut self, k: usize) {
        let Some(first) = self.rows.first() else { return };
        let (path, n) = (first.path.clone(), first.layers);
        let list = recipe(k, n);
        if !list.is_empty() {
            self.rows = list.into_iter().map(|(a, b)| Row { path: path.clone(), start: a as f32, end: b as f32, layers: n, counted: path.clone() }).collect();
        }
    }
    fn set(&mut self, spec: &str) -> Result<(), String> {
        let mut rows = Vec::new();
        for s in spec.split(',').filter(|s| !s.trim().is_empty()) {
            let sl = franken::parse_slice(s.trim()).map_err(|e| e.to_string())?;
            let mut row = Row::new(&sl.model.display().to_string());
            if row.layers < sl.end {
                return Err(format!("{} has {} layers; the slice asks for {}-{}", sl.model.display(), row.layers, sl.start, sl.end));
            }
            (row.start, row.end) = (sl.start as f32, sl.end as f32);
            rows.push(row);
        }
        if rows.is_empty() {
            return Err("give at least one slice, PATH:START-END".into());
        }
        self.rows = rows;
        Ok(())
    }
    fn build(&mut self) -> bool {
        if self.stream.is_some() {
            return false;
        }
        let slices = self.slices();
        if slices.is_empty() || self.out.trim().is_empty() {
            self.error = Some(tr("Give at least one slice of layers and where to write the model."));
            return false;
        }
        self.written.clear();
        self.trials.clear();
        self.result = None;
        self.run(Some(slices));
        true
    }
    /// Build (when there are slices to build), then try the sources and the result.
    fn run(&mut self, slices: Option<Vec<Slice>>) {
        let out = PathBuf::from(self.out.trim());
        let made = self.result.as_ref().and_then(|j| j.get("file")).and_then(Json::as_str).map(PathBuf::from);
        let (sources, prompt, text) = (self.sources(), self.prompt.clone(), self.text.clone());
        self.error = None;
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let mut file = made;
                    if let Some(slices) = &slices {
                        let r = franken::run(slices, &out, &|f, what| p.set(f as f32 * 0.6, what.to_string()), &mut |pick| {
                            send(Event::Wrote(pick.layer));
                        });
                        match r {
                            Ok(j) => {
                                file = j.get("file").and_then(Json::as_str).map(PathBuf::from);
                                send(Event::Done(j));
                            }
                            Err(e) => {
                                send(Event::Failed(e.to_string()));
                                return;
                            }
                        }
                    }
                    let Some(file) = file else { return };
                    let from = if slices.is_some() { 0.6 } else { 0.0 };
                    let all = sources.len() + 1;
                    for (i, path) in sources.iter().chain(std::iter::once(&file)).enumerate() {
                        let name = if i + 1 == all { tr("The new model") } else { modeldive_core::source::display_name(path) };
                        p.set(from + (1.0 - from) * i as f32 / all as f32, trf("Trying {}", &[&name]));
                        if !send(Event::Tried(name, parts::try_model(path, &text, &prompt, 40, p))) || p.cancelled() {
                            return;
                        }
                    }
                },
                Event::Failed,
            )
            .named(&tr("Franken-model")),
        );
    }
    fn pump(&mut self, ctx: &mut Ctx) {
        if self.checking.as_mut().is_some_and(|j| j.done().is_some()) {
            self.fit = self.checking.take().and_then(|j| j.result.clone());
        }
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for e in s.items.drain(..) {
            match e {
                Event::Wrote(Some(l)) => {
                    if !self.written.contains(&l) {
                        self.written.push(l)
                    }
                }
                Event::Wrote(None) => {}
                Event::Done(j) => {
                    ctx.notify(NoticeKind::Success, trf("Franken-model written: {}", &[&j.get("file").and_then(Json::as_str).unwrap_or_default()]));
                    self.result = Some(j);
                }
                Event::Tried(n, t) => self.trials.push((n, t)),
                Event::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }
    fn ensure(&mut self, ctx: &Ctx) {
        if !self.rows.is_empty() {
            return;
        }
        if let Ok(spec) = std::env::var("MODELDIVE_FRANKEN") {
            let _ = self.set(&spec);
        }
        if self.rows.is_empty() {
            if let Some(m) = &ctx.model {
                self.rows.push(Row::new(&m.path.display().to_string()));
                // An example that changes something, when there are layers enough.
                if self.rows[0].layers >= 6 {
                    self.use_recipe(1);
                }
            }
        }
        if self.out.is_empty() {
            self.out = std::env::var("MODELDIVE_FRANKEN_OUT").ok().or_else(|| ctx.model.as_ref().map(|m| {
                let dir = if m.path.is_dir() { m.path.clone() } else { m.path.parent().map(Path::to_path_buf).unwrap_or_default() };
                format!("{}-franken", dir.display())
            })).unwrap_or_default();
        }
    }
    /// Ask again whether the recipe fits when it changed.
    fn recheck(&mut self) {
        let spec = self.spec();
        if spec == self.checked || self.checking.is_some() {
            return;
        }
        self.checked = spec;
        self.fit = None;
        let slices = self.slices();
        if !slices.is_empty() {
            self.checking = Some(Job::spawn(move |_| check(&slices)));
        }
    }
}

impl View for Franken {
    fn name(&self) -> &'static str {
        mark("Franken-model")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn section(&self) -> Section {
        Section::Build
    }
    fn hint(&self) -> &'static str {
        mark("Stack slices of layers from models of the same width into a new, deeper or shallower model")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let fit = match &self.fit {
            Some(Ok(f)) => format!("The slices fit: {} tensors, {} parameters.{}", f.tensors, util::count(f.params), f.doubts.iter().map(|d| format!(" But {d}")).collect::<String>()),
            Some(Err(e)) => format!("They do not fit: {e}."),
            None => String::new(),
        };
        let mut s = format!("Franken-model: {} layers from slices [{}] to {}. {fit} {}", self.layers(), self.spec(), self.out, self.result.as_ref().map_or(String::new(), |j| format!("Written: {}", j.to_compact())));
        for (n, t) in &self.trials {
            s += &match t {
                Ok(t) => format!(" {n}: {:.3} bits per character, writes {:?}.", t.bits, short(&t.writes, 120)),
                Err(e) => format!(" {n} could not be tried: {e}."),
            };
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let slices: Vec<Json> = self.slices().iter().map(|s| obj! { "model" => s.model.display().to_string(), "start" => s.start as i64, "end" => s.end as i64 }).collect();
        let trials = self.trials.iter().map(|(n, t)| match t {
            Ok(t) => obj! { "model" => n.clone(), "bits_per_character" => t.bits, "perplexity" => t.perplexity, "tokens" => t.tokens, "writes" => t.writes.clone() },
            Err(e) => obj! { "model" => n.clone(), "error" => e.clone() },
        });
        obj! { "slices" => slices, "layers" => self.layers() as i64, "output" => self.out.clone(), "building" => self.stream.is_some(), "fits" => self.fit.as_ref().map(Result::is_ok), "why_not" => self.fit.as_ref().and_then(|f| f.as_ref().err().cloned()), "parameters" => self.fit.as_ref().and_then(|f| f.as_ref().ok()).map(|f| f.params), "doubts" => self.fit.as_ref().and_then(|f| f.as_ref().ok()).map(|f| f.doubts.clone()), "result" => self.result.clone(), "prompt" => self.prompt.clone(), "tried" => Json::Array(trials.collect()), "says" => judge(&self.trials).filter(|_| self.stream.is_none()).map(|v| v.0), "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let data = object(&[("fits", ty("boolean", "Whether the slices can be stacked.")), ("why_not", ty("string", "The reason when they cannot.")), ("doubts", ty("array", "Settings that differ although the shapes agree.")), ("result", ty("object", "The file written, its layers, tensors and bytes.")), ("tried", ty("array", "Bits per character, perplexity and a continuation for every source and for the new model.")), ("says", ty("string", "The comparison in one sentence."))]);
        vec![
            A::new("recipe", mark("Check a recipe"), "Set the slices and say whether they fit, without writing anything: give them, or a ready recipe over the first model.").str("slices", "Comma-separated PATH:START-END slices (half-open).").choice("ready", "A ready recipe.", &RECIPE_KEYS).returns("data", data.clone()),
            A::new("build", mark("Build a franken-model"), "Stack slices of layers from one or more models of the same width into a new safetensors model (mergekit's passthrough): layers are renumbered in order, embeddings / final norm / output head come from the first slice's model, config.json's layer count is updated. Ranges are half-open, like mergekit's layer_range. Then the sources and the result are scored on a text and continue a prompt.")
                .str("slices", "Comma-separated PATH:START-END slices, e.g. /m/a:0-16,/m/b:8-24.").req()
                .path("output", "Folder (or .safetensors path) to write.").req()
                .str("prompt", "What each model continues.").str("text", "The text each is scored on.")
                .long().returns("data", data.clone()),
            A::new("try", mark("Try the new model again"), "Score the sources and the model just built on another text or prompt.").str("prompt", "What each model continues.").str("text", "The text each is scored on.").long().returns("data", data),
            A::new("open", mark("Open the new model"), "Open the model just built."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        if let Some(p) = s("prompt") {
            self.prompt = p;
        }
        if let Some(t) = s("text") {
            self.text = t;
        }
        match action {
            "recipe" => {
                self.ensure(ctx);
                if let Some(Err(e)) = s("slices").map(|v| self.set(&v)) {
                    return Some(e);
                }
                if let Some(k) = s("ready").and_then(|r| RECIPE_KEYS.iter().position(|k| *k == r)) {
                    self.use_recipe(k);
                }
                self.checking = None;
                self.checked = self.spec();
                let fit = check(&self.slices());
                let say = match &fit {
                    Ok(f) => format!("it fits: {} layers, {} parameters{}", self.layers(), util::count(f.params), f.doubts.iter().map(|d| format!("; {d}")).collect::<String>()),
                    Err(e) => format!("it does not fit: {e}"),
                };
                self.fit = Some(fit);
                Some(say)
            }
            "build" => {
                if let Err(e) = self.set(&s("slices").unwrap_or_default()) {
                    return Some(e);
                }
                self.out = s("output").unwrap_or_default();
                Some(if self.build() { format!("building {} layers into {}", self.layers(), self.out) } else { self.error.clone().unwrap_or_else(|| "a build is already running".into()) })
            }
            "try" => {
                if self.result.is_none() || self.stream.is_some() {
                    return Some("build a model first".into());
                }
                self.trials.clear();
                self.run(None);
                Some("trying the models".into())
            }
            "open" => {
                let f = self.result.as_ref().and_then(|j| j.get("file")).and_then(Json::as_str).map(PathBuf::from);
                Some(match f {
                    Some(f) => {
                        let say = format!("opening {}", f.display());
                        ctx.opening = Some(crate::open(f));
                        say
                    }
                    None => "build a model first".into(),
                })
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.ensure(ctx);
        // By itself it only writes where it was told to.
        if std::env::var("MODELDIVE_AUTOSTART").is_ok() && std::env::var("MODELDIVE_FRANKEN_OUT").is_ok() && self.result.is_none() && self.stream.is_none() && self.error.is_none() && self.written.is_empty() {
            self.build();
        }
        self.pump(ctx);
        self.recheck();
        ui.state.animating |= self.stream.is_some() || self.checking.is_some();
        let body = super::super::header(ui, r, &tr("Franken-model"), &tr("Stack slices of layers, from this model or others of the same width, into a new model. Repeating middle layers makes a deeper model; dropping some makes a smaller one. The result is untrained, so it is tried beside the models it came from."));
        ui.scroll(id("franken-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let wide = page.w >= 640.0;
            // The recipe on the leading side, the stacking itself over the whole height beside it.
            let left_w = if wide { (page.w * 0.44).floor() } else { page.w };
            let left = ui.at(page, 0.0, left_w, page.y, page.h);
            let mut y = page.y + self.slices_ui(ui, ctx, left);
            y += self.verdict_ui(ui, left, y);
            let tower = if wide { ui.at(page, left_w + 16.0, page.w - left_w - 16.0, page.y, (body.h - 12.0).max(320.0)) } else { Rect::new(page.x, y, page.w, 340.0) };
            self.tower(ui, tower);
            if !wide {
                y = tower.bottom() + 12.0;
            }
            y += self.trials_ui(ui, ctx, Rect::new(left.x, y, left.w, 100.0));
            let y = y.max(tower.bottom() - 6.0);
            y + 10.0 - page.y
        });
    }
}

impl Franken {
    fn slices_ui(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        let mut y = r.y;
        // A ready recipe, or a slice of one's own.
        let names: Vec<String> = std::iter::once(tr("Start from a recipe…")).chain(RECIPES.iter().map(|s| tr_dyn(s))).collect();
        let add = tr("Add a slice");
        let aw = ui.button_width(&add);
        if let Some(i) = act::dropdown(ui, "recipe", id("fr-recipe"), ui.at(r, 0.0, (r.w - aw - 10.0).min(260.0), y, 30.0), &names, 0) {
            if i > 0 && !running {
                self.use_recipe(i - 1);
            }
        }
        if act::button_enabled(ui, "recipe", ui.at(r, r.w - aw, aw, y, 30.0), &add, ButtonKind::Normal, !running) {
            let p = self.rows.last().map(|r| r.path.clone()).or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string())).unwrap_or_default();
            self.rows.push(Row::new(&p));
        }
        y += 42.0;
        let mut remove = None;
        let label = tr("Remove");
        let rw = ui.button_width(&label);
        for (i, row) in self.rows.iter_mut().enumerate() {
            let card = Rect::new(r.x, y, r.w, 80.0);
            ui.card(card);
            let inner = card.inset(11.0);
            let dot = ui.at(inner, 0.0, 10.0, inner.y + 8.0, 10.0);
            ui.canvas.fill_round_rect(dot, 2.0, t.palette[i % 8]);
            act::text_field(ui, "recipe", id(&format!("fr-path{i}")), ui.at(inner, 18.0, inner.w - rw - 28.0, inner.y, 26.0), &mut row.path, &tr("Model path…"));
            if act::button_enabled(ui, "recipe", ui.at(inner, inner.w - rw, rw, inner.y, 26.0), &label, ButtonKind::Normal, !running) {
                remove = Some(i);
            }
            row.count();
            let n = row.layers.max(1) as f32;
            let says = if row.layers == 0 { tr("no layers found here") } else { trf("layers {} to {} of {}", &[&(row.start as usize), &((row.end as usize).saturating_sub(1)), &row.layers]) };
            let tw = ui.text_width(&says, 12.0, Font::Medium) + 8.0;
            let line = Rect::new(inner.x, inner.y + 33.0, inner.w, 26.0);
            let sw = ((inner.w - tw - 22.0) / 2.0).max(40.0);
            act::slider(ui, "recipe", id(&format!("fr-s{i}")), ui.at(line, 0.0, sw, line.y, 26.0), &mut row.start, 0.0, n);
            act::slider(ui, "recipe", id(&format!("fr-e{i}")), ui.at(line, sw + 10.0, sw, line.y, 26.0), &mut row.end, 0.0, n);
            row.start = row.start.round().min(n - 1.0).max(0.0);
            row.end = row.end.round().max(row.start + 1.0).min(n);
            ui.label(ui.at(line, inner.w - tw, tw, line.y, 26.0), &says, 12.0, Font::Medium, if row.layers == 0 { t.critical } else { t.ink });
            y += 90.0;
        }
        if let Some(i) = remove {
            self.rows.remove(i);
        }
        let build = tr("Build and try it");
        let bw = ui.button_width(&build);
        act::text_field(ui, "build", id("fr-out"), ui.at(r, 0.0, r.w - bw - 10.0, y, 30.0), &mut self.out, &tr("Where to write the new model…"));
        let fits = matches!(self.fit, Some(Ok(_)));
        if act::button_enabled(ui, "build", ui.at(r, r.w - bw, bw, y, 30.0), &build, ButtonKind::Primary, !running && fits && !self.out.trim().is_empty()) {
            self.build();
        }
        y + 42.0 - r.y
    }

    /// Whether the recipe fits, and how the work goes. `r` gives the column, `y` where to start.
    fn verdict_ui(&mut self, ui: &mut Ui, r: Rect, y: f32) -> f32 {
        let t = ui.theme.clone();
        let top = y;
        let mut y = y;
        let at = |y: f32| Rect::new(r.x, y, r.w, 20.0);
        match &self.fit {
            Some(Ok(f)) => {
                let same = self.sources().len() == 1 && self.rows.first().is_some_and(|x| recipe(0, x.layers) == self.slices().iter().map(|s| (s.start, s.end)).collect::<Vec<_>>());
                y += parts::say(ui, at(y), &trf("The slices fit: {} layers, {} tensors, {} parameters.", &[&self.layers(), &f.tensors, &util::count(f.params)]), t.good);
                if same {
                    y += parts::say(ui, at(y), &tr("This is the whole model once, so the result would be a copy. Change a slice, or choose a recipe."), t.ink2);
                }
                if !f.doubts.is_empty() {
                    y += parts::warn(ui, at(y), &trf("The shapes agree but these settings do not, and the first model's are used for every layer. {}", &[&f.doubts.join(" ")]));
                }
            }
            Some(Err(e)) => y += parts::warn(ui, at(y), &trf("This cannot be built: {}", &[e])),
            None => {}
        }
        if let Some(s) = &self.stream {
            let (k, what) = s.progress.get();
            y += parts::working(ui, Rect::new(r.x, y, r.w, 24.0), k, &what);
        }
        if let Some(e) = &self.error {
            y += parts::say(ui, at(y), e, t.critical);
        }
        y - top
    }

    /// The stacking: the layers of each source on one side, the new model on the other, and a
    /// band from every layer taken to where it goes. The first layer is the lowest.
    fn tower(&self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        stagecraft::ground(ui, r);
        let running = self.stream.is_some();
        let slices = self.slices();
        let total = self.layers().max(1);
        // The sources, each once, in the order they are first used.
        let mut from: Vec<(PathBuf, usize)> = Vec::new();
        for row in &self.rows {
            let path = PathBuf::from(row.path.trim());
            if row.layers > 0 && !from.iter().any(|f| f.0 == path) {
                from.push((path, row.layers));
            }
        }
        let (top, foot) = (r.y + 48.0, r.bottom() - 16.0);
        let thick = (r.w * 0.27).min(230.0);
        let (lx, rx) = (18.0, r.w - 18.0 - thick);
        let names: Vec<String> = from.iter().map(|f| modeldive_core::source::display_name(&f.0)).collect();
        let all: usize = from.iter().map(|f| f.1).sum::<usize>().max(1);
        let gap = 14.0 * from.len().saturating_sub(1) as f32;
        // One height for a layer on both sides, so that a deeper model is a higher stack.
        let h = ((foot - top - gap) / all as f32).min((foot - top) / total as f32).min(110.0);
        // A low stack stands in the middle of the room.
        let high = (all as f32 * h + gap).max(total as f32 * h);
        let foot = foot - (foot - top - high).max(0.0) / 2.0;
        let slab = |ui: &mut Ui, x: f32, y: f32, c: modeldive_ui::Color| {
            let b = ui.at(r, x, thick, y + h * 0.06, h * 0.88);
            ui.canvas.fill_round_rect(b, (h * 0.18).min(6.0), c);
            b
        };
        let over = (foot - high - 34.0).max(r.y + 14.0);
        let head = |ui: &mut Ui, x: f32, s: &str| {
            let b = ui.at(r, x - 6.0, thick + 12.0, over, 20.0);
            ui.label_center(b, s, 13.0, Font::Bold, t.ink);
            ui.tooltip(b, s.to_string());
        };
        head(ui, lx, &names.join(" + "));
        head(ui, rx, &trf("New model: {} layers", &[&self.layers()]));
        // Where a source's layer lies.
        let mut base = Vec::new();
        let mut y = foot;
        for (_, n) in &from {
            base.push(y);
            y -= *n as f32 * h + 14.0;
        }
        let used = |f: usize, l: usize| slices.iter().position(|s| s.model == from[f].0 && (s.start..s.end).contains(&l));
        for (f, (_, n)) in from.iter().enumerate() {
            for l in 0..*n {
                let on = used(f, l);
                let c = on.map_or(t.track, |s| t.palette[s % 8].mix(t.surface, 0.35));
                let b = slab(ui, lx, base[f] - (l + 1) as f32 * h, c);
                if h >= 15.0 {
                    ui.label_center(b, &trf("layer {}", &[&l]), 11.0f32.min(h * 0.6), Font::Medium, if on.is_some() { t.ink } else { t.muted });
                }
                ui.tooltip(b, format!("{} · {}", names[f], trf("layer {}", &[&l])));
            }
        }
        let grown = parts::grow(ui, id("franken-grow"), id(&format!("{:?}", slices.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>())), 0.9);
        let mut k = 0;
        for (si, s) in slices.iter().enumerate() {
            let c = t.palette[si % 8];
            let f = from.iter().position(|f| f.0 == s.model);
            let name = modeldive_core::source::display_name(&s.model);
            for l in s.start..s.end {
                let done = self.result.is_some() || self.written.contains(&k) || !running;
                let come = (grown * total as f32 - k as f32).clamp(0.0, 1.0);
                let to = foot - (k + 1) as f32 * h;
                if let Some(f) = f {
                    let a = base[f] - (l + 1) as f32 * h;
                    let (x0, x1) = (lx + thick + 2.0, rx - 2.0);
                    let pts: Vec<(f32, f32)> = (0..=(18.0 * come) as usize).map(|q| { let u = q as f32 / 18.0; let v = u * u * (3.0 - 2.0 * u); (ui.at(r, x0 + (x1 - x0) * u, 0.0, 0.0, 0.0).x, a + (to - a) * v + h / 2.0) }).collect();
                    ui.canvas.polyline(&pts, (h * 0.5).clamp(1.0, 12.0), t.surface.mix(c, if done { 0.32 } else { 0.14 }));
                    // The layer being written travels along its band.
                    if running && !done && !ui.state.reduced_motion && pts.len() > 2 {
                        let p = pts[((ui.input.time as f32 * 0.8 + k as f32 * 0.07).fract() * (pts.len() - 1) as f32) as usize];
                        ui.canvas.fill_circle(p.0, p.1, (h * 0.25).clamp(2.0, 6.0), c);
                    }
                }
                if come > 0.0 {
                    let b = slab(ui, rx, to, if done { c.with_alpha(come) } else { t.track.mix(c, 0.35) });
                    let what = trf("{}: layer {} of {}", &[&k, &l, &name]);
                    if h >= 15.0 {
                        let fits = ui.text_width(&what, 11.0, Font::Medium) < thick - 8.0;
                        ui.label_center(b, &if fits { what.clone() } else { trf("layer {}", &[&l]) }, 11.0f32.min(h * 0.6), Font::Medium, t.on_accent);
                    }
                    ui.tooltip(b, what);
                }
                k += 1;
            }
        }
    }

    fn trials_ui(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        let mut y = r.y;
        ui.label(Rect::new(r.x, y, r.w, 20.0), &tr("Before and after"), 14.0, Font::Bold, t.ink);
        y += 28.0;
        let again = tr("Try again");
        let bw = ui.button_width(&again);
        act::text_field(ui, "try", id("fr-prompt"), ui.at(r, 0.0, r.w - bw - 10.0, y, 30.0), &mut self.prompt, &tr("A prompt every model continues"));
        if act::button_enabled(ui, "try", ui.at(r, r.w - bw, bw, y, 30.0), &again, ButtonKind::Normal, !running && self.result.is_some()) {
            self.trials.clear();
            self.run(None);
        }
        y += 38.0;
        act::text_area(ui, "try", id("fr-text"), Rect::new(r.x, y, r.w, 64.0), &mut self.text, &tr("A text every model is scored on"));
        y += 74.0;
        if let Some(j) = &self.result {
            let n = |k: &str| j.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            let file = j.get("file").and_then(Json::as_str).unwrap_or_default().to_string();
            let open = tr("Open it");
            let ow = ui.button_width(&open);
            ui.label(ui.at(r, 0.0, r.w - ow - 10.0, y, 28.0), &trf("Written: {} layers, {} tensors, {} at {}", &[&n("layers"), &n("tensors"), &util::bytes(n("bytes")), &util::ltr(util::short_path(&file))]), 12.5, Font::Medium, t.good);
            if act::button_enabled(ui, "open", ui.at(r, r.w - ow, ow, y, 28.0), &open, ButtonKind::Normal, !running) {
                ctx.opening = Some(crate::open(PathBuf::from(&file)));
            }
            y += 38.0;
        }
        if self.trials.is_empty() {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("After the build, the models it came from and the new one are scored on this text and continue the prompt, so you see at once what the stacking cost."), t.muted);
        }
        if let Some((s, sound)) = judge(&self.trials).filter(|_| !running) {
            let at = Rect::new(r.x, y, r.w, 20.0);
            y += if sound { parts::say(ui, at, &s, t.ink) } else { parts::warn(ui, at, &s) } + 2.0;
        }
        for (name, trial) in &self.trials {
            let (text, col) = match trial {
                Ok(x) => (parts::own(ui, &format!("{} {}", self.prompt.trim(), x.writes.trim())), t.ink),
                Err(e) => (trf("Could not be tried: {}", &[e]), t.critical),
            };
            let h = 38.0 + ui.paragraph_height(r.w - 28.0, &text, 12.5, Font::Regular) + 12.0;
            let card = Rect::new(r.x, y, r.w, h);
            ui.card(card);
            ui.label(ui.at(card, 14.0, r.w * 0.5, y + 10.0, 18.0), name, 12.5, Font::Bold, t.ink);
            if let Ok(x) = trial {
                ui.label_right(ui.at(card, r.w * 0.5, r.w * 0.5 - 14.0, y + 10.0, 18.0), &trf("{} bits per character", &[&format!("{:.3}", x.bits)]), 12.0, Font::Medium, t.ink2);
            }
            ui.paragraph(ui.at(card, 14.0, r.w - 28.0, y + 34.0, h), &text, 12.5, Font::Regular, col);
            y += h + 8.0;
        }
        y - r.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_stay_inside_the_model() {
        for n in 1..40 {
            for k in 0..RECIPES.len() {
                let v = recipe(k, n);
                assert!(!v.is_empty() && v.iter().all(|s| s.0 < s.1 && s.1 <= n), "{k} {n} {v:?}");
            }
            assert_eq!(recipe(0, n), [(0, n)]);
        }
        let len = |k: usize| recipe(k, 30).iter().map(|s| s.1 - s.0).sum::<usize>();
        assert_eq!([len(1), len(2), len(3), len(4)], [20, 15, 40, 15]);
    }

    /// On the small test model: a slice past the end is refused with the reason, the model stacked
    /// as it is reads the text exactly like its source, and a build is scored.
    #[test]
    fn refused_with_a_reason_and_a_copy_scores_the_same() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_lm");
        let n = franken::layer_count(&*modeldive_engine::gguf::open(&model).unwrap());
        let slice = |start, end| Slice { model: model.clone(), start, end };
        assert!(check(&[slice(0, n + 1)]).unwrap_err().contains("layers"));
        assert!(check(&[slice(0, n), slice(0, n)]).unwrap().doubts.is_empty());
        let out = std::env::temp_dir().join(format!("modeldive-franken-{}", std::process::id()));
        franken::run(&[slice(0, n)], &out, &|_, _| {}, &mut |_| {}).unwrap();
        let p = crate::jobs::Progress::default();
        let of = |path: &Path| parts::try_model(path, "the cat sat on the mat", "the", 8, &p).unwrap();
        let (a, b) = (of(&model), of(&out));
        assert!((a.bits - b.bits).abs() < 1e-9 && a.writes == b.writes);
        assert!(judge(&[("a".into(), Ok(a)), ("b".into(), Ok(b))]).unwrap().1);
        std::fs::remove_dir_all(&out).unwrap();
    }
}
