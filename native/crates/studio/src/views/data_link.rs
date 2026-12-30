//! Dataset link: how hard each row of a dataset is for the open model (compared with a second
//! dataset), and whether the rows of a test were in the training data. The measuring is in
//! `pro::datalink`; the page opens on the practice data and runs by itself with a small model.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::depth_parts::{bar, numbers, pct, say, short, warn, working};
use super::{header, segmented_strip, Section, View};
use crate::catalog::spec::t;
use crate::components::table::{Column, Value};
use crate::components::{act, practice};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::pro::datalink;
use crate::{Ctx, ModelKind};

type A = super::ActionSpec;

#[derive(Clone, Debug)]
struct LossRow {
    /// 0: the dataset, 1: the one it is compared with.
    set: usize,
    index: usize,
    text: String,
    nll: f64,
    ppl: f64,
    min_k: f64,
    tokens: usize,
}

#[derive(Clone)]
struct ContRow {
    index: usize,
    text: String,
    overlap: f64,
    seen: usize,
    total: usize,
    min_k: Option<f64>,
    verdict: &'static str,
}

enum LinkEvent {
    Loss(LossRow),
    Cont(ContRow),
    Skipped,
    Trained(usize),
    Failed(String),
}

pub struct DataLink {
    tab: usize,
    /// The dataset to score, and the one to compare it with (may be empty).
    dataset: String,
    other: String,
    /// The training data and the test looked for in it.
    train: String,
    eval: String,
    limit: f32,
    ngram: f32,
    use_model: bool,
    stream: Option<Stream<LinkEvent>>,
    /// Which tab the running work belongs to.
    running_tab: usize,
    loss: Vec<LossRow>,
    cont: Vec<ContRow>,
    skipped: usize,
    trained_rows: usize,
    error: Option<String>,
    /// Each tab ran once by itself (or was started).
    greeted: [bool; 2],
    choosing: Option<usize>,
    table: crate::components::table::Table,
}

const LINK_TABS: [&str; 2] = [mark("How hard each row is"), mark("Was the test in the training data")];
const TAB_KEYS: [&str; 2] = ["loss", "contamination"];

impl Default for DataLink {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let (dataset, eval) = (env("MODELDIVE_LINK_DATASET"), env("MODELDIVE_LINK_EVAL"));
        DataLink {
            tab: usize::from(env("MODELDIVE_LINK_TAB") == "contamination"),
            train: dataset.clone(),
            dataset,
            other: String::new(),
            eval,
            limit: 60.0,
            ngram: 13.0,
            use_model: false,
            stream: None,
            running_tab: 0,
            loss: Vec::new(),
            cont: Vec::new(),
            skipped: 0,
            trained_rows: 0,
            error: None,
            greeted: [false; 2],
            choosing: None,
            table: Default::default(),
        }
    }
}

/// Practice training data with five questions of the practice quiz copied into it, so the check
/// has something to find.
pub fn leaky() -> Result<std::path::PathBuf, String> {
    let path = crate::settings::dir().join("samples").join("chat-with-5-quiz-questions.jsonl");
    let read = |n: &str| crate::practice_data::path(n).map_err(|e| e.to_string()).and_then(|p| std::fs::read_to_string(p).map_err(|e| e.to_string()));
    let mut text = read("chat.jsonl")?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    for l in read("eval.jsonl")?.lines().filter(|l| !l.trim().is_empty()).step_by(8).take(5) {
        text.push_str(l);
        text.push('\n');
    }
    if !std::fs::read_to_string(&path).is_ok_and(|x| x == text) {
        std::fs::create_dir_all(path.parent().ok_or("no folder")?).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| e.to_string())?;
    }
    Ok(path)
}

/// Of all pairs (a row of `a`, a row of `b`), the share in which the row of `a` has the lower loss
/// (ties count half): 0.5 is no difference.
pub fn easier(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let s: f64 = a.iter().map(|x| b.iter().map(|y| if x < y { 1.0 } else if x == y { 0.5 } else { 0.0 }).sum::<f64>()).sum();
    Some(s / (a.len() * b.len()) as f64)
}

fn file(p: &str) -> String {
    std::path::Path::new(p.trim()).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

fn verdict_words(v: &str) -> String {
    match v {
        "contaminated" => tr("In the training data"),
        "partial overlap" => tr("Partly"),
        "familiar to the model" => tr("The model knows it"),
        _ => tr("Not found"),
    }
}

impl DataLink {
    fn trained(&self, ctx: &Ctx) -> Vec<(String, String)> {
        let Some(m) = ctx.model.as_ref() else { return Vec::new() };
        datalink::trained_on(&m.path, &m.source.metadata(), &m.source.config(), &m.source.format())
    }

    /// The practice files, where nothing was chosen.
    fn fill(&mut self) {
        let practice = |n: &str| crate::practice_data::path(n).map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        if self.dataset.trim().is_empty() {
            self.dataset = practice("stories.txt");
            if self.other.trim().is_empty() {
                self.other = practice("eval.jsonl");
            }
        }
        if self.eval.trim().is_empty() {
            self.eval = practice("eval.jsonl");
        }
        if self.train.trim().is_empty() {
            self.train = leaky().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        }
    }

    fn writes(ctx: &Ctx) -> bool {
        ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::TextGeneration)
    }

    fn start_loss(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let engine = ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("Open a language model first, and wait until it is loaded."))?;
        let mut sets = vec![datalink::read(self.dataset.trim()).map_err(|e| trf("{} could not be read: {}", &[&file(&self.dataset), &e]))?];
        if !self.other.trim().is_empty() {
            sets.push(datalink::read(self.other.trim()).map_err(|e| trf("{} could not be read: {}", &[&file(&self.other), &e]))?);
        }
        let limit = self.limit.max(1.0) as usize;
        self.loss.clear();
        self.skipped = 0;
        self.error = None;
        (self.tab, self.running_tab) = (0, 0);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let total: usize = sets.iter().map(|s| s.len().min(limit)).sum();
                    let mut done = 0;
                    for (set, rows) in sets.iter().enumerate() {
                        for (index, row) in rows.iter().take(limit).enumerate() {
                            if modeldive_core::stop::check().is_err() {
                                return;
                            }
                            done += 1;
                            p.set(done as f32 / total.max(1) as f32, trf("Row {} of {}", &[&done, &total]));
                            let text = datalink::row_text(row);
                            let ev = match datalink::row_loss(&engine, &text, 512) {
                                Ok((nll, ppl, min_k, tokens)) => LinkEvent::Loss(LossRow { set, index, text, nll, ppl, min_k, tokens }),
                                Err(_) => LinkEvent::Skipped,
                            };
                            if !send(ev) {
                                return;
                            }
                        }
                    }
                },
                LinkEvent::Failed,
            )
            .named(&tr("How hard each row is")),
        );
        self.greeted[0] = true;
        Ok(tr("Reading every row with the model"))
    }

    fn start_contamination(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let train = datalink::read(self.train.trim()).map_err(|e| trf("{} could not be read: {}", &[&file(&self.train), &e]))?;
        let eval = datalink::read(self.eval.trim()).map_err(|e| trf("{} could not be read: {}", &[&file(&self.eval), &e]))?;
        let engine = if self.use_model { Some(ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("Open a language model first, and wait until it is loaded."))?) } else { None };
        let (n, limit) = (self.ngram.max(2.0) as usize, self.limit.max(1.0) as usize);
        self.cont.clear();
        self.skipped = 0;
        self.trained_rows = 0;
        self.error = None;
        (self.tab, self.running_tab) = (1, 1);
        let model = engine.is_some();
        let work = move |send: &dyn Fn(LinkEvent) -> bool, p: &crate::jobs::Progress| {
            p.set(0.0, trf("Reading {} training rows", &[&train.len()]));
            let texts: Vec<String> = train.iter().map(datalink::row_text).collect();
            let ix = datalink::Index::build(texts.iter().map(String::as_str), n);
            send(LinkEvent::Trained(ix.rows));
            let total = eval.len().min(limit);
            for (i, row) in eval.iter().take(limit).enumerate() {
                if modeldive_core::stop::check().is_err() {
                    return;
                }
                p.set(i as f32 / total.max(1) as f32, trf("Row {} of {}", &[&(i + 1), &total]));
                let text = datalink::row_text(row);
                let (overlap, seen, tot) = ix.overlap(&text);
                let min_k = engine.as_ref().and_then(|e| datalink::row_loss(e, &text, 256).ok()).map(|x| x.2);
                if !send(LinkEvent::Cont(ContRow { index: i, verdict: datalink::row_verdict(overlap, min_k), text, overlap, seen, total: tot, min_k })) {
                    return;
                }
            }
        };
        self.stream = Some(if model { Stream::spawn_model(work, LinkEvent::Failed) } else { Stream::spawn(work) }.named(&tr("Looking for the test in the training data")));
        self.greeted[1] = true;
        Ok(tr("Looking for the test in the training data"))
    }

    fn pump(&mut self, ctx: &Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for ev in std::mem::take(&mut s.items) {
            match ev {
                LinkEvent::Loss(r) => self.loss.push(r),
                LinkEvent::Cont(r) => self.cont.push(r),
                LinkEvent::Skipped => self.skipped += 1,
                LinkEvent::Trained(n) => self.trained_rows = n,
                LinkEvent::Failed(e) => self.error = Some(e),
            }
        }
        if open {
            return;
        }
        self.stream = None;
        let model = super::depth_parts::model_name(ctx);
        if self.running_tab == 0 && !self.loss.is_empty() {
            let v = self.losses(0);
            let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let mut rec = crate::results::Record::new("dataset_loss", &model, &trf("Loss on {}", &[&file(&self.dataset)]), vec![("mean_nll".into(), mean), ("rows".into(), v.len() as f64)]);
            rec.detail = self.data(ctx);
            crate::results::append(&rec);
        } else if self.running_tab == 1 && !self.cont.is_empty() {
            let s = datalink::summary(&self.cont_json());
            let found = s.get("contaminated").and_then(Json::as_f64).unwrap_or(0.0);
            let mut rec = crate::results::Record::new("contamination", &model, &trf("{} looked for in {}", &[&file(&self.eval), &file(&self.train)]), vec![("contaminated".into(), found), ("rows".into(), self.cont.len() as f64)]);
            rec.detail = s;
            crate::results::append(&rec);
        }
    }

    fn losses(&self, set: usize) -> Vec<f64> {
        self.loss.iter().filter(|r| r.set == set).map(|r| r.nll).collect()
    }

    fn cont_json(&self) -> Vec<Json> {
        self.cont.iter().map(|r| obj! { "row" => r.index as i64, "text" => short(&r.text, 300), "overlap" => r.overlap, "ngrams_seen" => r.seen as i64, "ngrams" => r.total as i64, "min_k" => r.min_k.map(Json::from).unwrap_or(Json::Null), "verdict" => r.verdict }).collect()
    }

    /// The first tab's result in words.
    fn loss_words(&self) -> String {
        let (a, b) = (self.losses(0), self.losses(1));
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let mut s = trf("On {}, the model is on average as unsure as if it chose between {} words at every step.", &[&file(&self.dataset), &format!("{:.1}", mean(&a).exp())]);
        if let Some(k) = easier(&a, &b) {
            s.push(' ');
            let (name, other) = (file(&self.dataset), file(&self.other));
            s.push_str(&if k >= 0.6 {
                trf("Its rows are easier than those of {} in {} of 100 pairs, so the model has probably learned from text like it.", &[&other, &format!("{:.0}", k * 100.0)])
            } else if k <= 0.4 {
                trf("The rows of {} are easier than its own in {} of 100 pairs, so {} is the more foreign text.", &[&other, &format!("{:.0}", (1.0 - k) * 100.0), &name])
            } else {
                trf("The rows of {} are about as hard.", &[&other])
            });
        }
        s
    }

    /// The second tab's result in words, and whether it is good news.
    fn cont_words(&self) -> (String, bool) {
        let count = |v: &str| self.cont.iter().filter(|r| r.verdict == v).count();
        let (n, inside, partly, known) = (self.cont.len(), count("contaminated"), count("partial overlap"), count("familiar to the model"));
        let mut s = if inside == 0 && partly == 0 {
            trf("None of the {} rows of {} was found in {}.", &[&n, &file(&self.eval), &file(&self.train)])
        } else {
            trf("{} of {} rows of {} are in {}. Leave them out, or a high score only shows that the model remembers them.", &[&(inside + partly), &n, &file(&self.eval), &file(&self.train)])
        };
        if known > 0 {
            s.push(' ');
            s.push_str(&trf("{} more look familiar to the model itself.", &[&known]));
        }
        (s, inside + partly + known == 0)
    }

    /// A file field with its button and name; returns the height.
    fn field(&mut self, ui: &mut Ui, r: Rect, which: usize) -> f32 {
        let c = ui.theme.ink2;
        let (title, hint) = match which {
            0 => (tr("Rows to read"), tr("A text file, JSON lines, JSON or CSV")),
            1 => (tr("Compare with"), tr("Another file, or leave it empty")),
            2 => (tr("Training data"), tr("A text file, JSON lines, JSON or CSV")),
            _ => (tr("Test"), tr("A text file, JSON lines, JSON or CSV")),
        };
        ui.label(ui.at(r, 0.0, r.w, r.y, 18.0), &title, 12.0, Font::Medium, c);
        let word = tr("Choose…");
        let bw = super::button_width(ui, &word, 70.0);
        let action = if which < 2 { "loss" } else { "contamination" };
        let v = match which {
            0 => &mut self.dataset,
            1 => &mut self.other,
            2 => &mut self.train,
            _ => &mut self.eval,
        };
        act::text_field(ui, action, id(["link-data", "link-other", "link-train", "link-eval"][which]), ui.at(r, 0.0, r.w - bw - 6.0, r.y + 20.0, 30.0), v, &hint);
        if act::button(ui, action, ui.at(r, r.w - bw, bw, r.y + 20.0, 30.0), &word, ButtonKind::Normal) {
            self.choosing = Some(which);
            modeldive_ui::request_open(false);
        }
        58.0
    }
}

impl View for DataLink {
    fn name(&self) -> &'static str {
        mark("Dataset link")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn section(&self) -> Section {
        Section::Data
    }
    fn hint(&self) -> &'static str {
        mark("How hard each row of a dataset is for the open model, and whether the questions of a test were in the training data")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn reset(&mut self) {
        self.stream = None;
        self.loss.clear();
        self.cont.clear();
        self.error = None;
        self.greeted = [false; 2];
        self.table = Default::default();
    }
    fn wants_path(&self) -> bool {
        self.choosing.is_some()
    }
    fn cancel_path(&mut self) {
        self.choosing = None;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        let which = self.choosing.take().unwrap_or(self.tab * 2);
        *match which {
            0 => &mut self.dataset,
            1 => &mut self.other,
            2 => &mut self.train,
            _ => &mut self.eval,
        } = path.to_string();
    }
    fn context(&self, ctx: &Ctx) -> String {
        let on: Vec<String> = self.trained(ctx).into_iter().map(|(d, f)| format!("{d} ({f})")).collect();
        let mut s = format!("Dataset link view, tab {}. Trained on (claimed by the model's files): {}.", LINK_TABS[self.tab], if on.is_empty() { "nothing stated".into() } else { on.join(", ") });
        if !self.loss.is_empty() {
            s.push_str(&format!(" {}", self.loss_words()));
        }
        if !self.cont.is_empty() {
            s.push_str(&format!(" {}", self.cont_words().0));
        }
        s
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut hard: Vec<&LossRow> = self.loss.iter().collect();
        hard.sort_by(|a, b| b.nll.total_cmp(&a.nll));
        let (a, b) = (self.losses(0), self.losses(1));
        let mean = |v: &[f64]| if v.is_empty() { Json::Null } else { Json::Float(v.iter().sum::<f64>() / v.len() as f64) };
        obj! {
            "tab" => TAB_KEYS[self.tab],
            "trained_on" => Json::Array(self.trained(ctx).into_iter().map(|(d, f)| obj! { "dataset" => d, "from" => f }).collect()),
            "dataset" => self.dataset.as_str(), "compared_with" => self.other.as_str(), "train" => self.train.as_str(), "eval" => self.eval.as_str(),
            "mean_loss" => mean(&a), "mean_loss_compared" => mean(&b), "easier_in_share_of_pairs" => easier(&a, &b).map_or(Json::Null, Json::Float),
            "loss" => Json::Array(hard.iter().map(|r| obj! { "dataset" => if r.set == 0 { self.dataset.as_str() } else { self.other.as_str() }, "row" => r.index as i64, "text" => short(&r.text, 300), "nll" => r.nll, "perplexity" => r.ppl, "min_k" => r.min_k, "tokens" => r.tokens as i64 }).collect()),
            "contamination" => Json::Array(self.cont_json()),
            "summary" => datalink::summary(&self.cont_json()),
            "says" => if self.tab == 0 && !self.loss.is_empty() { self.loss_words() } else if self.tab == 1 && !self.cont.is_empty() { self.cont_words().0 } else { String::new() },
            "skipped_rows" => self.skipped,
            "running" => self.stream.is_some(),
            "error" => self.error.clone().map(Json::from).unwrap_or(Json::Null),
        }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "tab, trained_on [{dataset, from}], dataset, compared_with, train, eval, mean_loss, mean_loss_compared (nats per token), easier_in_share_of_pairs (0.5: no difference), loss [{dataset, row, text, nll, perplexity, min_k, tokens}] hardest first, contamination [{row, text, overlap (share of the row's n-grams found), ngrams_seen, ngrams, min_k, verdict}], summary {rows, contaminated, partial, familiar, clean}, says, running, error.");
        vec![
            A::new("tab", mark("Show a Dataset link tab"), "Switch between the loss and contamination tabs.").choice("tab", "loss or contamination.", &TAB_KEYS).req().read_only().returns("data", d.clone()),
            A::new("loss", mark("Read every row with the model"), "The open text model's loss on every row of a dataset (text, JSON lines, JSON, CSV), and on a second one to compare it with: mean negative log-likelihood per token, perplexity and Min-20% log-probability; rows the model finds easy may be memorised.").path("dataset", "The dataset file (default: the practice stories).").path("compare", "A second file to compare with (default: the practice quiz, only when the dataset is the default too).").int("limit", "At most this many rows of each (60).").range(1.0, 1.0e6).long().returns("data", d.clone()),
            A::new("contamination", mark("Look for the test in the training data"), "Which rows of a test appear in a training set: share of each test row's n-grams (13 words by default, as GPT-3 and lm-eval-harness decontaminate; shorter rows must match whole) found in the training rows, and optionally how familiar the open model finds each.").path("train", "The training file.").path("eval", "The test file.").int("ngram", "Words in a row that must match (13).").range(2.0, 50.0).bool("use_model", "Also ask the open model how familiar each row is.").int("limit", "At most this many test rows (60).").range(1.0, 1.0e6).long().returns("data", d.clone()),
            A::new("stop", mark("Stop"), "Stop the running scoring.").read_only().returns("data", d.clone()),
            A::new("read", mark("Read the dataset link"), "Claimed training datasets, per-row losses and the contamination table, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let a = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        if let Some(l) = args.get("limit").and_then(Json::as_f64) {
            self.limit = l as f32;
        }
        let done = match action {
            "tab" => {
                self.tab = TAB_KEYS.iter().position(|k| Some(*k) == args.get("tab").and_then(Json::as_str))?;
                return Some(tr(LINK_TABS[self.tab]));
            }
            "loss" => {
                if let Some(d) = a("dataset") {
                    self.dataset = d;
                    self.other = a("compare").unwrap_or_default();
                } else if let Some(o) = a("compare") {
                    self.other = o;
                }
                self.fill();
                self.start_loss(ctx)
            }
            "contamination" => {
                if let Some(d) = a("train") {
                    self.train = d;
                }
                if let Some(e) = a("eval") {
                    self.eval = e;
                }
                if let Some(n) = args.get("ngram").and_then(Json::as_f64) {
                    self.ngram = n as f32;
                }
                if let Some(u) = args.get("use_model").and_then(Json::as_bool) {
                    self.use_model = u;
                }
                self.fill();
                self.start_contamination(ctx)
            }
            "stop" => {
                if let Some(s) = self.stream.as_ref() {
                    s.progress.cancel();
                }
                return Some(tr("Stopped"));
            }
            "read" => return Some("read".into()),
            _ => return None,
        };
        Some(match done {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(e.clone());
                e
            }
        })
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.fill();
        self.pump(ctx);
        let writes = Self::writes(ctx);
        let small = ctx.model.as_ref().is_some_and(|m| m.remote.is_none() && m.summary.get("bytes").and_then(Json::as_f64).is_some_and(|b| b < 60e6));
        // The practice data is read at once: the search needs no model, the reading a small one.
        if self.stream.is_none() && !self.greeted[self.tab] {
            if self.tab == 1 {
                let _ = self.start_contamination(ctx).map_err(|e| self.error = Some(e));
                self.greeted[1] = true;
            } else if writes && (small || std::env::var_os("MODELDIVE_AUTOSTART").is_some()) && ctx.model.as_mut().and_then(|m| m.engine()).is_some() {
                let _ = self.start_loss(ctx).map_err(|e| self.error = Some(e));
                self.greeted[0] = true;
            }
        }
        ui.state.animating |= self.stream.is_some();
        let th = ui.theme.clone();
        let r = header(ui, r, &tr("Dataset link"), &tr("What a model learned from: how easy each row is for it, and whether a test was in its training data."));
        modeldive_ui::audit::bind("tab");
        if let Some(k) = segmented_strip(ui, "link-tabs", Rect::new(r.x, r.y, r.w, 30.0), &LINK_TABS, self.tab) {
            self.tab = k;
            self.error = None;
            self.table = Default::default();
        }
        let r = r.pad(0.0, 42.0, 0.0, 0.0);
        ui.scroll(id("link-page"), r, |ui, a| {
            let a = ui.at(a, 0.0, a.w - 14.0, a.y, a.h);
            let mut y = a.y;
            // The two files, side by side where there is room.
            let two = a.w >= 640.0;
            let w = if two { (a.w - 14.0) / 2.0 } else { a.w };
            let base = self.tab * 2;
            let h = self.field(ui, ui.at(a, 0.0, w, y, 60.0), base);
            y += if two { 0.0 } else { h };
            y += self.field(ui, ui.at(a, if two { w + 14.0 } else { 0.0 }, w, y, 60.0), base + 1);
            let (chosen, h) = practice::row(ui, Rect::new(a.x, y, a.w, 28.0), if self.tab == 0 { &["text", "chat", "eval"] } else { &["chat", "eval"] });
            if let Some(Ok(p)) = chosen {
                if self.tab == 0 { self.dataset = p } else if p.contains("eval") { self.eval = p } else { self.train = p }
            }
            y += h + 6.0;
            // How many rows, the settings of the search, and the button.
            let mut x = 0.0;
            let word = tr("Rows of each");
            x = super::depth_parts::name(ui, Rect::new(a.x, y, a.w, 30.0), x, &word);
            let sizes = [20.0f32, 60.0, 200.0, 1000.0];
            let opts: Vec<String> = sizes.iter().map(|s| crate::util::thousands(*s as u64)).collect();
            let action = TAB_KEYS[self.tab];
            let at = sizes.iter().position(|s| *s >= self.limit).unwrap_or(3);
            if let Some(k) = act::dropdown(ui, action, id("link-limit"), ui.at(a, x, 90.0, y, 30.0), &opts, at) {
                self.limit = sizes[k];
            }
            x += 104.0;
            if self.tab == 1 {
                let word = tr("Words in a row that must match");
                let need = ui.text_width(&word, 12.0, Font::Medium) + 90.0;
                if x + need > a.w {
                    (x, y) = (0.0, y + 38.0);
                }
                x = super::depth_parts::name(ui, Rect::new(a.x, y, a.w, 30.0), x, &word);
                let sizes = [5.0f32, 8.0, 13.0, 20.0];
                let opts: Vec<String> = sizes.iter().map(|s| format!("{s}")).collect();
                let at = sizes.iter().position(|s| *s >= self.ngram).unwrap_or(2);
                if let Some(k) = act::dropdown(ui, action, id("link-ngram"), ui.at(a, x, 70.0, y, 30.0), &opts, at) {
                    self.ngram = sizes[k];
                }
                x += 84.0;
                if writes {
                    let word = tr("Also ask the model");
                    let need = ui.text_width(&word, 12.5, Font::Regular) + 34.0;
                    if x + need > a.w {
                        (x, y) = (0.0, y + 38.0);
                    }
                    act::checkbox(ui, action, ui.at(a, x, need, y + 5.0, 20.0), &word, &mut self.use_model);
                    x += need + 12.0;
                }
            }
            let running = self.stream.is_some();
            let label = if running { tr("Stop") } else if self.tab == 0 { tr("Read the rows") } else { tr("Look for the test") };
            let bw = ui.button_width(&label);
            if x + bw > a.w {
                (x, y) = (0.0, y + 38.0);
            }
            let b = ui.at(a, x, bw, y, 30.0);
            if running {
                if act::button(ui, "stop", b, &label, ButtonKind::Normal) {
                    self.act(ctx, "stop", &Json::object());
                }
            } else if act::button_enabled(ui, action, b, &label, ButtonKind::Primary, self.tab == 1 || writes) {
                self.act(ctx, action, &Json::object());
            }
            y += 44.0;
            if let Some(e) = &self.error {
                y += warn(ui, Rect::new(a.x, y, a.w, 20.0), e);
            }
            if let Some(s) = self.stream.as_ref() {
                let (k, msg) = s.progress.get();
                y += working(ui, Rect::new(a.x, y, a.w, 20.0), k, &msg) + 4.0;
            }
            let end = if self.tab == 0 { self.show_loss(ui, ctx, Rect::new(a.x, y, a.w, (r.bottom() - y).max(80.0)), writes) } else { self.show_cont(ui, ctx, Rect::new(a.x, y, a.w, (r.bottom() - y).max(80.0))) };
            y += end;
            let claimed = self.trained(ctx);
            if !claimed.is_empty() {
                let names = claimed.iter().map(|(d, f)| format!("{d} ({f})")).collect::<Vec<_>>().join(", ");
                y += say(ui, Rect::new(a.x, y, a.w, 20.0), &trf("The model's own files say it was trained on: {}.", &[&names]), th.ink2);
            }
            y - a.y + 6.0
        });
    }
}

impl DataLink {
    fn show_loss(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, writes: bool) -> f32 {
        let th = ui.theme.clone();
        let mut y = r.y;
        if self.loss.is_empty() {
            if self.stream.is_none() {
                let s = if writes { tr("The model reads each row and is asked how surprised it is by every word. Rows it finds easy are like what it learned from.") } else { tr("This page reads rows with a language model, one that writes text. Open one, or look for a test in training data on the other tab, which needs no model.") };
                y += say(ui, r, &s, th.ink2);
            }
            return y - r.y;
        }
        y += super::depth_parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &self.loss_words(), th.ink) + 2.0;
        // Both sets on one scale: every row a mark, the average a line.
        let (a, b) = (self.losses(0), self.losses(1));
        let all: Vec<f64> = a.iter().chain(&b).copied().filter(|x| x.is_finite()).collect();
        let (lo, hi) = all.iter().fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(*x), h.max(*x)));
        let span = (hi - lo).max(1e-6);
        let names = [short(&file(&self.dataset), 26), short(&file(&self.other), 26)];
        let lw = names.iter().map(|n| ui.text_width(n, 12.0, Font::Medium)).fold(60.0f32, f32::max).min(r.w * 0.35) + 12.0;
        let vw = 58.0;
        let pw = r.w - lw - vw;
        for (k, (v, c)) in [(&a, th.series), (&b, th.palette[1])].into_iter().enumerate().filter(|x| !x.1 .0.is_empty()) {
            // Every row is a dot, piled where many are alike, and as large as its text is long.
            let set: Vec<(usize, &LossRow)> = self.loss.iter().enumerate().filter(|(_, x)| x.set == k && x.nll.is_finite()).collect();
            let most = set.iter().map(|x| x.1.tokens).max().unwrap_or(1).max(1) as f32;
            let high = 96.0;
            let row = Rect::new(r.x, y, r.w, high);
            ui.label(ui.at(row, 0.0, lw - 8.0, y + high / 2.0 - 15.0, 30.0), &names[k], 12.0, Font::Medium, th.ink2);
            let track = ui.at(row, lw, pw, y + high / 2.0 - 0.5, 1.0);
            ui.canvas.fill_rect(track, th.border);
            let mut set = set;
            set.sort_by(|a, b| a.1.nll.total_cmp(&b.1.nll));
            let mut piles: Vec<usize> = vec![0; (pw / 9.0) as usize + 2];
            let small = if set.len() > 400 { 0.6 } else { 1.0 };
            for (_, x) in &set {
                let u = ((x.nll - lo) / span) as f32;
                let bin = ((u * pw / 9.0) as usize).min(piles.len() - 1);
                let n = piles[bin];
                piles[bin] += 1;
                let off = n.div_ceil(2) as f32 * 9.0 * small * if n.is_multiple_of(2) { 1.0 } else { -1.0 };
                let cy = y + high / 2.0 + off.clamp(-high / 2.0 + 5.0, high / 2.0 - 5.0);
                let p = ui.at(row, lw + u * (pw - 4.0) + 2.0, 0.0, cy, 0.0);
                let radius = (2.4 + 3.4 * (x.tokens as f32 / most).sqrt()) * small;
                let spot = Rect::new(p.x - 5.0, cy - 5.0, 10.0, 10.0);
                let over = ui.hover(spot);
                ui.canvas.fill_circle(p.x, cy, if over { radius + 2.0 } else { radius }, c.with_alpha(if over { 1.0 } else { 0.6 }));
                if over {
                    ui.tooltip(spot, format!("{} · {:.2}\n{}", trf("Row {}", &[&(x.index + 1)]), x.nll, short(&x.text, 160)));
                }
            }
            let at = |ui: &Ui, x: f64, w: f32, top: f32, h: f32| ui.at(row, lw + ((x - lo) / span) as f32 * (pw - 4.0) + 2.0 - w / 2.0, w, top, h);
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let m = at(ui, mean, 4.0, y + 4.0, high - 8.0);
            ui.canvas.fill_round_rect(m, 2.0, c);
            ui.label(ui.at(row, lw + pw + 10.0, vw - 10.0, y + high / 2.0 - 15.0, 30.0), &format!("{mean:.2}"), 12.5, Font::Mono, th.ink);
            y += high + 6.0;
        }
        let easy = tr("easy");
        let hard = tr("hard");
        let hw = ui.text_width(&hard, 11.5, Font::Regular) + 2.0;
        ui.label(ui.at(r, lw, 80.0, y, 16.0), &easy, 11.5, Font::Regular, th.muted);
        ui.label(ui.at(r, lw + pw - hw, hw, y, 16.0), &hard, 11.5, Font::Regular, th.muted);
        y += 22.0;
        y += say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("Each dot is a row and the thick line is the average. The number is the loss: the surprise at each word piece, 0 when every one was foreseen."), th.muted);
        if self.skipped > 0 {
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("{} rows were too short to read.", &[&self.skipped]), th.muted);
        }
        let mut rows = self.loss.clone();
        rows.sort_by(|a, b| b.nll.total_cmp(&a.nll));
        let two = !b.is_empty();
        let mut cols = vec![Column::new(mark("Row"), 0.09), Column::new(mark("Loss"), 0.1), Column::new(mark("Word pieces"), 0.13), Column::new(mark("Text"), if two { 0.48 } else { 0.68 })];
        if two {
            cols.insert(1, Column::new(mark("File"), 0.2));
        }
        let cell = |i: usize, c: usize| {
            let x = &rows[i];
            match if two || c == 0 { c } else { c + 1 } {
                0 => Value::Num(x.index as f64, (x.index + 1).to_string()),
                1 => Value::Text(file(if x.set == 0 { &self.dataset } else { &self.other })),
                2 => Value::Num(x.nll, format!("{:.2}", x.nll)),
                3 => Value::Num(x.tokens as f64, x.tokens.to_string()),
                _ => Value::Text(short(&x.text, 200)),
            }
        };
        let h = (r.bottom() - y).max(240.0).min(rows.len() as f32 * 26.0 + 44.0);
        let body = Rect::new(r.x, y, r.w, h);
        ui.card(body);
        self.table.draw(ui, ctx, "link-loss", body.inset(6.0), &cols, rows.len(), 26.0, &cell, None);
        if let Some(x) = self.table.selected.and_then(|i| rows.get(i)) {
            y += h + 10.0;
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("Row {}: loss {}, perplexity {}, and {} for its hardest fifth of word pieces.", &[&(x.index + 1), &format!("{:.3}", x.nll), &format!("{:.1}", x.ppl), &format!("{:.2}", -x.min_k)]), th.ink2);
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &super::depth_parts::own(ui, &x.text), th.ink);
            return y - r.y;
        }
        y + h + 10.0 - r.y
    }

    fn show_cont(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let th = ui.theme.clone();
        let mut y = r.y;
        if self.cont.is_empty() {
            return 0.0;
        }
        let (words, fine) = self.cont_words();
        if fine {
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &words, th.ink);
        } else {
            y += warn(ui, Rect::new(r.x, y, r.w, 20.0), &words);
        }
        if self.train.ends_with("chat-with-5-quiz-questions.jsonl") {
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("This practice file is the chat practice data with five of the quiz questions put in on purpose."), th.muted);
        }
        let count = |v: &str| self.cont.iter().filter(|r| r.verdict == v).count();
        let mut items = vec![(tr("In the training data"), count("contaminated").to_string()), (tr("Partly"), count("partial overlap").to_string()), (tr("Not found"), count("clean").to_string()), (tr("Training rows"), crate::util::thousands(self.trained_rows as u64))];
        if self.cont.iter().any(|r| r.min_k.is_some()) {
            items[3] = (tr("The model knows it"), count("familiar to the model").to_string());
        }
        y += numbers(ui, Rect::new(r.x, y, r.w, 60.0), &items);
        let share = (count("contaminated") + count("partial overlap")) as f64 / self.cont.len() as f64;
        let line = ui.at(r, 0.0, r.w - 70.0, y + 5.0, 6.0);
        bar(ui, line, share as f32, th.warning);
        ui.label(ui.at(r, r.w - 60.0, 60.0, y - 1.0, 18.0), &pct(share), 12.0, Font::Mono, th.ink2);
        y += 26.0;
        let mut rows = self.cont.clone();
        rows.sort_by(|a, b| b.overlap.total_cmp(&a.overlap).then(b.min_k.unwrap_or(-99.0).total_cmp(&a.min_k.unwrap_or(-99.0))));
        let cols = [Column::new(mark("Row"), 0.08), Column::new(mark("Found"), 0.24), Column::new(mark("Share found"), 0.14), Column::new(mark("Text"), 0.54)];
        let cell = |i: usize, c: usize| {
            let x = &rows[i];
            match c {
                0 => Value::Num(x.index as f64, (x.index + 1).to_string()),
                1 => Value::Text(verdict_words(x.verdict)),
                2 => Value::Num(x.overlap, pct(x.overlap)),
                _ => Value::Text(short(&x.text, 200)),
            }
        };
        let h = (r.bottom() - y).max(240.0).min(rows.len() as f32 * 26.0 + 44.0);
        let body = Rect::new(r.x, y, r.w, h);
        ui.card(body);
        self.table.draw(ui, ctx, "link-cont", body.inset(6.0), &cols, rows.len(), 26.0, &cell, None);
        if let Some(x) = self.table.selected.and_then(|i| rows.get(i)) {
            y += h + 10.0;
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("{} of the row's {} runs of words are in the training data.", &[&x.seen, &x.total]), th.ink2);
            y += say(ui, Rect::new(r.x, y, r.w, 20.0), &super::depth_parts::own(ui, &x.text), th.ink);
            return y - r.y;
        }
        y + h + 10.0 - r.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_are_counted_by_hand() {
        // 1 beats 2 and 4, 3 beats 4 only: 3 of 4 pairs.
        assert_eq!(easier(&[1.0, 3.0], &[2.0, 4.0]), Some(0.75));
        assert_eq!(easier(&[2.0], &[2.0]), Some(0.5));
        assert_eq!(easier(&[], &[1.0]), None);
    }

    #[test]
    fn the_practice_leak_is_found_and_only_that() {
        let train = datalink::read(&leaky().unwrap().to_string_lossy()).unwrap();
        let eval = datalink::read(&crate::practice_data::path("eval.jsonl").unwrap().to_string_lossy()).unwrap();
        assert_eq!((train.len(), eval.len()), (125, 40));
        let texts: Vec<String> = train.iter().map(datalink::row_text).collect();
        let ix = datalink::Index::build(texts.iter().map(String::as_str), 13);
        let hit: Vec<usize> = eval.iter().enumerate().filter(|(_, r)| ix.overlap(&datalink::row_text(r)).0 > 0.0).map(|x| x.0).collect();
        assert_eq!(hit, vec![0, 8, 16, 24, 32]);
    }

    #[test]
    fn stories_are_read_one_by_one() {
        let rows = datalink::read(&crate::practice_data::path("stories.txt").unwrap().to_string_lossy()).unwrap();
        assert!(rows.len() > 20, "{}", rows.len());
        assert!(datalink::row_text(&rows[0]).split_whitespace().count() > 10);
    }
}
