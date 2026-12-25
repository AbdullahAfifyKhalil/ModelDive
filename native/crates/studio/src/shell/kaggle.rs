//! "Open from Kaggle…": search Kaggle datasets, Kaggle Models (the former TensorFlow Hub models
//! too: every framework, variation and version) and competitions; look at a page (description,
//! licence, versions, files with sizes); open a dataset in Datasets or Datasets 3-D, a model in
//! the app (large files stay on Kaggle and are read by range), or keep a local copy in
//! kagglehub's cache layout. Credentials: stored here (Keychain), else KAGGLE_USERNAME +
//! KAGGLE_KEY, else kaggle.json, read only.

use modeldive_core::remote::kaggle::{self, CompetitionHit, DatasetHit, DatasetInfo, Instance, KFile, Kind, ModelHit, ModelInfo, Spec};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Key, Ui};

use crate::components::table::{Column, Table, Value};
use crate::components::{error, header_actions, pairs, segmented_fit, segmented_width, working};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_s, trf};
use crate::{util, Ctx};

const TABS: [&str; 3] = ["Datasets", "Models", "Competitions"];
const DS_SORTS: [&str; 5] = ["Hottest", "Most votes", "Updated", "Active", "Newest"];
const FILE_TYPES: [&str; 6] = ["Any file type", "CSV", "SQLite", "JSON", "BigQuery", "Parquet"];
const LICENCES: [&str; 5] = ["Any licence", "Creative Commons", "GPL", "Open Database", "Other"];
const M_SORTS: [&str; 5] = ["Hotness", "Downloads", "Most votes", "Notebooks", "Newest"];
const FRAMEWORKS: [&str; 10] = ["Any framework", "TensorFlow 2", "TensorFlow 1", "TFLite", "TF.js", "PyTorch", "JAX", "Keras", "Transformers", "GGUF"];

/// `(label, search query, optional direct kaggle:// URI, tooltip URL)`.
type KaggleStarter = (&'static str, &'static str, Option<&'static str>, &'static str);

const READY_DATASETS: [KaggleStarter; 6] = [
    (mark("Iris · UCI"), "iris", None, "https://www.kaggle.com/datasets/uciml/iris"),
    (mark("Titanic"), "titanic", None, "https://www.kaggle.com/datasets?search=titanic"),
    (mark("MNIST"), "mnist", None, "https://www.kaggle.com/datasets?search=mnist"),
    (mark("IMDB Reviews"), "imdb", None, "https://www.kaggle.com/datasets?search=imdb"),
    (mark("House Prices"), "house prices", None, "https://www.kaggle.com/datasets?search=house+prices"),
    (mark("Credit Card Fraud"), "credit card fraud", None, "https://www.kaggle.com/datasets?search=credit+card+fraud"),
];

const READY_MODELS: [KaggleStarter; 4] = [
    (mark("DeepMind Gemma 2"), "google/gemma-2", Some("kaggle://models/google/gemma-2"), "https://www.kaggle.com/models/google/gemma-2"),
    (mark("DeepMind PaliGemma"), "google/paligemma", Some("kaggle://models/google/paligemma"), "https://www.kaggle.com/models/google/paligemma"),
    (mark("Qwen 2.5"), "qwen-lm/qwen2.5", Some("kaggle://models/qwen-lm/qwen2.5"), "https://www.kaggle.com/models/qwen-lm/qwen2.5"),
    (mark("Llama 3"), "metaresearch/llama-3", Some("kaggle://models/metaresearch/llama-3"), "https://www.kaggle.com/models/metaresearch/llama-3"),
];

const READY_COMPETITIONS: [KaggleStarter; 3] = [
    (mark("Titanic"), "titanic", None, "https://www.kaggle.com/competitions/titanic"),
    (mark("House Prices"), "house-prices", None, "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques"),
    (mark("ARC Prize"), "arc-prize", None, "https://www.kaggle.com/competitions?search=arc-prize"),
];

/// What the browser asks the shell to do.
pub enum Action {
    /// Open a model variation version (its files) in the app.
    OpenModel(Box<Spec>, u32, Vec<KFile>, String),
    /// A dataset's files are on disk: open this path in Datasets (false) or Datasets 3-D (true).
    OpenDataset(String, bool),
}

enum Page {
    Dataset { spec: Spec, job: Job<DatasetInfo>, files: Table, chosen: Vec<String> },
    Model { spec: Spec, job: Job<ModelInfo>, variations: Table, at: Option<usize>, files: Option<Job<Vec<KFile>>>, file_table: Table },
    Competition { spec: Spec, job: Job<Vec<KFile>>, files: Table, chosen: Vec<String> },
}

enum Hits {
    Datasets(Vec<DatasetHit>),
    Models(Vec<ModelHit>),
    Competitions(Vec<CompetitionHit>),
}

#[derive(Default)]
pub struct KaggleBrowser {
    pub open: bool,
    tab: usize,
    query: String,
    ds_sort: usize,
    file_type: usize,
    licence: usize,
    m_sort: usize,
    framework: usize,
    search: Option<Job<Hits>>,
    hits: Option<Hits>,
    table: Table,
    page: Option<Page>,
    /// Fetching dataset files for Datasets / Datasets 3-D.
    fetch: Option<(Job<std::path::PathBuf>, bool)>,
    keep: Option<Job<std::path::PathBuf>>,
    user: String,
    key: String,
    cred_note: Option<String>,
    cred_src: Option<Option<&'static str>>,
}

/// Draw a segmented filter row when it fits, or wrap its options cleanly into button rows on narrow panes.
fn filter_options(ui: &mut Ui, r: Rect, y: &mut f32, options: &[&'static str], chosen: usize) -> Option<usize> {
    if segmented_width(ui, options) <= r.w {
        let hit = segmented_fit(ui, ui.at(r, 0.0, r.w, *y, 28.0), options, chosen);
        *y += 36.0;
        return hit;
    }
    let mut hit = None;
    let mut bx = 0.0f32;
    let mut by = *y;
    for (i, &opt) in options.iter().enumerate() {
        let label = tr(opt);
        let bw = (ui.text_width(&label, 12.0, Font::Medium) + 18.0).min(r.w);
        if bx > 0.0 && bx + bw > r.w {
            bx = 0.0;
            by += 30.0;
        }
        if ui.button(ui.at(r, bx, bw, by, 26.0), &label, if i == chosen { ButtonKind::Primary } else { ButtonKind::Normal }) {
            hit = Some(i);
        }
        bx += bw + 6.0;
    }
    *y = by + 34.0;
    hit
}

impl KaggleBrowser {
    /// Open the browser, optionally on a page (`kaggle://…`, a kaggle.com link) or with a search.
    pub fn show(&mut self, what: &str) {
        self.open = true;
        self.cred_src = None;
        if let Some(spec) = kaggle::parse(what) {
            self.go(spec);
        } else if let Some(rest) = what.strip_prefix("models:") {
            self.page = None;
            self.tab = 1;
            self.query = rest.into();
            self.start_search();
        } else if !what.is_empty() {
            self.page = None;
            self.query = what.to_string();
            self.start_search();
        } else {
            self.page = None;
        }
    }

    fn go(&mut self, spec: Spec) {
        self.keep = None;
        self.page = Some(match spec.kind {
            Kind::Dataset => {
                let (h, v) = (spec.handle.clone(), spec.version);
                Page::Dataset { job: Job::spawn(move |p| { p.set(0.2, tr("Reading the dataset")); kaggle::dataset_info(&h, v).map_err(|e| crate::remote::explain(&e)) }).named(&tr("Kaggle")), files: Table::default(), chosen: spec.path.iter().cloned().collect(), spec }
            }
            Kind::Model => {
                let h = spec.handle.clone();
                Page::Model { job: Job::spawn(move |p| { p.set(0.2, tr("Reading the model")); kaggle::model_info(&h).map_err(|e| crate::remote::explain(&e)) }).named(&tr("Kaggle")), variations: Table::default(), at: None, files: None, file_table: Table::default(), spec }
            }
            Kind::Competition => {
                let h = spec.handle.clone();
                Page::Competition { job: Job::spawn(move |_| kaggle::competition_files(&h).map_err(|e| crate::remote::explain(&e))).named(&tr("Kaggle")), files: Table::default(), chosen: Vec::new(), spec }
            }
        });
    }

    fn start_search(&mut self) {
        let q = self.query.trim().to_string();
        let tab = self.tab;
        let (ds, ft, lic, ms, fw) = (kaggle::DATASET_SORTS[self.ds_sort], kaggle::FILE_TYPES[self.file_type], kaggle::LICENCES[self.licence], kaggle::MODEL_SORTS[self.m_sort], kaggle::FRAMEWORKS[self.framework]);
        self.search = Some(
            Job::spawn(move |_| {
                let r = match tab {
                    0 => kaggle::search_datasets(&q, ds, ft, lic, None, None, 1).map(Hits::Datasets),
                    1 => kaggle::search_models(&q, ms, "", fw, 50).map(Hits::Models),
                    _ => kaggle::search_competitions(&q).map(Hits::Competitions),
                };
                r.map_err(|e| crate::remote::explain(&e))
            })
            .named(&tr("Searching Kaggle")),
        );
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Action> {
        self.draw_with_escape(ui, ctx, r, true)
    }

    pub fn draw_with_escape(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, allow_escape: bool) -> Option<Action> {
        if allow_escape && ui.input.key(Key::Escape) {
            ui.state.focus = None;
            if self.page.is_some() { self.page = None } else { self.open = false }
            return None;
        }
        let mut actions = vec![tr("Close")];
        if self.page.is_some() {
            actions.insert(0, tr("Back to search"));
        }
        let (body, clicked) = crate::components::header::as_page("Kaggle", || header_actions(ui, r, &tr("Open from Kaggle"), &tr("Search Kaggle datasets, models (including the former TensorFlow Hub models) and competitions, or paste a kaggle.com link. Model files stay on Kaggle and are read by range; dataset files are downloaded to a cache, which resumes."), &actions));
        match (clicked, self.page.is_some()) {
            (Some(0), true) => self.page = None,
            (Some(_), _) => {
                self.open = false;
                return None;
            }
            _ => {}
        }
        // A dataset being fetched for Datasets / Datasets 3-D.
        if let Some((job, three_d)) = self.fetch.as_mut() {
            match job.done() {
                None => {
                    working(ui, body, &tr("Downloading from Kaggle"), job.progress.get().0);
                    if ui.state.reduced_motion {
                        ui.wake_in(0.25);
                    } else {
                        ui.state.animating = true;
                    }
                    return None;
                }
                Some(Ok(p)) => {
                    let a = Action::OpenDataset(p.display().to_string(), *three_d);
                    self.fetch = None;
                    self.open = false;
                    return Some(a);
                }
                Some(Err(e)) => {
                    let e = e.clone();
                    self.fetch = None;
                    self.cred_note = Some(e);
                }
            }
        }
        let creds = Rect::new(body.x, body.bottom() - 34.0, body.w, 32.0);
        self.credentials_row(ui, ctx, creds);
        let body = Rect::new(body.x, body.y, body.w, body.h - 44.0);
        if self.page.is_some() {
            return self.draw_page(ui, ctx, body);
        }
        self.draw_search(ui, ctx, body)
    }

    fn draw_search(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) -> Option<Action> {
        let mut y = body.y;
        if let Some(i) = segmented_fit(ui, ui.at(body, 0.0, body.w.min(420.0), y, 30.0), &TABS, self.tab) {
            self.tab = i;
            self.hits = None;
            self.start_search();
        }
        y += 40.0;
        let go = tr("Search");
        let gw = ui.button_width(&go) + 6.0;
        let field = ui.at(body, 0.0, (body.w - gw - 10.0).max(80.0), y, 32.0);
        let enter = ui.text_field(id("kaggle-query"), field, &mut self.query, &tr("Search Kaggle, or paste a kaggle.com link or kaggle://…"));
        if enter || ui.button(ui.at(body, (body.w - gw).max(0.0), gw.min(body.w), y, 32.0), &go, ButtonKind::Primary) {
            match kaggle::parse(&self.query) {
                Some(spec) => self.go(spec),
                None => self.start_search(),
            }
        }
        y += 40.0;
        // Ready Kaggle databases, models & competitions links (1 click, small rounded pills).
        let t = ui.theme.clone();
        let starters: &[KaggleStarter] = match self.tab {
            0 => &READY_DATASETS,
            1 => &READY_MODELS,
            _ => &READY_COMPETITIONS,
        };
        let rl_label = tr_s("Ready links");
        let rl_w = ui.text_width(rl_label, 11.5, Font::Medium) + 8.0;
        ui.label(ui.at(body, 0.0, rl_w, y, 24.0), rl_label, 11.5, Font::Medium, t.muted);
        let mut bx = rl_w + 4.0;
        let mut by = y;
        let mut picked: Option<(&'static str, Option<&'static str>)> = None;
        for &(raw_lbl, query, uri, tip) in starters {
            let lbl = tr_s(raw_lbl);
            let pw = (ui.text_width(lbl, 11.5, Font::Medium) + 16.0).min(body.w);
            if bx > 0.0 && bx + pw > body.w {
                bx = 0.0;
                by += 28.0;
            }
            let pr = ui.at(body, bx, pw, by, 24.0);
            let hov = ui.hover(pr);
            ui.canvas.fill_round_rect(pr, 6.0, if hov { t.series.with_alpha(0.16) } else { t.wash });
            if hov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                ui.tooltip(pr, tip);
            }
            ui.label_center(pr, lbl, 11.5, Font::Medium, if hov { t.series_strong } else { t.ink2 });
            if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, lbl, false) {
                picked = Some((query, uri));
            }
            bx += pw + 6.0;
        }
        y = by + 32.0;
        if let Some((query, uri)) = picked {
            self.query = query.to_string();
            if let Some(u) = uri {
                self.go_uri(u);
                return None;
            }
            self.start_search();
        }
        let mut again = false;
        match self.tab {
            0 => {
                for (opts, at) in [(&DS_SORTS[..], &mut self.ds_sort), (&FILE_TYPES[..], &mut self.file_type), (&LICENCES[..], &mut self.licence)] {
                    if let Some(i) = filter_options(ui, body, &mut y, opts, *at) {
                        *at = i;
                        again = true;
                    }
                }
            }
            1 => {
                for (opts, at) in [(&M_SORTS[..], &mut self.m_sort), (&FRAMEWORKS[..], &mut self.framework)] {
                    if let Some(i) = filter_options(ui, body, &mut y, opts, *at) {
                        *at = i;
                        again = true;
                    }
                }
            }
            _ => {
                let t = ui.theme.clone();
                let ph = ui.paragraph(Rect::new(body.x, y, body.w, 60.0), &tr("Competition data needs your Kaggle credentials and the competition's rules accepted on kaggle.com."), 12.0, Font::Regular, t.muted);
                y += ph + 8.0;
            }
        }
        if again && (self.hits.is_some() || self.search.is_some()) {
            self.start_search();
        }
        let list = Rect::new(body.x, y + 4.0, body.w, (body.bottom() - y - 4.0).max(40.0));
        if let Some(job) = self.search.as_mut() {
            match job.done() {
                None => {
                    working(ui, list, &tr("Searching Kaggle"), job.progress.get().0);
                    if ui.state.reduced_motion {
                        ui.wake_in(0.25);
                    } else {
                        ui.state.animating = true;
                    }
                    return None;
                }
                Some(Ok(_)) => {
                    if let Some(Ok(h)) = self.search.take().and_then(|mut j| j.result.take()) {
                        self.hits = Some(h);
                    }
                }
                Some(Err(e)) => {
                    error(ui, list, &e.clone());
                    return None;
                }
            }
        }
        let Some(hits) = &self.hits else { return self.draw_recent(ui, ctx, list) };
        let n = match hits { Hits::Datasets(h) => h.len(), Hits::Models(h) => h.len(), Hits::Competitions(h) => h.len() };
        if n == 0 {
            crate::components::empty(ui, list, &tr("Nothing found on Kaggle"), &tr("Try other words, or fewer filters."));
            return None;
        }
        let ev = match hits {
            Hits::Datasets(h) => {
                let cols = [Column::new("Dataset", 4.0), Column::new("Size", 1.0), Column::new("Licence", 2.0), Column::new("Updated", 1.2), Column::new("Votes", 0.8)];
                self.table.draw(ui, ctx, "kaggle-ds", list, &cols, h.len(), 28.0, &|row, col| {
                    let d = &h[row];
                    match col {
                        0 => Value::Text(if d.title.is_empty() { d.handle.clone() } else { format!("{} · {}", d.title, d.handle) }),
                        1 => Value::Num(d.size as f64, util::bytes(d.size as f64)),
                        2 => Value::Text(d.license.clone()),
                        3 => Value::Text(d.updated.clone()),
                        _ => Value::Num(d.votes as f64, util::count(d.votes as f64)),
                    }
                }, None)
            }
            Hits::Models(h) => {
                let cols = [Column::new("Model", 3.5), Column::new("Author", 1.4), Column::new("Frameworks", 2.6), Column::new("Variations", 1.0), Column::new("Votes", 0.8)];
                self.table.draw(ui, ctx, "kaggle-models", list, &cols, h.len(), 28.0, &|row, col| {
                    let m = &h[row];
                    match col {
                        0 => Value::Text(format!("{} · {}", m.title, m.handle)),
                        1 => Value::Text(m.author.clone()),
                        2 => Value::Text(m.frameworks.join(", ")),
                        3 => Value::Num(m.variations as f64, m.variations.to_string()),
                        _ => Value::Num(m.votes as f64, util::count(m.votes as f64)),
                    }
                }, None)
            }
            Hits::Competitions(h) => {
                let cols = [Column::new("Competition", 4.0), Column::new("Category", 1.4), Column::new("Deadline", 1.2), Column::new("Reward", 1.2), Column::new("Joined", 0.8)];
                self.table.draw(ui, ctx, "kaggle-comps", list, &cols, h.len(), 28.0, &|row, col| {
                    let c = &h[row];
                    match col {
                        0 => Value::Text(format!("{} · {}", c.title, c.slug)),
                        1 => Value::Text(c.category.clone()),
                        2 => Value::Text(c.deadline.clone()),
                        3 => Value::Text(c.reward.clone()),
                        _ => Value::Text(if c.entered { "✓".into() } else { String::new() }),
                    }
                }, None)
            }
        };
        if let Some(row) = ev.activated.or(ev.clicked) {
            let uri = match hits {
                Hits::Datasets(h) => h.get(row).map(|d| format!("kaggle://datasets/{}", d.handle)),
                Hits::Models(h) => h.get(row).map(|m| format!("kaggle://models/{}", m.handle)),
                Hits::Competitions(h) => h.get(row).map(|c| format!("kaggle://competitions/{}", c.slug)),
            };
            if let Some(u) = uri {
                self.go_uri(&u);
            }
        }
        None
    }

    /// A model handle alone (`kaggle://models/o/m`) opens its page with no variation chosen.
    fn go_uri(&mut self, uri: &str) {
        if let Some(h) = uri.strip_prefix("kaggle://models/").filter(|h| h.split('/').count() == 2) {
            self.go(Spec { kind: Kind::Model, handle: h.into(), framework: String::new(), variation: String::new(), version: None, path: None });
        } else if let Some(s) = kaggle::parse(uri) {
            self.go(s);
        }
    }

    fn draw_recent(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        if ctx.settings.kaggle_recent.is_empty() {
            crate::components::empty(ui, r, &tr("Nothing opened from Kaggle yet"), &tr("Search above, or paste a link such as kaggle.com/datasets/uciml/iris."));
            return None;
        }
        let recent = ctx.settings.kaggle_recent.clone();
        let mut clicked_uri: Option<String> = None;
        ui.scroll(id("kaggle-recent"), r, |ui, a| {
            let mut y = a.y;
            ui.label(ui.at(a, 0.0, a.w, y, 18.0), &tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 24.0;
            for uri in recent.iter().take(10) {
                let row = ui.at(a, 0.0, a.w.min(620.0), y, 28.0);
                if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                ui.label(row.pad(8.0, 0.0, 8.0, 0.0), uri.trim_start_matches("kaggle://"), 13.0, Font::Medium, t.ink);
                if ui.clicked(row) {
                    clicked_uri = Some(uri.clone());
                }
                y += 30.0;
            }
            y - a.y + 6.0
        });
        if let Some(uri) = clicked_uri {
            self.go_uri(&uri);
        }
        None
    }

    /// Where the credentials come from now, and fields to store them in the Keychain.
    fn credentials_row(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let src = *self.cred_src.get_or_insert_with(kaggle::credentials_source);
        let source = if let Some(n) = &self.cred_note {
            n.clone()
        } else {
            match src {
                Some("app") => tr("Kaggle: credentials stored in ModelDive"),
                Some("env") => tr("Kaggle: from KAGGLE_USERNAME and KAGGLE_KEY (read only)"),
                Some(_) => tr("Kaggle: from kaggle.json (read only)"),
                None => tr("No Kaggle credentials: public datasets and models only"),
            }
        };
        let has_app = src == Some("app");
        let save = tr("Save");
        let forget = tr("Forget");
        let sw = ui.button_width(&save).min(r.w * 0.25);
        let fw2 = if has_app { ui.button_width(&forget).min(r.w * 0.25) + 8.0 } else { 0.0 };
        let lw = (ui.text_width(&source, 12.0, Font::Regular) + 10.0).min((r.w - sw - fw2 - 150.0).max(60.0)).min(r.w * 0.34);
        ui.label(ui.at(r, 0.0, lw, r.y, r.h), &source, 12.0, Font::Regular, t.ink2);
        let fw = ((r.w - lw - sw - fw2 - 22.0) / 2.0).clamp(56.0, 200.0);
        ui.text_field(id("kaggle-user"), ui.at(r, lw, fw, r.y, r.h), &mut self.user, &tr("Kaggle username"));
        let enter = ui.secret_field(id("kaggle-key"), ui.at(r, lw + fw + 6.0, fw, r.y, r.h), &mut self.key, &tr("API key (kept in the Keychain)"));
        let x = (lw + 2.0 * fw + 12.0).min((r.w - sw - fw2).max(0.0));
        if (ui.button(ui.at(r, x, sw.min((r.w - x).max(0.0)), r.y, r.h), &save, ButtonKind::Normal) || enter) && !self.user.trim().is_empty() && !self.key.trim().is_empty() {
            let ok = ctx.settings.set_kaggle_credentials(self.user.trim(), self.key.trim());
            self.key.clear();
            self.cred_src = None;
            let msg = if ok { tr("Saved") } else { tr("Could not save the credentials") };
            self.cred_note = Some(msg.clone());
            ctx.notify(if ok { modeldive_ui::NoticeKind::Success } else { modeldive_ui::NoticeKind::Error }, msg);
        }
        if has_app {
            let fx = (x + sw + 6.0).min((r.w - (fw2 - 8.0).max(0.0)).max(0.0));
            let fbw = (fw2 - 8.0).max(0.0).min((r.w - fx).max(0.0));
            if ui.button(ui.at(r, fx, fbw, r.y, r.h), &forget, ButtonKind::Ghost) {
                ctx.settings.set_kaggle_credentials("", "");
                self.cred_src = None;
                let msg = tr("Forgotten");
                self.cred_note = Some(msg.clone());
                ctx.notify(modeldive_ui::NoticeKind::Info, msg);
            }
        }
    }

    /// "Keep a local copy" status (or the button); returns `true` on the frame the user clicks it.
    fn keep_button_ui(&mut self, ui: &mut Ui, r: Rect, x: f32, by: f32, enabled: bool) -> bool {
        let t = ui.theme.clone();
        let avail = (r.w - x).max(0.0);
        let running = self.keep.as_mut().is_some_and(|j| j.running());
        match self.keep.as_mut() {
            Some(j) if running => {
                let k = j.progress.get().0;
                ui.label(ui.at(r, x, avail, by, 32.0), &trf("Keeping a local copy… {}%", &[&((k * 100.0) as i32)]), 12.0, Font::Regular, t.muted);
                if ui.state.reduced_motion {
                    ui.wake_in(0.25);
                } else {
                    ui.state.animating = true;
                }
                false
            }
            Some(j) => {
                let msg = match j.done() {
                    Some(Ok(p)) => trf("Local copy in {}", &[&p.display()]),
                    Some(Err(e)) => e.clone(),
                    None => String::new(),
                };
                ui.label(ui.at(r, x, avail, by, 32.0), &msg, 12.0, Font::Regular, t.muted);
                false
            }
            None => {
                let label = tr("Keep a local copy");
                let w = (ui.button_width(&label) + 6.0).min(avail);
                ui.button_enabled(ui.at(r, x, w, by, 32.0), &label, ButtonKind::Normal, enabled)
            }
        }
    }

    fn title(ui: &mut Ui, r: Rect, y: &mut f32, title: &str, subtitle: &str, handle: &str) {
        let t = ui.theme.clone();
        ui.label(ui.at(r, 0.0, r.w, *y, 26.0), if title.is_empty() { handle } else { title }, 18.0, Font::Bold, t.ink);
        *y += 28.0;
        let sub = if subtitle.is_empty() { handle.to_string() } else { format!("{handle} · {subtitle}") };
        ui.label(ui.at(r, 0.0, r.w, *y, 18.0), &sub, 12.5, Font::Regular, t.ink2);
        *y += 26.0;
    }

    fn description(ui: &mut Ui, r: Rect, y: &mut f32, text: &str) {
        let t = ui.theme.clone();
        let plain: String = text.replace(['#', '*', '`'], "").split_whitespace().collect::<Vec<_>>().join(" ");
        if plain.is_empty() {
            return;
        }
        let short: String = plain.chars().take(420).collect();
        let short = if plain.chars().count() > 420 { format!("{short}…") } else { short };
        *y += ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), *y, 60.0), &short, 12.5, Font::Regular, t.ink2) + 10.0;
    }

    fn file_table(ui: &mut Ui, ctx: &mut Ctx, table: &mut Table, key: &str, r: Rect, files: &[KFile], chosen: &mut Vec<String>, checks: bool) {
        let cols_c = [Column::new("Open", 0.5), Column::new("File", 5.0), Column::new("Size", 1.2)];
        let cols_n = [Column::new("File", 5.0), Column::new("Size", 1.2)];
        let ev = {
            let picked: &[String] = chosen;
            table.draw(ui, ctx, key, r, if checks { &cols_c } else { &cols_n }, files.len(), 26.0, &|row, col| {
                let f = &files[row];
                match (checks, col) {
                    (true, 0) => Value::Check(picked.iter().any(|p| p == &f.path)),
                    (true, 1) | (false, 0) => Value::Text(f.path.clone()),
                    _ => Value::Num(f.size as f64, util::bytes(f.size as f64)),
                }
            }, None)
        };
        if !checks {
            return;
        }
        if let Some((row, _)) = ev.toggled.or(ev.activated.map(|r| (r, 0))) {
            if let Some(f) = files.get(row) {
                if let Some(i) = chosen.iter().position(|p| *p == f.path) {
                    chosen.remove(i);
                } else {
                    chosen.push(f.path.clone());
                }
            }
        }
    }

    fn draw_page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        let loading = match self.page.as_mut()? {
            Page::Dataset { job, spec, .. } => job.done().map(|d| d.as_ref().err().cloned()).ok_or_else(|| spec.handle.clone()),
            Page::Model { job, spec, .. } => job.done().map(|d| d.as_ref().err().cloned()).ok_or_else(|| spec.handle.clone()),
            Page::Competition { job, spec, .. } => job.done().map(|d| d.as_ref().err().cloned()).ok_or_else(|| spec.handle.clone()),
        };
        match loading {
            Err(handle) => {
                working(ui, r, &trf("Reading {} from Kaggle", &[&handle]), 0.3);
                if ui.state.reduced_motion {
                    ui.wake_in(0.25);
                } else {
                    ui.state.animating = true;
                }
                return None;
            }
            Ok(Some(e)) => {
                if crate::components::error_retry(ui, Rect::new(r.x, r.y, r.w, 140.0), &e) {
                    let spec = match self.page.as_ref()? { Page::Dataset { spec, .. } | Page::Model { spec, .. } | Page::Competition { spec, .. } => spec.clone() };
                    self.go(spec);
                }
                return None;
            }
            Ok(None) => {}
        }
        let keep_w = ui.button_width(&tr("Keep a local copy")) + 6.0;
        let foot = match self.page.as_ref()? {
            Page::Dataset { .. } => {
                let w1 = ui.button_width(&tr("Open in Datasets")) + 6.0;
                let w2 = ui.button_width(&tr("Open in Datasets 3-D")) + 6.0;
                if w1 + w2 + keep_w + 20.0 > r.w { 78.0 } else { 44.0 }
            }
            Page::Model { .. } => {
                let lw = ui.button_width(&tr("Open — large files stay on Kaggle")) + 10.0;
                if lw + keep_w + 16.0 > r.w { 78.0 } else { 44.0 }
            }
            Page::Competition { .. } => {
                let w1 = ui.button_width(&tr("Open in Datasets")) + 6.0;
                if w1 + keep_w + 16.0 > r.w { 78.0 } else { 44.0 }
            }
        };
        let top_r = Rect::new(r.x, r.y, r.w, (r.h - foot - 6.0).max(60.0));
        let mut action = None;
        let mut keep_enabled = false;
        let mut fetch: Option<(Spec, u32, Vec<KFile>, bool)> = None;
        let mut switch_spec: Option<Spec> = None;
        let keep_pos;
        match self.page.as_mut()? {
            Page::Dataset { spec, job, files, chosen } => {
                let info = job.result.as_ref()?.as_ref().ok()?.clone();
                if chosen.is_empty() && !info.files.is_empty() {
                    // Default: the largest table, else everything.
                    let pick = info.files.iter().filter(|f| ["csv", "tsv", "parquet", "jsonl", "json", "arrow"].iter().any(|e| f.path.to_lowercase().ends_with(e))).max_by_key(|f| f.size);
                    *chosen = pick.map(|f| vec![f.path.clone()]).unwrap_or_else(|| info.files.iter().map(|f| f.path.clone()).collect());
                }
                ui.scroll(id("kaggle-ds-page"), top_r, |ui, a| {
                    let mut y = a.y;
                    Self::title(ui, a, &mut y, &info.title, &info.subtitle, &info.handle);
                    let mut kv = vec![
                        (tr("Licence"), if info.license.is_empty() { "—".into() } else { info.license.clone() }),
                        (tr("Size"), util::bytes(info.size as f64)),
                        (tr("Version"), trf("{} of {}", &[&info.version, &info.current])),
                        (tr("Downloads"), util::count(info.downloads as f64)),
                        (tr("Votes"), util::count(info.votes as f64)),
                        (tr("Usability"), format!("{:.1}/10", info.usability * 10.0)),
                    ];
                    if info.from_cache {
                        kv.push((tr("Offline"), tr("Shown from the cache")));
                    }
                    if kaggle::local_copy(spec, info.version).is_some() {
                        kv.push((tr("Local copy"), tr("Kept in the kagglehub cache")));
                    }
                    let tags: Vec<(String, String)> = info.tags.iter().take(12).map(|t| (String::new(), t.clone())).collect();
                    if a.w >= 540.0 {
                        let left_w = (a.w * 0.42).min(400.0);
                        let left_r = ui.at(a, 0.0, left_w, y, 200.0);
                        let h = pairs(ui, left_r, &kv);
                        let right_r = ui.at(a, left_w + 24.0, (a.w - left_w - 24.0).max(60.0), y, 24.0);
                        crate::components::chips(ui, right_r, &tags);
                        y += h + 10.0;
                    } else {
                        let h = pairs(ui, Rect::new(a.x, y, a.w, 200.0), &kv);
                        y += h + 8.0;
                        if !tags.is_empty() {
                            crate::components::chips(ui, Rect::new(a.x, y, a.w, 24.0), &tags);
                            y += 28.0;
                        }
                    }
                    Self::description(ui, a, &mut y, &info.description);
                    if info.versions.len() > 1 {
                        let lw = 100.0f32.min(a.w * 0.3);
                        ui.label(ui.at(a, 0.0, lw, y + 4.0, 20.0), &tr("Version"), 12.0, Font::Medium, t.ink2);
                        let names: Vec<String> = info.versions.iter().take(8).map(|v| format!("v{} · {}", v.0, v.1)).collect();
                        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                        let at = info.versions.iter().position(|v| v.0 == info.version).unwrap_or(0);
                        if let Some(i) = ui.segmented(ui.at(a, lw, (a.w - lw).max(80.0), y, 28.0), &refs, at) {
                            switch_spec = Some(Spec { version: Some(info.versions[i].0), path: None, ..spec.clone() });
                        }
                        y += 38.0;
                    }
                    let natural_h = ((info.files.len() as f32 + 1.0) * 26.0 + 10.0).clamp(120.0, 260.0);
                    let table_h = (top_r.bottom() - y).max(natural_h);
                    let list = Rect::new(a.x, y, a.w, table_h);
                    Self::file_table(ui, ctx, files, "kaggle-files", list, &info.files, chosen, true);
                    y += table_h + 8.0;
                    y - a.y
                });
                let has_picked = info.files.iter().any(|f| chosen.iter().any(|c| c == &f.path));
                let l1 = tr("Open in Datasets");
                let l2 = tr("Open in Datasets 3-D");
                let w1 = (ui.button_width(&l1) + 6.0).min(r.w);
                let w2 = (ui.button_width(&l2) + 6.0).min(r.w);
                let mut bx = 0.0;
                let mut by = r.bottom() - foot + 6.0;
                if ui.button_enabled(ui.at(r, bx, w1, by, 32.0), &l1, ButtonKind::Primary, has_picked) {
                    let picked: Vec<KFile> = info.files.iter().filter(|f| chosen.iter().any(|c| c == &f.path)).cloned().collect();
                    fetch = Some((spec.clone(), info.version, picked, false));
                }
                bx += w1 + 8.0;
                if bx + w2 > r.w {
                    bx = 0.0;
                    by += 36.0;
                }
                if ui.button_enabled(ui.at(r, bx, w2, by, 32.0), &l2, ButtonKind::Normal, has_picked) {
                    let picked: Vec<KFile> = info.files.iter().filter(|f| chosen.iter().any(|c| c == &f.path)).cloned().collect();
                    fetch = Some((spec.clone(), info.version, picked, true));
                }
                bx += w2 + 8.0;
                if bx + keep_w > r.w {
                    bx = 0.0;
                    by += 36.0;
                }
                keep_pos = (bx, by);
                keep_enabled = !info.files.is_empty();
            }
            Page::Competition { spec, job, files, chosen } => {
                let list_files = job.result.as_ref()?.as_ref().ok()?.clone();
                if chosen.is_empty() {
                    *chosen = list_files.iter().map(|f| f.path.clone()).collect();
                }
                ui.scroll(id("kaggle-comp-page"), top_r, |ui, a| {
                    let mut y = a.y;
                    Self::title(ui, a, &mut y, &spec.handle, &tr("Competition data"), &spec.handle);
                    let natural_h = ((list_files.len() as f32 + 1.0) * 26.0 + 10.0).clamp(120.0, 260.0);
                    let table_h = (top_r.bottom() - y).max(natural_h);
                    let list = Rect::new(a.x, y, a.w, table_h);
                    Self::file_table(ui, ctx, files, "kaggle-cfiles", list, &list_files, chosen, true);
                    y += table_h + 8.0;
                    y - a.y
                });
                let has_picked = list_files.iter().any(|f| chosen.iter().any(|c| c == &f.path));
                let l1 = tr("Open in Datasets");
                let w1 = (ui.button_width(&l1) + 6.0).min(r.w);
                let mut by = r.bottom() - foot + 6.0;
                if ui.button_enabled(ui.at(r, 0.0, w1, by, 32.0), &l1, ButtonKind::Primary, has_picked) {
                    let picked: Vec<KFile> = list_files.iter().filter(|f| chosen.iter().any(|c| c == &f.path)).cloned().collect();
                    fetch = Some((spec.clone(), 0, picked, false));
                }
                let mut bx = w1 + 8.0;
                if bx + keep_w > r.w {
                    bx = 0.0;
                    by += 36.0;
                }
                keep_pos = (bx, by);
                keep_enabled = !list_files.is_empty();
            }
            Page::Model { spec, job, variations, at, files, file_table } => {
                let info = job.result.as_ref()?.as_ref().ok()?.clone();
                if at.is_none() {
                    *at = info.instances.iter().position(|i| i.framework.eq_ignore_ascii_case(&spec.framework) && i.variation == spec.variation).or(if info.instances.len() == 1 { Some(0) } else { None });
                    if let Some(i) = *at {
                        *files = Some(load_files(&info.handle, &info.instances[i], spec.version));
                    }
                }
                let mut ready: Option<(Instance, Vec<KFile>)> = None;
                ui.scroll(id("kaggle-model-page"), top_r, |ui, a| {
                    let mut y = a.y;
                    Self::title(ui, a, &mut y, &info.title, &info.subtitle, &info.handle);
                    let kv = vec![(tr("Author"), info.author.clone()), (tr("Variations"), info.instances.len().to_string()), (tr("Votes"), util::count(info.votes as f64))];
                    let h = pairs(ui, ui.at(a, 0.0, (a.w * 0.6).min(400.0), y, 120.0), &kv);
                    y += h + 8.0;
                    Self::description(ui, a, &mut y, &info.description);
                    let half = ((top_r.bottom() - y) * 0.5).clamp(110.0, 220.0);
                    let cols = [Column::new("Framework", 1.4), Column::new("Variation", 3.0), Column::new("Version", 0.8), Column::new("Licence", 1.6), Column::new("Size", 1.0)];
                    let inst = &info.instances;
                    let chosen_row = *at;
                    let ev = variations.draw(ui, ctx, "kaggle-vars", Rect::new(a.x, y, a.w, half), &cols, inst.len(), 26.0, &|row, col| {
                        let i = &inst[row];
                        let mark = if chosen_row == Some(row) { "▸ " } else { "" };
                        match col {
                            0 => Value::Text(format!("{mark}{}", i.framework)),
                            1 => Value::Text(i.variation.clone()),
                            2 => Value::Num(i.version as f64, i.version.to_string()),
                            3 => Value::Text(i.license.clone()),
                            _ => Value::Num(i.size as f64, if i.size > 0 { util::bytes(i.size as f64) } else { "—".into() }),
                        }
                    }, None);
                    if let Some(row) = ev.activated.or(ev.clicked) {
                        if row < inst.len() && Some(row) != *at {
                            *at = Some(row);
                            *files = Some(load_files(&info.handle, &inst[row], None));
                            spec.framework = inst[row].framework.clone();
                            spec.variation = inst[row].variation.clone();
                            spec.version = None;
                        }
                    }
                    y += half + 8.0;
                    let list_h = (top_r.bottom() - y).max(110.0);
                    let list = Rect::new(a.x, y, a.w, list_h);
                    match (at.and_then(|i| inst.get(i)), files.as_mut()) {
                        (Some(i), Some(job)) => match job.done() {
                            None => {
                                working(ui, list, &tr("Reading the variation's files"), 0.4);
                                if ui.state.reduced_motion {
                                    ui.wake_in(0.25);
                                } else {
                                    ui.state.animating = true;
                                }
                            }
                            Some(Err(e)) => error(ui, list, &e.clone()),
                            Some(Ok(fl)) => {
                                let fl = fl.clone();
                                let mut none = Vec::new();
                                Self::file_table(ui, ctx, file_table, "kaggle-mfiles", list, &fl, &mut none, false);
                                ready = Some((i.clone(), fl));
                            }
                        },
                        _ => {
                            ui.label(Rect::new(list.x, list.y + 6.0, list.w, 20.0), &tr("Choose a variation above."), 12.5, Font::Regular, t.muted);
                        }
                    }
                    y += list_h + 8.0;
                    y - a.y
                });
                let label = tr("Open — large files stay on Kaggle");
                let lw = (ui.button_width(&label) + 10.0).min(r.w);
                let mut by = r.bottom() - foot + 6.0;
                if ui.button_enabled(ui.at(r, 0.0, lw, by, 32.0), &label, ButtonKind::Primary, ready.is_some()) {
                    if let Some((i, fl)) = &ready {
                        let version = spec.version.unwrap_or(i.version).max(1);
                        let s = Spec { framework: i.framework.clone(), variation: i.variation.clone(), version: Some(version), path: None, ..spec.clone() };
                        action = Some(Action::OpenModel(Box::new(s), version, fl.clone(), i.license.clone()));
                    }
                }
                let mut bx = lw + 10.0;
                if bx + keep_w > r.w {
                    bx = 0.0;
                    by += 36.0;
                }
                keep_pos = (bx, by);
                if ready.is_some() {
                    keep_enabled = true;
                }
            }
        }
        if let Some(s) = switch_spec {
            self.go(s);
            return None;
        }
        if self.keep_button_ui(ui, r, keep_pos.0, keep_pos.1, keep_enabled) {
            let keep_args: Option<(Spec, u32, Vec<KFile>)> = match self.page.as_ref() {
                Some(Page::Dataset { spec, job, .. }) => job.result.as_ref().and_then(|r| r.as_ref().ok()).map(|info| (Spec { path: None, ..spec.clone() }, info.version, info.files.clone())),
                Some(Page::Competition { spec, job, .. }) => job.result.as_ref().and_then(|r| r.as_ref().ok()).map(|fl| (spec.clone(), 0, fl.clone())),
                Some(Page::Model { spec, job, at, files, .. }) => job.result.as_ref().and_then(|r| r.as_ref().ok()).and_then(|info| {
                    let i = at.and_then(|idx| info.instances.get(idx))?;
                    let fl = files.as_ref()?.result.as_ref()?.as_ref().ok()?.clone();
                    let version = spec.version.unwrap_or(i.version).max(1);
                    Some((Spec { framework: i.framework.clone(), variation: i.variation.clone(), version: Some(version), path: None, ..spec.clone() }, version, fl))
                }),
                None => None,
            };
            if let Some((s, v, fl)) = keep_args {
                self.keep = Some(
                    Job::spawn(move |p| kaggle::keep(&s, v, &fl, &|d, t, f| p.set(d as f32 / t.max(1) as f32, f.to_string())).map_err(|e| crate::remote::explain(&e)))
                        .named(&tr("Keeping a local copy")),
                );
            }
        }
        if let Some((s, v, fl, three_d)) = fetch {
            ctx.settings.kaggle_opened(&s.uri());
            self.fetch = Some((Job::spawn(move |p| kaggle::fetch_for_datasets(&s, v, &fl, false, &|k, f| p.set(k, f.to_string())).map_err(|e| crate::remote::explain(&e))).named(&tr("Downloading from Kaggle")), three_d));
        }
        if let Some(Action::OpenModel(s, ..)) = &action {
            ctx.settings.kaggle_opened(&s.uri());
            self.open = false;
        }
        action
    }
}

fn load_files(handle: &str, i: &Instance, version: Option<u32>) -> Job<Vec<KFile>> {
    let (h, f, v, n) = (handle.to_string(), i.framework.clone(), i.variation.clone(), version.unwrap_or(i.version).max(1));
    Job::spawn(move |_| kaggle::instance_files(&h, &f, &v, n).map_err(|e| crate::remote::explain(&e))).named(&tr("Kaggle"))
}
