//! "Open from Hugging Face…": search the Hub, paste a repository id or URL, look at a
//! repository (card summary, licence, tags, files with sizes, revisions), and open it — the
//! weights stay on the server; only headers and the bytes views ask for are fetched.

use modeldive_core::remote::hub::{self, Hit, RepoInfo};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Key, Ui};

use crate::components::table::{Column, Table, Value};
use crate::components::{error, header_actions, pairs, segmented_fit, segmented_width, working};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use crate::{util, Ctx};

const SORTS: [&str; 3] = ["Downloads", "Likes", "Trending"];
const SORT_KEYS: [&str; 3] = ["downloads", "likes", "trendingScore"];
const TASKS: [&str; 7] = ["All tasks", "Text generation", "Embeddings", "Speech", "Vision", "Images", "Translation"];
const TASK_KEYS: [&str; 7] = ["", "text-generation", "feature-extraction", "automatic-speech-recognition", "image-classification", "text-to-image", "translation"];
const LIBS: [&str; 7] = ["Any library", "transformers", "GGUF", "ONNX", "diffusers", "sentence-transformers", "timm"];
const LIB_KEYS: [&str; 7] = ["", "transformers", "gguf", "onnx", "diffusers", "sentence-transformers", "timm"];
/// What the browser asks the shell to do.
pub enum Action {
    Open(Box<RepoInfo>, Vec<String>),
    /// Open and start a model at once: here, or on Hugging Face's own service.
    Use { repo: String, hosted: bool },
}

struct Page {
    repo: String,
    revision: String,
    job: Job<(RepoInfo, Vec<(String, String)>, String, Vec<String>)>,
    files: Table,
    chosen: Vec<String>,
    /// The GGUF variant (index into `gguf_variants`).
    variant: Option<usize>,
}

#[derive(Default)]
pub struct HubBrowser {
    pub open: bool,
    query: String,
    sort: usize,
    task: usize,
    library: usize,
    search: Option<Job<Vec<Hit>>>,
    hits: Vec<Hit>,
    searched: bool,
    table: Table,
    page: Option<Page>,
    token: String,
    token_note: Option<String>,
    token_src: Option<Option<&'static str>>,
    pub ready: super::ready_page::Ready,
    /// The words the last search was for, and when they were last changed.
    asked: String,
    typed_at: f64,
}

fn load_page(repo: String, revision: String) -> Job<(RepoInfo, Vec<(String, String)>, String, Vec<String>)> {
    Job::spawn(move |p| {
        p.set(0.1, tr("Reading the repository"));
        let info = hub::repo_info(&repo, &revision).map_err(|e| crate::remote::explain(&e))?;
        p.set(0.5, tr("Reading the model card"));
        let readme = hub::readme(&info).unwrap_or_default();
        let (fields, summary) = hub::card_summary(&readme);
        let refs = hub::refs(&repo).unwrap_or_default();
        Ok((info, fields, summary, refs))
    })
    .named(&tr("Hugging Face"))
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

impl HubBrowser {
    /// Open the browser, optionally on a repository page or with a search.
    pub fn show(&mut self, what: &str) {
        self.open = true;
        self.token_src = None;
        self.ready.refresh();
        self.searched = false;
        if let Some(spec) = hub::parse(what) {
            self.go_repo(&spec.repo, &spec.revision);
        } else if !what.is_empty() {
            self.page = None;
            self.query = what.to_string();
            self.start_search();
        } else {
            self.page = None;
            self.query.clear();
        }
    }

    fn go_repo(&mut self, repo: &str, revision: &str) {
        self.page = Some(Page { repo: repo.into(), revision: revision.into(), job: load_page(repo.into(), revision.into()), files: Table::default(), chosen: Vec::new(), variant: None });
    }

    fn start_search(&mut self) {
        let (q, task, lib, sort) = (self.query.trim().to_string(), TASK_KEYS[self.task], LIB_KEYS[self.library], SORT_KEYS[self.sort]);
        self.searched = true;
        self.asked = q.clone();
        self.search = Some(Job::spawn(move |_| hub::search(&q, Some(task), Some(lib), sort, 50).map_err(|e| crate::remote::explain(&e))).named(&tr("Searching Hugging Face")));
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
        let close = tr("Close");
        let back = tr("Back to search");
        let mut actions = vec![close];
        if self.page.is_some() {
            actions.insert(0, back);
        }
        let (body, clicked) = crate::components::header::as_page("Hugging Face", || header_actions(ui, r, &tr("Models from Hugging Face"), &tr("Pick one that is ready to use, or search all of Hugging Face. You can also paste owner/name or a link."), &actions));
        match (clicked, self.page.is_some()) {
            (Some(0), true) => self.page = None,
            (Some(_), _) => {
                self.open = false;
                return None;
            }
            _ => {}
        }
        if self.page.is_some() {
            return self.draw_page(ui, ctx, body);
        }
        // The search row.
        let mut y = body.y;
        let go = tr("Search");
        let gw = ui.button_width(&go) + 6.0;
        let field = ui.at(body, 0.0, (body.w - gw - 10.0).max(80.0), y, 32.0);
        let enter = ui.text_field(id("hub-query"), field, &mut self.query, &tr("Search models, or paste owner/name or a link"));
        let clicked_go = ui.button(ui.at(body, (body.w - gw).max(0.0), gw.min(body.w), y, 32.0), &go, ButtonKind::Primary);
        if enter || clicked_go {
            match hub::parse(&self.query) {
                Some(spec) if self.query.contains('/') => self.go_repo(&spec.repo, &spec.revision),
                _ => self.start_search(),
            }
        }
        y += 44.0;
        // Searching starts by itself when the typing pauses; an empty box shows the shelves again.
        let words = self.query.trim().to_string();
        if words != self.asked {
            if words.is_empty() {
                (self.searched, self.search, self.asked) = (false, None, String::new());
            } else if ui.input.text.is_empty() && ui.input.keys.is_empty() {
                if ui.input.time - self.typed_at > 0.5 && hub::parse(&words).is_none_or(|_| !words.contains('/')) {
                    self.start_search();
                } else {
                    ui.wake_in(0.1);
                }
            } else {
                self.typed_at = ui.input.time;
                ui.wake_in(0.1);
            }
        }
        if !self.searched {
            let foot = Rect::new(body.x, body.bottom() - 34.0, body.w, 32.0);
            let shelves = Rect::new(body.x, y, body.w, (foot.y - y - 10.0).max(40.0));
            let press = self.ready.draw(ui, ctx, shelves, &words);
            self.token_row(ui, ctx, foot);
            return press.and_then(|p| self.pressed(ctx, p));
        }
        let mut again = false;
        if let Some(i) = filter_options(ui, body, &mut y, &SORTS, self.sort) {
            self.sort = i;
            again = true;
        }
        if let Some(i) = filter_options(ui, body, &mut y, &TASKS, self.task) {
            self.task = i;
            again = true;
        }
        // The library is a word for people who build with models.
        if let Some(i) = (!ctx.settings.is_simple() || self.library > 0).then(|| filter_options(ui, body, &mut y, &LIBS, self.library)).flatten() {
            self.library = i;
            again = true;
        }
        y += 4.0;
        if again && self.searched {
            self.start_search();
        }
        let mut list = Rect::new(body.x, y, body.w, (body.bottom() - y - 44.0).max(40.0));
        // Ready models that match come first: they are known to run here.
        if !words.is_empty() && list.h > 350.0 && !crate::ready::search(&words).is_empty() {
            let top = Rect::new(list.x, list.y, list.w, 206.0);
            if let Some(p) = self.ready.draw(ui, ctx, top, &words) {
                return self.pressed(ctx, p);
            }
            list = Rect::new(list.x, list.y + 214.0, list.w, list.h - 214.0);
        }
        self.token_row(ui, ctx, Rect::new(body.x, body.bottom() - 34.0, body.w, 32.0));
        if let Some(job) = self.search.as_mut() {
            match job.done() {
                None => {
                    working(ui, list, &tr("Searching Hugging Face"), job.progress.get().0);
                    if ui.state.reduced_motion {
                        ui.wake_in(0.25);
                    } else {
                        ui.state.animating = true;
                    }
                    return None;
                }
                Some(Ok(h)) => {
                    self.hits = h.clone();
                    self.search = None;
                }
                Some(Err(e)) => {
                    error(ui, list, &e.clone());
                    return None;
                }
            }
        }
        if self.hits.is_empty() {
            crate::components::empty(ui, list, &tr("No models found"), &tr("Try other words, or fewer filters."));
            return None;
        }
        let cols = [Column::new("Repository", 4.0), Column::new("Task", 2.0), Column::new("Library", 1.6), Column::new("Downloads", 1.2), Column::new("Likes", 0.9)];
        let hits = &self.hits;
        let ev = self.table.draw(ui, ctx, "hub-hits", list, &cols, hits.len(), 28.0, &|row, col| {
            let h = &hits[row];
            match col {
                0 => Value::Text(if h.gated { format!("{} 🔒", h.id) } else { h.id.clone() }),
                1 => Value::Text(h.pipeline_tag.clone().unwrap_or_default()),
                2 => Value::Text(h.library.clone().unwrap_or_default()),
                3 => Value::Num(h.downloads as f64, util::count(h.downloads as f64)),
                _ => Value::Num(h.likes as f64, util::count(h.likes as f64)),
            }
        }, None);
        if let Some(row) = ev.activated.or(ev.clicked) {
            if let Some(h) = self.hits.get(row) {
                let id = h.id.clone();
                self.go_repo(&id, "main");
            }
        }
        None
    }

    /// Do what a card's button asks.
    fn pressed(&mut self, ctx: &mut Ctx, p: super::ready_page::Press) -> Option<Action> {
        use super::ready_page::Press;
        match p {
            Press::Use(repo) => Some(Action::Use { repo, hosted: false }),
            Press::Hosted(repo) => {
                if modeldive_core::remote::token().is_none() {
                    self.token_note = Some(tr("First add a token (free, from huggingface.co/settings/tokens)"));
                    ctx.notify(modeldive_ui::NoticeKind::Warning, tr("To run on Hugging Face, add a token below first."));
                    return None;
                }
                Some(Action::Use { repo, hosted: true })
            }
            Press::Download(repo) => {
                self.ready.start_download(&repo, None);
                None
            }
            Press::Details(repo) => {
                self.go_repo(&repo, "main");
                None
            }
        }
    }

    /// The token: where it comes from now, and a field to store one in the Keychain.
    fn token_row(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let src = *self.token_src.get_or_insert_with(modeldive_core::remote::token_source);
        let source = if let Some(n) = &self.token_note {
            n.clone()
        } else {
            match src {
                Some("app") => tr("Token: stored in ModelDive"),
                Some("HF_TOKEN") => tr("Token: from HF_TOKEN (read only)"),
                Some(_) => tr("Token: from the huggingface_hub token file (read only)"),
                None => tr("No token: public repositories only"),
            }
        };
        let lw = (ui.text_width(&source, 12.0, Font::Regular) + 12.0).min(r.w * 0.36);
        ui.label(ui.at(r, 0.0, lw, r.y, r.h), &source, 12.0, Font::Regular, t.ink2);
        let save = tr("Save token");
        let sw = ui.button_width(&save).min(r.w * 0.35);
        let fw = (r.w - lw - sw - 16.0).clamp(60.0, 320.0);
        let enter = ui.secret_field(id("hub-token"), ui.at(r, lw, fw, r.y, r.h), &mut self.token, &tr("hf_… (kept in the Keychain)"));
        let sx = (lw + fw + 8.0).min((r.w - sw).max(0.0));
        if (ui.button(ui.at(r, sx, sw.min((r.w - sx).max(0.0)), r.y, r.h), &save, ButtonKind::Normal) || enter) && !self.token.trim().is_empty() {
            let ok = ctx.settings.set_hf_token(self.token.trim());
            self.token.clear();
            self.token_src = None;
            let msg = if ok { tr("Saved") } else { tr("Could not save the token") };
            self.token_note = Some(msg.clone());
            ctx.notify(if ok { modeldive_ui::NoticeKind::Success } else { modeldive_ui::NoticeKind::Error }, msg);
        }
    }

    fn draw_page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        let mut retry = false;
        let page = self.page.as_mut()?;
        let data = match page.job.done() {
            None => {
                working(ui, r, &trf("Reading {} from Hugging Face", &[&page.repo]), page.job.progress.get().0);
                if ui.state.reduced_motion {
                    ui.wake_in(0.25);
                } else {
                    ui.state.animating = true;
                }
                return None;
            }
            Some(Err(e)) => {
                let e = e.clone();
                if crate::components::error_retry(ui, Rect::new(r.x, r.y, r.w, 140.0), &e) {
                    retry = true;
                }
                self.token_row(ui, ctx, Rect::new(r.x, r.y + 160.0, r.w, 32.0));
                if retry {
                    let (repo, rev) = (self.page.as_ref()?.repo.clone(), self.page.as_ref()?.revision.clone());
                    self.go_repo(&repo, &rev);
                }
                return None;
            }
            Some(Ok(d)) => d.clone(),
        };
        let (info, fields, summary, refs) = data;
        let variants = hub::gguf_variants(&info);
        if page.chosen.is_empty() {
            page.variant = hub::default_variant(&variants);
            page.chosen = hub::choose_files(&info, page.variant);
        }
        let foot = 44.0;
        let top_r = Rect::new(r.x, r.y, r.w, (r.h - foot - 6.0).max(60.0));
        let mut switch_rev: Option<(String, String)> = None;
        ui.scroll(id("hub-page-scroll"), top_r, |ui, a| {
            let mut y = a.y;
            // Title row with the star.
            let starred = ctx.settings.hub_favourites.contains(&info.id);
            let pw = crate::components::ask::width(ui);
            let star = if starred { tr("★ Starred") } else { tr("☆ Star") };
            let star_w = ui.button_width(&star).clamp(86.0, 130.0);
            let right_w = star_w + pw + 18.0;
            ui.label(ui.at(a, 0.0, (a.w - right_w).max(60.0), y, 26.0), &info.id, 18.0, Font::Bold, t.ink);
            let about = format!("Hugging Face repo {}\nsummary: {summary}\nfiles chosen to open: {:?}", info.id, page.chosen.iter().take(20).collect::<Vec<_>>());
            crate::components::ask::pill(ui, ui.at(a, (a.w - star_w - pw - 8.0).max(0.0), pw, y + 3.0, 22.0), &tr("What is this model, and can it run well on my computer?"), &info.id, &about);
            if ui.button(ui.at(a, (a.w - star_w).max(0.0), star_w, y, 28.0), &star, ButtonKind::Normal) {
                let f = &mut ctx.settings.hub_favourites;
                if starred { f.retain(|x| x != &info.id) } else { f.insert(0, info.id.clone()) }
            }
            y += 36.0;
            if !summary.is_empty() {
                y += ui.paragraph(ui.at(a, 0.0, a.w.min(900.0), y, 60.0), &summary, 13.0, Font::Regular, t.ink2) + 10.0;
            }
            let mut kv = vec![
                (tr("Task"), info.pipeline_tag.clone().unwrap_or_else(|| "—".into())),
                (tr("Library"), info.library.clone().unwrap_or_else(|| "—".into())),
                (tr("Licence"), info.license.clone().or_else(|| fields.iter().find(|f| f.0 == "license").map(|f| f.1.clone())).unwrap_or_else(|| "—".into())),
                (tr("Downloads"), util::count(info.downloads as f64)),
                (tr("Likes"), util::count(info.likes as f64)),
                (tr("Commit"), info.sha.chars().take(10).collect()),
                (tr("Size"), util::bytes(info.total_size() as f64)),
            ];
            let chosen_weights: u64 = info.files.iter().filter(|f| page.chosen.contains(&f.path) && hub::is_weights(&f.path)).map(|f| f.size).sum();
            let fit_bytes = if chosen_weights > 0 { chosen_weights } else { info.total_size() };
            if fit_bytes > 0 {
                if let Some((fit_text, _)) = hardware_fit(fit_bytes, &t) {
                    kv.push((tr("Hardware fit"), fit_text));
                }
            }
            if info.gated {
                kv.push((tr("Access"), tr("Gated: accept the conditions on huggingface.co first")));
            }
            if info.from_cache {
                kv.push((tr("Offline"), tr("Shown from the cache")));
            }
            let tags: Vec<(String, String)> = info.tags.iter().filter(|t| !t.starts_with("license:") && !t.starts_with("region:")).take(14).map(|t| (String::new(), t.clone())).collect();
            if a.w >= 540.0 {
                let left = ui.at(a, 0.0, (a.w * 0.45).min(420.0), y, 0.0);
                let h = pairs(ui, Rect::new(left.x, y, left.w, 200.0), &kv);
                let right = ui.at(a, left.w + 24.0, (a.w - left.w - 24.0).max(60.0), y, 0.0);
                crate::components::chips(ui, Rect::new(right.x, y, right.w, 60.0), &tags);
                y += h + 12.0;
            } else {
                let h = pairs(ui, Rect::new(a.x, y, a.w, 200.0), &kv);
                y += h + 8.0;
                if !tags.is_empty() {
                    crate::components::chips(ui, Rect::new(a.x, y, a.w, 24.0), &tags);
                    y += 30.0;
                }
            }
            // Revisions.
            if refs.len() > 1 {
                let lw = 100.0f32.min(a.w * 0.3);
                ui.label(ui.at(a, 0.0, lw, y + 4.0, 20.0), &tr("Revision"), 12.0, Font::Medium, t.ink2);
                let names: Vec<&str> = refs.iter().take(6).map(String::as_str).collect();
                let at = names.iter().position(|n| *n == page.revision).unwrap_or(0);
                if let Some(i) = ui.segmented(ui.at(a, lw, (a.w - lw).max(80.0), y, 28.0), &names, at) {
                    switch_rev = Some((page.repo.clone(), names[i].to_string()));
                }
                y += 38.0;
            }
            // The quantisation variant of a GGUF repository.
            if variants.len() > 1 {
                let lw = 100.0f32.min(a.w * 0.3);
                ui.label(ui.at(a, 0.0, lw, y + 4.0, 20.0), &tr("Variant"), 12.0, Font::Medium, t.ink2);
                // Labels only (sizes would not fit ten options in a row); the chosen one's size below.
                let names: Vec<&str> = variants.iter().take(10).map(|v| v.0.as_str()).collect();
                let at = page.variant.unwrap_or(0).min(names.len().saturating_sub(1));
                if let Some(i) = ui.segmented(ui.at(a, lw, (a.w - lw).max(80.0), y, 28.0), &names, at) {
                    page.variant = Some(i);
                    page.chosen = hub::choose_files(&info, Some(i));
                }
                if let Some(v) = variants.get(page.variant.unwrap_or(0)) {
                    ui.label(ui.at(a, lw, (a.w - lw).max(80.0), y + 30.0, 18.0), &format!("{} · {}", v.0, util::bytes(v.2 as f64)), 11.5, Font::Regular, t.muted);
                }
                y += 54.0;
            }
            // Files: ticked ones are opened.
            let files = &info.files;
            let natural_h = ((files.len() as f32 + 1.0) * 26.0 + 10.0).clamp(120.0, 280.0);
            let avail_h = top_r.bottom() - y;
            let table_h = if avail_h >= 120.0 { avail_h.min(natural_h.max(avail_h)) } else { natural_h };
            let list = Rect::new(a.x, y, a.w, table_h);
            let cols = [Column::new("Open", 0.5), Column::new("File", 5.0), Column::new("Size", 1.2)];
            let chosen = page.chosen.clone();
            let ev = page.files.draw(ui, ctx, "hub-files", list, &cols, files.len(), 26.0, &|row, col| {
                let f = &files[row];
                match col {
                    0 => Value::Check(chosen.contains(&f.path)),
                    1 => Value::Text(f.path.clone()),
                    _ => Value::Num(f.size as f64, util::bytes(f.size as f64)),
                }
            }, None);
            if let Some((row, _)) = ev.toggled.or(ev.activated.map(|r| (r, 0))) {
                if let Some(f) = files.get(row) {
                    if let Some(i) = page.chosen.iter().position(|p| *p == f.path) {
                        page.chosen.remove(i);
                    } else {
                        page.chosen.push(f.path.clone());
                    }
                }
            }
            y += table_h + 8.0;
            y - a.y
        });
        if let Some((repo, rev)) = switch_rev {
            self.go_repo(&repo, &rev);
            return None;
        }
        let page = self.page.as_ref()?;
        // Pinned bottom action bar.
        let weights: u64 = info.files.iter().filter(|f| page.chosen.contains(&f.path) && hub::is_weights(&f.path)).map(|f| f.size).sum();
        let label = tr("Open — weights stay on Hugging Face");
        let lw = (ui.button_width(&label) + 10.0).min(r.w);
        let by = r.bottom() - 34.0;
        let mut action = None;
        let mut download = None;
        if ui.button_enabled(ui.at(r, 0.0, lw, by, 32.0), &label, ButtonKind::Primary, !page.chosen.is_empty()) {
            action = Some(Action::Open(Box::new(info.clone()), page.chosen.clone()));
            self.open = false;
        }
        let down = tr("Download");
        let dw = ui.button_width(&down);
        let busy = self.ready.downloads.iter().any(|(repo, _)| *repo == info.id);
        let mut lw = lw;
        if lw + dw + 10.0 <= r.w {
            if ui.button_enabled(ui.at(r, lw + 10.0, dw, by, 32.0), &down, ButtonKind::Normal, !busy && !page.chosen.is_empty()) {
                download = Some((info.id.clone(), page.chosen.clone()));
            }
            lw += dw + 10.0;
        }
        let note_w = r.w - lw - 12.0;
        if note_w >= 80.0 {
            let mut x = lw + 12.0;
            if weights > 0 {
                if let Some((fit_txt, fit_col)) = hardware_fit(weights, &t) {
                    let bw = ui.text_width(&fit_txt, 11.5, Font::Medium) + 14.0;
                    if bw + 12.0 <= note_w {
                        let br = ui.at(r, x, bw, by + 6.0, 20.0);
                        ui.badge(br.x, br.y, &fit_txt, fit_col);
                        x += bw + 10.0;
                    }
                }
            }
            let rem_w = (r.w - x).max(0.0);
            if rem_w >= 80.0 {
                let note = match self.ready.downloads.iter().find(|(repo, _)| *repo == info.id) {
                    Some((_, job)) => {
                        ui.wake_in(0.25);
                        trf("Downloading… {}", &[&job.progress.get().1])
                    }
                    None => trf("{} files chosen · weights {} (read on demand)", &[&page.chosen.len(), &util::bytes(weights as f64)]),
                };
                ui.label(ui.at(r, x, rem_w, by, 32.0), &note, 12.0, Font::Regular, t.muted);
            }
        }
        if let Some((repo, files)) = download {
            self.ready.start_download(&repo, Some(files));
        }
        action
    }
}

/// Estimate whether `weight_bytes` fits in this machine's installed RAM and expected decode speed
/// from memory bandwidth, returning `(label, status_color)`.
fn hardware_fit(weight_bytes: u64, t: &modeldive_ui::Theme) -> Option<(String, modeldive_ui::canvas::Color)> {
    static HW_CAPS: std::sync::OnceLock<(Option<u64>, Option<f64>)> = std::sync::OnceLock::new();
    let &(ram_opt, bw_opt) = HW_CAPS.get_or_init(|| (modeldive_ui::sys::memory_installed(), modeldive_ui::sys::machine().bandwidth));
    let ram = ram_opt?;
    if ram == 0 || weight_bytes == 0 {
        return None;
    }
    let ram_s = util::mem_bytes(ram as f64);
    let ratio = weight_bytes as f64 / ram as f64;
    let speed = bw_opt.and_then(|bw| {
        let gb = weight_bytes as f64 / (1u64 << 30) as f64;
        if gb > 0.01 { Some((bw * 0.72 / gb).clamp(1.0, 999.0)) } else { None }
    });
    if ratio <= 0.58 {
        let txt = match speed {
            Some(tps) => trf("Fits in {} (~{} tok/s)", &[&ram_s, &format!("{tps:.0}")]),
            None => trf("Fits comfortably in {}", &[&ram_s]),
        };
        Some((txt, t.good))
    } else if ratio <= 0.85 {
        Some((trf("Tight fit in {} — try Q4_K_M", &[&ram_s]), t.warning))
    } else {
        Some((trf("Larger than {} — streams from disk", &[&ram_s]), t.critical))
    }
}
