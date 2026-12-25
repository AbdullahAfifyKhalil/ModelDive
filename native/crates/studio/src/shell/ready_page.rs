//! The first page of "Models from Hugging Face": the ready catalogue (`crate::ready`) as shelves
//! by what one wants to do, what is already on this computer, and the large models Hugging Face
//! runs itself. One press uses, downloads or runs a model; nothing else has to be known.

use modeldive_core::remote::{self, hub, local_copy};
use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{a11y, id, ButtonKind, Font, Ui};
use std::path::PathBuf;

use super::icons;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::ready::{self, Entry};
use crate::{util, Ctx};

/// What a press on a card asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Press {
    /// Open and start it here (read over the network, or from the local copy).
    Use(String),
    Download(String),
    /// Hugging Face runs it; this app sends the text.
    Hosted(String),
    Details(String),
}

/// A model kept in the Hugging Face cache on this computer.
#[derive(Debug, Clone, PartialEq)]
pub struct Kept {
    pub repo: String,
    pub bytes: u64,
}

#[derive(Default)]
pub struct Ready {
    /// Shelves shown whole, by name.
    whole: Vec<&'static str>,
    pub downloads: Vec<(String, Job<PathBuf>)>,
    kept: Option<Job<Vec<Kept>>>,
    /// The big models Hugging Face serves now, asked once per opening of the page.
    served: Option<Job<Vec<String>>>,
    /// The repository whose Delete was pressed once.
    deleting: Option<String>,
}

const SERVED: &str = mark("Too big for this computer");
const KEPT: &str = mark("On this computer");

fn folder_bytes(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.metadata().map_or(0, |m| if m.is_file() { m.len() } else { 0 })).sum()
}

/// Whole models in the cache folder: a snapshot, and no half-finished file.
pub fn kept_in(cache: &std::path::Path) -> Vec<Kept> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(cache).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some((owner, model)) = name.strip_prefix("models--").and_then(|n| n.split_once("--")) else { continue };
        let blobs = e.path().join("blobs");
        let half = std::fs::read_dir(&blobs).into_iter().flatten().flatten().any(|b| b.file_name().to_string_lossy().ends_with(".incomplete"));
        let snapshot = std::fs::read_dir(e.path().join("snapshots")).is_ok_and(|mut s| s.next().is_some());
        let bytes = folder_bytes(&blobs);
        // Under a megabyte there is only configuration: another program looked, nothing was kept.
        if snapshot && !half && bytes > 1 << 20 {
            out.push(Kept { repo: format!("{owner}/{model}"), bytes });
        }
    }
    out.sort_by(|a, b| a.repo.to_lowercase().cmp(&b.repo.to_lowercase()));
    out
}

/// Bytes free on the disk that holds `dir`, when the system says.
fn disk_free(dir: &std::path::Path) -> Option<u64> {
    let dir = dir.ancestors().find(|d| d.is_dir())?;
    #[cfg(unix)]
    {
        let out = std::process::Command::new("df").arg("-Pk").arg(dir).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        // Filesystem names may hold spaces: the numbers end right before the "NN%" column.
        let row: Vec<&str> = text.lines().nth(1)?.split_whitespace().collect();
        let at = row.iter().position(|c| c.ends_with('%') && c[..c.len() - 1].parse::<u32>().is_ok())?;
        row.get(at.checked_sub(1)?)?.parse::<u64>().ok().map(|k| k * 1024)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, free: *mut u64, total: *mut u64, all: *mut u64) -> i32;
        }
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free = 0u64;
        // SAFETY: `wide` ends in a zero and lives through the call; null is allowed for the rest.
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
        (ok != 0).then_some(free)
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// Download a whole model into the Hugging Face cache. Stopped halfway, it goes on from there
/// the next time.
pub fn download(repo: &str, files: Option<Vec<String>>) -> Job<PathBuf> {
    let repo = repo.to_string();
    let name = repo.rsplit('/').next().unwrap_or(&repo).to_string();
    Job::spawn(move |p| {
        let say = |e| crate::remote::explain(&e);
        p.set(0.0, tr("Reading the repository"));
        let info = hub::repo_info(&repo, "main").map_err(say)?;
        let chosen = files.unwrap_or_else(|| hub::choose_files(&info, None));
        let need: u64 = info.files.iter().filter(|f| chosen.contains(&f.path)).map(|f| f.size).sum();
        if let Some(free) = disk_free(&local_copy::hub_cache()) {
            if free < need + (1 << 30) {
                return Err(trf("Not enough free disk space: this needs {} and {} is free.", &[&util::bytes(need as f64), &util::bytes(free as f64)]));
            }
        }
        let path = hub::materialize(&info, &chosen, &|_, f| p.set(0.0, trf("Fetching {}", &[&f]))).map_err(say)?;
        let stub = remote::stub_folder(&path).ok_or_else(|| tr("Already on this computer"))?;
        local_copy::keep(&stub, &|done, total, _| p.set(done as f32 / total.max(1) as f32, trf("{} of {}", &[&util::bytes(done as f64), &util::bytes(total as f64)]))).map_err(say)
    })
    .named(&trf("Downloading {}", &[&name]))
}

/// The chat models the hosted service answers for now, in its own order.
fn ask_served() -> Result<Vec<String>, String> {
    let (status, body) = crate::net::send(&crate::net::Request::get(&format!("{}/models", crate::settings::hf_router())).timeout(20))?;
    if status != 200 {
        return Err(format!("HTTP {status}"));
    }
    let j = Json::parse(&body).map_err(|e| e.0)?;
    let live = |m: &&Json| m.get("providers").and_then(Json::as_array).is_some_and(|p| p.iter().any(|p| p.get("status").and_then(Json::as_str) == Some("live")));
    Ok(j.get("data").and_then(Json::as_array).unwrap_or(&[]).iter().filter(live).filter_map(|m| m.get("id").and_then(Json::as_str)).filter(|i| hub::parse(i).is_some()).map(str::to_string).collect())
}

impl Ready {
    /// Read again what is on the disk and what is served (the page was opened).
    pub fn refresh(&mut self) {
        self.kept = None;
        self.deleting = None;
        if self.served.as_mut().is_some_and(|j| matches!(j.done(), Some(Err(_)))) {
            self.served = None;
        }
    }

    pub fn start_download(&mut self, repo: &str, files: Option<Vec<String>>) {
        if self.downloads.iter_mut().any(|(r, j)| r == repo && j.running()) {
            return;
        }
        self.downloads.retain(|(r, _)| r != repo);
        self.downloads.push((repo.to_string(), download(repo, files)));
    }

    /// Downloads that ended since the last frame: (repository, what went wrong if anything did).
    pub fn finished(&mut self) -> Vec<(String, Option<String>)> {
        let mut out = Vec::new();
        self.downloads.retain_mut(|(repo, job)| match job.done() {
            None => true,
            Some(r) => {
                out.push((repo.clone(), r.as_ref().err().cloned()));
                false
            }
        });
        if !out.is_empty() {
            self.kept = None;
        }
        out
    }

    fn kept(&mut self) -> Vec<Kept> {
        let job = self.kept.get_or_insert_with(|| Job::spawn(|_| Ok(kept_in(&local_copy::hub_cache()))));
        job.done().and_then(|r| r.as_ref().ok()).cloned().unwrap_or_default()
    }

    /// All shelves, or the rows that answer `query`.
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, query: &str) -> Option<Press> {
        let t = ui.theme.clone();
        let kept = self.kept();
        let mut press = None;
        let query = query.trim();
        let found = if query.is_empty() { Vec::new() } else { ready::search(query) };
        ui.scroll(id("ready-models"), r, |ui, a| {
            // Clear of the scroll bar.
            let a = if ui.state.rtl { a.pad(14.0, 0.0, 0.0, 0.0) } else { a.pad(0.0, 0.0, 14.0, 0.0) };
            let mut y = a.y;
            if !query.is_empty() {
                if !found.is_empty() {
                    y = shelf_title(ui, a, y, icons::Icon::Star, &tr("Ready to use"), None).0;
                    let list: Vec<&Entry> = found.iter().map(|f| f.1).collect();
                    y = self.cards(ui, a, y, &list, &kept, &mut press);
                }
                return y - a.y;
            }
            if !kept.is_empty() {
                y = shelf_title(ui, a, y, icons::Icon::Database, &tr(KEPT), None).0;
                y = self.kept_rows(ui, ctx, a, y, &kept, &mut press) + 18.0;
            }
            for (purpose, list) in ready::SHELVES {
                let cols = columns(a.w);
                let whole = self.whole.contains(purpose);
                let more = (list.len() > cols).then(|| if whole { tr("Show less") } else { trf("Show all {}", &[&list.len()]) });
                let (ny, toggled) = shelf_title(ui, a, y, ready::icon(purpose), &tr(purpose), more.as_deref());
                if toggled {
                    if whole { self.whole.retain(|w| w != purpose) } else { self.whole.push(purpose) }
                }
                let shown: Vec<&Entry> = list.iter().take(if whole { list.len() } else { cols }).collect();
                // Rows out of sight are measured, not drawn.
                y = if ny > r.bottom() + 40.0 || ny + card_rows(shown.len(), cols) < r.y - 40.0 {
                    ny + card_rows(shown.len(), cols)
                } else {
                    self.cards(ui, a, ny, &shown, &kept, &mut press)
                } + 14.0;
            }
            // Asked for only when the shelf comes into sight.
            y = shelf_title(ui, a, y, icons::Icon::Server, &tr(SERVED), None).0;
            y += ui.paragraph(ui.at(a, 0.0, a.w.min(760.0), y, 60.0), &tr("Hugging Face runs these on its own computers and you chat with them from here. What you write is sent there. It needs a Hugging Face token and may cost money."), 12.5, Font::Regular, t.ink2) + 10.0;
            if y < r.bottom() + 40.0 {
                self.served.get_or_insert_with(|| Job::spawn(|_| ask_served()));
            }
            let whole = self.whole.contains(&SERVED);
            match self.served.as_mut().map(|j| j.done()) {
                Some(Some(Ok(list))) => {
                    let n = if whole { list.len() } else { list.len().min(12) };
                    let cols = columns(a.w);
                    let w = (a.w - 12.0 * (cols as f32 - 1.0)) / cols as f32;
                    for (i, repo) in list.iter().take(n).enumerate() {
                        let c = ui.at(a, (i % cols) as f32 * (w + 12.0), w, y + (i / cols) as f32 * 58.0, 50.0);
                        let (owner, name) = repo.split_once('/').unwrap_or(("", repo));
                        ui.card(c);
                        let hot = ui.hover(c);
                        if hot {
                            ui.canvas.fill_round_rect(c, 10.0, t.wash);
                            ui.set_cursor(modeldive_ui::Cursor::Hand);
                        }
                        ui.label(Rect::new(c.x + 14.0, c.y + 7.0, c.w - 28.0, 18.0), name, 13.0, Font::Bold, t.ink);
                        ui.label(Rect::new(c.x + 14.0, c.y + 26.0, c.w - 28.0, 16.0), owner, 11.5, Font::Regular, t.muted);
                        if ui.clicked(c) | ui.a11y_control(a11y::Role::Button, c, &trf("Run {} on Hugging Face", &[&name]), false) {
                            press = Some(Press::Hosted(repo.clone()));
                        }
                    }
                    y += n.div_ceil(cols) as f32 * 58.0;
                    if list.len() > 12 {
                        let lab = if whole { tr("Show less") } else { trf("Show all {}", &[&list.len()]) };
                        let bw = ui.button_width(&lab);
                        if ui.button(ui.at(a, 0.0, bw, y + 4.0, 28.0), &lab, ButtonKind::Normal) {
                            if whole { self.whole.retain(|w| *w != SERVED) } else { self.whole.push(SERVED) }
                        }
                        y += 40.0;
                    }
                }
                Some(Some(Err(e))) => {
                    ui.label(ui.at(a, 0.0, a.w, y, 20.0), &trf("The list could not be read: {}", &[&e]), 12.5, Font::Regular, t.muted);
                    y += 26.0;
                }
                _ => {
                    ui.label(ui.at(a, 0.0, a.w, y, 20.0), &tr("Asking Hugging Face…"), 12.5, Font::Regular, t.muted);
                    ui.wake_in(0.25);
                    y += 26.0;
                }
            }
            y + 12.0 - a.y
        });
        press
    }

    fn cards(&mut self, ui: &mut Ui, a: Rect, y: f32, list: &[&Entry], kept: &[Kept], press: &mut Option<Press>) -> f32 {
        let cols = columns(a.w);
        let w = (a.w - 12.0 * (cols as f32 - 1.0)) / cols as f32;
        for (i, e) in list.iter().enumerate() {
            let c = ui.at(a, (i % cols) as f32 * (w + 12.0), w, y + (i / cols) as f32 * (CARD + 12.0), CARD);
            if let Some(p) = self.card(ui, c, e, kept.iter().any(|k| k.repo.eq_ignore_ascii_case(e.repo))) {
                *press = Some(p);
            }
        }
        y + card_rows(list.len(), cols)
    }

    fn card(&mut self, ui: &mut Ui, c: Rect, e: &Entry, here: bool) -> Option<Press> {
        let t = ui.theme.clone();
        let mut press = None;
        ui.card(c);
        let inner = c.inset(14.0);
        ui.label(ui.at(inner, 0.0, inner.w, inner.y, 20.0), e.name, 14.0, Font::Bold, t.ink);
        ui.paragraph(ui.at(inner, 0.0, inner.w, inner.y + 23.0, 34.0), &tr(e.what), 12.5, Font::Regular, t.ink2);
        let (fit, color) = fits(e.bytes, &t);
        let mut meta = format!("{} · {fit}", util::bytes(e.bytes as f64));
        if e.gated {
            meta = format!("{meta} · {}", tr("needs permission"));
        }
        let m = ui.at(inner, 0.0, inner.w, inner.bottom() - 50.0, 16.0);
        ui.label(m, &meta, 11.5, Font::Medium, color);
        if !e.licence.is_empty() {
            ui.tooltip(m, &trf("Licence: {}", &[&e.licence]));
        }
        let by = inner.bottom() - 28.0;
        // A download under way takes the place of the buttons.
        if let Some((_, job)) = self.downloads.iter_mut().find(|(r, _)| r == e.repo) {
            let (k, text) = job.progress.get();
            let stop = tr("Pause");
            let sw = ui.button_width(&stop).min(inner.w * 0.4);
            ui.progress(ui.at(inner, 0.0, inner.w - sw - 12.0, by + 4.0, 5.0), k);
            ui.label(ui.at(inner, 0.0, inner.w - sw - 12.0, by + 12.0, 16.0), &text, 11.0, Font::Regular, t.muted);
            if ui.button(ui.at(inner, inner.w - sw, sw, by, 28.0), &stop, ButtonKind::Normal) {
                job.cancel();
            }
            ui.wake_in(0.25);
            return None;
        }
        let mut x = 0.0;
        let mut row = vec![(tr("Use now"), ButtonKind::Primary, Press::Use(e.repo.into()))];
        if !here {
            row.push((tr("Download"), ButtonKind::Normal, Press::Download(e.repo.into())));
        }
        if e.hosted.is_some() {
            row.push((tr("On Hugging Face"), ButtonKind::Normal, Press::Hosted(e.repo.into())));
        }
        for (label, kind, what) in row {
            let bw = ui.button_width(&label);
            if x > 0.0 && x + bw > inner.w {
                break;
            }
            let b = ui.at(inner, x, bw.min(inner.w), by, 28.0);
            let tip = match &what {
                Press::Use(_) if here => tr("Opens the copy on this computer and starts an example."),
                Press::Use(_) => tr("Reads the model from Hugging Face while it runs and starts an example. Nothing is saved as a download."),
                Press::Download(_) => trf("Saves {} on this computer, so it opens without the internet.", &[&util::bytes(e.bytes as f64)]),
                _ => tr("Hugging Face runs it and shows the answer here. What you write is sent there; it needs a token."),
            };
            ui.tooltip(b, &tip);
            if ui.button(b, &label, kind) {
                press = Some(what);
            }
            x += bw + 8.0;
        }
        // The rest of the card opens the details.
        let top = Rect::new(c.x, c.y, c.w, (by - c.y - 4.0).max(0.0));
        if ui.hover(top) {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        if press.is_none() && (ui.clicked(top) | ui.a11y_control(a11y::Role::Button, top, &trf("About {}", &[&e.name]), false)) {
            press = Some(Press::Details(e.repo.into()));
        }
        press
    }

    fn kept_rows(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect, mut y: f32, kept: &[Kept], press: &mut Option<Press>) -> f32 {
        let t = ui.theme.clone();
        let whole = self.whole.contains(&KEPT);
        for k in kept.iter().take(if whole { kept.len() } else { 4 }) {
            let row = ui.at(a, 0.0, a.w, y, 34.0);
            let sure = self.deleting.as_deref() == Some(k.repo.as_str());
            let (open, del) = (tr("Use now"), if sure { trf("Delete {}?", &[&util::bytes(k.bytes as f64)]) } else { tr("Delete") });
            let (ow, dw) = (ui.button_width(&open), ui.button_width(&del));
            let name = ready::find(&k.repo).map_or(k.repo.as_str(), |e| e.name);
            ui.label(ui.at(row, 0.0, (row.w - ow - dw - 100.0).max(40.0), y, 28.0), name, 13.0, Font::Medium, t.ink);
            ui.label(ui.at(row, (row.w - ow - dw - 96.0).max(0.0), 80.0, y, 28.0), &util::bytes(k.bytes as f64), 12.0, Font::Regular, t.muted);
            if ui.button(ui.at(row, row.w - ow - dw - 8.0, ow, y, 28.0), &open, ButtonKind::Normal) {
                *press = Some(Press::Use(k.repo.clone()));
            }
            let d = ui.at(row, row.w - dw, dw, y, 28.0);
            ui.tooltip(d, &tr("This folder is shared: other programs that use Hugging Face models lose this one too."));
            if ui.button(d, &del, if sure { ButtonKind::Primary } else { ButtonKind::Normal }) {
                if sure {
                    self.deleting = None;
                    self.kept = None;
                    let said = delete(&k.repo);
                    ctx.notify(if said.is_ok() { modeldive_ui::NoticeKind::Success } else { modeldive_ui::NoticeKind::Error }, said.map_or_else(|e| e, |_| tr("Deleted")));
                } else {
                    self.deleting = Some(k.repo.clone());
                }
            }
            y += 36.0;
        }
        if kept.len() > 4 {
            let lab = if whole { tr("Show less") } else { trf("Show all {}", &[&kept.len()]) };
            let bw = ui.button_width(&lab);
            if ui.button(ui.at(a, 0.0, bw, y, 28.0), &lab, ButtonKind::Normal) {
                if whole { self.whole.retain(|w| *w != KEPT) } else { self.whole.push(KEPT) }
            }
            y += 34.0;
        }
        y
    }
}

/// Remove one model from the cache (only a real `models--owner--name` folder directly in it).
fn delete(repo: &str) -> Result<(), String> {
    let dir = local_copy::repo_dir(repo);
    let ok = dir.parent() == Some(local_copy::hub_cache().as_path()) && dir.file_name().is_some_and(|n| n.to_string_lossy().starts_with("models--")) && !dir.is_symlink();
    if !ok {
        return Err(tr("This model is not in the cache folder."));
    }
    std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())
}

const CARD: f32 = 152.0;

fn columns(w: f32) -> usize {
    ((w + 12.0) / 292.0).floor().clamp(1.0, 4.0) as usize
}

fn card_rows(n: usize, cols: usize) -> f32 {
    n.div_ceil(cols) as f32 * (CARD + 12.0)
}

/// Does a model of this size fit in this computer's memory? In plain words, with its colour.
fn fits(bytes: u64, t: &modeldive_ui::Theme) -> (String, modeldive_ui::canvas::Color) {
    static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    match *RAM.get_or_init(modeldive_ui::sys::memory_installed) {
        Some(ram) if ram > 0 && bytes as f64 > ram as f64 * 0.85 => (tr("too big for this computer"), t.critical),
        Some(ram) if ram > 0 && bytes as f64 > ram as f64 * 0.5 => (tr("a tight fit"), t.warning),
        Some(ram) if ram > 0 => (tr("runs on this computer"), t.good),
        _ => (String::new(), t.muted),
    }
}

fn shelf_title(ui: &mut Ui, a: Rect, y: f32, icon: icons::Icon, title: &str, more: Option<&str>) -> (f32, bool) {
    let t = ui.theme.clone();
    let s = ui.at(a, 0.0, 26.0, y, 26.0);
    ui.canvas.fill_round_rect(s, 7.0, t.series.with_alpha(if t.dark { 0.18 } else { 0.11 }));
    icons::draw(ui, icon, s.inset(5.0), t.series_strong);
    let mw = more.map_or(0.0, |m| ui.button_width(m));
    ui.label(ui.at(a, 36.0, (a.w - 46.0 - mw).max(40.0), y, 26.0), title, 15.0, Font::Bold, t.ink);
    let hit = more.is_some_and(|m| ui.button(ui.at(a, a.w - mw, mw, y, 26.0), m, ButtonKind::Normal));
    (y + 36.0, hit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_whole_models_only() {
        let d = std::env::temp_dir().join(format!("md-kept-{}", std::process::id()));
        let make = |name: &str, file: &str, n: usize| {
            std::fs::create_dir_all(d.join(name).join("snapshots/abc")).unwrap();
            std::fs::create_dir_all(d.join(name).join("blobs")).unwrap();
            std::fs::write(d.join(name).join("blobs").join(file), vec![0u8; n]).unwrap();
        };
        make("models--a--whole", "x", 2 << 20);
        make("models--a--half", "x.incomplete", 2 << 20);
        make("models--a--config-only", "x", 900);
        make("datasets--a--rows", "x", 2 << 20);
        assert_eq!(kept_in(&d), vec![Kept { repo: "a/whole".into(), bytes: 2 << 20 }]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn reads_free_space() {
        assert!(disk_free(&std::env::temp_dir().join("not/there/yet")).is_some_and(|b| b > 1 << 20));
    }
}
