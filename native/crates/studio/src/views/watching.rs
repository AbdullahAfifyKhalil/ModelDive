//! Watch mode: watch a file or folder and, when it changes, run a page's action through the
//! catalog (the same call the API, MCP and the assistant make). It waits until the files are
//! quiet, says which ones changed, keeps every result, and follows one of its numbers from run
//! to run, with a limit that raises a notice when it is crossed.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, NoticeKind, Ui};

use super::super::{ActionSpec, View};
use super::depth_parts::{self as parts, short};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::act;
use crate::components::stagecraft;
use crate::components::table::{Column, Table, Value};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::util::{self, short_path};
use crate::Ctx;

/// Every file under a path (up to 20,000; hidden ones skipped) with its size and last change.
pub type Listing = BTreeMap<String, (u64, u128)>;

/// `None` when the path is gone. `only`: comma-separated endings or parts of names; empty for all.
pub fn listing(path: &Path, only: &str) -> Option<Listing> {
    let meta = std::fs::metadata(path).ok()?;
    let stamp = |m: &std::fs::Metadata| m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
    let mut out = Listing::new();
    if !meta.is_dir() {
        out.insert(path.file_name().unwrap_or_default().to_string_lossy().into(), (meta.len(), stamp(&meta)));
        return Some(out);
    }
    let want: Vec<String> = only.split(',').map(|s| s.trim().trim_start_matches('*').to_lowercase()).filter(|s| !s.is_empty()).collect();
    let mut stack = vec![path.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            // Follow links: a model folder is often links into a cache.
            let Ok(m) = std::fs::metadata(e.path()) else { continue };
            if name.starts_with('.') {
                continue;
            }
            let link = e.file_type().is_ok_and(|t| t.is_symlink());
            if m.is_dir() {
                if !link {
                    stack.push(e.path());
                }
            } else if want.is_empty() || want.iter().any(|w| name.to_lowercase().contains(w.as_str())) {
                let rel = e.path().strip_prefix(path).map(|p| p.display().to_string().replace(std::path::MAIN_SEPARATOR, "/")).unwrap_or(name);
                out.insert(rel, (m.len(), stamp(&m)));
            }
            if out.len() >= 20_000 {
                return Some(out);
            }
        }
    }
    Some(out)
}

/// What differs: "+ new", "~ changed", "- removed", in name order.
pub fn differences(old: &Listing, new: &Listing) -> Vec<String> {
    let mut v: Vec<(&String, char)> = new.iter().filter_map(|(k, n)| match old.get(k) { None => Some((k, '+')), Some(o) if o != n => Some((k, '~')), _ => None }).collect();
    v.extend(old.keys().filter(|k| !new.contains_key(*k)).map(|k| (k, '-')));
    v.sort();
    v.into_iter().map(|(k, c)| format!("{c} {k}")).collect()
}

/// The numbers in a result, by the path that leads to them (`suites.0.passed`), at most `most`.
pub fn numbers_in(j: &Json, most: usize) -> Vec<(String, f64)> {
    fn walk(j: &Json, at: &str, depth: usize, most: usize, out: &mut Vec<(String, f64)>) {
        let join = |k: &str| if at.is_empty() { k.to_string() } else { format!("{at}.{k}") };
        if out.len() >= most || depth > 5 {
            return;
        }
        match j {
            Json::Object(f) => f.iter().for_each(|(k, v)| walk(v, &join(k), depth + 1, most, out)),
            Json::Array(a) => a.iter().take(12).enumerate().for_each(|(i, v)| walk(v, &join(&i.to_string()), depth + 1, most, out)),
            Json::Bool(b) => out.push((at.into(), f64::from(u8::from(*b)))),
            _ => out.extend(j.as_f64().filter(|v| v.is_finite()).map(|v| (at.to_string(), v))),
        }
    }
    let mut out = Vec::new();
    // An action's answer keeps its measurements under `data`.
    walk(j.get("data").unwrap_or(j), "", 0, most, &mut out);
    out
}

/// One number of a result by its path.
pub fn number_at(j: &Json, path: &str) -> Option<f64> {
    let mut j = j.get("data").unwrap_or(j);
    for k in path.split('.') {
        j = match j {
            Json::Array(a) => a.get(k.parse::<usize>().ok()?)?,
            _ => j.get(k)?,
        };
    }
    j.as_bool().map(|b| f64::from(u8::from(b))).or_else(|| j.as_f64())
}

#[derive(Clone, Debug)]
pub struct WatchRun {
    pub when: String,
    pub why: String,
    pub ok: bool,
    pub seconds: f64,
    pub summary: String,
    /// The files that set it off.
    pub files: Vec<String>,
    pub result: Arc<Json>,
}

#[derive(Default)]
pub struct Watcher {
    pub stop: bool,
    pub finished: bool,
    pub checks: u64,
    pub runs: Vec<WatchRun>,
    pub running: bool,
    /// Files are changing: waiting for them to settle.
    pub waiting: bool,
    /// Files seen at the last look.
    pub seen: usize,
    /// Only files with one of these in their name; empty for all.
    pub only: String,
    /// Seconds without a change before the action runs.
    pub quiet: f64,
}

fn clock() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{:02}:{:02}:{:02} UTC", (s / 3600) % 24, (s / 60) % 60, s % 60)
}

fn lock(w: &Mutex<Watcher>) -> MutexGuard<'_, Watcher> {
    w.lock().unwrap_or_else(|e| e.into_inner())
}

/// Look at `path` every `every` seconds; on a change (and once at the start when `now`), call `call`.
pub fn watch_loop(h: crate::catalog::owner::Handle, path: std::path::PathBuf, call: String, args: Json, every: f64, now: bool, w: Arc<Mutex<Watcher>>) {
    let run = |w: &Arc<Mutex<Watcher>>| {
        let w = w.clone();
        h.call_wait(&call, args.clone(), "watch", std::time::Duration::from_secs(3600), &mut |_, _| !lock(&w).stop).map(|v| v.json).map_err(|e| e.message)
    };
    watch_with(&run, &path, every, now, &w);
}

fn watch_with(run: &dyn Fn(&Arc<Mutex<Watcher>>) -> Result<Json, String>, path: &Path, every: f64, now: bool, w: &Arc<Mutex<Watcher>>) {
    let (only, quiet) = {
        let g = lock(w);
        (g.only.clone(), g.quiet)
    };
    let mut last = listing(path, &only);
    let mut before = last.clone();
    let mut still = std::time::Instant::now();
    let mut first = now;
    while !lock(w).stop {
        let new = listing(path, &only);
        if new != before {
            still = std::time::Instant::now();
            before = new.clone();
        }
        let changed = new != last;
        let settled = still.elapsed().as_secs_f64() >= quiet;
        {
            let mut g = lock(w);
            g.checks += 1;
            g.seen = new.as_ref().map_or(0, BTreeMap::len);
            g.waiting = changed && !settled && !first;
        }
        if first || changed && settled {
            let why = if first { tr("started") } else if new.is_none() { tr("removed") } else { tr("changed") };
            let files = if first { Vec::new() } else { differences(&last.unwrap_or_default(), new.as_ref().unwrap_or(&Listing::new())) };
            first = false;
            lock(w).running = true;
            let t0 = std::time::Instant::now();
            let (ok, summary, result) = match run(w) {
                Ok(j) => (true, super::super::creative4::summary_of(&j), j),
                Err(e) => (false, e, Json::Null),
            };
            let mut g = lock(w);
            g.running = false;
            g.runs.insert(0, WatchRun { when: clock(), why, ok, seconds: t0.elapsed().as_secs_f64(), summary, files, result: Arc::new(result) });
            g.runs.truncate(50);
            // Changes made while the action ran (often by the action itself) do not set it off.
            last = listing(path, &only);
            before = last.clone();
        }
        let mut slept = 0.0;
        while slept < every && !lock(w).stop {
            std::thread::sleep(std::time::Duration::from_millis(200));
            slept += 0.2;
        }
    }
    lock(w).finished = true;
}

const SIDES: [&str; 3] = [mark("no limit"), mark("tell me above"), mark("tell me below")];
const SIDE_KEYS: [&str; 3] = ["none", "above", "below"];

pub struct Watch {
    path: String,
    view: String,
    action: String,
    args: String,
    only: String,
    every: f64,
    quiet: f64,
    follow: String,
    side: usize,
    limit: String,
    /// Runs already held against the limit.
    told: usize,
    watcher: Option<Arc<Mutex<Watcher>>>,
    error: Option<String>,
    start_next: bool,
    /// The view names and their actions, built once instead of every frame.
    catalog_cache: Vec<(&'static str, Vec<(&'static str, &'static str)>)>,
    choosing_path: bool,
    pick: usize,
    table: Table,
}

impl Default for Watch {
    fn default() -> Self {
        Watch {
            path: String::new(),
            view: "Model card".into(),
            action: "make".into(),
            args: "{}".into(),
            only: String::new(),
            every: 2.0,
            quiet: 2.0,
            follow: String::new(),
            side: 0,
            limit: String::new(),
            told: 0,
            watcher: None,
            error: None,
            start_next: false,
            catalog_cache: Vec::new(),
            choosing_path: false,
            pick: 0,
            table: Table::default(),
        }
    }
}

const SELF_NAME: &str = "Watch mode";

/// What the watcher looks like now.
#[derive(Default)]
struct Now {
    checks: u64,
    runs: Vec<WatchRun>,
    running: bool,
    waiting: bool,
    seen: usize,
    on: bool,
}

impl Watch {
    fn stop(&mut self) {
        if let Some(w) = &self.watcher {
            lock(w).stop = true;
        }
    }
    fn call_name(&self) -> String {
        format!("view.{}.{}", crate::catalog::slug(&self.view), self.action)
    }
    fn start(&mut self, ctx: &Ctx) -> Result<String, String> {
        self.stop();
        self.error = None;
        let path = std::path::PathBuf::from(self.path.trim());
        if self.path.trim().is_empty() || !path.exists() {
            return Err(trf("Nothing to watch at {}", &[&self.path]));
        }
        if self.view == SELF_NAME {
            return Err(tr("Watch mode cannot watch itself."));
        }
        let Some(v) = super::super::all().into_iter().find(|v| v.name() == self.view) else { return Err(trf("No view called {}", &[&self.view])) };
        if !v.actions().iter().any(|a| a.name == self.action) {
            return Err(trf("{} has no action {}", &[&self.view, &self.action]));
        }
        let args = Json::parse(if self.args.trim().is_empty() { "{}" } else { self.args.trim() }).map_err(|e| trf("The arguments are not JSON: {}", &[&e]))?;
        let Some(h) = ctx.api.clone() else { return Err(tr("The app's call queue is not available here.")) };
        let w = Arc::new(Mutex::new(Watcher { only: self.only.clone(), quiet: self.quiet, ..Watcher::default() }));
        self.watcher = Some(w.clone());
        self.told = 0;
        self.pick = 0;
        let (call, every) = (self.call_name(), self.every.max(0.5));
        std::thread::spawn(move || watch_loop(h, path, call, args, every, true, w));
        Ok(format!("watching {} → {}", self.path.trim(), self.call_name()))
    }
    fn now(&self) -> Now {
        self.watcher.as_ref().map_or_else(Now::default, |w| {
            let g = lock(w);
            Now { checks: g.checks, runs: g.runs.clone(), running: g.running, waiting: g.waiting, seen: g.seen, on: !g.finished && !g.stop }
        })
    }
    fn limit(&self) -> Option<f64> {
        self.limit.trim().replace(',', ".").parse().ok()
    }
    fn crossed(&self, v: f64) -> bool {
        match (self.side, self.limit()) {
            (1, Some(l)) => v > l,
            (2, Some(l)) => v < l,
            _ => false,
        }
    }
    /// The followed number of each run, the oldest first.
    fn track(&self, runs: &[WatchRun]) -> Vec<(String, f64)> {
        if self.follow.is_empty() {
            return Vec::new();
        }
        runs.iter().rev().filter_map(|r| Some((r.when.clone(), number_at(&r.result, &self.follow)?))).collect()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.stop();
    }
}

fn figure(v: f64) -> String {
    util::ltr(crate::lang::digits(&util::num(v)))
}

impl View for Watch {
    fn name(&self) -> &'static str {
        mark("Watch mode")
    }
    fn group(&self) -> &'static str {
        "App"
    }
    fn section(&self) -> super::super::Section {
        super::super::Section::App
    }
    fn hint(&self) -> &'static str {
        mark("Watch a file or folder and re-run any screen's action when it changes")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        false
    }
    fn context(&self, _ctx: &Ctx) -> String {
        if self.watcher.is_none() {
            return "Watch mode: not watching.".into();
        }
        let n = self.now();
        let mut s = format!("Watch mode: {} {:?} → {} {} (every {} s, {} files, {} checks, {} runs{}).\n", if n.on { "watching" } else { "stopped" }, self.path, self.call_name(), self.args, self.every, n.seen, n.checks, n.runs.len(), if n.running { ", running now" } else if n.waiting { ", waiting for the files to settle" } else { "" });
        let track = self.track(&n.runs);
        if !track.is_empty() {
            s += &format!("{} over the runs: {}\n", self.follow, track.iter().map(|t| t.1.to_string()).collect::<Vec<_>>().join(", "));
        }
        for r in n.runs.iter().take(10) {
            s += &format!("- {} {} {} in {:.1} s{}: {}\n", r.when, r.why, if r.ok { "ok" } else { "failed" }, r.seconds, if r.files.is_empty() { String::new() } else { format!(" ({})", short(&r.files.join(", "), 120)) }, short(&r.summary, 200));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let n = self.now();
        obj! { "path" => self.path.clone(), "only" => self.only.clone(), "call" => self.call_name(), "args" => self.args.clone(), "every" => self.every, "quiet" => self.quiet, "watching" => n.on, "running" => n.running, "waiting" => n.waiting, "files" => n.seen, "checks" => n.checks, "follow" => self.follow.clone(), "limit" => self.limit().filter(|_| self.side > 0), "limit_side" => SIDE_KEYS[self.side],
            "runs" => Json::Array(n.runs.iter().map(|r| {
                let v = number_at(&r.result, &self.follow);
                obj! { "when" => r.when.clone(), "why" => r.why.clone(), "ok" => r.ok, "seconds" => r.seconds, "value" => v, "past_limit" => v.map(|v| self.crossed(v)), "files" => r.files.clone(), "summary" => r.summary.clone() }
            }).collect()) }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        let run = object(&[("when", ty("string", "Clock time, UTC.")), ("why", ty("string", "started, changed or removed.")), ("ok", ty("boolean", "Whether the action succeeded.")), ("seconds", ty("number", "How long it took.")), ("value", ty("number", "The followed number.")), ("files", ty("array", "Files that set it off: + new, ~ changed, - removed.")), ("summary", ty("string", "The action's result in words."))]);
        let data = object(&[("watching", ty("boolean", "Whether it is on.")), ("runs", array_of(run, "The runs, newest first (at most 50)."))]);
        vec![
            ActionSpec::new("start", mark("Start watching"), "Watch a file or folder (looked at regularly; folders walked, hidden entries skipped) and run a view's action through the catalog once now and again whenever it changes and has been quiet for a moment. Changes made while the action runs do not set it off again.")
                .path("path", "File or folder to watch.").req().str("view", "View name, e.g. Model card.").req().str("action", "That view's action, e.g. make.").req().any("args", "Arguments for the action (JSON object).")
                .str("only", "Only files with one of these in their name, with commas: .safetensors, config.json. Empty for all.")
                .num("every", "Seconds between checks (default 2, at least 0.5).").num("quiet", "Seconds without a change before it runs, so a file still being written is left alone (default 2).").range(0.0, 600.0)
                .str("follow", "A number of the result to follow from run to run, by its path in the action's data, e.g. suites.0.passed.").returns("data", data.clone()),
            ActionSpec::new("stop", mark("Stop watching"), "Stop the watcher; a running action finishes, no further changes set it off."),
            ActionSpec::new("follow", mark("Follow a number of the result"), "Chart one number of the action's result over the runs, and raise a notice when it goes past a limit.").str("number", "Its path in the action's data, e.g. kl or suites.0.passed; empty for none.").req().choice("side", "Tell when it is above or below the limit.", &SIDE_KEYS).num("limit", "The limit.").returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "start" => {
                for (k, to) in [("path", &mut self.path), ("view", &mut self.view), ("action", &mut self.action), ("only", &mut self.only), ("follow", &mut self.follow)] {
                    if let Some(v) = s(k) {
                        *to = v;
                    }
                }
                match args.get("args") {
                    Some(Json::Str(t)) => self.args = t.clone(),
                    Some(j @ Json::Object(_)) => self.args = j.to_compact(),
                    _ => {}
                }
                if let Some(e) = args.get("every").and_then(Json::as_f64) {
                    self.every = e.max(0.5);
                }
                if let Some(q) = args.get("quiet").and_then(Json::as_f64) {
                    self.quiet = q.max(0.0);
                }
                Some(self.start(ctx).unwrap_or_else(|e| e))
            }
            "stop" => {
                self.stop();
                Some("stopped".into())
            }
            "follow" => {
                self.follow = s("number").unwrap_or_default();
                if let Some(i) = s("side").and_then(|v| SIDE_KEYS.iter().position(|k| *k == v)) {
                    self.side = i;
                }
                if let Some(l) = args.get("limit").and_then(Json::as_f64) {
                    self.limit = l.to_string();
                }
                let runs = self.now().runs;
                let have = runs.first().map(|r| numbers_in(&r.result, 40)).unwrap_or_default();
                Some(if self.follow.is_empty() || runs.is_empty() || !self.track(&runs).is_empty() { format!("following {:?}", self.follow) } else { format!("the result has no number at {:?}; it has: {}", self.follow, have.iter().map(|h| h.0.as_str()).collect::<Vec<_>>().join(", ")) })
            }
            _ => None,
        }
    }
    fn wants_path(&self) -> bool {
        self.choosing_path
    }
    fn cancel_path(&mut self) {
        self.choosing_path = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing_path = false;
        self.path = path.to_string();
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let body = super::super::header(ui, r, &tr("Watch mode"), &tr("Pick a file or folder and a screen's action. The action runs once now and again every time the file or folder changes: re-measure a checkpoint folder, re-run a benchmark on a new export, rebuild a model card."));
        if let Ok(p) = std::env::var("MODELDIVE_WATCH") {
            if self.path.is_empty() {
                self.path = p;
                self.start_next = true;
            }
        }
        // An example ready to start: the open model, so an export over it is noticed.
        if self.path.is_empty() {
            self.path = ctx.model.as_ref().map(|m| m.path.display().to_string()).unwrap_or_default();
        }
        if self.catalog_cache.is_empty() {
            self.catalog_cache = super::super::all().iter().filter(|v| !v.actions().is_empty() && v.name() != SELF_NAME).map(|v| (v.name(), v.actions().into_iter().map(|a| (a.name, a.label)).collect())).collect();
            self.catalog_cache.sort_by_key(|(n, _)| tr_dyn(n));
        }
        let now = self.now();
        ui.state.animating |= now.on;
        // The limit, once for every new run.
        for k in (0..now.runs.len().saturating_sub(self.told)).rev() {
            if let Some(v) = number_at(&now.runs[k].result, &self.follow).filter(|v| self.crossed(*v)) {
                ctx.notify(NoticeKind::Warning, trf("Watch mode: {} is {}, past the limit of {}", &[&self.follow, &figure(v), &self.limit]));
            }
        }
        self.told = now.runs.len();
        ui.scroll(id("watch-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let mut y = page.y + self.inputs(ui, ctx, page, &now);
            if let Some(e) = &self.error {
                super::super::error(ui, Rect::new(page.x, y, page.w, 60.0), e);
                y += 70.0;
            }
            let left = body.bottom() - y;
            let h = if now.runs.is_empty() { (left - 6.0).max(250.0) } else { (left * 0.5).clamp(230.0, 420.0) };
            self.round(ui, Rect::new(page.x, y, page.w, h), &now);
            y += h + 14.0;
            if !now.runs.is_empty() {
                y += self.following(ui, Rect::new(page.x, y, page.w, 60.0), &now.runs);
                y += self.runs(ui, ctx, Rect::new(page.x, y, page.w, 200.0), &now.runs);
            }
            y + 10.0 - page.y
        });
    }
}

impl Watch {
    /// What happens, as it happens: the file, the change that is noticed, the action and its
    /// result, with every run a bead under them.
    fn round(&mut self, ui: &mut Ui, stage: Rect, now: &Now) {
        let t = ui.theme.clone();
        stagecraft::ground(ui, stage);
        let started = self.watcher.is_some();
        let state = if now.running { tr("running") } else if now.waiting { tr("waiting for quiet") } else if now.on { tr("watching") } else if started { tr("stopped") } else { tr("No runs yet") };
        let mut said = vec![(state, now.on.then_some(t.good), String::new())];
        if started {
            said.extend([(tr("Files watched"), now.seen.to_string()), (tr("Checks"), now.checks.to_string()), (tr("Runs"), now.runs.len().to_string())].map(|(n, v)| (format!("{n} {v}"), None, String::new())));
        }
        stagecraft::chips(ui, stage, 12.0, &said);
        let last = now.runs.first();
        let say = last.map_or_else(|| tr("Start watching; the action runs once now and after every change."), |x| {
            // Its first line in plain words: some results are written with marks of their own.
            let line = x.summary.lines().map(|l| l.trim_matches(|c: char| "#*_ ".contains(c))).find(|l| !l.is_empty()).unwrap_or_default();
            parts::own(ui, line)
        });
        let mut foot = stagecraft::caption(ui, stage, &stagecraft::one_sentence(&say), &say, 12.0).y - 12.0;
        // The beads, the newest at the end.
        if !now.runs.is_empty() {
            let shown = now.runs.len().min(((stage.w - 60.0) / 26.0) as usize);
            let x0 = (stage.w - shown as f32 * 26.0) / 2.0;
            let y = foot - 12.0;
            ui.canvas.fill_rect(ui.at(stage, x0, shown as f32 * 26.0, y - 1.0, 2.0), t.track);
            for k in 0..shown {
                let i = shown - 1 - k;
                let x = &now.runs[i];
                let b = ui.at(stage, x0 + k as f32 * 26.0, 26.0, y - 13.0, 26.0);
                let c = if x.ok { t.good } else { t.critical };
                ui.canvas.fill_circle(b.x + 13.0, y, 8.0, c);
                if i == self.pick {
                    ui.canvas.stroke_circle(b.x + 13.0, y, 11.0, 2.0, t.ink);
                }
                if ui.hover(b) {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    ui.tooltip(b, format!("{}\n{}", x.when, x.summary));
                }
                if ui.clicked(b) {
                    self.pick = i;
                }
            }
            foot -= 34.0;
        }
        let top = stage.y + 46.0;
        let action = self.catalog_cache.iter().find(|(n, _)| *n == self.view).and_then(|(_, a)| a.iter().find(|a| a.0 == self.action)).map(|a| tr_dyn(a.1)).unwrap_or_default();
        let names = [util::ltr(std::path::Path::new(self.path.trim()).file_name().map_or_else(|| short_path(self.path.trim()).to_string(), |n| n.to_string_lossy().into_owned())), tr("watching"), action, tr("Result")];
        let slot = stage.w / 4.0;
        let rad = ((foot - top - 34.0) / 2.0).min(slot * 0.36).clamp(18.0, 110.0);
        let cy = top + (foot - top - 30.0) / 2.0;
        let mid = |ui: &Ui, k: usize| ui.at(stage, slot * (k as f32 + 0.5), 0.0, 0.0, 0.0).x;
        let clock = ui.input.time as f32;
        let moving = now.on && !ui.state.reduced_motion;
        // How far a change has come: to the eye while it waits, through the action while it runs.
        let reach = if now.running { 3 } else if now.waiting { 2 } else if last.is_some() && now.on { 1 } else { 0 };
        for k in 0..3 {
            let (a, b) = (mid(ui, k), mid(ui, k + 1));
            let way = if b > a { 1.0 } else { -1.0 };
            let (a, b) = (a + way * (rad + 8.0), b - way * (rad + 8.0));
            ui.canvas.line(a, cy, b, cy, 3.0, t.track);
            ui.canvas.fill_triangle([(b, cy), (b - way * 9.0, cy - 6.0), (b - way * 9.0, cy + 6.0)], t.track);
            if moving && k < reach.max(1) {
                for q in 0..3 {
                    let u = (clock * 0.7 + q as f32 / 3.0).fract();
                    ui.canvas.fill_circle(a + (b - a) * u, cy, 4.0, t.series_strong.with_alpha(1.0 - (2.0 * u - 1.0).abs()));
                }
            }
        }
        for (k, name) in names.iter().enumerate() {
            let cx = mid(ui, k);
            let lit = match k { 0 | 1 => now.on, 2 => now.running, _ => last.is_some() };
            let c = if !lit { t.muted } else if k == 3 { if last.is_some_and(|x| x.ok) { t.good } else { t.critical } } else { t.series_strong };
            ui.canvas.fill_circle(cx, cy, rad, t.surface.mix(c, if t.dark { 0.22 } else { 0.12 }));
            ui.canvas.stroke_circle(cx, cy, rad, 2.0, c.with_alpha(0.55));
            let q = rad * 0.5;
            let w = (rad * 0.06).max(2.0);
            match k {
                // A sheet with a folded corner.
                0 => {
                    let p = [(cx - q * 0.7, cy - q), (cx + q * 0.25, cy - q), (cx + q * 0.7, cy - q * 0.55), (cx + q * 0.7, cy + q), (cx - q * 0.7, cy + q), (cx - q * 0.7, cy - q)];
                    ui.canvas.polyline(&p, w, c);
                    for d in [-0.2, 0.15, 0.5] {
                        ui.canvas.line(cx - q * 0.4, cy + q * d, cx + q * 0.4, cy + q * d, w * 0.8, c);
                    }
                }
                // An eye that looks along.
                1 => {
                    for up in [-1.0f32, 1.0] {
                        let lid: Vec<(f32, f32)> = (0..=16).map(|i| { let u = i as f32 / 16.0; (cx - q * 1.15 + u * q * 2.3, cy + up * (u * std::f32::consts::PI).sin() * q * 0.68) }).collect();
                        ui.canvas.polyline(&lid, w, c);
                    }
                    let look = if moving { (clock * 1.3).sin() * q * 0.35 } else { 0.0 };
                    ui.canvas.fill_circle(cx + look, cy, q * 0.34, c);
                }
                // A wheel that turns while the action runs.
                2 => {
                    let turn = if now.running && moving { clock * 2.0 } else { 0.0 };
                    for i in 0..8 {
                        let a = turn + i as f32 * std::f32::consts::FRAC_PI_4;
                        ui.canvas.line(cx + a.cos() * q * 0.6, cy + a.sin() * q * 0.6, cx + a.cos() * q, cy + a.sin() * q, w * 2.4, c);
                    }
                    ui.canvas.stroke_circle(cx, cy, q * 0.62, w * 1.6, c);
                }
                _ => {
                    if last.is_some_and(|x| !x.ok) {
                        ui.canvas.line(cx - q * 0.6, cy - q * 0.6, cx + q * 0.6, cy + q * 0.6, w * 1.6, c);
                        ui.canvas.line(cx - q * 0.6, cy + q * 0.6, cx + q * 0.6, cy - q * 0.6, w * 1.6, c);
                    } else {
                        ui.canvas.line(cx - q * 0.7, cy, cx - q * 0.15, cy + q * 0.55, w * 1.6, c);
                        ui.canvas.line(cx - q * 0.15, cy + q * 0.55, cx + q * 0.8, cy - q * 0.55, w * 1.6, c);
                    }
                }
            }
            let words = Rect::new(cx - slot / 2.0 + 6.0, cy + rad + 10.0, slot - 12.0, 18.0);
            ui.label_center(words, name, 12.5, Font::Medium, if lit { t.ink } else { t.ink2 });
            ui.tooltip(words, if k == 0 { self.path.clone() } else { name.clone() });
        }
    }

    fn inputs(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, now: &Now) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let cw = ui.button_width(&tr("Choose…")).max(84.0);
        act::text_field(ui, "start", id("watch-path"), ui.at(r, 0.0, r.w - cw - 8.0, y, 30.0), &mut self.path, &tr("File or folder to watch"));
        if ui.button(ui.at(r, r.w - cw, cw, y, 30.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing_path = true;
            modeldive_ui::request_open(true);
        }
        y += 40.0;
        let half = (r.w - 12.0) / 2.0;
        let opts: Vec<String> = self.catalog_cache.iter().map(|(n, _)| tr_dyn(n)).collect();
        let chosen = self.catalog_cache.iter().position(|(n, _)| *n == self.view).unwrap_or(0);
        if let Some(i) = act::dropdown(ui, "start", id("watch-view"), ui.at(r, 0.0, half, y, 30.0), &opts, chosen) {
            self.view = self.catalog_cache[i].0.to_string();
            self.action = self.catalog_cache[i].1.first().map(|a| a.0.to_string()).unwrap_or_default();
        }
        let acts = self.catalog_cache.iter().find(|(n, _)| *n == self.view).map(|(_, a)| a.clone()).unwrap_or_default();
        if !acts.is_empty() {
            let names: Vec<String> = acts.iter().map(|a| tr_dyn(a.1)).collect();
            let at = acts.iter().position(|a| a.0 == self.action).unwrap_or(0);
            self.action = acts[at].0.to_string();
            if let Some(i) = act::dropdown(ui, "start", id("watch-action"), ui.at(r, half + 12.0, half, y, 30.0), &names, at) {
                self.action = acts[i].0.to_string();
            }
        }
        y += 40.0;
        // Arguments are for those who write JSON; the rest never need them.
        let plain = !ctx.settings.is_advanced() && matches!(self.args.trim(), "" | "{}");
        if !plain {
            act::text_field(ui, "start", id("watch-args"), ui.at(r, 0.0, half, y, 30.0), &mut self.args, &tr("Arguments (JSON)"));
        }
        let only = if plain { ui.at(r, 0.0, r.w, y, 30.0) } else { ui.at(r, half + 12.0, half, y, 30.0) };
        act::text_field(ui, "start", id("watch-only"), only, &mut self.only, &tr("Only names with… (.safetensors, config.json)"));
        y += 40.0;
        let waits = [0.0, 2.0, 10.0, 60.0];
        let names: Vec<String> = waits.iter().map(|w| if *w == 0.0 { tr("Run at the first change") } else { trf("Run after {} s without a change", &[&(*w as u32)]) }).collect();
        let label = if now.on { tr("Stop watching") } else { tr("Start watching") };
        let bw = super::super::button_width(ui, &label, 130.0);
        if let Some(i) = act::dropdown(ui, "start", id("watch-quiet"), ui.at(r, bw + 12.0, (r.w - bw - 12.0).min(280.0), y + 1.0, 30.0), &names, waits.iter().position(|w| *w >= self.quiet).unwrap_or(3)) {
            self.quiet = waits[i];
        }
        let asked = std::mem::take(&mut self.start_next);
        if act::button_enabled(ui, if now.on { "stop" } else { "start" }, ui.at(r, 0.0, bw, y, 32.0), &label, if now.on { ButtonKind::Normal } else { ButtonKind::Primary }, true) || (asked && !now.on) {
            if now.on {
                self.stop();
            } else {
                match self.start(ctx) {
                    Ok(_) => {}
                    Err(e) => self.error = Some(e),
                }
            }
        }
        y += 38.0;
        if ctx.settings.is_advanced() {
            ui.label(Rect::new(r.x, y, r.w, 16.0), &util::ltr(self.call_name()), 11.5, Font::Mono, t.muted);
            y += 16.0;
        }
        y + 12.0 - r.y
    }

    /// The number followed from run to run, and its limit.
    fn following(&mut self, ui: &mut Ui, r: Rect, runs: &[WatchRun]) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let have = runs.iter().find(|x| x.ok).map(|x| numbers_in(&x.result, 200)).unwrap_or_default();
        if have.is_empty() {
            return parts::say(ui, r, &tr("This action's result holds no number to follow."), t.muted);
        }
        let mut names = vec![tr("Follow a number of the result…")];
        names.extend(have.iter().map(|h| util::ltr(&h.0)));
        let w = ((r.w - 20.0) / 3.0).min(280.0);
        let at = have.iter().position(|h| h.0 == self.follow).map_or(0, |i| i + 1);
        if let Some(i) = act::dropdown(ui, "follow", id("watch-follow"), ui.at(r, 0.0, w, y, 28.0), &names, at) {
            self.follow = i.checked_sub(1).map(|i| have[i].0.clone()).unwrap_or_default();
        }
        let track = self.track(runs);
        if !self.follow.is_empty() {
            let sides: Vec<String> = SIDES.iter().map(|s| tr_dyn(s)).collect();
            if let Some(i) = act::dropdown(ui, "follow", id("watch-side"), ui.at(r, w + 10.0, w, y, 28.0), &sides, self.side) {
                self.side = i;
            }
            if self.side > 0 {
                act::text_field(ui, "follow", id("watch-limit"), ui.at(r, 2.0 * w + 20.0, w.min(120.0), y, 28.0), &mut self.limit, &tr("limit"));
            }
        }
        y += 38.0;
        if let (Some(first), Some(last)) = (track.first(), track.last()) {
            let text = if track.len() < 2 { trf("{} is {}. It will be drawn here from the second run on.", &[&util::ltr(&self.follow), &figure(last.1)]) } else { trf("{} went from {} to {} over {} runs.", &[&util::ltr(&self.follow), &figure(first.1), &figure(last.1), &track.len()]) };
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, if self.crossed(last.1) { t.critical } else { t.ink });
        }
        if track.len() > 1 {
            let panel = ui.panel(Rect::new(r.x, y, r.w, 170.0), &util::ltr(&self.follow));
            let vals: Vec<f32> = track.iter().map(|t| t.1 as f32).collect();
            let line = vec![self.limit().unwrap_or(0.0) as f32; vals.len()];
            let (name, limit) = (util::ltr(&self.follow), tr("limit"));
            let mut series = vec![Series { name: &name, values: &vals, color: t.series_strong }];
            if self.side > 0 && self.limit().is_some() {
                series.push(Series { name: &limit, values: &line, color: t.critical });
            }
            charts::line_chart(ui, panel, &series, &|i| track.get(i).map(|t| t.0.clone()).unwrap_or_default());
            y += 182.0;
        }
        y - r.y
    }

    fn runs(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, runs: &[WatchRun]) -> f32 {
        let t = ui.theme.clone();
        let cols = [Column::new(mark("When"), 0.2), Column::new(mark("Why"), 0.4), Column::new(mark("Result"), 0.14), Column::new(mark("Took"), 0.12), Column::new(mark("Number"), 0.14)];
        let follow = self.follow.clone();
        let cell = |k: usize, c: usize| {
            let x = &runs[k];
            match c {
                0 => Value::Text(x.when.clone()),
                1 => Value::Text(match x.files.len() { 0 => x.why.clone(), 1 => x.files[0].clone(), n => trf("{} and {} more", &[&x.files[0], &(n - 1)]) }),
                2 => Value::Text(if x.ok { tr("done") } else { tr("failed") }),
                3 => Value::Num(x.seconds, trf("{} s", &[&format!("{:.1}", x.seconds)])),
                _ => number_at(&x.result, &follow).map_or(Value::Num(f64::MIN, "·".into()), |v| Value::Num(v, figure(v))),
            }
        };
        let h = (runs.len() as f32 * 28.0 + 44.0).min(240.0);
        let card = Rect::new(r.x, r.y, r.w, h);
        ui.card(card);
        self.pick = self.pick.min(runs.len() - 1);
        self.table.selected = Some(self.pick);
        let ev = self.table.draw(ui, ctx, "watch-runs", card.inset(6.0), &cols, runs.len(), 28.0, &cell, None);
        self.pick = ev.clicked.unwrap_or(self.pick);
        let mut y = card.bottom() + 12.0;
        let x = &runs[self.pick];
        ui.label(Rect::new(r.x, y, r.w, 18.0), &trf("The run of {}", &[&x.when]), 13.0, Font::Bold, t.ink);
        y += 24.0;
        if !x.files.is_empty() {
            let mut text = x.files.iter().take(12).map(|f| util::ltr(short_path(f))).collect::<Vec<_>>().join("\n");
            if x.files.len() > 12 {
                text += &format!("\n{}", trf("and {} more", &[&(x.files.len() - 12)]));
            }
            y += ui.paragraph(Rect::new(r.x, y, r.w, 20.0), &text, 12.0, Font::Mono, t.ink2) + 10.0;
        }
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &parts::own(ui, &x.summary), if x.ok { t.ink2 } else { t.critical });
        y - r.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("md-watch-{name}-{}", std::process::id()));
        std::fs::create_dir_all(d.join("sub")).unwrap();
        d
    }

    #[test]
    fn changes_are_named() {
        let d = folder("names");
        std::fs::write(d.join("a.txt"), "1").unwrap();
        std::fs::write(d.join("b.txt"), "1").unwrap();
        let old = listing(&d, "").unwrap();
        std::fs::write(d.join("a.txt"), "22").unwrap();
        std::fs::remove_file(d.join("b.txt")).unwrap();
        std::fs::write(d.join("sub/c.safetensors"), "1").unwrap();
        let new = listing(&d, "").unwrap();
        assert_eq!(differences(&old, &new), ["~ a.txt", "- b.txt", "+ sub/c.safetensors"]);
        assert_eq!(listing(&d, "*.safetensors, zz").unwrap().len(), 1);
        assert!(listing(&d.join("none"), "").is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn numbers_are_found_by_path() {
        let j = obj! { "context" => "x", "data" => obj! { "kl" => 0.5, "name" => "n", "rows" => Json::Array(vec![obj! { "ok" => true }, obj! { "ok" => false }]) } };
        let v = numbers_in(&j, 10);
        assert_eq!(v, [("kl".into(), 0.5), ("rows.0.ok".into(), 1.0), ("rows.1.ok".into(), 0.0)]);
        assert!(v.iter().all(|(p, x)| number_at(&j, p) == Some(*x)));
        assert_eq!(number_at(&j, "rows.7.ok"), None);
    }

    /// Runs once at the start, again after a change, and not for what the action itself writes.
    #[test]
    fn runs_after_a_change_and_not_after_its_own() {
        let d = folder("loop");
        let w = Arc::new(Mutex::new(Watcher::default()));
        let (d2, w2) = (d.clone(), w.clone());
        let t = std::thread::spawn(move || {
            let own = d2.join("card.md");
            watch_with(&|_| { std::fs::write(&own, format!("{:?}", std::time::Instant::now())).unwrap(); Ok(Json::from(1)) }, &d2, 0.2, true, &w2)
        });
        let until = |n: usize| (0..100).any(|_| { std::thread::sleep(std::time::Duration::from_millis(50)); lock(&w).runs.len() >= n });
        assert!(until(1));
        std::thread::sleep(std::time::Duration::from_millis(700));
        assert_eq!(lock(&w).runs.len(), 1, "its own file set it off");
        std::fs::write(d.join("new.txt"), "1").unwrap();
        assert!(until(2));
        assert_eq!(lock(&w).runs[0].files, ["+ new.txt"]);
        lock(&w).stop = true;
        t.join().unwrap();
        std::fs::remove_dir_all(&d).unwrap();
    }
}
