//! Recordings (ROADMAP 6p, "live everywhere"): every result that forms over time is kept as a
//! timeline of frames so it can be replayed with the shared scrubber, tied to the app clock
//! (`ws.clock`), shown in the headset and exported (CSV, JSON, animated GIF).
//!
//! Two producers feed it:
//! - every background job, sampled each frame (`sample_jobs`): its progress fraction and message,
//!   under the view that was showing when it started — so every job-backed view (Convert,
//!   Benchmark, Compare, Data prep, Calibration, Hub and Kaggle downloads, Fingerprint…) records
//!   without code of its own;
//! - views that have numbers forming as they go (`push`): a loss per step, a running score, KL
//!   per block. Their frames carry named values, drawn as curves on replay.
//!
//! A finished recording is written to the results store (`results.jsonl`, kind `recording`, the
//! frames in `detail`), so the History list and `results.*` capabilities see it too.

use std::sync::Mutex;

use modeldive_core::{obj, Json};

/// Frames kept per recording; longer runs are thinned (every other frame) as they grow.
pub const MAX_FRAMES: usize = 2000;

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Seconds since the recording started.
    pub t: f64,
    /// The producer's step (training step, question, block); the frame index for jobs.
    pub step: usize,
    /// Progress, 0..=1 (negative when unknown).
    pub fraction: f32,
    /// What was happening ("block 12 of 40", "question 31").
    pub note: String,
    pub values: Vec<(String, f64)>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Recording {
    pub id: String,
    /// The view it belongs to (English name), e.g. "Convert".
    pub source: String,
    pub title: String,
    pub model: String,
    pub when: String,
    pub frames: Vec<Frame>,
    /// Still being recorded.
    pub live: bool,
}

impl Recording {
    pub fn new(source: &str, title: &str, model: &str) -> Recording {
        let r = crate::results::Record::new("recording", model, title, vec![]);
        Recording { id: r.id, source: source.into(), title: title.into(), model: model.into(), when: r.when, frames: Vec::new(), live: true }
    }

    /// Names of every value any frame carries, in first-seen order.
    pub fn value_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for f in &self.frames {
            for (k, _) in &f.values {
                if !out.contains(k) {
                    out.push(k.clone());
                }
            }
        }
        out
    }

    /// One value across frames (NaN where a frame lacks it).
    pub fn series(&self, name: &str) -> Vec<f64> {
        self.frames.iter().map(|f| f.values.iter().find(|(k, _)| k == name).map_or(f64::NAN, |(_, v)| *v)).collect()
    }

    pub fn seconds(&self) -> f64 {
        self.frames.last().map_or(0.0, |f| f.t)
    }

    /// The frame index showing `step` (the last frame at or before it).
    pub fn index_of_step(&self, step: usize) -> usize {
        let mut best = 0;
        for (i, f) in self.frames.iter().enumerate() {
            if f.step <= step {
                best = i;
            } else {
                break;
            }
        }
        best
    }

    fn add(&mut self, f: Frame) {
        if self.frames.last().is_some_and(|l| l.step == f.step && l.values == f.values && l.note == f.note && (l.fraction - f.fraction).abs() < 1e-4) {
            return;
        }
        self.frames.push(f);
        if self.frames.len() > MAX_FRAMES {
            let last = self.frames.pop();
            let mut k = 0;
            self.frames.retain(|_| {
                k += 1;
                k % 2 == 1
            });
            self.frames.extend(last);
        }
    }

    pub fn to_json(&self) -> Json {
        let frames = Json::Array(
            self.frames
                .iter()
                .map(|f| {
                    let mut v = Json::Object(Default::default());
                    for (k, x) in &f.values {
                        v.insert(k, *x);
                    }
                    obj! { "t" => (f.t * 1000.0).round() / 1000.0, "step" => f.step, "fraction" => f.fraction as f64, "note" => f.note.clone(), "values" => v }
                })
                .collect(),
        );
        obj! { "id" => self.id.clone(), "source" => self.source.clone(), "title" => self.title.clone(), "model" => self.model.clone(), "when" => self.when.clone(), "live" => self.live, "frames" => frames }
    }

    pub fn from_json(j: &Json) -> Option<Recording> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let frames = j
            .get("frames")?
            .as_array()?
            .iter()
            .map(|f| Frame {
                t: f.get("t").and_then(Json::as_f64).unwrap_or(0.0),
                step: f.get("step").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
                fraction: f.get("fraction").and_then(Json::as_f64).unwrap_or(-1.0) as f32,
                note: f.get("note").and_then(Json::as_str).unwrap_or("").to_string(),
                values: match f.get("values") {
                    Some(Json::Object(m)) => m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect(),
                    _ => Vec::new(),
                },
            })
            .collect();
        Some(Recording { id: s("id"), source: s("source"), title: s("title"), model: s("model"), when: s("when"), frames, live: false })
    }

    /// The summary row the list and the API show (no frames).
    pub fn summary(&self) -> Json {
        obj! { "id" => self.id.clone(), "source" => self.source.clone(), "title" => self.title.clone(), "model" => self.model.clone(), "when" => self.when.clone(), "live" => self.live, "frames" => self.frames.len(), "seconds" => (self.seconds() * 10.0).round() / 10.0, "values" => Json::Array(self.value_names().into_iter().map(Json::from).collect()) }
    }

    /// As a results-store record: the last value of each series as metrics, frames in detail.
    pub fn to_record(&self) -> crate::results::Record {
        let mut metrics: Vec<(String, f64)> = self.value_names().into_iter().filter_map(|k| self.series(&k).into_iter().rev().find(|v| v.is_finite()).map(|v| (k, v))).collect();
        metrics.push(("frames".into(), self.frames.len() as f64));
        metrics.push(("seconds".into(), self.seconds()));
        let mut r = crate::results::Record::new("recording", &self.model, &format!("{} · {}", self.source, self.title), metrics);
        r.id = self.id.clone();
        r.when = self.when.clone();
        r.detail = self.to_json();
        r
    }
}

struct Live {
    key: String,
    started: std::time::Instant,
    rec: Recording,
    touched: std::time::Instant,
}

static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());
/// Finished this session (also persisted), newest last.
static DONE: Mutex<Vec<Recording>> = Mutex::new(Vec::new());
/// Persist finished recordings (off in unit tests that do not set a settings folder).
static PERSIST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_persist(on: bool) {
    PERSIST.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn view_key(source: &str) -> String {
    format!("view:{source}")
}

/// Add a frame to the view's live recording (started on the first frame). `step` is the
/// producer's own step; `values` the numbers forming now.
pub fn push(source: &str, title: &str, model: &str, step: usize, fraction: f32, note: &str, values: &[(&str, f64)]) {
    let key = view_key(source);
    let Ok(mut live) = LIVE.lock() else { return };
    let now = std::time::Instant::now();
    let i = match live.iter().position(|l| l.key == key) {
        Some(i) => i,
        None => {
            live.push(Live { key, started: now, rec: Recording::new(source, title, model), touched: now });
            live.len() - 1
        }
    };
    let l = &mut live[i];
    l.touched = now;
    let t = l.started.elapsed().as_secs_f64();
    l.rec.add(Frame { t, step, fraction, note: note.to_string(), values: values.iter().filter(|(_, v)| v.is_finite()).map(|(k, v)| (k.to_string(), *v)).collect() });
}

/// Lightweight metadata for a recording (used by UI bars/chips every frame without cloning frames).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    pub id: String,
    pub source: String,
    pub title: String,
    pub live: bool,
    pub frames: usize,
}

fn persist_record_async(rec: Recording) {
    static TX: std::sync::OnceLock<std::sync::mpsc::Sender<Recording>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Recording>();
        let _ = std::thread::Builder::new()
            .name("recordings-persist".into())
            .stack_size(4 << 20)
            .spawn(move || {
                while let Ok(r) = rx.recv() {
                    crate::results::append(&r.to_record());
                }
            });
        tx
    });
    if tx.send(rec.clone()).is_err() {
        crate::results::append(&rec.to_record());
    }
}

/// Finish every currently active live recording (used during graceful shutdown).
pub fn finish_all() {
    let keys: Vec<String> = LIVE
        .lock()
        .map(|l| l.iter().map(|x| x.key.clone()).collect())
        .unwrap_or_default();
    for k in keys {
        if let Some(l) = LIVE.lock().ok().and_then(|mut live| {
            let i = live.iter().position(|x| x.key == k)?;
            Some(live.remove(i))
        }) {
            let mut rec = l.rec;
            rec.live = false;
            if !rec.frames.is_empty() && PERSIST.load(std::sync::atomic::Ordering::Relaxed) {
                crate::results::append(&rec.to_record());
            }
        }
    }
}

/// End the view's live recording: keep it (results store) and return its id.
pub fn finish(source: &str) -> Option<String> {
    finish_key(&view_key(source), 1)
}

fn finish_key(key: &str, min_frames: usize) -> Option<String> {
    let l = {
        let mut live = LIVE.lock().ok()?;
        let i = live.iter().position(|l| l.key == key)?;
        live.remove(i)
    };
    let mut rec = l.rec;
    rec.live = false;
    if rec.frames.len() < min_frames {
        return None;
    }
    if PERSIST.load(std::sync::atomic::Ordering::Relaxed) {
        persist_record_async(rec.clone());
    }
    let id = rec.id.clone();
    if let Ok(mut d) = DONE.lock() {
        d.push(rec);
        let n = d.len();
        if n > 32 {
            d.drain(..n - 32);
        }
    }
    Some(id)
}

/// Sample every running job into a recording of its own (called once a frame by the shell and the
/// headless owner). A job that is gone is finished; runs shorter than a second or with fewer than
/// three distinct frames are dropped as noise.
pub fn sample_jobs(view: &str, model: &str) {
    let jobs = crate::jobs::active();
    let events = crate::jobs::take_events();
    let now = std::time::Instant::now();
    let mut gone = Vec::new();
    if let Ok(mut live) = LIVE.lock() {
        for a in &jobs {
            let key = format!("job:{}", a.id);
            // A job nobody named is titled after the view that was showing when it started.
            let label = if a.label.is_empty() { crate::lang::trf("{} job", &[&crate::lang::tr_dyn(view)]) } else { a.label.clone() };
            let (started, evs) = events.iter().find(|e| e.0 == a.id).map(|e| (e.2, e.3.clone())).unwrap_or((now, Vec::new()));
            let i = match live.iter().position(|l| l.key == key) {
                Some(i) => i,
                None => {
                    live.push(Live { key, started, rec: Recording::new(view, &label, model), touched: now });
                    live.len() - 1
                }
            };
            let l = &mut live[i];
            l.touched = now;
            if !a.label.is_empty() && l.rec.title != a.label {
                l.rec.title = a.label.clone();
            }
            // One frame per progress event the job reported; the current state when it reported
            // none since the last look (a job that only sets its progress once).
            let evs = if evs.is_empty() { vec![(a.fraction, a.message.clone(), now)] } else { evs };
            for (fraction, message, at) in evs {
                if !fraction.is_finite() {
                    continue;
                }
                if l.rec.frames.last().is_some_and(|f| f.note == message && (f.fraction - fraction).abs() < 0.002) {
                    continue;
                }
                let step = l.rec.frames.len();
                let t = at.saturating_duration_since(l.started).as_secs_f64();
                let mut values = vec![("progress".to_string(), fraction as f64)];
                values.extend(values_in(&message));
                l.rec.add(Frame { t, step, fraction, note: message, values });
            }
        }
        for l in live.iter() {
            if l.key.starts_with("job:") && !jobs.iter().any(|a| format!("job:{}", a.id) == l.key) {
                gone.push((l.key.clone(), l.rec.seconds()));
            }
        }
        // A view recording no one has pushed to for two minutes is finished too.
        for l in live.iter() {
            if l.key.starts_with("view:") && now.duration_since(l.touched).as_secs() > 120 {
                gone.push((l.key.clone(), 1.0));
            }
        }
    }
    for (k, secs) in gone {
        if secs < 1.0 && k.starts_with("job:") {
            if let Ok(mut live) = LIVE.lock() {
                live.retain(|l| l.key != k);
            }
        } else {
            finish_key(&k, 3);
        }
    }
}

/// Numbers a progress message carries as `name=value` words ("chunk 3 of 20 · kl=0.012"), so a
/// job's partial results become curves without the job knowing about recordings.
pub fn values_in(msg: &str) -> Vec<(String, f64)> {
    msg.split(|c: char| c.is_whitespace() || c == '·' || c == ',' || c == ';')
        .filter_map(|w| {
            let (k, v) = w.split_once('=')?;
            let v: f64 = v.trim_end_matches('%').parse().ok()?;
            (!k.is_empty() && k.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') && v.is_finite()).then(|| (k.to_string(), v))
        })
        .collect()
}

/// Recordings being made now.
pub fn live() -> Vec<Recording> {
    LIVE.lock().map(|l| l.iter().map(|l| l.rec.clone()).collect()).unwrap_or_default()
}

/// Is a recording running for this view?
pub fn live_for(source: &str) -> Option<Recording> {
    LIVE.lock().ok()?.iter().rev().find(|l| l.rec.source == source).map(|l| l.rec.clone())
}

/// Lightweight summary of a live recording for `source` (zero frame cloning).
pub fn live_summary_for(source: &str) -> Option<Summary> {
    LIVE.lock().ok()?.iter().rev().find(|l| l.rec.source == source).map(|l| Summary {
        id: l.rec.id.clone(),
        source: l.rec.source.clone(),
        title: l.rec.title.clone(),
        live: l.rec.live,
        frames: l.rec.frames.len(),
    })
}

/// Lightweight summary of the latest recording for `source` (live, session-done, or cached stored)
/// without cloning frame vectors every frame.
pub fn latest_summary_for(source: &str) -> Option<Summary> {
    if let Some(s) = live_summary_for(source) {
        return Some(s);
    }
    if let Ok(d) = DONE.lock() {
        if let Some(r) = d.iter().rev().find(|r| r.source == source) {
            return Some(Summary {
                id: r.id.clone(),
                source: r.source.clone(),
                title: r.title.clone(),
                live: r.live,
                frames: r.frames.len(),
            });
        }
    }
    stored_summary_for(source)
}

/// Every recording: live ones first, then stored ones newest first (stored and this session's
/// merged by id).
pub fn all() -> Vec<Recording> {
    let mut out = live();
    let mut stored: Vec<Recording> = crate::results::load("recording").iter().filter_map(|r| Recording::from_json(&r.detail)).collect();
    if let Ok(d) = DONE.lock() {
        for r in d.iter() {
            if !stored.iter().any(|s| s.id == r.id) {
                stored.push(r.clone());
            }
        }
    }
    stored.reverse();
    out.extend(stored);
    out
}

/// The headset scene of a view's run: its live recording, or the last one this session (no file
/// read, so it is cheap at the headset's 10 Hz). Playhead at the newest frame.
pub fn view_scene(source: &str) -> Option<crate::xr::scene::Scene> {
    let r = live_for(source).or_else(|| DONE.lock().ok()?.iter().rev().find(|r| r.source == source).cloned()).or_else(|| stored_for(source))?;
    (r.frames.len() >= 2).then(|| scene(&r, r.frames.len() - 1))
}

/// A view's run to show in its own panel: live, else the last one this session, else the newest
/// saved one.
pub fn latest_for(source: &str) -> Option<Recording> {
    live_for(source).or_else(|| DONE.lock().ok()?.iter().rev().find(|r| r.source == source).cloned()).or_else(|| stored_for(source))
}

struct StoredCache {
    sig: Option<(u64, u64)>,
    checked_at: std::time::Instant,
    loading: bool,
    by_source: std::collections::HashMap<String, Recording>,
}

fn stored_cache() -> &'static Mutex<StoredCache> {
    static CACHE: std::sync::OnceLock<Mutex<StoredCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(StoredCache {
            sig: None,
            checked_at: std::time::Instant::now() - std::time::Duration::from_secs(60),
            loading: false,
            by_source: std::collections::HashMap::new(),
        })
    })
}

/// Trigger an asynchronous refresh of the `results.jsonl` recording cache when the file changes
/// so the UI thread never blocks on reading or parsing `results.jsonl`.
fn maybe_refresh_stored_async() {
    let file_sig = std::fs::metadata(crate::settings::dir().join("results.jsonl")).ok().map(|m| {
        let secs = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        (secs, m.len())
    });
    let should_spawn = if let Ok(mut c) = stored_cache().lock() {
        if c.loading || (c.sig == file_sig && c.checked_at.elapsed().as_secs() < 5) {
            false
        } else if file_sig.is_none() {
            c.sig = None;
            c.checked_at = std::time::Instant::now();
            c.by_source.clear();
            false
        } else {
            c.loading = true;
            c.checked_at = std::time::Instant::now();
            true
        }
    } else {
        false
    };
    if should_spawn {
        let _ = std::thread::Builder::new()
            .name("recordings-load".into())
            .stack_size(4 << 20)
            .spawn(move || {
                let mut map = std::collections::HashMap::new();
                for x in crate::results::load("recording").iter().rev() {
                    if let Some(r) = Recording::from_json(&x.detail) {
                        map.entry(r.source.clone()).or_insert(r);
                    }
                }
                if let Ok(mut c) = stored_cache().lock() {
                    c.sig = file_sig;
                    c.checked_at = std::time::Instant::now();
                    c.by_source = map;
                    c.loading = false;
                }
            });
    }
}

fn stored_for(source: &str) -> Option<Recording> {
    maybe_refresh_stored_async();
    stored_cache().lock().ok()?.by_source.get(source).cloned()
}

fn stored_summary_for(source: &str) -> Option<Summary> {
    maybe_refresh_stored_async();
    stored_cache().lock().ok()?.by_source.get(source).map(|r| Summary {
        id: r.id.clone(),
        source: r.source.clone(),
        title: r.title.clone(),
        live: r.live,
        frames: r.frames.len(),
    })
}

/// A request the local server answered (Serve: the request flow as it happens): tokens in and
/// out, seconds and tokens per second, one frame per request.
pub fn serve_request(model: &str, n: usize, line: &crate::server::LogLine) {
    let tps = if line.seconds > 0.0 { line.tokens as f64 / line.seconds } else { 0.0 };
    let note = format!("{} · {}", line.route, line.status);
    push("Serve", "requests", model, n + 1, -1.0, &note, &[("prompt tokens", line.prompt_tokens as f64), ("tokens", line.tokens as f64), ("seconds", line.seconds), ("tokens per second", tps), ("status", line.status as f64)]);
}

/// Bytes fetched from the Hub / Kaggle while a model opens (remote stats), as a "Hub" recording;
/// `opening` false finishes it.
pub fn sample_download(opening: bool, model: &str) {
    let (fetched, cached, total, requests) = modeldive_core::remote::stats();
    if !opening {
        let has_live = LIVE.lock().is_ok_and(|l| l.iter().any(|x| x.rec.source == "Hub"));
        if has_live {
            finish("Hub");
        }
        return;
    }
    let in_flight = modeldive_core::remote::in_flight();
    let mb = |b: u64| b as f64 / 1_048_576.0;
    let vals = [("fetched MB", mb(fetched)), ("cached MB", mb(cached)), ("requests", requests as f64)];
    let (has_live, unchanged, step) = if let Ok(live) = LIVE.lock() {
        match live.iter().rev().find(|l| l.rec.source == "Hub") {
            Some(l) => {
                let same = l
                    .rec
                    .frames
                    .last()
                    .is_some_and(|f| f.values.iter().map(|(_, v)| *v).eq(vals.iter().map(|(_, v)| *v)));
                (true, same, l.rec.frames.len())
            }
            None => (false, false, 0),
        }
    } else {
        (false, false, 0)
    };
    if !has_live && (fetched + cached == 0 || in_flight.is_none()) {
        return;
    }
    if unchanged {
        return;
    }
    let file = in_flight.map(|(f, got, of)| format!("{f} {got}/{of}")).unwrap_or_default();
    let frac = if total > 0 { ((fetched + cached) as f64 / total as f64).min(1.0) as f32 } else { -1.0 };
    push("Hub", "download", model, step, frac, &file, &vals);
}

pub fn get(id: &str) -> Option<Recording> {
    all().into_iter().find(|r| r.id == id)
}

/// The newest recording of a view.
pub fn newest_for(source: &str) -> Option<Recording> {
    all().into_iter().find(|r| r.source == source)
}

// ---- export ----

pub fn export_dir() -> std::path::PathBuf {
    crate::settings::dir().join("recordings")
}

/// Frames as CSV: t, step, fraction, note, then one column per value.
pub fn csv(r: &Recording) -> String {
    let names = r.value_names();
    let mut s = String::from("t,step,fraction,note");
    for n in &names {
        s.push(',');
        s.push_str(&csv_cell(n));
    }
    s.push('\n');
    for f in &r.frames {
        s.push_str(&format!("{:.3},{},{},{}", f.t, f.step, f.fraction, csv_cell(&f.note)));
        for n in &names {
            s.push(',');
            if let Some((_, v)) = f.values.iter().find(|(k, _)| k == n) {
                s.push_str(&format!("{v}"));
            }
        }
        s.push('\n');
    }
    s
}

fn csv_cell(s: &str) -> String {
    let safe = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        format!("'{s}")
    } else {
        s.to_string()
    };
    if safe.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", safe.replace('"', "\"\""))
    } else {
        safe
    }
}

const PALETTE: [[u8; 3]; 8] = [[250, 250, 252], [222, 224, 230], [40, 110, 220], [230, 120, 40], [40, 160, 100], [190, 60, 160], [120, 120, 130], [30, 30, 36]];

/// The curves drawn forming, frame by frame, as an animated GIF (`w`×`h`, at most 60 frames).
pub fn gif(r: &Recording, w: u16, h: u16) -> Vec<u8> {
    let w = w.max(14);
    let h = h.max(14);
    let frames = indexed_frames(r, w as usize, h as usize, 60);
    modeldive_engine::math::gif::encode(w, h, &PALETTE, &frames, 8)
}

/// `count` pictures (palette indices into `PALETTE`) of the curves forming, each series scaled to
/// its own range so a learning rate and a loss are both readable.
fn indexed_frames(r: &Recording, ww: usize, hh: usize, count: usize) -> Vec<Vec<u8>> {
    let pad = 6usize;
    if ww < 2 * pad + 2 || hh < 2 * pad + 2 {
        return vec![vec![0u8; ww.saturating_mul(hh)]];
    }
    let names = r.value_names();
    let series: Vec<Vec<f64>> = names.iter().take(5).map(|n| r.series(n)).collect();
    let n = r.frames.len().max(1);
    let norm: Vec<(f64, f64)> = series
        .iter()
        .map(|s| {
            let (lo, hi) = s.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
            if lo.is_finite() && hi > lo {
                (lo, hi)
            } else {
                (lo.min(0.0), lo.max(0.0) + 1.0)
            }
        })
        .collect();
    let count = n.min(count).max(1);
    let mut frames = Vec::with_capacity(count);
    for k in 1..=count {
        let upto = (k * n).div_ceil(count);
        let mut px = vec![0u8; ww * hh];
        for gy in 1..4 {
            let y = pad + (hh - 2 * pad) * gy / 4;
            px[y * ww + pad..y * ww + ww - pad].fill(1);
        }
        // Progress bar along the bottom.
        let bar = (ww - 2 * pad) * upto / n;
        for x in pad..pad + bar {
            px[(hh - 2) * ww + x] = 6;
        }
        for (si, s) in series.iter().enumerate() {
            let (lo, hi) = norm[si];
            let mut prev: Option<(i64, i64)> = None;
            for (i, v) in s.iter().take(upto).enumerate() {
                if !v.is_finite() {
                    prev = None;
                    continue;
                }
                let x = pad as f64 + if n > 1 { i as f64 / (n - 1) as f64 } else { 0.5 } * (ww - 2 * pad - 1) as f64;
                let y = (hh - pad - 1) as f64 - (v - lo) / (hi - lo) * (hh - 2 * pad - 1) as f64;
                let p = (x.round() as i64, y.round() as i64);
                line(&mut px, ww, hh, prev.unwrap_or(p), p, 2 + si as u8);
                prev = Some(p);
            }
        }
        frames.push(px);
    }
    frames
}

/// The curves forming as an H.264 MP4 (AVFoundation, macOS): 640×320, up to 240 frames at 24 fps.
#[cfg(target_os = "macos")]
pub fn mp4(r: &Recording, path: &std::path::Path) -> Result<std::path::PathBuf, String> {
    let (w, h) = (640usize, 320usize);
    let frames = indexed_frames(r, w, h, 240);
    let mut rec = modeldive_ui::mac::video::Recorder::start(path, w, h, 24, false)?;
    let mut canvas = modeldive_ui::canvas::Canvas::new(w, h, 1.0);
    let lut: Vec<u32> = PALETTE.iter().map(|c| 0xFF00_0000 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32).collect();
    // Hold the last picture for a second so the finished curves can be read.
    let last = frames.len().saturating_sub(1);
    let order = (0..frames.len()).chain(std::iter::repeat_n(last, 24));
    for (k, i) in order.enumerate() {
        for (o, p) in canvas.px.iter_mut().zip(&frames[i]) {
            *o = lut[*p as usize];
        }
        // The writer takes a frame when it is ready; give it a moment instead of dropping one.
        let before = rec.frames;
        for _ in 0..200 {
            rec.frame(&canvas, modeldive_ui::canvas::Rect::new(0.0, 0.0, w as f32, h as f32), k as f64 / 24.0);
            if rec.frames > before {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    rec.finish()
}

fn line(px: &mut [u8], w: usize, h: usize, a: (i64, i64), b: (i64, i64), c: u8) {
    if w == 0 || h == 0 {
        return;
    }
    let max_x = w as i64 - 1;
    let max_y = h as i64 - 1;
    let a = (a.0.clamp(0, max_x), a.1.clamp(0, max_y));
    let b = (b.0.clamp(0, max_x), b.1.clamp(0, max_y));
    let (mut x, mut y) = a;
    let (dx, dy) = ((b.0 - a.0).abs(), -(b.1 - a.1).abs());
    let (sx, sy) = (if a.0 < b.0 { 1 } else { -1 }, if a.1 < b.1 { 1 } else { -1 });
    let mut err = dx + dy;
    loop {
        for (ox, oy) in [(0, 0), (0, 1)] {
            let (xx, yy) = (x + ox, y + oy);
            if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                px[yy as usize * w + xx as usize] = c;
            }
        }
        if x == b.0 && y == b.1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Write the recording as `csv`, `json` or `gif` into the recordings folder; returns the path.
pub fn export(r: &Recording, format: &str) -> Result<std::path::PathBuf, String> {
    let dir = export_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let safe: String = r.id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let (bytes, ext) = match format {
        "csv" => (csv(r).into_bytes(), "csv"),
        "json" => (r.to_json().to_pretty().into_bytes(), "json"),
        "gif" => (gif(r, 320, 160), "gif"),
        // A shareable replay: one self-contained HTML page with its own player (ROADMAP F45).
        "html" => (crate::replay_html::html(r).into_bytes(), "html"),
        "mp4" => {
            // H.264 through AVFoundation on macOS; elsewhere (or if the writer fails) a GIF.
            #[cfg(target_os = "macos")]
            {
                match mp4(r, &dir.join(format!("{safe}.mp4"))) {
                    Ok(p) => return Ok(p),
                    Err(e) => crate::crash::log(crate::crash::Level::Warn, &format!("recording mp4 failed, writing a GIF: {e}")),
                }
            }
            (gif(r, 320, 160), "gif")
        }
        other => return Err(format!("unknown format {other} (csv, json, gif, mp4)")),
    };
    let p = dir.join(format!("{safe}.{ext}"));
    std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
    Ok(p)
}

// ---- headset ----

/// The recording as a 3-D scene: each value a ribbon of spheres (x = time, y = value, z = series),
/// a progress ramp behind them, the frame at `at` lit, and the timeline set so the headset's
/// scrubber moves the same clock.
pub fn scene(r: &Recording, at: usize) -> crate::xr::scene::Scene {
    use crate::xr::scene::{tint, Edge, Node, Pick, Scene};
    let names = r.value_names();
    let n = r.frames.len();
    let stride = n.div_ceil(300).max(1);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for (si, name) in names.iter().take(6).enumerate() {
        let s = r.series(name);
        let (lo, hi) = s.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let span = if hi > lo { hi - lo } else { 1.0 };
        let z = si as f32 * 0.18;
        let col = tint(si as f32 / names.len().max(1) as f32);
        let mut prev: Option<String> = None;
        for i in (0..n).step_by(stride) {
            let v = s[i];
            if !v.is_finite() {
                continue;
            }
            let x = -0.8 + 1.6 * if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 };
            let y = 0.9 + 0.6 * ((v - lo) / span) as f32;
            let lit = i <= at && at < i + stride;
            let id = format!("{si}.{i}");
            let mut node = Node::sphere(id.clone(), "frame", [x, y, z], if lit { 0.03 } else { 0.012 }, if lit { [255, 176, 64] } else { col }).pick(Pick { token: Some(i), ..Default::default() }).alpha(if i <= at { 1.0 } else { 0.35 });
            if lit || i == 0 {
                node = node.label(format!("{name} {v:.4}"));
            }
            nodes.push(node);
            if let Some(p) = prev {
                edges.push(Edge::new(format!("e{id}"), p, id.clone(), 0.2, col));
            }
            prev = Some(id);
        }
    }
    let note = r.frames.get(at).map(|f| f.note.clone()).unwrap_or_default();
    nodes.push(Node::panel("caption", [0.0, 1.7, 0.0], 1.2, 0.12).label(format!("{} · {}", r.source, r.title)).info(note));
    Scene { source: "Recordings".into(), style: "recording".into(), title: r.title.clone(), family: "recording".into(), nodes, edges, timeline: Some((n, at.min(n.saturating_sub(1)))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_finish_round_trip_export() {
        set_persist(false);
        for i in 0..5 {
            push("TestView", "unit", "m", i, i as f32 / 4.0, &format!("step {i}"), &[("loss", 5.0 - i as f64), ("acc", i as f64 * 0.1)]);
        }
        assert!(live_for("TestView").is_some());
        let id = finish("TestView").unwrap();
        let r = DONE.lock().unwrap().iter().find(|r| r.id == id).cloned().unwrap();
        assert_eq!(r.frames.len(), 5);
        assert_eq!(r.value_names(), vec!["loss".to_string(), "acc".to_string()]);
        let back = Recording::from_json(&r.to_json()).unwrap();
        assert_eq!(back.frames.iter().map(|f| (f.step, f.values.clone(), f.note.clone())).collect::<Vec<_>>(), r.frames.iter().map(|f| (f.step, f.values.clone(), f.note.clone())).collect::<Vec<_>>());
        assert!(back.frames.iter().zip(&r.frames).all(|(a, b)| (a.t - b.t).abs() < 1e-3 && (a.fraction - b.fraction).abs() < 1e-6));
        assert_eq!(r.index_of_step(3), 3);
        let c = csv(&r);
        assert!(c.starts_with("t,step,fraction,note,loss,acc\n"));
        assert_eq!(c.lines().count(), 6);
        let g = gif(&r, 64, 32);
        assert_eq!(&g[..6], b"GIF89a");
        let s = scene(&r, 2);
        assert_eq!(s.timeline, Some((5, 2)));
        assert!(s.nodes.len() >= 10);
        assert!(r.to_record().metric("loss") == Some(1.0));
    }

    #[test]
    fn values_ride_on_messages() {
        assert_eq!(values_in("chunk 3 of 20 · kl=0.012 · top1=0.95"), vec![("kl".to_string(), 0.012), ("top1".to_string(), 0.95)]);
        assert!(values_in("blk.0.attn_q.weight").is_empty());
        assert!(values_in("a=b x=").is_empty());
        // The Edit direction search and the layer-by-layer load put their numbers on the message.
        let d = values_in("direction · state 2 · add 4 · strength=4 · rate=0.5000 · log_odds=-0.1200 · kl=0.01000 · perplexity=12.500");
        assert_eq!(d.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["strength", "rate", "log_odds", "kl", "perplexity"]);
        assert_eq!(values_in("Reading layer 3 of 28 · layer=2 · mb=44.500"), vec![("layer".to_string(), 2.0), ("mb".to_string(), 44.5)]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mp4_export_writes_a_video() {
        let mut r = Recording::new("x", "video", "");
        for i in 0..30 {
            r.add(Frame { t: i as f64 * 0.1, step: i, fraction: i as f32 / 29.0, note: String::new(), values: vec![("loss".into(), 3.0 / (1.0 + i as f64)), ("lr".into(), 1e-4 * i as f64)] });
        }
        let dir = std::env::temp_dir().join(format!("modeldive-rec-mp4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = mp4(&r, &dir.join("v.mp4")).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert!(bytes.len() > 1000 && &bytes[4..8] == b"ftyp", "{} bytes", bytes.len());
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn frames_are_thinned_and_deduplicated() {
        let mut r = Recording::new("x", "y", "");
        for i in 0..(MAX_FRAMES + 10) {
            r.add(Frame { t: i as f64, step: i, fraction: 0.0, note: String::new(), values: vec![] });
            r.add(Frame { t: i as f64, step: i, fraction: 0.0, note: String::new(), values: vec![] });
        }
        assert!(r.frames.len() <= MAX_FRAMES);
        assert_eq!(r.frames.last().unwrap().step, MAX_FRAMES + 9);
    }
}
