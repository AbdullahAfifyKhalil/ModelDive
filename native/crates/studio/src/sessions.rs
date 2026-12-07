//! Several models running at once (ROADMAP 6k, eighth ask). The Workspace's open model stays the
//! one every view shows; next to it, `Sessions` holds any number of extra *model sessions*, each
//! with its own engine and its own run thread: load, run a prompt (its own or the same as the
//! others, for side-by-side comparison), pause, resume, stop and unload, independently.
//!
//! Before a session loads, its memory need is estimated from the file (weights + a 2,048-token KV
//! cache + one step's working memory, the Hardware view's rule) and checked against what the
//! computer allows: refused with a reason when it can never fit, queued (and started by itself
//! later) when the sessions already loaded leave too little. Once loaded the estimate is refined
//! from the engine (`views::hardware::job_need`'s rule), and each session reports the process
//! memory it added while loading, its KV cache in use, tokens per second and its status.
//!
//! The Models view (`views/models.rs`) shows them on the desktop and exposes them as catalog
//! actions; the headset gets them in the shared state and as live towers in the scene
//! (`xr_nodes`), so each live model can be placed, run, paused and unloaded from either side.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};

use crate::lang::{mark, tr, trf};
use crate::util;
use crate::xr::scene::{Node, Pick};

/// What a session is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Waiting for memory to be freed by another session.
    Queued,
    Loading,
    /// Loaded, nothing running.
    Ready,
    Running,
    Paused,
    /// Will never fit on this computer (see `reason`).
    Refused,
    Failed,
    Unloaded,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Queued => "queued",
            Status::Loading => "loading",
            Status::Ready => "ready",
            Status::Running => "running",
            Status::Paused => "paused",
            Status::Refused => "refused",
            Status::Failed => "failed",
            Status::Unloaded => "unloaded",
        }
    }
    pub fn title(self) -> String {
        tr(match self {
            Status::Queued => mark("Queued"),
            Status::Loading => mark("Loading"),
            Status::Ready => mark("Ready"),
            Status::Running => mark("Running"),
            Status::Paused => mark("Paused"),
            Status::Refused => mark("Refused"),
            Status::Failed => mark("Failed"),
            Status::Unloaded => mark("Unloaded"),
        })
    }
    /// Holds memory (counted against the budget).
    pub fn holds(self) -> bool {
        matches!(self, Status::Loading | Status::Ready | Status::Running | Status::Paused)
    }
}

/// What the run thread reports (shared with the UI).
#[derive(Debug, Clone)]
pub struct Live {
    pub status: Status,
    pub reason: String,
    pub prompt: String,
    /// The written text (prompt not included).
    pub text: String,
    /// Each written token's text and probability (the newest 256).
    pub tokens: Vec<(String, f32)>,
    pub written: usize,
    pub tokens_per_second: f64,
    /// Seconds spent writing (pauses excluded).
    pub seconds: f64,
    /// Process memory added while this session loaded (bytes; other sessions loading at the
    /// same moment are serialised, so it is this one's).
    pub loaded_bytes: u64,
    /// KV cache (or recurrent state) in use now.
    pub cache_bytes: u64,
    pub load_seconds: f64,
    pub layers: usize,
    pub heads: usize,
    pub model_type: String,
    /// Runs finished so far (bumped when a run ends).
    pub runs: u64,
    /// The last run's start and end (seconds since the Unix epoch; end 0 while running), so
    /// overlapping runs of different sessions can be shown.
    pub started: f64,
    pub ended: f64,
}

impl Default for Live {
    fn default() -> Self {
        Live { status: Status::Queued, reason: String::new(), prompt: String::new(), text: String::new(), tokens: Vec::new(), written: 0, tokens_per_second: 0.0, seconds: 0.0, loaded_bytes: 0, cache_bytes: 0, load_seconds: 0.0, layers: 0, heads: 0, model_type: String::new(), runs: 0, started: 0.0, ended: 0.0 }
    }
}

enum Msg {
    Run { prompt: String, max_tokens: usize, temperature: f32 },
}

/// One extra model.
pub struct ModelSession {
    pub id: u64,
    pub path: PathBuf,
    pub name: String,
    /// Bytes this session is expected to need (file estimate, then the engine's).
    pub need: u64,
    /// Where it stands in the headset room, relative to the open model (metres), and its scale.
    pub place: [f32; 3],
    pub scale: f32,
    pub live: Arc<Mutex<Live>>,
    pause: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    quit: Arc<AtomicBool>,
    /// Set by the worker thread only after the `Engine` has actually been dropped (frees multi-GB RAM).
    dropped: Arc<AtomicBool>,
    tx: Option<Sender<Msg>>,
    /// A run asked for while still queued or loading (sent once loaded).
    pending: Option<(String, usize, f32)>,
    /// The loaded engine, shared read-only with the eval runner, the arena and the profiler.
    engine: Arc<Mutex<Option<Arc<crate::Engine>>>>,
}

impl ModelSession {
    pub fn snapshot(&self) -> Live {
        self.live.lock().map(|l| l.clone()).unwrap_or_default()
    }
    /// The engine once loaded (None while queued, loading, failed or unloaded).
    pub fn engine(&self) -> Option<Arc<crate::Engine>> {
        if !self.status().holds() {
            return None;
        }
        self.engine.lock().ok().and_then(|e| e.clone())
    }
    pub fn status(&self) -> Status {
        self.live.lock().map(|l| l.status).unwrap_or(Status::Failed)
    }
    fn set(&self, status: Status, reason: String) {
        if let Ok(mut l) = self.live.lock() {
            l.status = status;
            l.reason = reason;
        }
    }
    pub fn to_json(&self) -> Json {
        let l = self.snapshot();
        obj! {
            "id" => self.id as i64, "name" => self.name.as_str(), "path" => self.path.display().to_string(),
            "status" => l.status.name(), "status_label" => l.status.title(), "reason" => l.reason.as_str(),
            "need_bytes" => self.need as i64, "loaded_bytes" => l.loaded_bytes as i64, "cache_bytes" => l.cache_bytes as i64,
            "memory_bytes" => (l.loaded_bytes.max(1) + l.cache_bytes) as i64,
            "tokens_per_second" => (l.tokens_per_second * 100.0).round() / 100.0, "written" => l.written as i64, "seconds" => (l.seconds * 1000.0).round() / 1000.0,
            "load_seconds" => (l.load_seconds * 100.0).round() / 100.0,
            "prompt" => l.prompt.as_str(), "text" => l.text.as_str(), "runs" => l.runs as i64,
            "started" => l.started, "ended" => l.ended, "layers" => l.layers as i64, "heads" => l.heads as i64, "model_type" => l.model_type.as_str(),
            "place" => Json::Array(self.place.iter().map(|v| Json::from(*v as f64)).collect()), "scale" => self.scale as f64,
        }
    }
}

/// Every extra model session.
pub struct Sessions {
    pub list: Vec<ModelSession>,
    /// Sessions currently unloading whose worker thread has not yet dropped its `Engine`.
    unloading: Vec<(u64, Arc<AtomicBool>)>,
    next: u64,
    /// Changes whenever something the headset shows changes (cheap check for the scene).
    pub rev: u64,
}

impl Default for Sessions {
    fn default() -> Self {
        Sessions { list: Vec::new(), unloading: Vec::new(), next: 1, rev: 0 }
    }
}

/// 2-second TTL cache for OS memory queries so `Sessions::tick()` never calls OS syscalls at 120 Hz.
fn cached_memory() -> (Option<u64>, Option<u64>) {
    static CACHE: Mutex<Option<(std::time::Instant, Option<u64>, Option<u64>)>> = Mutex::new(None);
    if let Ok(g) = CACHE.lock() {
        if let Some((at, avail, in_use)) = *g {
            if at.elapsed() < std::time::Duration::from_secs(2) {
                return (avail, in_use);
            }
        }
    }
    let avail = modeldive_ui::sys::memory_available();
    let in_use = modeldive_ui::sys::memory_in_use();
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((std::time::Instant::now(), avail, in_use));
    }
    (avail, in_use)
}

/// One load at a time, so each session's measured memory is its own.
static LOADING: Mutex<()> = Mutex::new(());

/// Unit tests set this instead of `MODELDIVE_SESSIONS_BUDGET` (0 = unset; no env change).
#[cfg(test)]
static TEST_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Memory the sessions may use in all: 85 % of installed memory (unified memory on Apple
/// silicon, so this is also the GPU's), or `MODELDIVE_SESSIONS_BUDGET` bytes (tests).
pub fn budget() -> u64 {
    #[cfg(test)]
    if let b @ 1.. = TEST_BUDGET.load(std::sync::atomic::Ordering::Relaxed) {
        return b;
    }
    if let Some(b) = std::env::var("MODELDIVE_SESSIONS_BUDGET").ok().and_then(|v| v.parse::<u64>().ok()) {
        return b;
    }
    (modeldive_ui::sys::memory_installed().unwrap_or(8 << 30) as f64 * 0.85) as u64
}

fn estimate_from_config(weights: u64, cfg: &Json) -> (u64, String) {
    let num = |keys: &[&str]| keys.iter().find_map(|k| cfg.get(k).or_else(|| cfg.at(&["text_config", k])).and_then(Json::as_f64)).unwrap_or(0.0);
    let layers = num(&["num_hidden_layers", "n_layer", "num_layers", "block_count"]).max(1.0);
    let heads = num(&["num_attention_heads", "n_head"]).max(1.0);
    let hidden = num(&["hidden_size", "d_model", "n_embd"]).max(64.0);
    let kv_heads = { let k = num(&["num_key_value_heads"]); if k > 0.0 { k } else { heads } };
    let head_dim = { let d = num(&["head_dim"]); if d > 0.0 { d } else { hidden / heads } };
    let vocab = num(&["vocab_size"]).max(256.0);
    let kv = 2.0 * layers * kv_heads * head_dim * 4.0 * 2048.0;
    let step = (hidden * 16.0 + vocab) * 4.0 + heads * 4096.0 * 4.0;
    let need = weights as f64 + kv + step;
    (need as u64, cfg.get("model_type").and_then(Json::as_str).unwrap_or("").to_string())
}

/// Fast, non-blocking estimate of what running `path` needs (filesystem sizes + `config.json`,
/// never calling `gguf::open` on the UI thread; the worker verifies exact metadata off-thread).
pub fn estimate(path: &Path) -> Result<(u64, String), String> {
    if !path.exists() {
        return Err(format!("not found: {}", path.display()));
    }
    if path.is_dir() {
        let mut weights = 0u64;
        if let Ok(rd) = std::fs::read_dir(path) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() {
                    let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
                    if matches!(ext.as_str(), "safetensors" | "bin" | "gguf" | "pt" | "pth" | "onnx" | "mlmodel") {
                        weights = weights.saturating_add(e.metadata().map(|m| m.len()).unwrap_or(0));
                    }
                }
            }
        }
        let cfg = std::fs::read_to_string(path.join("config.json"))
            .ok()
            .and_then(|t| Json::parse(&t).ok())
            .unwrap_or(Json::Null);
        return Ok(estimate_from_config(weights, &cfg));
    }
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let weights = meta.len();
    let cfg = path
        .parent()
        .and_then(|d| std::fs::read_to_string(d.join("config.json")).ok())
        .and_then(|t| Json::parse(&t).ok())
        .unwrap_or(Json::Null);
    if !matches!(cfg, Json::Null) {
        return Ok(estimate_from_config(weights, &cfg));
    }
    // Single-file model (e.g. GGUF): fast heuristic overhead until worker reads exact header.
    let overhead = (weights / 6).clamp(16 << 20, 2 << 30);
    Ok((weights.saturating_add(overhead), String::new()))
}

impl Sessions {
    pub fn get(&self, id: u64) -> Option<&ModelSession> {
        self.list.iter().find(|s| s.id == id)
    }
    fn get_mut(&mut self, id: u64) -> Option<&mut ModelSession> {
        self.list.iter_mut().find(|s| s.id == id)
    }

    /// Bytes held by sessions that are loading, loaded, or still dropping their `Engine`.
    pub fn committed(&self) -> u64 {
        let active: u64 = self.list.iter().filter(|s| s.status().holds()).map(|s| s.need).sum();
        let dropping: u64 = self
            .unloading
            .iter()
            .filter(|(_, d)| !d.load(Ordering::Acquire))
            .map(|(n, _)| *n)
            .sum();
        active.saturating_add(dropping)
    }

    /// Add a model: estimate, then refuse, queue or start loading it. Returns its id and what happened.
    pub fn add(&mut self, path: &Path) -> Result<(u64, String), String> {
        let (need, _) = estimate(path)?;
        let id = self.next;
        self.next += 1;
        let name = path.file_name().and_then(|f| f.to_str()).unwrap_or("model").to_string();
        let k = self.list.len() as f32 + 1.0;
        let s = ModelSession { id, path: path.to_path_buf(), name, need, place: [1.8 * k, 0.0, 0.0], scale: 1.0, live: Arc::new(Mutex::new(Live::default())), pause: Arc::default(), stop: Arc::default(), quit: Arc::default(), dropped: Arc::new(AtomicBool::new(false)), tx: None, pending: None, engine: Arc::default() };
        let budget = budget();
        let said = if need > budget {
            let why = trf("Refused: it needs about {} and this computer allows {} for models.", &[&util::bytes(need as f64), &util::bytes(budget as f64)]);
            s.set(Status::Refused, why.clone());
            why
        } else {
            let why = trf("Queued: it needs about {}; {} of {} is taken by the models already loaded.", &[&util::bytes(need as f64), &util::bytes(self.committed() as f64), &util::bytes(budget as f64)]);
            s.set(Status::Queued, why.clone());
            why
        };
        self.list.push(s);
        self.tick();
        let now = self.get(id).map(|s| s.status()).unwrap_or(Status::Failed);
        self.rev += 1;
        Ok((id, if now == Status::Loading { trf("Loading (needs about {}).", &[&util::bytes(need as f64)]) } else { said }))
    }

    /// Start queued sessions that now fit, hand pending runs to loaded ones. Call every frame.
    pub fn tick(&mut self) {
        self.unloading.retain(|(_, d)| !d.load(Ordering::Acquire));
        let budget = budget();
        let mut free_opt: Option<u64> = None;
        for i in 0..self.list.len() {
            if self.list[i].status() == Status::Queued && self.list[i].tx.is_none() {
                let committed = self.committed();
                let free = *free_opt.get_or_insert_with(|| cached_memory().0.unwrap_or(u64::MAX));
                let need = self.list[i].need;
                if committed.saturating_add(need) <= budget && need <= free.saturating_add(need / 2) {
                    self.start(i);
                } else if need > free.saturating_add(need / 2) {
                    self.list[i].set(Status::Queued, trf("Queued: it needs about {}, and only {} of memory is free right now.", &[&util::bytes(need as f64), &util::bytes(free as f64)]));
                }
            }
            let st = self.list[i].status();
            if matches!(st, Status::Ready) {
                if let (Some((p, n, t)), Some(tx)) = (self.list[i].pending.take(), self.list[i].tx.as_ref()) {
                    let _ = tx.send(Msg::Run { prompt: p, max_tokens: n, temperature: t });
                    self.rev += 1;
                }
            }
        }
    }

    fn start(&mut self, i: usize) {
        let s = &mut self.list[i];
        let (tx, rx) = channel();
        s.tx = Some(tx);
        s.set(Status::Loading, String::new());
        let (path, live, pause, stop, quit, dropped, slot) = (s.path.clone(), s.live.clone(), s.pause.clone(), s.stop.clone(), s.quit.clone(), s.dropped.clone(), s.engine.clone());
        let dropped_w = dropped.clone();
        if let Err(e) = std::thread::Builder::new().name(format!("model-session-{}", s.id)).stack_size(8 << 20).spawn(move || worker(path, live, pause, stop, quit, dropped_w, rx, slot)) {
            s.tx = None;
            dropped.store(true, Ordering::Release);
            s.set(Status::Failed, trf("Could not start session thread: {}", &[&e]));
        }
        self.rev += 1;
    }

    /// Run a prompt (queued until the model is loaded).
    pub fn run(&mut self, id: u64, prompt: &str, max_tokens: usize, temperature: f32) -> Result<String, String> {
        let s = self.get_mut(id).ok_or_else(|| format!("no model session {id}"))?;
        let st = s.status();
        let r = match st {
            Status::Refused | Status::Failed | Status::Unloaded => return Err(format!("{}: {} ({})", s.name, st.name(), s.snapshot().reason)),
            Status::Running | Status::Paused => {
                s.stop.store(true, Ordering::SeqCst);
                s.pause.store(false, Ordering::SeqCst);
                s.pending = Some((prompt.to_string(), max_tokens, temperature));
                format!("{}: stopping the current run, then running", s.name)
            }
            Status::Ready => {
                s.stop.store(false, Ordering::SeqCst);
                if let Some(tx) = &s.tx {
                    let _ = tx.send(Msg::Run { prompt: prompt.to_string(), max_tokens, temperature });
                }
                // Mark it at once so a status read right after sees it.
                if let Ok(mut l) = s.live.lock() {
                    l.status = Status::Running;
                    l.prompt = prompt.to_string();
                }
                format!("{}: running", s.name)
            }
            _ => {
                s.pending = Some((prompt.to_string(), max_tokens, temperature));
                format!("{}: will run once loaded", s.name)
            }
        };
        self.rev += 1;
        Ok(r)
    }

    pub fn pause(&mut self, id: u64, on: bool) -> Result<String, String> {
        let s = self.get_mut(id).ok_or_else(|| format!("no model session {id}"))?;
        s.pause.store(on, Ordering::SeqCst);
        let name = s.name.clone();
        self.rev += 1;
        Ok(format!("{name}: {}", if on { "paused" } else { "resumed" }))
    }

    pub fn stop(&mut self, id: u64) -> Result<String, String> {
        let s = self.get_mut(id).ok_or_else(|| format!("no model session {id}"))?;
        s.stop.store(true, Ordering::SeqCst);
        s.pause.store(false, Ordering::SeqCst);
        s.pending = None;
        let r = format!("{}: stopped", s.name);
        self.rev += 1;
        Ok(r)
    }

    /// Free its memory (the thread drops the engine); queued sessions wait until the engine
    /// actually finishes dropping so peak memory does not spike into an OOM.
    pub fn unload(&mut self, id: u64) -> Result<String, String> {
        let i = self.list.iter().position(|s| s.id == id).ok_or_else(|| format!("no model session {id}"))?;
        let s = self.list.remove(i);
        let had_worker = s.tx.is_some();
        s.quit.store(true, Ordering::SeqCst);
        s.stop.store(true, Ordering::SeqCst);
        s.pause.store(false, Ordering::SeqCst);
        drop(s.tx);
        if had_worker && !s.dropped.load(Ordering::Acquire) {
            self.unloading.push((s.need, s.dropped));
        }
        self.rev += 1;
        self.tick();
        Ok(format!("{}: unloaded", s.name))
    }

    pub fn place(&mut self, id: u64, at: Option<[f32; 3]>, scale: Option<f32>) -> Result<String, String> {
        let s = self.get_mut(id).ok_or_else(|| format!("no model session {id}"))?;
        if let Some(p) = at {
            s.place = p;
        }
        if let Some(k) = scale {
            s.scale = k.clamp(0.1, 10.0);
        }
        let r = format!("{} at {:?} ×{}", s.name, s.place, s.scale);
        self.rev += 1;
        Ok(r)
    }

    pub fn to_json(&self) -> Json {
        let (avail, in_use) = cached_memory();
        obj! {
            "sessions" => Json::Array(self.list.iter().map(ModelSession::to_json).collect()),
            "budget_bytes" => budget() as i64, "committed_bytes" => self.committed() as i64,
            "memory_available" => avail.unwrap_or(0) as i64,
            "memory_in_use" => in_use.unwrap_or(0) as i64,
        }
    }

    /// Lightweight fingerprint of what the headset shows (reads only `written` & `status`,
    /// without cloning generated text or token vectors on every frame).
    pub fn key(&self) -> u64 {
        self.list.iter().fold(self.rev, |h, s| {
            let (written, status) = s.live.lock().map(|l| (l.written as u64, l.status as u64)).unwrap_or((0, Status::Failed as u64));
            h.wrapping_mul(31).wrapping_add(s.id.wrapping_mul(1000).wrapping_add(written.wrapping_mul(10)).wrapping_add(status))
        })
    }

    /// Each live model as a tower in the shared scene, beside the open model: a block per layer
    /// lit by the newest token's probability, the written tokens as a row, a panel with status,
    /// memory, tok/s and the text, and the probabilities of the newest 32 tokens as bars. Picking
    /// a part selects nothing in the app (ids are `S<id>.…`); the menu acts on the session.
    pub fn xr_nodes(&self) -> Vec<Node> {
        let mut out = Vec::new();
        for s in &self.list {
            let l = s.snapshot();
            let k = s.scale;
            let base = [s.place[0], s.place[1], s.place[2]];
            let at = |x: f32, y: f32, z: f32| [base[0] + x * k, base[1] + y * k, base[2] + z * k];
            let layers = l.layers.clamp(1, 96);
            let h = 1.2 / layers as f32;
            let last_p = l.tokens.last().map(|t| t.1).unwrap_or(0.0);
            let colour: [u8; 3] = match l.status {
                Status::Running => [80, 170, 255],
                Status::Paused => [240, 176, 64],
                Status::Ready => [120, 200, 140],
                Status::Refused | Status::Failed => [220, 80, 80],
                _ => [140, 150, 165],
            };
            for i in 0..layers {
                // A running model's layers pulse with the token count so movement shows it is live.
                let pulse = if l.status == Status::Running { 0.5 + 0.5 * (((l.written + i) % 6) as f32 / 5.0) } else { 0.6 };
                out.push(Node::cube(format!("S{}.L{i}", s.id), "block", at(0.0, 0.15 + h * (i as f32 + 0.5), 0.0), [0.22 * k, h * 0.42 * k, 0.22 * k], colour).alpha(0.35 + 0.5 * pulse * (0.4 + 0.6 * last_p)).info(format!("{} · layer {i}", s.name)));
            }
            for (j, (t, p)) in l.tokens.iter().rev().take(16).enumerate() {
                out.push(Node::sphere(format!("S{}.T{j}", s.id), "token", at(-0.5 + 0.0, 1.45, 0.25 - j as f32 * 0.06), (0.012 + 0.02 * p) * k, [255, 200, 90]).label(t.clone()).info(format!("p = {:.3}", p)));
            }
            let memory = l.loaded_bytes + l.cache_bytes;
            let detail = format!(
                "{} · {}\n{}: {} ({} {})\n{}: {:.1} tok/s · {} {}\n{}\n{}",
                s.name,
                l.status.title(),
                tr("Memory"),
                util::bytes(memory as f64),
                tr("estimate"),
                util::bytes(s.need as f64),
                tr("Speed"),
                l.tokens_per_second,
                l.written,
                tr("tokens"),
                if l.reason.is_empty() { l.prompt.clone() } else { l.reason.clone() },
                l.text.chars().rev().take(240).collect::<Vec<_>>().into_iter().rev().collect::<String>()
            );
            let probs: Vec<f32> = l.tokens.iter().rev().take(32).rev().map(|t| t.1).collect();
            out.push(Node::panel(format!("S{}.P", s.id), at(0.0, 1.7, 0.0), 0.5 * k, 0.3 * k).label(format!("{} · {}", s.name, l.status.title())).bars(&probs).info(detail).pick(Pick::default()));
        }
        out
    }
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// The run thread of one session: load (one at a time), then wait for runs.
#[allow(clippy::too_many_arguments)]
fn worker(path: PathBuf, live: Arc<Mutex<Live>>, pause: Arc<AtomicBool>, stop: Arc<AtomicBool>, quit: Arc<AtomicBool>, dropped: Arc<AtomicBool>, rx: Receiver<Msg>, slot: Arc<Mutex<Option<Arc<crate::Engine>>>>) {
    struct DropSignal(Arc<AtomicBool>);
    impl Drop for DropSignal {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    // Dropped LAST when this worker function returns, guaranteeing `engine` and `slot` have
    // already released their memory before `Sessions::tick()` allows a queued session to start.
    let _drop_signal = DropSignal(dropped);
    let set = |f: &dyn Fn(&mut Live)| {
        if let Ok(mut l) = live.lock() {
            f(&mut l);
        }
    };
    let engine = {
        let _one = LOADING.lock().unwrap_or_else(|e| e.into_inner());
        if quit.load(Ordering::SeqCst) {
            return;
        }
        let _core_stop = modeldive_core::stop::install(quit.clone());
        let _stop = modeldive_engine::stop::install(quit.clone());
        let progress = crate::jobs::Progress::with_cancel(quit.clone());
        let before = modeldive_ui::sys::memory_in_use().unwrap_or(0);
        let started = std::time::Instant::now();
        let r = modeldive_engine::gguf::open(&path).map_err(|e| e.to_string()).and_then(|src| crate::load_engine(src.as_ref(), &progress));
        if quit.load(Ordering::SeqCst) {
            return;
        }
        match r {
            Ok(e) => {
                let after = modeldive_ui::sys::memory_in_use().unwrap_or(0);
                let m = &e.model;
                let heads = m.blocks.first().map(|b| b.attention.heads).unwrap_or(0);
                let (layers, model_type) = (m.layers(), m.model_type.clone());
                set(&|l| {
                    l.status = if l.status == Status::Running { Status::Running } else { Status::Ready };
                    l.loaded_bytes = after.saturating_sub(before);
                    l.load_seconds = started.elapsed().as_secs_f64();
                    l.layers = layers;
                    l.heads = heads;
                    l.model_type = model_type.clone();
                });
                if !matches!(live.lock().map(|l| l.status), Ok(Status::Running)) {
                    set(&|l| l.status = Status::Ready);
                }
                let e = Arc::new(e);
                if let Ok(mut s) = slot.lock() {
                    *s = Some(e.clone());
                }
                e
            }
            Err(e) => {
                set(&|l| {
                    l.status = Status::Failed;
                    l.reason = e.clone();
                });
                return;
            }
        }
    };
    let kv_per_token: u64 = engine.model.blocks.iter().map(|b| 2 * b.attention.kv_heads as u64 * b.attention.head_dim as u64 * 4).sum();
    let state: u64 = engine.model.blocks.iter().map(|b| b.state_floats() as u64 * 4).sum();
    let stop_ids = crate::views::run::stop_tokens(&engine);
    while let Ok(Msg::Run { prompt, max_tokens, temperature }) = rx.recv() {
        if quit.load(Ordering::SeqCst) {
            break;
        }
        stop.store(false, Ordering::SeqCst);
        set(&|l| {
            l.status = Status::Running;
            l.prompt = prompt.clone();
            l.text.clear();
            l.tokens.clear();
            l.written = 0;
            l.seconds = 0.0;
            l.tokens_per_second = 0.0;
            l.reason.clear();
            l.started = now();
            l.ended = 0.0;
        });
        let ids = engine.tokenizer.with_start(engine.tokenizer.encode(&prompt));
        let mut session = modeldive_engine::inspect::Session::new(&engine.model);
        let sampling = modeldive_engine::inspect::Sampling { temperature, ..Default::default() };
        let mut clock = std::time::Instant::now();
        let mut busy = 0.0f64;
        let mut written = 0usize;
        let mut out_ids: Vec<u32> = Vec::new();
        // Incremental O(N) token decoding: commit stable prefixes every 16 tokens so decode never
        // re-scans the entire history in O(N²).
        let mut committed_text = String::new();
        let mut committed_ids = 0usize;
        let r = session.generate(&ids, &sampling, max_tokens, &stop_ids, |step| {
            // Pausing holds the thread between tokens (the cache stays); time paused is not counted.
            busy += clock.elapsed().as_secs_f64();
            if pause.load(Ordering::SeqCst) {
                set(&|l| l.status = Status::Paused);
                while pause.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) && !quit.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                set(&|l| l.status = Status::Running);
            }
            clock = std::time::Instant::now();
            if stop_ids.contains(&step.token) {
                return modeldive_engine::inspect::Flow::Stop;
            }
            written += 1;
            out_ids.push(step.token);
            let piece = util::visible(&engine.tokenizer.decode(&[step.token], false));
            let window = &out_ids[committed_ids..];
            let mut tail = engine.tokenizer.decode(window, true);
            if window.len() >= 32 {
                let split = 16;
                let head = engine.tokenizer.decode(&window[..split], true);
                let rest = engine.tokenizer.decode(&window[split..], true);
                if !head.contains('\u{FFFD}') && !rest.contains('\u{FFFD}') && tail.len() == head.len() + rest.len() && tail.starts_with(&head) && tail.ends_with(&rest) {
                    committed_text.push_str(&head);
                    committed_ids += split;
                    tail = rest;
                }
            }
            let text = if committed_text.is_empty() {
                tail
            } else {
                let mut full = String::with_capacity(committed_text.len() + tail.len());
                full.push_str(&committed_text);
                full.push_str(&tail);
                full
            };
            let cache = (ids.len() + written) as u64 * kv_per_token + state;
            let (w, b) = (written, busy);
            set(&|l| {
                l.tokens.push((piece.clone(), step.probability));
                if l.tokens.len() > 256 {
                    l.tokens.remove(0);
                }
                l.text = text.clone();
                l.written = w;
                l.seconds = b;
                l.tokens_per_second = if b > 0.0 { w as f64 / b } else { 0.0 };
                l.cache_bytes = cache;
            });
            if stop.load(Ordering::SeqCst) || quit.load(Ordering::SeqCst) {
                modeldive_engine::inspect::Flow::Stop
            } else {
                modeldive_engine::inspect::Flow::Continue
            }
        });
        set(&|l| {
            l.status = Status::Ready;
            l.runs += 1;
            l.ended = now();
            if let Err(e) = &r {
                l.reason = e.to_string();
            }
        });
        if quit.load(Ordering::SeqCst) {
            break;
        }
    }
    if let Ok(mut s) = slot.lock() {
        *s = None;
    }
    drop(engine);
    set(&|l| l.status = Status::Unloaded);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_what_never_fits_and_queues_what_waits() {
        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_lm");
        let (need, _) = estimate(&tiny).unwrap();
        assert!(need > 0);
        TEST_BUDGET.store(need + need / 2, std::sync::atomic::Ordering::Relaxed);
        let mut s = Sessions::default();
        let (a, said) = s.add(&tiny).unwrap();
        assert_eq!(s.get(a).unwrap().status(), Status::Loading, "{said}");
        // A second copy does not fit beside the first: queued with a reason, started after unload drops.
        let (b, said) = s.add(&tiny).unwrap();
        assert_eq!(s.get(b).unwrap().status(), Status::Queued, "{said}");
        assert!(said.contains("Queued"), "{said}");
        s.unload(a).unwrap();
        let wait_drop = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while s.get(b).unwrap().status() == Status::Queued {
            assert!(std::time::Instant::now() < wait_drop, "queued session never started after unload");
            s.tick();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(matches!(s.get(b).unwrap().status(), Status::Loading | Status::Ready));
        TEST_BUDGET.store(1000, std::sync::atomic::Ordering::Relaxed);
        let (c, said) = s.add(&tiny).unwrap();
        assert_eq!(s.get(c).unwrap().status(), Status::Refused, "{said}");
        TEST_BUDGET.store(0, std::sync::atomic::Ordering::Relaxed);
        // The loaded one runs and writes tokens.
        let end = std::time::Instant::now() + std::time::Duration::from_secs(60);
        s.run(b, "The cat", 6, 0.0).unwrap();
        while s.get(b).unwrap().snapshot().runs == 0 {
            assert!(std::time::Instant::now() < end, "{:?}", s.get(b).unwrap().snapshot());
            s.tick();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let l = s.get(b).unwrap().snapshot();
        assert!(l.written > 0 && l.tokens_per_second > 0.0, "{l:?}");
        assert!(!s.xr_nodes().is_empty());
    }
}
