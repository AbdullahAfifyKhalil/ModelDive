//! Work that takes a while runs on its own thread, so the window never stops responding. Each job
//! reports progress and hands back its result when done; views poll their jobs every frame.

use crate::lang::{tr, trf};
use std::collections::VecDeque;
use std::sync::mpsc::{channel, sync_channel, Receiver, TrySendError};
use std::sync::{Arc, Mutex};

/// Everything running in the background right now, for the status bar.
struct Entry {
    id: u64,
    /// The API call (task id) whose work started this job, if any (`with_origin`).
    origin: Option<u64>,
    label: Arc<Mutex<String>>,
    progress: Progress,
    started: std::time::Instant,
}

static ACTIVE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// One running task as the status bar shows it.
pub struct Activity {
    pub id: u64,
    pub origin: Option<u64>,
    pub label: String,
    pub fraction: f32,
    pub message: String,
    pub seconds: f64,
}

/// A job that ended in an error, kept for the jobs popover ("Ask why this failed").
#[derive(Debug, Clone)]
pub struct Failure {
    pub label: String,
    pub error: String,
    /// The last progress message before it failed (what it was doing).
    pub doing: String,
    pub seconds: f64,
}

static FAILED: Mutex<Vec<Failure>> = Mutex::new(Vec::new());

/// A recently completed background job shown in the unified Jobs & Downloads popover.
#[derive(Debug, Clone)]
pub struct Completed {
    pub label: String,
    pub seconds: f64,
}

static COMPLETED: Mutex<Vec<Completed>> = Mutex::new(Vec::new());

pub fn record_completed(c: Completed) {
    if c.label.is_empty() {
        return;
    }
    if let Ok(mut list) = COMPLETED.lock() {
        list.push(c);
        let n = list.len();
        if n > 8 {
            list.drain(..n - 8);
        }
    }
}

pub fn completed() -> Vec<Completed> {
    COMPLETED.lock().map(|l| l.clone()).unwrap_or_default()
}

pub fn clear_completed() {
    if let Ok(mut l) = COMPLETED.lock() {
        l.clear();
    }
}

/// Record a failed job (the last five are kept).
pub fn record_failure(f: Failure) {
    if let Ok(mut list) = FAILED.lock() {
        list.push(f);
        let n = list.len();
        if n > 5 {
            list.drain(..n - 5);
        }
    }
}

/// Jobs that failed lately, oldest first.
pub fn failures() -> Vec<Failure> {
    FAILED.lock().map(|l| l.clone()).unwrap_or_default()
}

/// Forget a failure (dismissed in the popover).
pub fn dismiss_failure(i: usize) {
    if let Ok(mut l) = FAILED.lock() {
        if i < l.len() {
            l.remove(i);
        }
    }
}

/// What is running now, oldest first.
pub fn active() -> Vec<Activity> {
    ACTIVE
        .lock()
        .map(|list| {
            list.iter()
                .map(|e| {
                    let (fraction, message) = e.progress.get();
                    Activity { id: e.id, origin: e.origin, label: e.label.lock().map(|l| l.clone()).unwrap_or_default(), fraction, message, seconds: e.started.elapsed().as_secs_f64() }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Every running job's progress events since the last call: (job id, label, started, events).
/// The recorder turns each event into a frame (`recordings::sample_jobs`).
pub fn take_events() -> Vec<(u64, String, std::time::Instant, Vec<(f32, String, std::time::Instant)>)> {
    ACTIVE
        .lock()
        .map(|list| list.iter().map(|e| (e.id, e.label.lock().map(|l| l.clone()).unwrap_or_default(), e.started, e.progress.take_events())).collect())
        .unwrap_or_default()
}

/// Ask a running task to stop (it stops at its next check).
pub fn cancel(id: u64) {
    if let Ok(list) = ACTIVE.lock() {
        if let Some(e) = list.iter().find(|e| e.id == id) {
            e.progress.cancel();
        }
    }
}

/// Held by whatever is running the model, so model jobs run one at a time (in the order asked).
static MODEL: Mutex<()> = Mutex::new(());

/// What a model job is expected to need in free memory, for the open model: (bytes, model name).
/// Set from the open model's shape (`set_need`); without an estimate no job is refused.
static NEED: Mutex<Option<(u64, String)>> = Mutex::new(None);

/// Record what a job on the open model needs in free memory (working memory beyond the weights
/// that are already loaded or mapped).
pub fn set_need(bytes: u64, model: &str) {
    if let Ok(mut n) = NEED.lock() {
        *n = Some((bytes, model.to_string()));
    }
}

/// Why a model job should not start now, if free memory is below the open model's need.
fn short_of_memory() -> Option<String> {
    let (need, model) = NEED.lock().ok()?.clone()?;
    let free = modeldive_ui::sys::memory_available()?;
    (free < need).then(|| trf("Running {} needs about {} of free memory; {} is free now. Close other apps or wait for the running job, then try again.", &[&model, &crate::util::bytes(need as f64), &crate::util::bytes(free as f64)]))
}

/// Wait for the model to be free (polling `p.cancelled()` so cancelled jobs never turn into
/// stuck zombie threads), check there is memory to run, then run `f`.
fn with_model<R>(p: &Progress, f: impl FnOnce() -> R, refuse: impl FnOnce(String) -> R) -> R {
    let mut waited = false;
    let guard = loop {
        if p.cancelled() {
            return refuse(tr("Cancelled"));
        }
        match MODEL.try_lock() {
            Ok(g) => break g,
            Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                if !waited {
                    p.set(0.0, tr("Waiting for the model (another job is using it)"));
                    waited = true;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    };
    if p.cancelled() {
        return refuse(tr("Cancelled"));
    }
    if let Some(why) = short_of_memory() {
        return refuse(why);
    }
    let r = f();
    drop(guard);
    r
}

thread_local! {
    static ORIGIN: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with jobs it starts tagged as the work of API call (task) `origin`.
pub fn with_origin<R>(origin: Option<u64>, f: impl FnOnce() -> R) -> R {
    let before = ORIGIN.with(|o| o.replace(origin.or(o.get())));
    let r = f();
    ORIGIN.with(|o| o.set(before));
    r
}

/// Register a task; it leaves the list when the returned guard is dropped (its thread ends).
fn register(progress: &Progress) -> (Arc<Mutex<String>>, Guard) {
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let label = Arc::new(Mutex::new(String::new()));
    if let Ok(mut list) = ACTIVE.lock() {
        list.push(Entry { id, origin: ORIGIN.with(|o| o.get()), label: label.clone(), progress: progress.clone(), started: std::time::Instant::now() });
    }
    (label, Guard(id))
}

struct Guard(u64);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Ok(mut list) = ACTIVE.lock() {
            list.retain(|e| e.id != self.0);
        }
    }
}

/// Run an analysis that reports through its own progress object: its progress is shown on the
/// job, and cancelling the job cancels the analysis.
pub fn with_analysis<R>(p: &Progress, f: impl FnOnce(&modeldive_analysis::progress::Progress) -> R) -> R {
    struct DoneGuard(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for DoneGuard {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let progress = modeldive_analysis::progress::Progress::new();
    let watcher = progress.clone();
    let pp = p.clone();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let d2 = done.clone();
    let _done_guard = DoneGuard(done);
    let _ = std::thread::Builder::new().spawn(move || {
        while !d2.load(std::sync::atomic::Ordering::Relaxed) {
            let (k, msg, _) = watcher.snapshot();
            pp.set(k as f32, crate::lang::tr_dyn(&msg));
            if pp.cancelled() {
                watcher.cancel();
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    });
    f(&progress)
}

#[derive(Clone, Default)]
pub struct Progress {
    inner: Arc<Mutex<(f32, String)>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    /// Every `set` since the recorder last looked (fraction, message, when), so a job's recording
    /// has one frame per progress event, not one per frame the shell happened to draw.
    events: Arc<Mutex<VecDeque<(f32, String, std::time::Instant)>>>,
}

/// Progress events kept for the recorder between two looks (older ones are dropped).
const EVENTS_KEPT: usize = 4096;
/// Stack size for background job/stream threads (8 MiB instead of 64 MiB virtual/RSS bloat).
const WORKER_STACK_BYTES: usize = 8 << 20;
/// Bounded channel capacity for `Stream` backpressure.
const STREAM_CHANNEL_CAP: usize = 4096;
/// Safety cap on un-drained items accumulated inside `Stream::items`.
const MAX_STREAM_ITEMS: usize = 32_768;

impl Progress {
    /// A progress handle backed by a caller-owned cancellation flag.
    pub fn with_cancel(cancelled: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { cancelled, ..Self::default() }
    }
    pub fn set(&self, fraction: f32, message: impl Into<String>) {
        let message = message.into();
        if let Ok(mut e) = self.events.lock() {
            if e.len() >= EVENTS_KEPT {
                e.pop_front();
            }
            e.push_back((fraction, message.clone(), std::time::Instant::now()));
        }
        if let Ok(mut g) = self.inner.lock() {
            *g = (fraction, message);
        }
    }
    /// The progress events since the last call, oldest first.
    pub fn take_events(&self) -> Vec<(f32, String, std::time::Instant)> {
        self.events.lock().map(|mut e| e.drain(..).collect()).unwrap_or_default()
    }
    pub fn get(&self) -> (f32, String) {
        self.inner.lock().map(|g| g.clone()).unwrap_or_default()
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn cancel_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.cancelled.clone()
    }
}

pub struct Job<T> {
    rx: Receiver<Result<T, String>>,
    label: Arc<Mutex<String>>,
    pub result: Option<Result<T, String>>,
    pub progress: Progress,
    pub started: std::time::Instant,
}

impl<T> Drop for Job<T> {
    fn drop(&mut self) {
        self.progress.cancel();
    }
}

impl<T: Send + 'static> Job<T> {
    pub fn spawn(f: impl FnOnce(&Progress) -> Result<T, String> + Send + 'static) -> Job<T> {
        let (tx, rx) = channel();
        let progress = Progress::default();
        let p = progress.clone();
        let (label, guard) = register(&progress);
        let label_t = label.clone();
        let spawned = std::thread::Builder::new()
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || {
                let _guard = guard;
                let started = std::time::Instant::now();
                modeldive_engine::pool::below_interface();
                // Cancelling the job stops both core HTTP/IO loops and engine loops on this thread.
                let _core_stop = modeldive_core::stop::install(p.cancelled.clone());
                let _stop = modeldive_engine::stop::install(p.cancelled.clone());
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&p))).unwrap_or_else(|e| {
                    let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| tr("it stopped unexpectedly"));
                    Err(trf("Something went wrong: {}", &[&msg]))
                });
                let r = if p.cancelled() { r.map_err(|_| tr("Cancelled")) } else { r };
                match &r {
                    Ok(_) if !p.cancelled() => {
                        let label = label_t.lock().map(|l| l.clone()).unwrap_or_default();
                        record_completed(Completed { label, seconds: started.elapsed().as_secs_f64() });
                    }
                    Err(e) if !p.cancelled() => {
                        let label = label_t.lock().map(|l| l.clone()).unwrap_or_default();
                        record_failure(Failure { label, error: e.clone(), doing: p.get().1, seconds: started.elapsed().as_secs_f64() });
                    }
                    _ => {}
                }
                let _ = tx.send(r);
            });
        let result = match spawned {
            Ok(_) => None,
            Err(e) => Some(Err(trf("Could not start a background thread: {}", &[&e]))),
        };
        Job { rx, label, result, progress, started: std::time::Instant::now() }
    }

    /// A job that runs the model: it waits its turn (one model job at a time) and does not start
    /// when memory is nearly gone.
    pub fn spawn_model(f: impl FnOnce(&Progress) -> Result<T, String> + Send + 'static) -> Job<T> {
        Job::spawn(move |p| with_model(p, || f(p), Err))
    }

    /// Name the task for the status bar.
    pub fn named(self, label: &str) -> Self {
        if let Ok(mut l) = self.label.lock() {
            *l = label.to_string();
        }
        self
    }

    /// Ask it to stop.
    pub fn cancel(&self) {
        self.progress.cancel();
    }

    /// Collect the result if it has arrived. True while still running.
    pub fn running(&mut self) -> bool {
        if self.result.is_none() {
            match self.rx.try_recv() {
                Ok(r) => self.result = Some(r),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.result = Some(Err(if self.progress.cancelled() {
                        tr("Cancelled")
                    } else {
                        tr("The background task stopped unexpectedly")
                    }));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        self.result.is_none()
    }

    pub fn done(&mut self) -> Option<&Result<T, String>> {
        self.running();
        self.result.as_ref()
    }

    pub fn ok(&mut self) -> Option<&T> {
        match self.done() {
            Some(Ok(v)) => Some(v),
            _ => None,
        }
    }

    pub fn error(&mut self) -> Option<String> {
        match self.done() {
            Some(Err(e)) => Some(e.clone()),
            _ => None,
        }
    }
}

/// A stream of messages from a running thread (generation, long scans).
pub struct Stream<T> {
    rx: Receiver<T>,
    label: Arc<Mutex<String>>,
    pub items: Vec<T>,
    pub open: bool,
    pub progress: Progress,
}

impl<T> Drop for Stream<T> {
    fn drop(&mut self) {
        self.progress.cancel();
    }
}

impl<T: Send + 'static> Stream<T> {
    pub fn spawn(f: impl FnOnce(&dyn Fn(T) -> bool, &Progress) + Send + 'static) -> Stream<T> {
        let (tx, rx) = sync_channel::<T>(STREAM_CHANNEL_CAP);
        let progress = Progress::default();
        let p = progress.clone();
        let (label, guard) = register(&progress);
        let open = std::thread::Builder::new()
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || {
                let _guard = guard;
                modeldive_engine::pool::below_interface();
                let _core_stop = modeldive_core::stop::install(p.cancelled.clone());
                let _stop = modeldive_engine::stop::install(p.cancelled.clone());
                let send = |mut v: T| {
                    loop {
                        if p.cancelled() {
                            return false;
                        }
                        match tx.try_send(v) {
                            Ok(()) => return !p.cancelled(),
                            Err(TrySendError::Full(returned)) => {
                                v = returned;
                                std::thread::sleep(std::time::Duration::from_millis(5));
                            }
                            Err(TrySendError::Disconnected(_)) => return false,
                        }
                    }
                };
                if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&send, &p))) {
                    let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into());
                    crate::crash::log(crate::crash::Level::Warn, &format!("stream thread panicked: {msg}"));
                }
            })
            .is_ok();
        Stream { rx, label, items: Vec::new(), open, progress }
    }

    /// Name the task for the status bar.
    pub fn named(self, label: &str) -> Self {
        if let Ok(mut l) = self.label.lock() {
            *l = label.to_string();
        }
        self
    }

    /// A stream that runs the model, waiting its turn like `Job::spawn_model`. When it cannot
    /// start, `refused` turns the reason into the stream's last message.
    pub fn spawn_model(f: impl FnOnce(&dyn Fn(T) -> bool, &Progress) + Send + 'static, refused: impl FnOnce(String) -> T + Send + 'static) -> Stream<T> {
        Stream::spawn(move |send, p| {
            with_model(p, || f(send, p), |why| {
                send(refused(why));
            })
        })
    }

    /// Take what has arrived; false once the thread has finished and everything is read.
    pub fn pump(&mut self) -> bool {
        loop {
            match self.rx.try_recv() {
                Ok(v) => {
                    if self.items.len() >= MAX_STREAM_ITEMS {
                        let drop_n = MAX_STREAM_ITEMS / 4;
                        self.items.drain(..drop_n);
                    }
                    self.items.push(v);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return true,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.open = false;
                    return false;
                }
            }
        }
    }
}

/// Reports the two phases of writing text, for the status bar: reading the whole prompt at once
/// (prefill), then writing one token at a time (decode), with speeds for each.
pub struct GenProgress {
    progress: Progress,
    prompt: usize,
    max: usize,
    started: std::time::Instant,
    first: Option<std::time::Instant>,
    written: usize,
}

impl GenProgress {
    pub fn new(progress: &Progress, prompt: usize, max: usize) -> GenProgress {
        progress.set(0.0, trf("Prefill: reading {} prompt tokens", &[&prompt]));
        GenProgress { progress: progress.clone(), prompt, max: max.max(1), started: std::time::Instant::now(), first: None, written: 0 }
    }

    /// Call once per token written.
    pub fn step(&mut self) {
        self.written += 1;
        let now = std::time::Instant::now();
        let first = *self.first.get_or_insert(now);
        let prefill = (first - self.started).as_secs_f64();
        let decode = (now - first).as_secs_f64();
        let pp = if prefill > 0.0 { self.prompt as f64 / prefill } else { 0.0 };
        let tg = if decode > 0.0 { (self.written - 1) as f64 / decode } else { 0.0 };
        self.progress.set(
            self.written as f32 / self.max as f32,
            trf("Decode: token {} · {} tok/s · prefill {} tokens in {}s ({} tok/s)", &[&self.written, &format!("{:.1}", tg), &self.prompt, &format!("{:.2}", prefill), &format!("{:.0}", pp)]),
        );
    }
}

#[cfg(test)]
mod model_queue {
    use super::*;

    #[test]
    fn model_jobs_run_one_at_a_time() {
        let busy = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let most = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut jobs: Vec<Job<()>> = (0..4)
            .map(|_| {
                let (busy, most) = (busy.clone(), most.clone());
                Job::spawn_model(move |_| {
                    let now = busy.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    most.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    busy.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(())
                })
            })
            .collect();
        while jobs.iter_mut().any(|j| j.running()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(most.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
mod cancel_tests {
    use super::*;

    #[test]
    fn cancelling_a_job_stops_engine_loops() {
        let mut job = Job::spawn(|_| {
            // An engine call that would run for minutes: it checks the stop flag every step.
            for _ in 0..600_000 {
                modeldive_engine::stop::check().map_err(|e| e.to_string())?;
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
            Ok(())
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        job.cancel();
        let started = std::time::Instant::now();
        while job.done().is_none() {
            assert!(started.elapsed().as_secs() < 5, "the job did not stop");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(job.done().cloned(), Some(Err(tr("Cancelled"))));
    }
}
