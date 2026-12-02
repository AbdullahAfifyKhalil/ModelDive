//! Long calls while they run: each is polled by the owner thread once per tick (a frame in the
//! window) until it has a result.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::tasks::Tasks;
use super::{CallError, Value};
use crate::jobs::{Job, Progress};
use crate::Studio;

pub enum Poll {
    Wait,
    Done(Result<Value, CallError>),
    /// Carry on as another pending call (a runner finished loading; now run it).
    Then(Box<dyn Pending>),
}

/// What a pending call may report while it runs.
pub struct TaskCtx<'a> {
    pub tasks: &'a Tasks,
    pub id: u64,
}

impl TaskCtx<'_> {
    pub fn progress(&self, fraction: f32, message: &str) {
        self.tasks.progress(self.id, fraction, message);
    }
    pub fn event(&self, ev: Json) {
        self.tasks.event(self.id, ev);
    }
    pub fn jobs(&self, ids: &[u64]) {
        self.tasks.with(self.id, |t| {
            for i in ids {
                if !t.jobs.contains(i) {
                    t.jobs.push(*i);
                }
            }
        });
    }
}

pub trait Pending {
    fn poll(&mut self, studio: &mut Studio, cx: &TaskCtx) -> Poll;
    fn cancel(&mut self, _studio: &mut Studio) {}
}

/// Waits for a view to finish what an action started: at least a few frames, then until the
/// view is not busy and the app jobs it started have ended. Sends the view's context as a
/// partial result when it changes (at most twice a second).
pub struct ViewWait {
    pub view: &'static str,
    pub action: &'static str,
    pub message: String,
    frames: u32,
    quiet: u32,
    started: Instant,
    timeout: Duration,
    before: HashSet<u64>,
    mine: Vec<u64>,
    last_context: String,
    last_sent: Instant,
}

impl ViewWait {
    pub fn new(view: &'static str, action: &'static str, message: String, timeout: Duration) -> ViewWait {
        let before = crate::jobs::active().iter().map(|a| a.id).collect();
        ViewWait { view, action, message, frames: 0, quiet: 0, started: Instant::now(), timeout, before, mine: Vec::new(), last_context: String::new(), last_sent: Instant::now() }
    }
    fn result(&self, studio: &Studio, done: bool) -> Value {
        let png = studio.views.iter().find(|v| v.name() == self.view).and_then(|v| v.output_png());
        let mut json = obj! { "view" => self.view, "action" => self.action, "message" => self.message.clone(), "context" => studio.view_context(self.view), "done" => done };
        let data = studio.view_data(self.view);
        if !data.is_null() {
            json.insert("data", data);
        }
        Value { json, png }
    }
}

impl Pending for ViewWait {
    fn poll(&mut self, studio: &mut Studio, cx: &TaskCtx) -> Poll {
        self.frames += 1;
        // Exact attribution: jobs tagged with this call's id (started by the action, or by the
        // view while drawing for it — `Studio::frame` tags the view's draws).
        studio.view_origin.insert(self.view, cx.id);
        let active = crate::jobs::active();
        for a in &active {
            if a.origin == Some(cx.id) && !self.mine.contains(&a.id) {
                self.mine.push(a.id);
            }
        }
        let _ = &self.before;
        cx.jobs(&self.mine);
        let mine: Vec<&crate::jobs::Activity> = active.iter().filter(|a| self.mine.contains(&a.id)).collect();
        if let Some(a) = mine.first() {
            cx.progress(a.fraction.clamp(0.0, 1.0), &format!("{} {}", a.label, a.message));
        }
        let busy = studio.views.iter().find(|v| v.name() == self.view).is_some_and(|v| v.busy()) || !mine.is_empty() || studio.ctx.opening.is_some();
        if self.last_sent.elapsed() > Duration::from_millis(500) {
            let ctx = studio.view_context(self.view);
            if ctx != self.last_context {
                cx.event(obj! { "type" => "partial", "context" => ctx.clone() });
                self.last_context = ctx;
            }
            self.last_sent = Instant::now();
        }
        if self.frames >= 3 && !busy {
            self.quiet += 1;
        } else {
            self.quiet = 0;
        }
        if self.quiet >= 3 {
            studio.view_origin.remove(self.view);
            return Poll::Done(Ok(self.result(studio, true)));
        }
        if self.started.elapsed() > self.timeout {
            studio.view_origin.remove(self.view);
            return Poll::Done(Ok(self.result(studio, false)));
        }
        Poll::Wait
    }
    fn cancel(&mut self, studio: &mut Studio) {
        studio.view_origin.remove(self.view);
        for id in &self.mine {
            crate::jobs::cancel(*id);
        }
    }
}

/// Waits for a model to open.
pub struct OpenWait {
    pub path: String,
}

impl Pending for OpenWait {
    fn poll(&mut self, studio: &mut Studio, cx: &TaskCtx) -> Poll {
        if let Some(j) = studio.ctx.opening.as_ref() {
            let (f, m) = j.progress.get();
            cx.progress(f, &m);
            return Poll::Wait;
        }
        match &studio.ctx.model {
            Some(m) if studio.ctx.notice.is_none() || m.path.display().to_string() == self.path || self.path.contains("://") => Poll::Done(Ok(Value::json(super::app_caps::model_json(m)))),
            _ => Poll::Done(Err(CallError::failed(studio.ctx.notice.as_ref().map(|n| n.0.clone()).unwrap_or_else(|| "the model did not open".into())))),
        }
    }
    fn cancel(&mut self, studio: &mut Studio) {
        if let Some(j) = studio.ctx.opening.take() {
            j.cancel();
        }
    }
}

/// Partial results a job thread sends (tokens as they are written).
pub type Sink = Arc<Mutex<Vec<Json>>>;

/// Runs work on a job thread (the model queue for model work) and waits for it.
pub struct JobWait {
    job: Job<Value>,
    sink: Sink,
}

impl JobWait {
    pub fn model(label: &str, f: impl FnOnce(&Progress, &Sink) -> Result<Value, String> + Send + 'static) -> JobWait {
        let sink: Sink = Arc::new(Mutex::new(Vec::new()));
        let s2 = sink.clone();
        let job = Job::spawn_model(move |p| f(p, &s2)).named(label);
        JobWait { job, sink }
    }
    pub fn plain(label: &str, f: impl FnOnce(&Progress, &Sink) -> Result<Value, String> + Send + 'static) -> JobWait {
        let sink: Sink = Arc::new(Mutex::new(Vec::new()));
        let s2 = sink.clone();
        let job = Job::spawn(move |p| f(p, &s2)).named(label);
        JobWait { job, sink }
    }
}

impl Pending for JobWait {
    fn poll(&mut self, _studio: &mut Studio, cx: &TaskCtx) -> Poll {
        if let Ok(mut s) = self.sink.lock() {
            for ev in s.drain(..) {
                cx.event(ev);
            }
        }
        if self.job.running() {
            let (f, m) = self.job.progress.get();
            cx.progress(f, &m);
            return Poll::Wait;
        }
        match self.job.result.take() {
            Some(Ok(v)) => Poll::Done(Ok(v)),
            Some(Err(e)) if self.job.progress.cancelled() => Poll::Done(Err(CallError::new("cancelled", e))),
            Some(Err(e)) => Poll::Done(Err(CallError::failed(e))),
            None => Poll::Done(Err(CallError::failed("the job ended without a result"))),
        }
    }
    fn cancel(&mut self, _studio: &mut Studio) {
        self.job.cancel();
    }
}

/// Waits until `ready` has something to run (a runner loading), then runs it.
pub struct WaitThen<F: FnMut(&mut Studio) -> Option<Result<Box<dyn Pending>, CallError>>> {
    pub ready: F,
    pub started: Instant,
    pub what: &'static str,
}

impl<F: FnMut(&mut Studio) -> Option<Result<Box<dyn Pending>, CallError>>> Pending for WaitThen<F> {
    fn poll(&mut self, studio: &mut Studio, cx: &TaskCtx) -> Poll {
        match (self.ready)(studio) {
            Some(Ok(p)) => Poll::Then(p),
            Some(Err(e)) => Poll::Done(Err(e)),
            None if self.started.elapsed() > Duration::from_secs(1800) => Poll::Done(Err(CallError::new("timeout", format!("{} did not load", self.what)))),
            None => {
                cx.progress(0.0, &format!("Loading {}", self.what));
                Poll::Wait
            }
        }
    }
}

/// A result already in hand, as a pending call (for `WaitThen` chains that end at once).
pub struct Ready(pub Option<Value>);

impl Pending for Ready {
    fn poll(&mut self, _studio: &mut Studio, _cx: &TaskCtx) -> Poll {
        Poll::Done(self.0.take().ok_or_else(|| CallError::failed("no result")))
    }
}
