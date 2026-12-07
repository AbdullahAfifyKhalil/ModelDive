//! Tasks: the long calls in flight or recently finished, readable from any thread (the HTTP
//! and MCP servers wait on them and stream their events) while the owner thread drives them.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::clients::Caller;
use super::scopes::Scope;
use super::{CallError, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Running,
    Done,
    Failed,
    Cancelled,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Running => "running",
            Status::Done => "done",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Task {
    pub id: u64,
    pub name: String,
    pub origin: String,
    /// Client id that started this task (None for trusted local GUI/CLI tasks).
    pub owner_client_id: Option<String>,
    pub status: Status,
    pub progress: f32,
    pub message: String,
    /// (sequence number, event): `{"type":"progress"|"partial"|"token"|"done", …}`.
    pub events: VecDeque<(u64, Json)>,
    pub next_seq: u64,
    pub result: Option<Result<Value, CallError>>,
    pub started: Instant,
    pub finished: Option<Instant>,
    pub cancel: bool,
    /// App jobs (`jobs::active`) this task started.
    pub jobs: Vec<u64>,
}

impl Task {
    /// Whether `caller` may read, stream events from, or cancel this task:
    /// trusted/local callers (`None` or `trusted`), `Scope::Admin` callers, or the owning client.
    pub fn can_access(&self, caller: Option<&Caller>) -> bool {
        let Some(c) = caller else { return true };
        if c.trusted || c.scopes.contains(&Scope::Admin) {
            return true;
        }
        self.owner_client_id.as_deref() == Some(c.id.as_str())
    }

    pub fn to_json(&self) -> Json {
        let mut j = obj! {
            "id" => format!("t{}", self.id), "capability" => self.name.clone(), "origin" => self.origin.clone(), "status" => self.status.name(),
            "progress" => self.progress as f64, "message" => self.message.clone(), "seconds" => self.finished.unwrap_or_else(Instant::now).duration_since(self.started).as_secs_f64(),
            "events" => self.next_seq,
        };
        match &self.result {
            Some(Ok(v)) => j.insert("result", v.with_image_inline()),
            Some(Err(e)) => j.insert("error", e.to_json().get("error").cloned().unwrap_or_default()),
            None => {}
        }
        j
    }
}

/// Events kept per task (older ones are dropped; a slow reader skips ahead).
const MAX_EVENTS: usize = 4000;
/// Finished tasks kept for reading back.
const KEEP_FINISHED: usize = 64;

#[derive(Default)]
pub struct Tasks {
    list: Mutex<(u64, Vec<Task>)>,
    changed: Condvar,
}

impl Tasks {
    /// The id the next `start` will give (tasks start only on the owner thread, so this is exact
    /// there): lets a view action tag the jobs it starts with its call before the task exists.
    pub fn next_id(&self) -> u64 {
        self.list.lock().map(|g| g.0 + 1).unwrap_or(0)
    }

    pub fn start(&self, name: &str, origin: &str) -> u64 {
        self.start_owned(name, origin, None)
    }

    pub fn start_owned(&self, name: &str, origin: &str, owner_client_id: Option<String>) -> u64 {
        let Ok(mut g) = self.list.lock() else { return 0 };
        g.0 += 1;
        let id = g.0;
        g.1.push(Task { id, name: name.to_string(), origin: origin.to_string(), owner_client_id, status: Status::Running, progress: 0.0, message: String::new(), events: VecDeque::new(), next_seq: 0, result: None, started: Instant::now(), finished: None, cancel: false, jobs: Vec::new() });
        // Forget the oldest finished ones.
        let finished = g.1.iter().filter(|t| t.status != Status::Running).count();
        if finished > KEEP_FINISHED {
            let mut drop = finished - KEEP_FINISHED;
            g.1.retain(|t| {
                if drop > 0 && t.status != Status::Running {
                    drop -= 1;
                    false
                } else {
                    true
                }
            });
        }
        id
    }

    pub fn with<R>(&self, id: u64, f: impl FnOnce(&mut Task) -> R) -> Option<R> {
        let mut g = self.list.lock().ok()?;
        let r = g.1.iter_mut().find(|t| t.id == id).map(f);
        drop(g);
        self.changed.notify_all();
        r
    }

    pub fn event(&self, id: u64, ev: Json) {
        self.with(id, |t| {
            t.events.push_back((t.next_seq, ev));
            t.next_seq += 1;
            if t.events.len() > MAX_EVENTS {
                t.events.pop_front();
            }
        });
    }

    pub fn progress(&self, id: u64, fraction: f32, message: &str) {
        self.with(id, |t| {
            if (t.progress - fraction).abs() > 0.004 || t.message != message {
                t.progress = fraction;
                t.message = message.to_string();
                let ev = obj! { "type" => "progress", "progress" => fraction as f64, "message" => message };
                t.events.push_back((t.next_seq, ev));
                t.next_seq += 1;
                if t.events.len() > MAX_EVENTS {
                    t.events.pop_front();
                }
            }
        });
    }

    pub fn finish(&self, id: u64, result: Result<Value, CallError>) {
        self.with(id, |t| {
            t.status = match &result {
                Ok(_) => Status::Done,
                Err(e) if e.code == "cancelled" => Status::Cancelled,
                Err(_) => Status::Failed,
            };
            t.progress = if t.status == Status::Done { 1.0 } else { t.progress };
            t.finished = Some(Instant::now());
            let ev = obj! { "type" => "done", "status" => t.status.name() };
            t.events.push_back((t.next_seq, ev));
            t.next_seq += 1;
            t.result = Some(result);
        });
    }

    /// Ask a task to stop (the owner carries it out on its next tick).
    pub fn cancel(&self, id: u64) -> bool {
        self.with(id, |t| {
            if t.status == Status::Running {
                t.cancel = true;
                true
            } else {
                false
            }
        })
        .unwrap_or(false)
    }

    pub fn get(&self, id: u64) -> Option<Task> {
        self.list.lock().ok()?.1.iter().find(|t| t.id == id).cloned()
    }

    pub fn list(&self) -> Vec<Task> {
        self.list.lock().map(|g| g.1.clone()).unwrap_or_default()
    }

    pub fn running(&self) -> usize {
        self.list.lock().map(|g| g.1.iter().filter(|t| t.status == Status::Running).count()).unwrap_or(0)
    }

    /// Events after `seq` (and whether the task has ended), waiting up to `wait` for news.
    pub fn events_after(&self, id: u64, seq: Option<u64>, wait: Duration) -> Option<(Vec<(u64, Json)>, bool)> {
        let deadline = Instant::now() + wait;
        let mut g = self.list.lock().ok()?;
        loop {
            let t = g.1.iter().find(|t| t.id == id)?;
            let new: Vec<(u64, Json)> = t.events.iter().filter(|(s, _)| seq.is_none_or(|q| *s > q)).cloned().collect();
            let ended = t.status != Status::Running;
            if !new.is_empty() || ended {
                return Some((new, ended));
            }
            let now = Instant::now();
            if now >= deadline {
                return Some((Vec::new(), false));
            }
            g = self.changed.wait_timeout(g, deadline - now).ok()?.0;
        }
    }
}

/// Parse a task id as the API shows it (`t12` or `12`).
pub fn parse_id(s: &str) -> Option<u64> {
    s.trim_start_matches('t').parse().ok()
}
