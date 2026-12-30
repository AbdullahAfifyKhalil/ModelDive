//! The single owner of the app state and the queue that reaches it.
//!
//! The `Studio` (views, Workspace, open model) lives on one thread: the window's, or the
//! headless owner's (`headless`). Server threads hold a `Handle` and send calls; the owner drains
//! them once per tick (`Studio::api_tick`, called every frame), runs quick ones at once and turns
//! long ones into tasks it polls on later ticks. Nothing else touches the Studio, so there are no
//! locks around app state, and what an API client changes is what the user sees.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::clients::Caller;
use super::confirm::Gate;
use super::scopes::Scope;
use super::pending::{Pending, Poll, TaskCtx};
use super::tasks::Tasks;
use super::{CallError, Capability, Value};
use crate::{ModelKind, Studio};

/// Authorization context attached to a dispatched catalog call so nested executors (`pipeline.run`,
/// `pipeline.run_script`) and task/assistant checks enforce the original caller's identity, scopes,
/// scope ceiling, and confirmer.
#[derive(Clone, Default)]
pub struct CallContext {
    pub caller: Option<Caller>,
    pub gate: Option<Gate>,
}

thread_local! {
    static CURRENT_CALL: RefCell<Option<(String, Option<CallContext>)>> = const { RefCell::new(None) };
}

fn with_call_context<R>(origin: &str, ctx: Option<CallContext>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<(String, Option<CallContext>)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CURRENT_CALL.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = CURRENT_CALL.with(|c| c.borrow_mut().replace((origin.to_string(), ctx)));
    let _g = Guard(prev);
    f()
}

/// The caller authorization context for the capability currently running on the owner thread.
pub fn current_context() -> Option<CallContext> {
    CURRENT_CALL.with(|c| c.borrow().as_ref().and_then(|(_, ctx)| ctx.clone()))
}

/// The origin label for the capability currently running on the owner thread.
pub fn current_origin() -> String {
    CURRENT_CALL.with(|c| c.borrow().as_ref().map(|(o, _)| o.clone()).unwrap_or_default())
}

/// Whether the caller of the capability now running may be shown something that is worth `scopes`:
/// the app itself and trusted local callers may, a client only when it holds them already.
pub fn may_see(scopes: &[Scope]) -> bool {
    let origin = current_origin();
    match current_context().and_then(|c| c.caller) {
        Some(c) => c.trusted || super::scopes::missing(scopes, &c.scopes).is_empty(),
        // A server that forgot to say who is asking gets nothing.
        None => !["http", "mcp", "headset", "xr"].iter().any(|p| origin.starts_with(p)),
    }
}

/// What a call turned into.
pub enum Started {
    Done(Value),
    Task(u64),
}

pub enum Msg {
    Call { name: String, args: Json, origin: String, ctx: Option<CallContext>, reply: Sender<Result<Started, CallError>> },
}

/// One line of the audit log.
#[derive(Debug, Clone)]
pub struct CallLog {
    pub when: String,
    pub origin: String,
    pub name: String,
    pub args: String,
    /// ok, error code, or "running" (a task).
    pub status: String,
    pub ms: f64,
    pub task: Option<u64>,
}

/// What every thread may read about the catalog without asking the owner.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    pub caps: Vec<Capability>,
    pub kind: Option<ModelKind>,
    pub model: Option<String>,
    pub path: Option<String>,
    /// Bumped when the open model (and so which capabilities apply) changes.
    pub generation: u64,
    pub views_here: Vec<String>,
}

impl Meta {
    pub fn find(&self, name: &str) -> Option<&Capability> {
        self.caps.iter().find(|c| c.name == name || c.tool_name() == name)
    }
}

/// Calls per minute a client may make (all clients together).
pub const RATE_PER_MINUTE: usize = 1200;

#[derive(Clone)]
pub struct Handle {
    tx: Sender<Msg>,
    pub queued: Arc<AtomicUsize>,
    pub tasks: Arc<Tasks>,
    pub log: Arc<Mutex<VecDeque<CallLog>>>,
    pub meta: Arc<RwLock<Meta>>,
    recent: Arc<Mutex<VecDeque<Instant>>>,
    /// Set while a client's view action runs (`on_behalf_of`): (origin, who asked).
    bound: Option<(String, CallContext)>,
}

impl Handle {
    /// This handle, limited to what the client behind `ctx` may do: its plain `call`s are checked
    /// as if that client had made them. A view action that starts other calls (Serve's Try it, a
    /// canvas run, a script, Watch mode) gets such a handle, so that it cannot be used to reach
    /// what the client itself could not.
    fn on_behalf_of(&self, origin: &str, ctx: &CallContext) -> Handle {
        Handle { bound: ctx.caller.is_some().then(|| (origin.to_string(), ctx.clone())), ..self.clone() }
    }

    /// A call refused before it ran (missing scope, denied or unanswered in the window) goes
    /// into the audit log too, with the reason.
    pub fn log_refused(&self, origin: &str, name: &str, args: &Json, e: &CallError) {
        let mut a = args.to_compact();
        if a.len() > 300 {
            let cut = (0..=300).rev().find(|i| a.is_char_boundary(*i)).unwrap_or(0);
            a.truncate(cut);
        }
        if let Ok(mut l) = self.log.lock() {
            l.push_back(CallLog { when: crate::bench::now_string(), origin: origin.to_string(), name: name.to_string(), args: a, status: format!("{}: {}", e.code, e.message), ms: 0.0, task: None });
            while l.len() > 300 {
                l.pop_front();
            }
        }
    }

    pub fn meta(&self) -> Meta {
        self.meta.read().map(|m| m.clone()).unwrap_or_default()
    }

    fn rate_ok(&self) -> bool {
        let Ok(mut r) = self.recent.lock() else { return true };
        let now = Instant::now();
        while r.front().is_some_and(|t| now.duration_since(*t) > Duration::from_secs(60)) {
            r.pop_front();
        }
        if r.len() >= RATE_PER_MINUTE {
            return false;
        }
        r.push_back(now);
        true
    }

    /// Validate arguments and file paths BEFORE `Gate::check` / `Confirmer::ask` so malformed
    /// calls or forbidden private paths fail immediately without prompting the user.
    pub fn preflight(&self, name: &str, args: &Json) -> Result<Capability, CallError> {
        let meta = self.meta();
        let cap = meta
            .find(name)
            .cloned()
            .ok_or_else(|| CallError::new("not_found", format!("no capability named {name}; GET /v1/capabilities lists them")))?;
        super::spec::validate(&cap.params, args).map_err(CallError::bad)?;
        check_paths(&cap, args)?;
        Ok(cap)
    }

    /// Send a call to the owner; a quick one comes back done, a long one as a task id.
    pub fn call(&self, name: &str, args: Json, origin: &str) -> Result<Started, CallError> {
        if let Some((outer, ctx)) = &self.bound {
            return self.call_checked(name, args, &format!("{outer} -> {origin}"), ctx.caller.clone(), &ctx.gate.clone().unwrap_or_default());
        }
        self.call_with_ctx(name, args, origin, None)
    }

    /// Send a call to the owner with caller authorization context attached (for task ownership,
    /// `assistant.open` guards, and nested pipeline authorization).
    pub fn call_with_ctx(&self, name: &str, args: Json, origin: &str, ctx: Option<CallContext>) -> Result<Started, CallError> {
        if !self.rate_ok() {
            return Err(CallError::new("rate_limited", format!("more than {RATE_PER_MINUTE} calls in a minute; slow down")));
        }
        let (reply, rx) = channel();
        self.queued.fetch_add(1, Ordering::SeqCst);
        if self.tx.send(Msg::Call { name: name.to_string(), args, origin: origin.to_string(), ctx, reply }).is_err() {
            self.queued.fetch_sub(1, Ordering::SeqCst);
            return Err(CallError::new("unavailable", "the app is not running"));
        }
        modeldive_ui::wake();
        rx.recv_timeout(Duration::from_secs(300)).map_err(|_| CallError::new("unavailable", "the app did not answer (is the window frozen?)"))?
    }

    /// Run `preflight` + `Gate::check` under `caller`/`gate`, then dispatch with `CallContext`.
    pub fn call_checked(&self, name: &str, args: Json, origin: &str, caller: Option<Caller>, gate: &Gate) -> Result<Started, CallError> {
        let cap = self.preflight(name, &args)?;
        if let Err(e) = gate.check(caller.as_ref(), &cap, &args) {
            self.log_refused(origin, &cap.name, &args, &e);
            return Err(e);
        }
        self.call_with_ctx(&cap.name, args, origin, Some(CallContext { caller, gate: Some(gate.clone()) }))
    }

    /// Call and wait for the result, passing each task event to `on_event` (progress, partial
    /// results, tokens). `timeout` bounds the wait; the task keeps running after it.
    pub fn call_wait(&self, name: &str, args: Json, origin: &str, timeout: Duration, on_event: &mut dyn FnMut(u64, &Json) -> bool) -> Result<Value, CallError> {
        match self.call(name, args, origin)? {
            Started::Done(v) => Ok(v),
            Started::Task(id) => self.wait_task(id, timeout, on_event),
        }
    }

    /// Checked variant of `call_wait`: runs `preflight` + `Gate::check` and threads caller context.
    #[allow(clippy::too_many_arguments)]
    pub fn call_wait_checked(&self, name: &str, args: Json, origin: &str, caller: Option<Caller>, gate: &Gate, timeout: Duration, on_event: &mut dyn FnMut(u64, &Json) -> bool) -> Result<Value, CallError> {
        match self.call_checked(name, args, origin, caller, gate)? {
            Started::Done(v) => Ok(v),
            Started::Task(id) => self.wait_task(id, timeout, on_event),
        }
    }

    pub fn wait_task(&self, id: u64, timeout: Duration, on_event: &mut dyn FnMut(u64, &Json) -> bool) -> Result<Value, CallError> {
        let deadline = Instant::now() + timeout;
        let mut seq = None;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let Some((events, ended)) = self.tasks.events_after(id, seq, left.min(Duration::from_millis(500))) else { return Err(CallError::new("not_found", "the task is gone")) };
            for (s, ev) in &events {
                seq = Some(*s);
                if !on_event(id, ev) {
                    // The listener went away: the client cancelled.
                    self.tasks.cancel(id);
                }
            }
            if ended {
                return self.tasks.get(id).and_then(|t| t.result).unwrap_or_else(|| Err(CallError::failed("no result")));
            }
            if Instant::now() >= deadline {
                return Err(CallError::new("timeout", format!("still running as task t{id}; follow /v1/jobs/t{id}/events")));
            }
        }
    }
}

/// A long call, with the context it was made in (its later ticks run in it too).
struct InFlight {
    id: u64,
    work: Box<dyn Pending>,
    origin: String,
    ctx: Option<CallContext>,
}

/// The owner's side: the queue, the long calls in flight.
pub struct Owner {
    rx: Receiver<Msg>,
    inbox: VecDeque<Msg>,
    pub handle: Handle,
    pending: Vec<InFlight>,
    seen_model: Option<String>,
    built: bool,
}

impl Default for Owner {
    fn default() -> Self {
        Owner::new()
    }
}

impl Owner {
    pub fn new() -> Owner {
        let (tx, rx) = channel();
        let handle = Handle { tx, queued: Arc::new(AtomicUsize::new(0)), tasks: Arc::new(Tasks::default()), log: Arc::new(Mutex::new(VecDeque::new())), meta: Arc::new(RwLock::new(Meta::default())), recent: Arc::new(Mutex::new(VecDeque::new())), bound: None };
        Owner { rx, inbox: VecDeque::new(), handle, pending: Vec::new(), seen_model: None, built: false }
    }

    /// Block up to `d` for the next call (headless owner, when idle).
    pub fn wait(&mut self, d: Duration) {
        if self.inbox.is_empty() {
            if let Ok(m) = self.rx.recv_timeout(d) {
                self.inbox.push_back(m);
            }
        }
    }

    pub fn active(&self) -> bool {
        !self.pending.is_empty() || !self.inbox.is_empty() || self.handle.queued.load(Ordering::SeqCst) > 0
    }

    fn log(&self, entry: CallLog) {
        if let Ok(mut l) = self.handle.log.lock() {
            l.push_back(entry);
            while l.len() > 300 {
                l.pop_front();
            }
        }
    }

    /// Keep the shared catalog in step with the open model.
    fn refresh(&mut self, s: &Studio) {
        let path = s.ctx.model.as_ref().map(|m| m.path.display().to_string());
        if self.built && path == self.seen_model {
            return;
        }
        self.built = true;
        self.seen_model = path.clone();
        let caps = super::build(&s.view_infos());
        if let Ok(mut m) = self.handle.meta.write() {
            m.caps = caps;
            m.kind = s.ctx.model.as_ref().map(|m| m.kind);
            m.model = s.ctx.model.as_ref().map(|m| m.name());
            m.path = path;
            m.generation += 1;
            m.views_here = s.ctx.views_here.iter().map(|v| v.to_string()).collect();
        }
    }

    fn dispatch(&mut self, s: &mut Studio, msg: Msg) {
        let Msg::Call { name, args, origin, ctx, reply } = msg;
        let started = Instant::now();
        let meta = self.handle.meta();
        let args_text: String = args.to_compact().chars().take(160).collect();
        let owner_client_id = ctx.as_ref().and_then(|c| c.caller.as_ref().map(|w| w.id.clone()));
        let kept = ctx.clone();
        let r = with_call_context(&origin, ctx, || -> Result<Started, CallError> {
            let cap = meta.find(&name).cloned().ok_or_else(|| CallError::new("not_found", format!("no capability named {name}; GET /v1/capabilities lists them")))?;
            super::spec::validate(&cap.params, &args).map_err(CallError::bad)?;
            let kind = s.ctx.model.as_ref().map(|m| m.kind);
            if cap.needs_model && !cap.model_optional && kind.is_none() {
                return Err(CallError::new("no_model", "no model is open; call model.open first"));
            }
            if !cap.applies(kind) {
                return Err(CallError::new("not_applicable", format!("{} is for {} models; the open model is {}", cap.name, cap.kinds.join(", "), kind.map(super::spec::kind_slug).unwrap_or("none"))));
            }
            check_paths(&cap, &args)?;
            let outcome = match cap.view {
                Some((view, action)) => {
                    // Jobs the action starts belong to this call (its task id, when it is long).
                    let origin = cap.long.then(|| self.handle.tasks.next_id());
                    crate::jobs::with_origin(origin, || view_action(s, view, action, &args, cap.long))?
                }
                None => match super::app_caps::call(s, &cap.name, &args) {
                    Some(r) => r?,
                    None => super::token_caps::call(s, &cap.name, &args).or_else(|| super::runners::call(s, &cap.name, &args)).or_else(|| crate::pipeline::caps::call(s, &cap.name, &args)).ok_or_else(|| CallError::new("not_found", format!("{} has no implementation", cap.name)))??,
                },
            };
            Ok(match outcome {
                Outcome::Done(v) => Started::Done(v),
                Outcome::Pending(p) => {
                    let id = self.handle.tasks.start_owned(&cap.name, &origin, owner_client_id);
                    self.pending.push(InFlight { id, work: p, origin: origin.clone(), ctx: kept });
                    Started::Task(id)
                }
            })
        });
        let (status, task) = match &r {
            Ok(Started::Done(_)) => ("ok".to_string(), None),
            Ok(Started::Task(id)) => ("running".to_string(), Some(*id)),
            Err(e) => (e.code.to_string(), None),
        };
        self.log(CallLog { when: crate::bench::now_string(), origin, name, args: args_text, status, ms: started.elapsed().as_secs_f64() * 1000.0, task });
        let _ = reply.send(r);
    }

    fn poll(&mut self, s: &mut Studio) {
        let mut i = 0;
        while i < self.pending.len() {
            let id = self.pending[i].id;
            let cancel = self.handle.tasks.get(id).is_none_or(|t| t.cancel);
            let cx = TaskCtx { tasks: &self.handle.tasks, id };
            let call = &mut self.pending[i];
            let result = with_call_context(&call.origin, call.ctx.clone(), || {
                if cancel {
                    call.work.cancel(s);
                    Poll::Done(Err(CallError::new("cancelled", "cancelled")))
                } else {
                    call.work.poll(s, &cx)
                }
            });
            match result {
                Poll::Wait => i += 1,
                Poll::Then(p) => {
                    self.pending[i].work = p;
                    i += 1;
                }
                Poll::Done(r) => {
                    let status = match &r {
                        Ok(_) => "ok".to_string(),
                        Err(e) => e.code.to_string(),
                    };
                    self.handle.tasks.finish(id, r);
                    if let Ok(mut l) = self.handle.log.lock() {
                        if let Some(e) = l.iter_mut().rev().find(|e| e.task == Some(id)) {
                            e.status = status;
                            e.ms = self.handle.tasks.get(id).map_or(0.0, |t| t.started.elapsed().as_secs_f64() * 1000.0);
                        }
                    }
                    self.pending.remove(i);
                }
            }
        }
    }
}

pub enum Outcome {
    Done(Value),
    Pending(Box<dyn Pending>),
}

/// File parameters: what is read must exist; what is written must be a new file (or
/// `overwrite`), never the app's private settings.
pub(crate) fn check_paths(cap: &Capability, args: &Json) -> Result<(), CallError> {
    let has_overwrite = cap.params.iter().any(|p| p.name == "overwrite");
    let overwrite = args.get("overwrite").and_then(Json::as_bool).unwrap_or(false);
    let action = cap.name.rsplit('.').next().unwrap_or("");
    let pure_writer = cap.writes && matches!(action, "save" | "export" | "write" | "record");
    for p in cap.params.iter().filter(|p| p.ty == super::spec::Ty::Path) {
        let Some(v) = args.get(p.name).and_then(Json::as_str) else { continue };
        let target = p.name == "save_to"
            || (cap.writes && matches!(p.name, "file" | "out"))
            || (pure_writer && has_overwrite && p.name == "path")
            || (p.name == "file" && super::scopes::exports_room(&cap.name, args));
        if target && has_overwrite {
            super::util::writable(v, overwrite)?;
        } else if target || matches!(p.name, "output" | "out") || (pure_writer && matches!(p.name, "path" | "folder")) {
            super::util::output_path(v)?;
        } else if !(cap.name == "model.open" && p.name == "path" && super::scopes::is_remote_uri(v)) {
            super::util::readable(v)?;
        }
    }
    // Words that may also name a file (a run id or its rows file, a session or its .json, a list of
    // models): a private place is refused there too, whatever the parameter is called.
    match args {
        Json::Object(fields) => fields.iter().try_for_each(|(_, v)| no_private_file(v)),
        _ => Ok(()),
    }
}

/// Refuse a value that names an existing private file or folder, by itself or in a list.
fn no_private_file(v: &Json) -> Result<(), CallError> {
    match v {
        Json::Str(s) => {
            let named = |p: &str| -> Result<(), CallError> {
                let p = p.trim();
                let path = match p.strip_prefix("~/") {
                    Some(rest) => crate::settings::home_dir().join(rest),
                    None => std::path::PathBuf::from(p.strip_prefix("file://").unwrap_or(p)),
                };
                if p.is_empty() || p.len() > 4096 || p.contains('\0') || !path.exists() {
                    return Ok(());
                }
                super::util::refuse_private(&path)
            };
            // Long texts (a prompt, a script) are not names of files.
            if s.len() > 16 << 10 {
                return Ok(());
            }
            named(s)?;
            s.split([',', ';', '|', '\n']).filter(|p| p.len() < s.len()).try_for_each(named)
        }
        Json::Array(a) => a.iter().try_for_each(no_private_file),
        Json::Object(f) => f.iter().try_for_each(|(_, v)| no_private_file(v)),
        _ => Ok(()),
    }
}

/// A view action: the view is shown (so its work runs and the user sees it), then asked.
fn view_action(s: &mut Studio, view: &'static str, action: &'static str, args: &Json, long: bool) -> Result<Outcome, CallError> {
    // Asking for headset mode's status (the CLI polls it every 2 s) must not pull the window
    // away from the view a headset or the user is on.
    // The Models view acts on extra model sessions: a headset or client asking it must not move the window either.
    // Only reading a view does not go there either, nor does moving a replay on by a step: a late step
    // would bring back the view just left.
    let reads = s.views.iter().find(|v| v.name().eq_ignore_ascii_case(view)).is_some_and(|v| v.actions().iter().any(|a| a.name == action && a.read_only));
    let quiet = reads || matches!(action, "step" | "replay") || (view == "Headset" && action == "status") || view == "Models";
    if !quiet && !s.current().eq_ignore_ascii_case(view) {
        s.go(crate::workspace::Target { view: view.to_string(), ..Default::default() });
    }
    // The prompt is shared by every view (Workspace): a prompt given to one view's action is
    // the prompt, or the view's prompt sync would pull the older one back on its next frame.
    if let Some(p) = args.get("prompt").and_then(Json::as_str) {
        s.ctx.ws.set_prompt(p);
    }
    // The view only takes its own arguments.
    let mut args = args.clone();
    if let Json::Object(f) = &mut args {
        f.retain(|(k, _)| k != "overwrite" || action != "save");
    }
    // Long work on a language model's engine (Edit, fine-tuning) waits for the engine to load
    // instead of answering "still loading" (a pipeline calls right after opening the model).
    let needs_engine = long && (view == "Edit" || (view == "Train" && action.starts_with("ft_"))) && s.ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::TextGeneration);
    if needs_engine && s.ctx.model.as_mut().and_then(|m| m.engine()).is_none() {
        let a = args.clone();
        return Ok(Outcome::Pending(Box::new(super::pending::WaitThen {
            ready: move |st: &mut Studio| {
                st.ctx.model.as_mut()?.engine()?;
                Some(view_action(st, view, action, &a, long).map(|o| match o {
                    Outcome::Pending(p) => p,
                    Outcome::Done(v) => Box::new(super::pending::Ready(Some(v))) as Box<dyn Pending>,
                }))
            },
            started: Instant::now(),
            what: "the model",
        })));
    }
    // What the action starts through the catalog is done for this caller, with its scopes.
    let own = s.ctx.api.clone();
    if let (Some(h), Some(c)) = (&own, current_context()) {
        s.ctx.api = Some(h.on_behalf_of(&current_origin(), &c));
    }
    let said = s.act(view, action, &args);
    s.ctx.api = own;
    let said = said.ok_or_else(|| CallError::new("not_applicable", format!("the {view} view did not take \"{action}\" with these arguments (does it apply to this model?)")))?;
    if long {
        return Ok(Outcome::Pending(Box::new(super::pending::ViewWait::new(view, action, said, Duration::from_secs(1800)))));
    }
    let mut j = obj! { "view" => view, "action" => action, "message" => said, "context" => s.view_context(view), "done" => true };
    let mut data = s.view_data(view);
    if view == "Headset" && may_see(&[Scope::Modify, Scope::Run]) {
        // `Headset::data` leaves the code out: it lets whoever has it pair, which gives a token
        // with these scopes.
        if let (Json::Object(entries), Some(info)) = (&mut data, &s.ctx.xr.info) {
            if let Some((_, running)) = entries.iter_mut().find(|(k, _)| k == "running") {
                running.insert("pair_code", info.code.as_str());
            }
        }
    }
    if !data.is_null() {
        j.insert("data", data);
    }
    Ok(Outcome::Done(Value::json(j)))
}

impl Studio {
    /// Carry out the API calls waiting (once per frame, and on the headless owner's loop).
    /// True when it answered at least one call.
    pub fn api_tick(&mut self) -> bool {
        if self.in_snapshot {
            return false;
        }
        let Some(mut owner) = self.api.take() else { return false };
        owner.refresh(self);
        while let Ok(m) = owner.rx.try_recv() {
            owner.inbox.push_back(m);
        }
        let busy_before = !owner.pending.is_empty();
        let mut n = 0;
        while n < 16 {
            let Some(m) = owner.inbox.pop_front() else { break };
            owner.handle.queued.fetch_sub(1, Ordering::SeqCst);
            owner.dispatch(self, m);
            n += 1;
            // A call may have opened a model: the next call sees the new catalog.
            owner.refresh(self);
        }
        owner.poll(self);
        owner.refresh(self);
        if n > 0 || busy_before {
            super::events::bump();
        }
        self.api = Some(owner);
        n > 0
    }

    /// The catalog's handle (for the server, the assistant and tests).
    pub fn api_handle(&self) -> Option<Handle> {
        self.api.as_ref().map(|o| o.handle.clone())
    }

    pub fn api_active(&self) -> bool {
        self.api.as_ref().is_some_and(|o| o.active())
    }

    /// Wait for the next call up to `d` (headless owner when idle).
    pub fn api_wait(&mut self, d: Duration) {
        if let Some(o) = self.api.as_mut() {
            o.wait(d);
        }
    }
}
