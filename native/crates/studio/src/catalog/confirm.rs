//! Access checks for calls from clients: scopes first (always), then — when the window is open
//! — an in-window confirmation for calls that change state, write files or reach the network,
//! unless the client has a standing approval for that capability. The sheet does not block the
//! window; the asking connection waits up to `timeout`, after which the call is denied.
//! Headless servers never prompt: scopes alone decide (plus `--allow`, which narrows or widens
//! what the app token and unscoped local callers may do).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::Json;

use super::clients::{Caller, Clients};
use super::scopes;
use super::{CallError, Capability};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Once,
    Always,
    Deny,
    /// Nobody answered in time (treated as Deny, logged as such).
    TimedOut,
}

/// One question on the sheet.
#[derive(Debug, Clone)]
pub struct Ask {
    pub id: u64,
    pub client: String,
    pub client_id: String,
    pub capability: String,
    pub title: String,
    pub arguments: String,
    pub asked: Instant,
}

struct Waiting {
    ask: Ask,
    reply: Sender<Answer>,
}

pub struct Confirmer {
    queue: Mutex<Vec<Waiting>>,
    window: AtomicBool,
    next: AtomicU64,
    pub timeout: Duration,
}

/// Maximum pending confirmation questions overall and per client (anti-flood DoS).
const MAX_PENDING_TOTAL: usize = 16;
const MAX_PENDING_PER_CLIENT: usize = 2;

/// High-risk argument keys always surfaced untruncated at the top of the confirmation text.
const HIGH_RISK_FIELDS: &[&str] = &["path", "file", "folder", "save_to", "output", "out", "overwrite", "url", "repo", "scopes", "key", "image", "send", "confirm"];

fn format_ask_args(args: &Json) -> String {
    let mut head = Vec::new();
    let mut rest = Vec::new();
    if let Json::Object(fields) = args {
        for &k in HIGH_RISK_FIELDS {
            if let Some((_, v)) = fields.iter().find(|(fk, _)| fk == k) {
                let mut vs = v.to_compact();
                // Keep security-relevant targets readable untruncated (sanity cap 4 KiB).
                if vs.len() > 4096 {
                    let cut = (0..=4096).rev().find(|i| vs.is_char_boundary(*i)).unwrap_or(0);
                    vs.truncate(cut);
                    vs.push('…');
                }
                head.push(format!("{k}={vs}"));
            }
        }
        for (k, v) in fields {
            if !HIGH_RISK_FIELDS.contains(&k.as_str()) {
                rest.push((k.clone(), v.clone()));
            }
        }
    }
    let mut body = if head.is_empty() {
        args.to_compact()
    } else if rest.is_empty() {
        return head.join("  ");
    } else {
        Json::Object(rest).to_compact()
    };
    if body.len() > 600 {
        let cut = (0..=600).rev().find(|i| body.is_char_boundary(*i)).unwrap_or(0);
        body.truncate(cut);
        body.push('…');
    }
    if head.is_empty() {
        body
    } else {
        format!("{}\n{}", head.join("  "), body)
    }
}

/// Standing approval key for `(cap, args)` so approving low-risk forms never silently covers
/// elevated dynamic forms (e.g. local `model.open` vs remote URI, read-only vs `save_to` snapshot).
fn approval_key(cap: &Capability, args: &Json) -> String {
    match cap.name.as_str() {
        "model.open" if args.get("path").and_then(Json::as_str).is_some_and(scopes::is_remote_uri) => "model.open:remote".into(),
        "snapshot.view" if args.get("save_to").and_then(Json::as_str).is_some_and(|s| !s.is_empty()) => "snapshot.view:write".into(),
        "assistant.open" if args.get("send").and_then(Json::as_bool) == Some(true) || args.get("image").and_then(Json::as_str).is_some_and(|s| !s.is_empty()) => "assistant.open:send".into(),
        "settings.set" if args.get("key").and_then(Json::as_str).is_some_and(|k| scopes::ADMIN_SETTINGS_KEYS.contains(&k)) => "settings.set:admin".into(),
        _ if scopes::exports_room(&cap.name, args) => "view.headset.rooms:write".into(),
        // Any file of this computer is another matter than the model already open.
        "view.models.add" if args.get("current").and_then(Json::as_bool) != Some(true) => "view.models.add:file".into(),
        _ => cap.name.clone(),
    }
}

impl Confirmer {
    pub fn new(timeout: Duration) -> Arc<Confirmer> {
        Arc::new(Confirmer { queue: Mutex::new(Vec::new()), window: AtomicBool::new(false), next: AtomicU64::new(1), timeout })
    }
    pub fn set_window(&self, open: bool) {
        self.window.store(open, Ordering::Relaxed);
    }
    pub fn window_open(&self) -> bool {
        self.window.load(Ordering::Relaxed)
    }

    /// Ask and wait (on the caller's connection thread). Times out or rejects queue overflow as Deny.
    pub fn ask(&self, caller: &Caller, cap: &Capability, args: &Json) -> Answer {
        let (tx, rx) = channel();
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let a = format_ask_args(args);
        let ask = Ask { id, client: caller.name.clone(), client_id: caller.id.clone(), capability: cap.name.clone(), title: cap.title.clone(), arguments: a, asked: Instant::now() };
        if let Ok(mut q) = self.queue.lock() {
            if q.len() >= MAX_PENDING_TOTAL || q.iter().filter(|w| w.ask.client_id == caller.id).count() >= MAX_PENDING_PER_CLIENT {
                return Answer::Deny;
            }
            q.push(Waiting { ask, reply: tx });
        } else {
            return Answer::Deny;
        }
        let ans = rx.recv_timeout(self.timeout).unwrap_or(Answer::TimedOut);
        if let Ok(mut q) = self.queue.lock() {
            q.retain(|w| w.ask.id != id);
        }
        ans
    }

    /// What the sheet shows (oldest first).
    pub fn pending(&self) -> Vec<Ask> {
        self.queue.lock().map(|q| q.iter().map(|w| w.ask.clone()).collect()).unwrap_or_default()
    }

    pub fn has_pending(&self) -> bool {
        self.queue.lock().map(|q| !q.is_empty()).unwrap_or(false)
    }

    pub fn answer(&self, id: u64, a: Answer) -> bool {
        let Ok(mut q) = self.queue.lock() else { return false };
        match q.iter().position(|w| w.ask.id == id) {
            Some(i) => {
                let w = q.remove(i);
                let _ = w.reply.send(a);
                true
            }
            None => false,
        }
    }

    /// A sample question (snapshots): "client|capability|arguments".
    pub fn demo(&self, spec: &str) {
        let mut p = spec.splitn(3, '|');
        let (client, cap, args) = (p.next().unwrap_or("notebook"), p.next().unwrap_or("model.open"), p.next().unwrap_or("{}"));
        let (tx, _rx) = channel();
        let ask = Ask { id: self.next.fetch_add(1, Ordering::Relaxed), client: client.into(), client_id: "demo".into(), capability: cap.into(), title: cap.into(), arguments: args.into(), asked: Instant::now() };
        if let Ok(mut q) = self.queue.lock() {
            q.push(Waiting { ask, reply: tx });
        }
    }

    pub fn seconds_left(&self, a: &Ask) -> u64 {
        self.timeout.saturating_sub(a.asked.elapsed()).as_secs()
    }
}

/// The checks a server applies: the client store and (in the window) the confirmer.
#[derive(Clone, Default)]
pub struct Gate {
    pub clients: Option<Arc<Clients>>,
    pub confirm: Option<Arc<Confirmer>>,
}

impl Gate {
    /// `None` is a trusted local caller (stdio MCP, the CLI): no checks.
    pub fn check(&self, caller: Option<&Caller>, cap: &Capability, args: &Json) -> Result<(), CallError> {
        match caller {
            None => Ok(()),
            Some(c) => authorize(c, cap, args, self.clients.as_deref(), self.confirm.as_deref()),
        }
    }
}

/// The scopes alone, before anything is said about the arguments: a caller without the scope is
/// told so, and not whether a file it named exists.
pub fn scopes_ok(caller: Option<&Caller>, cap: &Capability, args: &Json) -> Result<(), CallError> {
    let Some(c) = caller else { return Ok(()) };
    let mut need = scopes::required_for(cap, args);
    // `authorize` decides about the network (paired headsets have an exception there).
    need.retain(|s| *s != scopes::Scope::Network);
    let miss = scopes::missing(&need, &c.scopes);
    if miss.is_empty() {
        return Ok(());
    }
    Err(CallError::new("forbidden", format!("client \"{}\" lacks the scope {} needed for {}", c.name, scopes::list_string(&miss), cap.name)))
}

/// May this caller make this call? Scopes, then the window's confirmation.
pub fn authorize(caller: &Caller, cap: &Capability, args: &Json, clients: Option<&Clients>, confirm: Option<&Confirmer>) -> Result<(), CallError> {
    // External (non-trusted) callers may never programmatically approve assistant tool confirmations.
    if cap.name == "assistant.open"
        && !caller.trusted
        && args.get("confirm").and_then(Json::as_str).is_some_and(|a| matches!(a, "allow" | "always"))
    {
        return Err(CallError::new("forbidden", "external callers cannot approve assistant tool confirmations; confirm in the ModelDive window"));
    }
    let mut need = scopes::required_for(cap, args);
    // A paired headset holds no network scope, but may start the app's own checked models and
    // show its well-known proteins: both are picked from fixed lists, never by an address.
    // It may also ask the user's own assistant a question; what that wants to do is still confirmed.
    if matches!(cap.name.as_str(), "models.start" | "view.bioinformatics.show" | "learn.ask") && clients.is_some_and(|c| c.approved(&caller.id, crate::xr::server::PAIRED_MARK)) {
        need.retain(|s| *s != scopes::Scope::Network);
    }
    let miss = scopes::missing(&need, &caller.scopes);
    if !miss.is_empty() {
        return Err(CallError::new("forbidden", format!("client \"{}\" lacks the scope {} needed for {} (it has: {})", caller.name, scopes::list_string(&miss), cap.name, if caller.scopes.is_empty() { "none".into() } else { scopes::list_string(&caller.scopes) })));
    }
    if caller.trusted || !scopes::needs_confirmation_for(cap, args) {
        return Ok(());
    }
    let key = approval_key(cap, args);
    if clients.is_some_and(|c| c.approved(&caller.id, &key)) {
        return Ok(());
    }
    match confirm {
        Some(c) if c.window_open() => match c.ask(caller, cap, args) {
            Answer::Once => Ok(()),
            Answer::Always => {
                if let Some(cs) = clients {
                    cs.approve(&caller.id, &key);
                }
                Ok(())
            }
            Answer::Deny => Err(CallError::new("denied", format!("{} from \"{}\" was denied in the ModelDive window", cap.name, caller.name))),
            Answer::TimedOut => Err(CallError::new("denied", format!("{} from \"{}\" was not answered in the ModelDive window within {} s (timed out)", cap.name, caller.name, c.timeout.as_secs()))),
        },
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::scopes::{Scope, ALL};
    use modeldive_core::obj;

    fn cap(name: &str, read_only: bool, writes: bool, open_world: bool) -> Capability {
        Capability { name: name.into(), version: 1, title: name.into(), description: String::new(), params: Vec::new(), output: Json::Null, long: false, read_only, open_world, writes, needs_model: false, model_optional: false, kinds: Vec::new(), view: None }
    }

    #[test]
    fn timeout_denies_and_answers_flow() {
        let c = Confirmer::new(Duration::from_millis(150));
        c.set_window(true);
        let who = Caller { id: "c1".into(), name: "nb".into(), scopes: ALL.to_vec(), trusted: false };
        let k = cap("workspace.set", false, false, false);
        let t = Instant::now();
        assert!(authorize(&who, &k, &obj! {}, None, Some(&c)).is_err_and(|e| e.code == "denied"));
        assert!(t.elapsed() >= Duration::from_millis(150));
        assert!(!c.has_pending(), "a timed-out question leaves the sheet");
        // Answered from another thread: Always is remembered.
        let cs = Arc::new(Clients::memory(""));
        let (cl, _) = cs.create("nb", ALL.to_vec(), None, None).expect("create");
        let who = Caller { id: cl.id.clone(), ..who };
        let c2 = Confirmer::new(Duration::from_secs(5));
        c2.set_window(true);
        let c3 = c2.clone();
        let th = std::thread::spawn(move || loop {
            if let Some(a) = c3.pending().first() {
                assert_eq!(a.client, "nb");
                c3.answer(a.id, Answer::Always);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        });
        assert!(authorize(&who, &k, &obj! { "layer" => 3 }, Some(&cs), Some(&c2)).is_ok());
        let _ = th.join();
        assert!(cs.approved(&cl.id, "workspace.set"));
        assert!(authorize(&who, &k, &obj! {}, Some(&cs), Some(&c2)).is_ok(), "standing approval: no question");
        assert!(!c2.has_pending());
    }

    #[test]
    fn read_only_and_headless_do_not_prompt() {
        let c = Confirmer::new(Duration::from_millis(10));
        let who = Caller { id: "c1".into(), name: "nb".into(), scopes: ALL.to_vec(), trusted: false };
        assert!(authorize(&who, &cap("workspace.set", false, false, false), &Json::Null, None, Some(&c)).is_ok(), "no window: scopes decide");
        c.set_window(true);
        assert!(authorize(&who, &cap("workspace.get", true, false, false), &Json::Null, None, Some(&c)).is_ok());
    }

    /// Every capability of the real catalog against every single-scope token, and all scopes.
    #[test]
    fn scope_matrix() {
        let caps = crate::catalog::standard();
        assert!(caps.len() > 80);
        let mut rows = 0;
        for k in &caps {
            let need = scopes::required(k);
            for s in ALL {
                let who = Caller { id: "x".into(), name: "x".into(), scopes: vec![s], trusted: true };
                let ok = authorize(&who, k, &Json::Null, None, None).is_ok();
                assert_eq!(ok, need == vec![s], "{} with only {:?} (needs {:?})", k.name, s, need);
                rows += 1;
            }
            let all = Caller { id: "x".into(), name: "x".into(), scopes: ALL.to_vec(), trusted: true };
            assert!(authorize(&all, k, &Json::Null, None, None).is_ok());
            let none = Caller { scopes: Vec::new(), ..all };
            assert!(authorize(&none, k, &Json::Null, None, None).is_err_and(|e| e.code == "forbidden"));
            if k.writes {
                assert!(need.contains(&Scope::Files), "{}", k.name);
            }
            if k.open_world {
                assert!(need.contains(&Scope::Network), "{}", k.name);
            }
            if k.name.starts_with("tokens.") {
                assert_eq!(need, vec![Scope::Admin], "{}", k.name);
            } else if k.read_only && !k.writes && !k.open_world {
                assert_eq!(need, vec![Scope::Read], "{}", k.name);
            }
        }
        assert_eq!(rows, caps.len() * 6);
    }

    /// What a paired headset's own buttons call keeps working with its three scopes; other
    /// clients, and other calls from it, need the network scope.
    #[test]
    fn a_paired_headset_keeps_its_fixed_lists() {
        let cs = Clients::memory("");
        let make = |n: &str| cs.create(n, vec![Scope::Read, Scope::Modify, Scope::Run], None, None).expect("create").0;
        let (headset, other) = (make("headset"), make("other"));
        cs.approve(&headset.id, crate::xr::server::PAIRED_MARK);
        let caps = crate::catalog::standard();
        let may = |c: &crate::catalog::clients::Client, n: &str, args: Json| {
            let who = Caller { id: c.id.clone(), name: c.name.clone(), scopes: c.scopes.clone(), trusted: false };
            authorize(&who, caps.iter().find(|k| k.name == n).unwrap(), &args, Some(&cs), None).is_ok()
        };
        for (n, args) in [("models.start", obj! { "repo" => "a/b" }), ("view.bioinformatics.show", obj! { "name" => "p53" }), ("learn.ask", obj! { "question" => "why" })] {
            assert!(may(&headset, n, args.clone()) && !may(&other, n, args), "{n}");
        }
        assert!(!may(&headset, "models.download", obj! { "repo" => "a/b" }) && !may(&headset, "view.bioinformatics.pdb", obj! {}));
    }

    #[test]
    fn queue_caps_and_high_risk_fields_untruncated() {
        let c = Confirmer::new(Duration::from_millis(200));
        c.set_window(true);
        // High-risk fields (save_to, path, overwrite) appear untruncated even with huge sibling args.
        let big = "x".repeat(2000);
        let formatted = format_ask_args(&obj! { "filler" => big, "save_to" => "/tmp/secret_out.png", "overwrite" => true });
        assert!(formatted.contains("save_to=\"/tmp/secret_out.png\""), "{formatted}");
        assert!(formatted.contains("overwrite=true"), "{formatted}");

        // Per-client queue cap (MAX_PENDING_PER_CLIENT = 2) rejects the 3rd concurrent prompt immediately.
        let c_cap = Confirmer::new(Duration::from_secs(5));
        c_cap.set_window(true);
        let caller = Caller { id: "c1".into(), name: "client-a".into(), scopes: ALL.to_vec(), trusted: false };
        let k = cap("workspace.set", false, false, false);
        let mut handles = Vec::new();
        for _ in 0..MAX_PENDING_PER_CLIENT {
            let cc = c_cap.clone();
            let who = caller.clone();
            let kk = k.clone();
            handles.push(std::thread::spawn(move || cc.ask(&who, &kk, &obj! {})));
        }
        let wait_start = Instant::now();
        while c_cap.pending().len() < MAX_PENDING_PER_CLIENT && wait_start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(c_cap.pending().len(), MAX_PENDING_PER_CLIENT);
        assert_eq!(c_cap.ask(&caller, &k, &obj! {}), Answer::Deny);
        for a in c_cap.pending() {
            c_cap.answer(a.id, Answer::Deny);
        }
        for h in handles {
            let _ = h.join();
        }
    }

    #[test]
    fn dynamic_scopes_and_confirmation_rules() {
        let c = Confirmer::new(Duration::from_millis(50));
        c.set_window(true);
        // 1. Remote `model.open` requires Scope::Network AND is NOT auto-approved by local approval.
        let model_open = cap("model.open", false, false, false);
        let no_net = Caller { id: "c1".into(), name: "c1".into(), scopes: vec![Scope::Read, Scope::Modify], trusted: false };
        assert!(authorize(&no_net, &model_open, &obj! { "path" => "hf://owner/repo" }, None, None).is_err_and(|e| e.code == "forbidden"));
        let cs = Arc::new(Clients::memory(""));
        let (cl, _) = cs.create("c1", vec![Scope::Read, Scope::Modify, Scope::Network], None, None).unwrap();
        cs.approve(&cl.id, "model.open");
        let with_net = Caller { id: cl.id.clone(), name: cl.name.clone(), scopes: cl.scopes.clone(), trusted: false };
        // Local model.open succeeds via standing approval, but remote URI uses a distinct approval key and asks.
        assert!(authorize(&with_net, &model_open, &obj! { "path" => "/tmp/local.gguf" }, Some(&cs), Some(&c)).is_ok());
        assert!(authorize(&with_net, &model_open, &obj! { "path" => "hf://owner/repo" }, Some(&cs), Some(&c)).is_err_and(|e| e.code == "denied"));

        // 2. `snapshot.view` is read-only without `save_to`, and requires Scope::Files + confirmation with `save_to`.
        let snap = cap("snapshot.view", true, false, false);
        let reader = Caller { id: "r1".into(), name: "r1".into(), scopes: vec![Scope::Read], trusted: false };
        assert!(authorize(&reader, &snap, &obj! { "view" => "Overview" }, None, Some(&c)).is_ok());
        assert!(authorize(&reader, &snap, &obj! { "view" => "Overview", "save_to" => "/tmp/a.png" }, None, Some(&c)).is_err_and(|e| e.code == "forbidden"));

        // 3. `settings.set` admin keys require Scope::Admin.
        let sset = cap("settings.set", false, false, false);
        let mod_only = Caller { id: "m1".into(), name: "m1".into(), scopes: vec![Scope::Modify], trusted: false };
        assert!(authorize(&mod_only, &sset, &obj! { "key" => "api_enabled", "value" => true }, None, None).is_err_and(|e| e.code == "forbidden"));
        assert!(authorize(&mod_only, &sset, &obj! { "key" => "appearance", "value" => 1 }, None, None).is_ok());

        // 4. External caller passing `confirm: "allow" | "always"` on `assistant.open` is forbidden.
        let aopen = cap("assistant.open", false, false, false);
        let admin_ext = Caller { id: "a1".into(), name: "a1".into(), scopes: ALL.to_vec(), trusted: false };
        assert!(authorize(&admin_ext, &aopen, &obj! { "confirm" => "allow" }, None, None).is_err_and(|e| e.code == "forbidden"));
        assert!(authorize(&admin_ext, &aopen, &obj! { "confirm" => "always" }, None, None).is_err_and(|e| e.code == "forbidden"));
    }
}
