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

    /// Ask and wait (on the caller's connection thread). Times out as Deny.
    pub fn ask(&self, caller: &Caller, cap: &Capability, args: &Json) -> Answer {
        let (tx, rx) = channel();
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut a = args.to_compact();
        if a.len() > 600 {
            let cut = (0..=600).rev().find(|i| a.is_char_boundary(*i)).unwrap_or(0);
            a.truncate(cut);
            a.push('…');
        }
        let ask = Ask { id, client: caller.name.clone(), client_id: caller.id.clone(), capability: cap.name.clone(), title: cap.title.clone(), arguments: a, asked: Instant::now() };
        if let Ok(mut q) = self.queue.lock() {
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

/// May this caller make this call? Scopes, then the window's confirmation.
pub fn authorize(caller: &Caller, cap: &Capability, args: &Json, clients: Option<&Clients>, confirm: Option<&Confirmer>) -> Result<(), CallError> {
    let need = scopes::required(cap);
    let miss = scopes::missing(&need, &caller.scopes);
    if !miss.is_empty() {
        return Err(CallError::new("forbidden", format!("client \"{}\" lacks the scope {} needed for {} (it has: {})", caller.name, scopes::list_string(&miss), cap.name, if caller.scopes.is_empty() { "none".into() } else { scopes::list_string(&caller.scopes) })));
    }
    if caller.trusted || !scopes::needs_confirmation(cap) {
        return Ok(());
    }
    if clients.is_some_and(|c| c.approved(&caller.id, &cap.name)) {
        return Ok(());
    }
    match confirm {
        Some(c) if c.window_open() => match c.ask(caller, cap, args) {
            Answer::Once => Ok(()),
            Answer::Always => {
                if let Some(cs) = clients {
                    cs.approve(&caller.id, &cap.name);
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
        Capability { name: name.into(), version: 1, title: name.into(), description: String::new(), params: Vec::new(), output: Json::Null, long: false, read_only, open_world, writes, needs_model: false, kinds: Vec::new(), view: None }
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
}
