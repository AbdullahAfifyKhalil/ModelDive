//! The stdio transport: newline-delimited JSON-RPC on stdin/stdout (nothing else is ever
//! written to stdout; logs go to stderr). Each request runs on its own thread so a
//! `notifications/cancelled` can arrive while it works.

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use modeldive_core::Json;

use super::{error, Mcp, Session, INTERNAL_ERROR, PARSE_ERROR};

/// Longest line accepted (bytes).
const MAX_LINE: usize = 16 << 20;
/// Maximum concurrent request worker threads on one stdio session.
const MAX_WORKERS: usize = 16;
/// Maximum pending requests queued behind saturated workers (never blocks stdin reading).
const MAX_QUEUED: usize = 64;

enum LineError {
    TooLong,
    Io(std::io::Error),
}

struct WorkerGuard(Arc<(Mutex<usize>, Condvar)>);

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        cvar.notify_one();
    }
}

/// Serve one client over `input`/`output` until the input ends.
pub fn serve(mcp: Arc<Mcp>, input: impl BufRead, output: impl Write + Send + 'static) {
    let session = Session::new("stdio");
    if let Ok(mut c) = session.caller.lock() {
        *c = mcp.local_caller();
    }
    mcp.add(session.clone());
    let out = Arc::new(Mutex::new(output));
    let send = {
        let out = out.clone();
        move |j: &Json| -> bool {
            let line = j.to_compact();
            match out.lock() {
                Ok(mut o) => writeln!(o, "{line}").and_then(|_| o.flush()).is_ok(),
                Err(_) => false,
            }
        }
    };
    // Session notifications (list changes, resource updates, log messages).
    let notifier = {
        let (session, send) = (session.clone(), send.clone());
        std::thread::spawn(move || {
            while !session.closed.load(Ordering::SeqCst) {
                if let Some(n) = session.next_notification(Duration::from_millis(500)) {
                    if !send(&n) {
                        break;
                    }
                }
            }
        })
    };
    let inflight = Arc::new((Mutex::new(0usize), Condvar::new()));
    let queue: Arc<(Mutex<(VecDeque<Json>, bool)>, Condvar)> = Arc::new((Mutex::new((VecDeque::new(), false)), Condvar::new()));
    // Dispatcher thread: drains queued requests into bounded worker threads so the stdin reader
    // NEVER blocks when all 16 workers are busy — `notifications/cancelled` and `ping` always
    // process immediately on the reader thread.
    let dispatcher = {
        let (mcp, session, send, queue, inflight) = (mcp.clone(), session.clone(), send.clone(), queue.clone(), inflight.clone());
        std::thread::Builder::new().name("mcp-stdio-dispatch".into()).spawn(move || {
            let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
            loop {
                let msg = {
                    let (lock, cvar) = &*queue;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while st.0.is_empty() && !st.1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    match st.0.pop_front() {
                        Some(m) => m,
                        None => break,
                    }
                };
                let mut still = Vec::with_capacity(workers.len());
                for h in workers.drain(..) {
                    if h.is_finished() {
                        let _ = h.join();
                    } else {
                        still.push(h);
                    }
                }
                workers = still;
                {
                    let (lock, cvar) = &*inflight;
                    let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while *count >= MAX_WORKERS {
                        count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
                    }
                    *count += 1;
                }
                let guard = WorkerGuard(inflight.clone());
                let (mcp, session, send) = (mcp.clone(), session.clone(), send.clone());
                if let Ok(h) = std::thread::Builder::new().name("mcp-stdio-req".into()).spawn(move || {
                    let _guard = guard;
                    let mut progress = |n: Json| send(&n);
                    if let Some(r) = mcp.handle(&session, &msg, &mut progress) {
                        send(&r);
                    }
                }) {
                    workers.push(h);
                }
            }
            for h in workers {
                let _ = h.join();
            }
        })
    };
    let mut reader = input;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match read_line_bounded(&mut reader, &mut buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(LineError::TooLong) => {
                send(&error(&Json::Null, PARSE_ERROR, "line too long"));
                continue;
            }
            Err(LineError::Io(e)) => {
                if e.kind() != std::io::ErrorKind::BrokenPipe {
                    eprintln!("mcp stdio read error: {e}");
                }
                break;
            }
        }
        let line = String::from_utf8_lossy(&buf);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let msg = match Json::parse(line) {
            Ok(m) => m,
            Err(_) => {
                send(&error(&Json::Null, PARSE_ERROR, "not valid JSON"));
                continue;
            }
        };
        let is_request = msg.get("id").is_some() && msg.get("method").is_some();
        let is_fast_inline = !is_request || msg.get("method").and_then(Json::as_str) == Some("ping");
        if is_fast_inline {
            // Handle notifications (including `notifications/cancelled`) and `ping` directly on
            // the reader thread without waiting for busy workers.
            let mut progress = |n: Json| send(&n);
            if let Some(r) = mcp.handle(&session, &msg, &mut progress) {
                send(&r);
            }
        } else {
            let (lock, cvar) = &*queue;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if st.0.len() >= MAX_QUEUED {
                let id = msg.get("id").cloned().unwrap_or(Json::Null);
                drop(st);
                send(&error(&id, INTERNAL_ERROR, "too many queued requests; retry later"));
            } else {
                st.0.push_back(msg);
                cvar.notify_one();
            }
        }
    }
    // Signal EOF to dispatcher and wait for every in-flight request to finish writing its response.
    {
        let (lock, cvar) = &*queue;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = true;
        cvar.notify_all();
    }
    if let Ok(d) = dispatcher {
        let _ = d.join();
    }
    session.close();
    mcp.remove(&session.id);
    let _ = notifier.join();
}

fn read_line_bounded(r: &mut impl BufRead, buf: &mut Vec<u8>) -> Result<usize, LineError> {
    let mut total = 0usize;
    let mut overflow = false;
    loop {
        let (done, used) = {
            let avail = match r.fill_buf() {
                Ok(a) => a,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(LineError::Io(e)),
            };
            if avail.is_empty() {
                if overflow {
                    return Err(LineError::TooLong);
                }
                return Ok(total);
            }
            match avail.iter().position(|b| *b == b'\n') {
                Some(i) => {
                    if !overflow && buf.len().saturating_add(i) <= MAX_LINE {
                        buf.extend_from_slice(&avail[..i]);
                    } else {
                        overflow = true;
                    }
                    (true, i + 1)
                }
                None => {
                    if !overflow && buf.len().saturating_add(avail.len()) <= MAX_LINE {
                        buf.extend_from_slice(avail);
                    } else {
                        overflow = true;
                    }
                    (false, avail.len())
                }
            }
        };
        r.consume(used);
        total = total.saturating_add(used);
        if done {
            if overflow {
                return Err(LineError::TooLong);
            }
            return Ok(total);
        }
    }
}
