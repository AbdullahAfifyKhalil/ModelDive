//! The stdio transport: newline-delimited JSON-RPC on stdin/stdout (nothing else is ever
//! written to stdout; logs go to stderr). Each request runs on its own thread so a
//! `notifications/cancelled` can arrive while it works.

use std::io::{BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use modeldive_core::Json;

use super::{error, Mcp, Session, PARSE_ERROR};

/// Longest line accepted (bytes).
const MAX_LINE: usize = 16 << 20;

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
    {
        let (session, send) = (session.clone(), send.clone());
        std::thread::spawn(move || {
            while !session.closed.load(Ordering::SeqCst) {
                if let Some(n) = session.next_notification(Duration::from_millis(500)) {
                    if !send(&n) {
                        break;
                    }
                }
            }
        });
    }
    let mut reader = input;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match read_line_bounded(&mut reader, &mut buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => {
                send(&error(&Json::Null, PARSE_ERROR, "line too long"));
                continue;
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
        let (mcp, session, send) = (mcp.clone(), session.clone(), send.clone());
        let is_request = msg.get("id").is_some() && msg.get("method").is_some();
        let work = move || {
            let mut progress = |n: Json| send(&n);
            if let Some(r) = mcp.handle(&session, &msg, &mut progress) {
                send(&r);
            }
        };
        if is_request {
            std::thread::spawn(work);
        } else {
            work();
        }
    }
    session.close();
    mcp.remove(&session.id);
}

fn read_line_bounded(r: &mut impl BufRead, buf: &mut Vec<u8>) -> std::io::Result<usize> {
    let mut total = 0;
    loop {
        let (done, used) = {
            let avail = r.fill_buf()?;
            if avail.is_empty() {
                return Ok(total);
            }
            match avail.iter().position(|b| *b == b'\n') {
                Some(i) => {
                    if buf.len() + i < MAX_LINE {
                        buf.extend_from_slice(&avail[..i]);
                    }
                    (true, i + 1)
                }
                None => {
                    if buf.len() + avail.len() < MAX_LINE {
                        buf.extend_from_slice(avail);
                    }
                    (false, avail.len())
                }
            }
        };
        r.consume(used);
        total += used;
        if done {
            if buf.len() >= MAX_LINE - 1 {
                return Err(std::io::Error::other("too long"));
            }
            return Ok(total);
        }
    }
}
