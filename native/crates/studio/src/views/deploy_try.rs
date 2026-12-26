//! Does the server really answer? Starts the same `modeldive serve` the page's first command
//! starts, on a free port, waits until it is ready, asks it, asks it several times at once, and
//! stops it. What comes back is measured on this computer, not estimated.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use crate::jobs::Progress;
use crate::lang::{tr, trf};

/// One request's answer.
#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub seconds: f64,
    pub read: usize,
    pub written: usize,
    pub text: String,
    /// Times the server was busy and had to be asked again.
    pub away: usize,
}

/// Several requests sent together.
#[derive(Clone, Debug)]
pub struct Load {
    pub at_once: usize,
    pub failed: usize,
    /// Times one of them was told to come back later.
    pub away: usize,
    /// Tokens written per second over all of them.
    pub tokens_per_s: f64,
    /// The middle and the longest wait for a whole answer.
    pub middle: f64,
    pub longest: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Checked {
    pub port: u16,
    /// Seconds from starting the program to its first sign of life.
    pub ready: f64,
    /// The first request (it loads what it needs) and the same one again.
    pub first: Answer,
    pub again: Answer,
    pub loads: Vec<Load>,
}

/// The child is stopped whatever happens to the check.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A port nobody listens on.
fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

/// (status, body) of a request to this computer.
fn request(port: u16, method: &str, path: &str, body: &str, patience: Duration) -> Result<(u16, String), String> {
    let say = |e: std::io::Error| e.to_string();
    let mut s = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_secs(2)).map_err(say)?;
    s.set_read_timeout(Some(patience)).map_err(say)?;
    write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(say)?;
    let mut all = Vec::new();
    s.read_to_end(&mut all).map_err(say)?;
    parse(&all).ok_or_else(|| tr("The server's answer was not HTTP."))
}

fn parse(all: &[u8]) -> Option<(u16, String)> {
    let cut = all.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&all[..cut]).to_lowercase();
    let status = head.split_whitespace().nth(1)?.parse().ok()?;
    let mut rest = &all[cut + 4..];
    if !head.contains("transfer-encoding: chunked") {
        return Some((status, String::from_utf8_lossy(rest).into_owned()));
    }
    let mut out = Vec::new();
    while let Some(end) = rest.windows(2).position(|w| w == b"\r\n") {
        let n = usize::from_str_radix(std::str::from_utf8(&rest[..end]).ok()?.split(';').next()?.trim(), 16).ok()?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(rest.get(end + 2..end + 2 + n)?);
        rest = rest.get(end + 2 + n + 2..).unwrap_or(&[]);
    }
    Some((status, String::from_utf8_lossy(&out).into_owned()))
}

fn ask(port: u16, model: &str, prompt: &str, tokens: usize) -> Result<Answer, String> {
    let body = obj! { "model" => model, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => prompt }]), "max_tokens" => tokens, "temperature" => 0.0 };
    let (t, mut away) = (Instant::now(), 0);
    // A busy server says so (429); a client waits a moment and asks again, and so does this.
    let (status, text) = loop {
        let r = request(port, "POST", "/v1/chat/completions", &body.to_compact(), Duration::from_secs(300))?;
        if r.0 != 429 || t.elapsed() > Duration::from_secs(300) {
            break r;
        }
        away += 1;
        std::thread::sleep(Duration::from_millis(20));
    };
    let seconds = t.elapsed().as_secs_f64();
    if status != 200 {
        return Err(trf("The server answered with status {}: {}", &[&status, &text.chars().take(300).collect::<String>()]));
    }
    let j = Json::parse(&text).map_err(|e| e.to_string())?;
    let used = |k: &str| j.get("usage").and_then(|u| u.get(k)).and_then(Json::as_f64).unwrap_or(0.0) as usize;
    let said = j.get("choices").and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.get("message")).and_then(|m| m.get("content")).and_then(Json::as_str).unwrap_or_default();
    Ok(Answer { seconds, read: used("prompt_tokens"), written: used("completion_tokens"), text: said.into(), away })
}

/// The load of `n` requests at the same time, from their answers and the time all took.
fn load(n: usize, answers: &[Result<Answer, String>], seconds: f64) -> Load {
    let ok: Vec<&Answer> = answers.iter().filter_map(|a| a.as_ref().ok()).collect();
    let mut waits: Vec<f64> = ok.iter().map(|a| a.seconds).collect();
    waits.sort_by(f64::total_cmp);
    Load { at_once: n, failed: n - ok.len(), away: ok.iter().map(|a| a.away).sum(), tokens_per_s: ok.iter().map(|a| a.written).sum::<usize>() as f64 / seconds.max(1e-9), middle: waits.get(waits.len() / 2).copied().unwrap_or(0.0), longest: waits.last().copied().unwrap_or(0.0) }
}

/// Start the server for `file`, ask it, and stop it.
pub fn check(exe: &str, file: &str, name: &str, prompt: &str, tokens: usize, at_once: &[usize], p: &Progress) -> Result<Checked, String> {
    let port = free_port().map_err(|e| e.to_string())?;
    p.set(0.05, tr("Starting the server"));
    let t = Instant::now();
    // What it says goes to a file: a pipe nobody empties would stop it.
    let log = std::env::temp_dir().join(format!("modeldive-deploy-{}-{port}.log", std::process::id()));
    let sink = std::fs::File::create(&log).map_err(|e| e.to_string())?;
    let child = Command::new(exe).args(["serve", file, &port.to_string(), "--open-model-routes"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(sink).spawn().map_err(|e| trf("The server could not be started: {}", &[&e]))?;
    let mut child = Running(child);
    let r = talk(&mut child, port, name, prompt, tokens, at_once, t, p);
    drop(child);
    let said = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    r.map_err(|e| match said.lines().rev().find(|l| !l.trim().is_empty()) {
        Some(l) => format!("{e} {}", l.trim().chars().take(300).collect::<String>()),
        None => e,
    })
}

#[allow(clippy::too_many_arguments)]
fn talk(child: &mut Running, port: u16, name: &str, prompt: &str, tokens: usize, at_once: &[usize], started: Instant, p: &Progress) -> Result<Checked, String> {
    loop {
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
        if let Ok(Some(s)) = child.0.try_wait() {
            return Err(trf("The server stopped before it was ready ({}).", &[&s]));
        }
        if request(port, "GET", "/health", "", Duration::from_secs(2)).is_ok_and(|r| r.0 == 200) {
            break;
        }
        if started.elapsed() > Duration::from_secs(300) {
            return Err(tr("The server was not ready after 5 minutes."));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut out = Checked { port, ready: started.elapsed().as_secs_f64(), ..Checked::default() };
    p.set(0.3, tr("Asking it once"));
    out.first = ask(port, name, prompt, tokens)?;
    p.set(0.45, tr("Asking it again"));
    out.again = ask(port, name, prompt, tokens)?;
    for (k, &n) in at_once.iter().enumerate() {
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
        p.set(0.55 + 0.45 * k as f32 / at_once.len() as f32, trf("{} requests at the same time", &[&n]));
        let t = Instant::now();
        let answers: Vec<Result<Answer, String>> = std::thread::scope(|s| {
            let all: Vec<_> = (0..n).map(|_| s.spawn(|| ask(port, name, prompt, tokens))).collect();
            all.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(String::new()))).collect()
        });
        out.loads.push(load(n, &answers, t.elapsed().as_secs_f64()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_are_read_whole_or_in_chunks() {
        assert_eq!(parse(b"HTTP/1.1 200 OK\r\nA: b\r\n\r\nhello"), Some((200, "hello".into())));
        assert_eq!(parse(b"HTTP/1.1 404 No\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6;x\r\n world\r\n0\r\n\r\n"), Some((404, "hello world".into())));
        assert_eq!(parse(b"nonsense"), None);
    }

    #[test]
    fn a_load_counts_tokens_over_the_whole_time() {
        let a = |s: f64| Ok(Answer { seconds: s, written: 10, ..Answer::default() });
        let l = load(4, &[a(1.0), a(3.0), a(2.0), Err("x".into())], 3.0);
        assert_eq!((l.failed, l.tokens_per_s, l.middle, l.longest), (1, 10.0, 2.0, 3.0));
    }

    #[test]
    fn a_program_that_ends_at_once_is_reported() {
        let e = check(if cfg!(windows) { "cmd" } else { "/bin/echo" }, "x", "x", "hi", 4, &[1], &Progress::default()).unwrap_err();
        assert!(!e.is_empty());
    }
}
