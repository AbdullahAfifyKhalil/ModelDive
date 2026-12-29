//! Speaking text aloud, without ever blocking the window.
//!
//! Two ways:
//! - an OpenAI-compatible speech endpoint (`POST {base}/audio/speech`, model `gpt-4o-mini-tts`)
//!   when the assistant's provider speaks that API and has a key. The WAV is fetched by curl in a
//!   background thread into the app's cache folder (reused when the same text is asked again)
//!   and played by the system's player: `afplay` (macOS), `paplay`/`aplay` (Linux) or
//!   PowerShell's SoundPlayer (Windows);
//! - the system voice, free and offline: `say` (macOS), `spd-say`/`espeak` (Linux) or
//!   PowerShell's System.Speech (Windows).
//!
//! Playback is a child process. A watchdog kills it when the view that started it stops drawing
//! (it was left), so speech never outlives what it describes.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The voices of the speech endpoint.
pub const API_VOICES: [&str; 10] = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"];

#[derive(Debug, Clone, PartialEq)]
pub enum How {
    /// An OpenAI-compatible service: base URL, key, voice.
    Api { base: String, key: String, voice: String },
    /// The system voice; `None` picks the default for the language.
    System { voice: Option<String>, rate: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Idle,
    /// Waiting for the audio from the service.
    Fetching,
    Speaking,
    /// The last text has been spoken to the end.
    Finished,
}

pub struct Speaker {
    child: Arc<Mutex<Option<Child>>>,
    fetch: Option<Receiver<(u64, Result<PathBuf, String>)>>,
    generation: u64,
    heartbeat: Arc<AtomicU64>,
    state: State,
    /// What went wrong with the service, if it did (the system voice is used instead).
    pub error: Option<String>,
    /// The text and system fallback for a fetch in flight.
    fallback: Option<(String, How)>,
    /// Which way the last text was actually spoken.
    pub used: Option<&'static str>,
}

impl Default for Speaker {
    fn default() -> Self {
        Speaker { child: Arc::new(Mutex::new(None)), fetch: None, generation: 0, heartbeat: Arc::new(AtomicU64::new(now_ms())), state: State::Idle, error: None, fallback: None, used: None }
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn now_ms() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

fn hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Unit tests set this instead of `MODELDIVE_VOICE_CACHE` (no process-wide env change).
#[cfg(test)]
static TEST_CACHE: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Where fetched speech is kept.
pub fn cache_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(d) = TEST_CACHE.lock().ok().and_then(|g| g.clone()) {
        return d;
    }
    if let Some(d) = std::env::var_os("MODELDIVE_VOICE_CACHE") {
        return PathBuf::from(d);
    }
    crate::settings::dir().join("cache").join("voice")
}

impl Speaker {
    /// Say "I am still on screen". Call every frame while the speech belongs to what is shown.
    pub fn beat(&self) {
        self.heartbeat.store(now_ms(), Ordering::Relaxed);
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Stop speaking (and forget any audio being fetched). Reaps the killed child off the UI
    /// thread so a hung audio process never freezes the window.
    pub fn stop(&mut self) {
        self.generation += 1;
        self.fetch = None;
        self.fallback = None;
        if let Ok(mut c) = self.child.lock() {
            if let Some(mut ch) = c.take() {
                let running = matches!(ch.try_wait(), Ok(None));
                let pid = ch.id();
                let _ = ch.kill();
                std::thread::spawn(move || {
                    let _ = ch.wait();
                });
                if running {
                    record(&format!("stop pid={pid}"));
                }
            }
        }
        self.state = State::Idle;
    }

    /// Start speaking `text` (stopping whatever was being said).
    pub fn speak(&mut self, text: &str, how: &How, system_fallback: How) {
        self.stop();
        self.beat();
        self.error = None;
        match how {
            How::Api { base, key, voice } => {
                let kind = if is_elevenlabs(base) { "elevenlabs" } else { "gpt-4o-mini-tts" };
                let file = cache_dir().join(format!("{:016x}.wav", hash(&format!("{kind}|{voice}|{text}"))));
                if file.is_file() {
                    record(&format!("cache hit {}", file.display()));
                    self.play_file(&file);
                    self.used = Some("api");
                    return;
                }
                let (tx, rx) = channel();
                let gen = self.generation;
                let (base, key, voice, text_owned) = (base.clone(), key.clone(), voice.clone(), text.to_string());
                std::thread::spawn(move || {
                    let _ = tx.send((gen, fetch(&base, &key, &voice, &text_owned, &file)));
                });
                self.fetch = Some(rx);
                self.fallback = Some((text.to_string(), system_fallback));
                self.state = State::Fetching;
            }
            How::System { voice, rate } => {
                self.say(text, voice.as_deref(), *rate);
                self.used = Some("system");
            }
        }
    }

    /// Check on the speech; call once a frame.
    pub fn poll(&mut self) -> State {
        if let Some(rx) = &self.fetch {
            if let Ok((gen, result)) = rx.try_recv() {
                self.fetch = None;
                if gen == self.generation {
                    match result {
                        Ok(file) => {
                            record(&format!("fetched {}", file.display()));
                            self.fallback = None;
                            self.play_file(&file);
                            self.used = Some("api");
                        }
                        Err(e) => {
                            record(&format!("service failed, system voice instead: {e}"));
                            self.error = Some(e);
                            if let Some((text, How::System { voice, rate })) = self.fallback.take() {
                                self.say(&text, voice.as_deref(), rate);
                                self.used = Some("system");
                            } else {
                                self.state = State::Finished;
                            }
                        }
                    }
                }
            }
        }
        if self.state == State::Speaking {
            let done = match self.child.lock() {
                Ok(mut c) => match c.as_mut() {
                    Some(ch) => !matches!(ch.try_wait(), Ok(None)),
                    None => true,
                },
                Err(_) => true,
            };
            if done {
                if let Ok(mut c) = self.child.lock() {
                    c.take();
                }
                self.state = State::Finished;
            }
        }
        self.state
    }

    fn start(&mut self, cmd: Option<Command>) {
        let Some(mut cmd) = cmd else {
            self.state = State::Finished;
            return;
        };
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        match cmd.spawn() {
            Ok(child) => {
                record(&format!("start pid={} {:?} {:?}", child.id(), cmd.get_program(), cmd.get_args().collect::<Vec<_>>()));
                if let Ok(mut c) = self.child.lock() {
                    *c = Some(child);
                }
                self.state = State::Speaking;
                self.watch();
            }
            Err(e) => {
                self.error = Some(e.to_string());
                self.state = State::Finished;
            }
        }
    }

    /// Kill the child when the heartbeat stops (the view was left).
    fn watch(&self) {
        let child = self.child.clone();
        let beat = self.heartbeat.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(200));
            let Ok(mut c) = child.lock() else { return };
            let Some(ch) = c.as_mut() else { return };
            if !matches!(ch.try_wait(), Ok(None)) {
                return;
            }
            if now_ms().saturating_sub(beat.load(Ordering::Relaxed)) > 900 {
                record(&format!("watchdog stop pid={}", ch.id()));
                let _ = ch.kill();
                let _ = ch.wait();
                c.take();
                return;
            }
        });
    }

    fn play_file(&mut self, file: &std::path::Path) {
        self.start(player(file));
    }

    fn say(&mut self, text: &str, voice: Option<&str>, rate: f32) {
        self.start(system_command(text, voice, rate));
    }
}

/// The speech models tried in order: the current one, then the older one some compatible
/// servers still only know.
pub const API_MODELS: [&str; 2] = ["gpt-4o-mini-tts", "tts-1"];

fn is_elevenlabs(base: &str) -> bool {
    base.to_ascii_lowercase().contains("elevenlabs")
}

/// Wrap raw 16-bit signed little-endian mono PCM bytes into a standard 44-byte RIFF/WAVE file.
fn pcm_to_wav(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Maximum voice cache disk footprint (100 MiB).
const MAX_CACHE_BYTES: u64 = 100 << 20;

/// Strict loopback URL check (rejects `@` userinfo and prefix spoofs like `http://localhost.attacker.example`).
fn is_local_url(url: &str) -> bool {
    let rest = if let Some(r) = url.strip_prefix("http://") {
        r
    } else if let Some(r) = url.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    let authority = rest.split(&['/', '?', '#'][..]).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return false;
    }
    let host = if let Some(after) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after.split_once(']') else { return false };
        if !tail.is_empty() {
            let Some(port) = tail.strip_prefix(':') else { return false };
            if port.is_empty() || port.parse::<u16>().is_err() {
                return false;
            }
        }
        ipv6
    } else if let Some((h, port)) = authority.rsplit_once(':') {
        if h.contains(':') || port.is_empty() || port.parse::<u16>().is_err() {
            return false;
        }
        h
    } else {
        authority
    };
    let h = host.to_ascii_lowercase();
    matches!(h.as_str(), "localhost" | "127.0.0.1" | "::1")
}

/// Percent-encode a single URL path segment (RFC 3986 unreserved characters pass through).
fn percent_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Unique temp path beside `file` so concurrent fetches never collide on one `.part` file.
fn unique_part_path(file: &std::path::Path) -> PathBuf {
    static PART_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = PART_SEQ.fetch_add(1, Ordering::Relaxed);
    file.with_extension(format!("part.{}.{}", std::process::id(), seq))
}

/// Evict oldest cached `.wav` files in `dir` until total size is at most `max_bytes`.
fn prune_cache(dir: &std::path::Path, max_bytes: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("wav") {
            continue;
        }
        if let Ok(m) = e.metadata() {
            let len = m.len();
            let ts = m.modified().or_else(|_| m.accessed()).unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            total = total.saturating_add(len);
            entries.push((ts, len, p));
        }
    }
    if total <= max_bytes {
        return;
    }
    entries.sort_by_key(|(ts, _, _)| *ts);
    for (_, len, p) in entries {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

fn fetch(base: &str, key: &str, voice: &str, text: &str, file: &std::path::Path) -> Result<PathBuf, String> {
    let local = is_local_url(base);
    if !local && (modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some()) {
        return Err("offline mode".into());
    }
    let parent = file.parent().unwrap_or(std::path::Path::new("."));
    let _ = std::fs::create_dir_all(parent);
    let part = unique_part_path(file);
    if is_elevenlabs(base) {
        let mut body = modeldive_core::Json::object();
        body.insert("text", text);
        body.insert("model_id", "eleven_multilingual_v2");
        record(&format!("request elevenlabs voice={voice} {} chars", text.chars().count()));
        let encoded_voice = percent_encode_segment(voice);
        let url = format!("{}/text-to-speech/{encoded_voice}?output_format=pcm_24000", base.trim_end_matches('/'));
        let req = crate::net::Request::post(&url, body.to_compact()).header("xi-api-key", key).timeout(45);
        let status = crate::net::download(&req, &part).inspect_err(|_| {
            let _ = std::fs::remove_file(&part);
        })?;
        if (200..300).contains(&status) {
            let raw = std::fs::read(&part).map_err(|e| e.to_string())?;
            if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WAVE" {
                modeldive_core::map::atomic_replace(&part, file).map_err(|e| e.to_string())?;
                prune_cache(parent, MAX_CACHE_BYTES);
                return Ok(file.to_path_buf());
            }
            if raw.len() < 4 || raw.len() % 2 != 0 || raw.starts_with(b"{") || raw.starts_with(b"<") {
                let _ = std::fs::remove_file(&part);
                return Err("the answer is not valid PCM/WAV audio".into());
            }
            let wrapped = pcm_to_wav(&raw, 24_000);
            std::fs::write(&part, &wrapped).map_err(|e| e.to_string())?;
            modeldive_core::map::atomic_replace(&part, file).map_err(|e| e.to_string())?;
            prune_cache(parent, MAX_CACHE_BYTES);
            return Ok(file.to_path_buf());
        }
        let msg = std::fs::read_to_string(&part).unwrap_or_default();
        let _ = std::fs::remove_file(&part);
        let said = modeldive_core::Json::parse(&msg)
            .ok()
            .and_then(|j| j.at(&["detail", "message"]).or_else(|| j.get("detail")).or_else(|| j.at(&["error", "message"])).and_then(modeldive_core::Json::as_str).map(str::to_string));
        return Err(format!("HTTP {status}: {}", said.unwrap_or(msg).chars().take(200).collect::<String>()));
    }
    let mut last = String::new();
    for (i, model) in API_MODELS.iter().enumerate() {
        let mut body = modeldive_core::Json::object();
        body.insert("model", *model);
        body.insert("voice", voice);
        body.insert("input", text);
        body.insert("response_format", "wav");
        record(&format!("request {model} voice={voice} {} chars", text.chars().count()));
        let req = crate::net::Request::post(&format!("{}/audio/speech", base.trim_end_matches('/')), body.to_compact()).header("Authorization", &format!("Bearer {key}")).timeout(45);
        let status = crate::net::download(&req, &part).inspect_err(|_| {
            let _ = std::fs::remove_file(&part);
        })?;
        if (200..300).contains(&status) {
            let head = std::fs::read(&part).map(|b| b.get(..12).map(<[u8]>::to_vec).unwrap_or_default()).unwrap_or_default();
            if head.len() < 12 || &head[..4] != b"RIFF" || &head[8..12] != b"WAVE" {
                let _ = std::fs::remove_file(&part);
                return Err("the answer is not a WAV file".into());
            }
            modeldive_core::map::atomic_replace(&part, file).map_err(|e| e.to_string())?;
            prune_cache(parent, MAX_CACHE_BYTES);
            return Ok(file.to_path_buf());
        }
        let msg = std::fs::read_to_string(&part).unwrap_or_default();
        let _ = std::fs::remove_file(&part);
        // The service's own message when it sends the usual {"error":{"message":…}}.
        let said = modeldive_core::Json::parse(&msg).ok().and_then(|j| j.at(&["error", "message"]).and_then(modeldive_core::Json::as_str).map(str::to_string));
        last = format!("HTTP {status}: {}", said.unwrap_or_else(|| msg.clone()).chars().take(200).collect::<String>());
        // Only an unknown model is worth a second try; keys and outages are not.
        let model_problem = (status == 400 || status == 404) && msg.to_lowercase().contains("model");
        if !(model_problem && i + 1 < API_MODELS.len()) {
            break;
        }
    }
    Err(last)
}

/// `MODELDIVE_VOICE_LOG=path`: append a line for every playback started or stopped and every
/// request sent (for checking the narration end to end without listening).
fn record(line: &str) {
    let Some(path) = std::env::var_os("MODELDIVE_VOICE_LOG") else { return };
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{} {line}", now_ms());
    }
}

/// `MODELDIVE_VOICE_DRY=1`: play nothing; a silent stand-in process (`sleep`) takes the
/// player's or the voice's place for as long as the real one would roughly run.
fn dry(seconds: f32) -> Option<Command> {
    if !is_dry() {
        return None;
    }
    let mut c = Command::new("sleep");
    c.arg(format!("{:.1}", seconds.clamp(0.5, 30.0)));
    Some(c)
}

/// Is playback replaced by a silent stand-in?
pub(crate) fn is_dry() -> bool {
    std::env::var_os("MODELDIVE_VOICE_DRY").is_some_and(|v| !v.is_empty() && v != "0")
}

pub(crate) fn have(program: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(program).is_file()))
}

/// The command that plays a WAV file.
pub(crate) fn player(file: &std::path::Path) -> Option<Command> {
    if let Some(c) = dry(4.0) {
        record(&format!("dry play {}", file.display()));
        return Some(c);
    }
    if cfg!(target_os = "macos") {
        let mut c = Command::new("afplay");
        c.arg(file);
        Some(c)
    } else if cfg!(windows) {
        let mut c = Command::new("powershell");
        // Pass path via environment variable (never string-interpolated into PowerShell code).
        c.env("MODELDIVE_WAV", file);
        c.args(["-NoProfile", "-NonInteractive", "-Command", "(New-Object Media.SoundPlayer $env:MODELDIVE_WAV).PlaySync()"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000);
        }
        Some(c)
    } else {
        let program = ["paplay", "aplay"].into_iter().find(|p| have(p))?;
        let mut c = Command::new(program);
        c.arg(file);
        Some(c)
    }
}

/// The command that speaks text with the system voice.
fn system_command(text: &str, voice: Option<&str>, rate: f32) -> Option<Command> {
    let lang = crate::lang::language();
    if let Some(c) = dry(text.chars().count() as f32 / (15.0 * rate.max(0.25))) {
        record(&format!("dry say rate={rate} voice={voice:?} {} chars", text.chars().count()));
        return Some(c);
    }
    if cfg!(target_os = "macos") {
        let mut c = Command::new("say");
        let chosen = voice.map(str::to_string).or_else(|| system_voices().into_iter().next().map(|v| v.0));
        if let Some(v) = chosen {
            c.arg("-v").arg(v);
        }
        c.arg("-r").arg(format!("{}", (180.0 * rate).round() as i32));
        c.arg("--").arg(text);
        Some(c)
    } else if cfg!(windows) {
        // Text, file path, voice, and rate all pass through files/env vars — zero PowerShell
        // string interpolation (eliminates Unicode quote synonym injection).
        let dir = cache_dir();
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("say.txt");
        modeldive_core::map::atomic_write(&file, text.as_bytes()).ok()?;
        let rate = ((rate - 1.0) * 5.0).round().clamp(-10.0, 10.0) as i32;
        let script = "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = [int]$env:MODELDIVE_SAY_RATE; if ($env:MODELDIVE_SAY_VOICE) { $s.SelectVoice($env:MODELDIVE_SAY_VOICE) }; $s.Speak((Get-Content -Raw -Encoding UTF8 -LiteralPath $env:MODELDIVE_SAY_FILE))";
        let mut c = Command::new("powershell");
        c.env("MODELDIVE_SAY_FILE", &file);
        c.env("MODELDIVE_SAY_RATE", rate.to_string());
        if let Some(v) = voice {
            c.env("MODELDIVE_SAY_VOICE", v);
        } else {
            c.env_remove("MODELDIVE_SAY_VOICE");
        }
        c.args(["-NoProfile", "-NonInteractive", "-Command", script]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000);
        }
        Some(c)
    } else if have("spd-say") {
        let mut c = Command::new("spd-say");
        c.args(["--wait", "-l", lang.code, "-r", &format!("{}", ((rate - 1.0) * 60.0).round().clamp(-100.0, 100.0) as i32), "--"]).arg(text);
        Some(c)
    } else if have("espeak-ng") || have("espeak") {
        let mut c = Command::new(if have("espeak-ng") { "espeak-ng" } else { "espeak" });
        c.args(["-v", lang.code, "-s", &format!("{}", (170.0 * rate).round() as i32), "--"]).arg(text);
        Some(c)
    } else {
        None
    }
}

/// The system voices that speak the interface language: (name, locale), best first. Read once
/// per language in the background; empty until ready (the system default is used meanwhile).
pub fn system_voices() -> Vec<(String, String)> {
    static LIST: OnceLock<Mutex<(String, Option<Vec<(String, String)>>, bool)>> = OnceLock::new();
    let code = crate::lang::code().to_string();
    let cell = LIST.get_or_init(|| Mutex::new((String::new(), None, false)));
    let Ok(mut g) = cell.lock() else { return Vec::new() };
    if g.0 == code {
        return g.1.clone().unwrap_or_default();
    }
    if !g.2 {
        g.2 = true;
        let want = code.clone();
        std::thread::spawn(move || {
            let list = read_voices(&want);
            if let Some(cell) = LIST.get() {
                if let Ok(mut g) = cell.lock() {
                    *g = (want, Some(list), false);
                }
            }
        });
    }
    Vec::new()
}

pub(crate) fn read_voices(code: &str) -> Vec<(String, String)> {
    if !cfg!(target_os = "macos") {
        return Vec::new();
    }
    let Ok(out) = Command::new("say").args(["-v", "?"]).stdin(Stdio::null()).output() else { return Vec::new() };
    let text = String::from_utf8_lossy(&out.stdout);
    let tag = crate::lang::find(code).map(|l| l.tag.replace('-', "_")).unwrap_or_default();
    // "pt-PT" is read by any Portuguese voice, best by one of that region.
    let code = code.split('-').next().unwrap_or(code);
    let mut found: Vec<(i32, String, String)> = Vec::new();
    for line in text.lines() {
        let left = line.split('#').next().unwrap_or("").trim_end();
        let Some(split) = left.rfind(char::is_whitespace) else { continue };
        let (name, locale) = (left[..split].trim().to_string(), left[split..].trim().to_string());
        if !locale.starts_with(&format!("{code}_")) && locale != code {
            continue;
        }
        // The exact region first, then the voices with natural names (not the novelty ones).
        let novelty = ["Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester", "Organ", "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox", "Albert", "Fred", "Junior", "Kathy", "Ralph"];
        if novelty.iter().any(|n| name.starts_with(n)) {
            continue;
        }
        // macOS lists a voice twice when more than one quality of it is installed.
        if found.iter().any(|f| f.1 == name) {
            continue;
        }
        let mut score = if locale == tag { 0 } else { 10 };
        if name.contains('(') {
            score += 5;
        }
        found.push((score, name, locale));
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    found.into_iter().map(|(_, n, l)| (n, l)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speaks one short sentence with the system voice (run by hand: it makes a sound).
    #[test]
    #[ignore]
    fn system_voice_speaks_and_finishes() {
        let mut s = Speaker::default();
        let how = How::System { voice: None, rate: 1.2 };
        s.speak("Tokens flow into the layer.", &how, how.clone());
        let started = Instant::now();
        while s.poll() == State::Speaking && started.elapsed() < Duration::from_secs(20) {
            s.beat();
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(s.state(), State::Finished, "{:?}", s.error);
        assert_eq!(s.used, Some("system"));
    }

    /// The watchdog stops speech when the heartbeat stops (the view was left).
    #[test]
    #[ignore]
    fn speech_stops_when_the_view_is_left() {
        let mut s = Speaker::default();
        let how = How::System { voice: None, rate: 1.0 };
        s.speak("This sentence is long enough that it would still be speaking after two seconds have passed.", &how, how.clone());
        std::thread::sleep(Duration::from_millis(1600));
        assert_eq!(s.poll(), State::Finished);
    }

    /// A local stand-in for `POST /v1/audio/speech`. Modes: "ok", "401", "500", "slow",
    /// "old" (rejects gpt-4o-mini-tts like a server that only knows tts-1), "json" (200 but not audio).
    pub(crate) struct FakeSpeech {
        pub base: String,
        pub hits: Arc<Mutex<Vec<String>>>,
        pub mode: Arc<Mutex<String>>,
    }

    pub(crate) fn wav(ms: u32) -> Vec<u8> {
        let rate = 24000u32;
        let n = rate * ms / 1000;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + n * 2).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * 2).to_le_bytes());
        v.extend_from_slice(&2u16.to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(n * 2).to_le_bytes());
        v.resize(v.len() + (n * 2) as usize, 0);
        v
    }

    pub(crate) fn fake_speech(mode: &str) -> FakeSpeech {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let hits = Arc::new(Mutex::new(Vec::new()));
        let mode = Arc::new(Mutex::new(mode.to_string()));
        let (h, m) = (hits.clone(), mode.clone());
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut c) = conn else { continue };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head, body) = loop {
                    let n = c.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break (String::new(), Vec::new());
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..p]).to_string();
                        let len = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0))).unwrap_or(0);
                        while buf.len() < p + 4 + len {
                            let n = c.read(&mut chunk).unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        break (head, buf[p + 4..].to_vec());
                    }
                };
                let body = String::from_utf8_lossy(&body).to_string();
                h.lock().unwrap().push(format!("{}\n\n{}", head, body));
                let mode = m.lock().unwrap().clone();
                let json = modeldive_core::Json::parse(&body).ok();
                let field = |k: &str| json.as_ref().and_then(|j| j.get(k)).and_then(|v| v.as_str()).unwrap_or("").to_string();
                let first = head.lines().next().unwrap_or("");
                let auth = head.lines().any(|l| l.eq_ignore_ascii_case("authorization: bearer test-key"));
                let send = |c: &mut std::net::TcpStream, code: &str, ty: &str, data: &[u8]| {
                    let _ = write!(c, "HTTP/1.1 {code}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len());
                    let _ = c.write_all(data);
                };
                if !first.starts_with("POST /v1/audio/speech ") {
                    send(&mut c, "404 Not Found", "application/json", br#"{"error":{"message":"not found"}}"#);
                } else if !auth || mode == "401" {
                    send(&mut c, "401 Unauthorized", "application/json", br#"{"error":{"message":"Incorrect API key provided"}}"#);
                } else if mode == "500" {
                    send(&mut c, "500 Internal Server Error", "application/json", br#"{"error":{"message":"server error"}}"#);
                } else if field("input").is_empty() || field("voice").is_empty() || field("response_format") != "wav" || !["gpt-4o-mini-tts", "tts-1"].contains(&field("model").as_str()) {
                    send(&mut c, "400 Bad Request", "application/json", br#"{"error":{"message":"bad body"}}"#);
                } else if mode == "old" && field("model") == "gpt-4o-mini-tts" {
                    send(&mut c, "400 Bad Request", "application/json", br#"{"error":{"message":"The model `gpt-4o-mini-tts` does not exist","code":"model_not_found"}}"#);
                } else if mode == "json" {
                    send(&mut c, "200 OK", "application/json", br#"{"ok":true}"#);
                } else {
                    if mode == "slow" {
                        std::thread::sleep(Duration::from_secs(3));
                    }
                    send(&mut c, "200 OK", "audio/wav", &wav(300));
                }
            }
        });
        FakeSpeech { base, hits, mode }
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("modeldive-voice-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn speech_request_has_the_openai_shape_and_lands_in_the_file() {
        let s = fake_speech("ok");
        let d = temp("shape");
        let f = d.join("a.wav");
        fetch(&s.base, "test-key", "coral", "Hello there.", &f).unwrap();
        assert_eq!(&std::fs::read(&f).unwrap()[..4], b"RIFF");
        let hits = s.hits.lock().unwrap();
        assert_eq!(hits.len(), 1);
        let (head, body) = hits[0].split_once("\n\n").unwrap();
        assert!(head.starts_with("POST /v1/audio/speech HTTP/1.1"), "{head}");
        assert!(head.to_lowercase().contains("content-type: application/json"));
        let j = modeldive_core::Json::parse(body).unwrap();
        assert_eq!(j.get("model").and_then(|v| v.as_str()), Some("gpt-4o-mini-tts"));
        assert_eq!(j.get("voice").and_then(|v| v.as_str()), Some("coral"));
        assert_eq!(j.get("input").and_then(|v| v.as_str()), Some("Hello there."));
        assert_eq!(j.get("response_format").and_then(|v| v.as_str()), Some("wav"));
        // The key goes in a header, never in the body.
        assert!(!body.contains("test-key"));
    }

    #[test]
    fn speech_falls_back_to_tts1_when_the_model_is_unknown() {
        let s = fake_speech("old");
        let f = temp("old").join("a.wav");
        fetch(&s.base, "test-key", "alloy", "Hi.", &f).unwrap();
        let hits = s.hits.lock().unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits[1].contains("\"tts-1\""));
    }

    #[test]
    fn speech_errors_are_reported_and_not_retried() {
        for (mode, want, tries) in [("401", "HTTP 401", 1), ("500", "HTTP 500", 1), ("json", "not a WAV", 1)] {
            let s = fake_speech(mode);
            let f = temp(mode).join("a.wav");
            let e = fetch(&s.base, "test-key", "alloy", "Hi.", &f).unwrap_err();
            assert!(e.contains(want), "{mode}: {e}");
            assert_eq!(s.hits.lock().unwrap().len(), tries, "{mode}");
            assert!(!f.exists() && !f.with_extension("part").exists(), "{mode}: no file is left behind");
        }
        // Wrong key.
        let s = fake_speech("ok");
        let e = fetch(&s.base, "other", "alloy", "Hi.", &temp("key").join("a.wav")).unwrap_err();
        assert!(e.contains("401"), "{e}");
    }

    /// The whole path through the Speaker: fetched in the background without blocking, cached,
    /// played, stopped; the second time comes from the cache; failures fall back to the system
    /// voice with the error kept for the notice. (Plays 0.3 s of silence; the fallback says one word.)
    #[test]
    fn speaker_fetches_caches_plays_stops_and_falls_back() {
        let s = fake_speech("slow");
        let d = temp("speaker");
        *TEST_CACHE.lock().unwrap() = Some(d.clone());
        let api = How::Api { base: s.base.clone(), key: "test-key".into(), voice: "nova".into() };
        let sys = How::System { voice: None, rate: 1.0 };
        let mut sp = Speaker::default();
        let t0 = Instant::now();
        sp.speak("Cached sentence.", &api, sys.clone());
        assert!(t0.elapsed() < Duration::from_millis(100), "speak() must not wait for the network");
        assert_eq!(sp.poll(), State::Fetching);
        while sp.poll() == State::Fetching && t0.elapsed() < Duration::from_secs(20) {
            sp.beat();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(t0.elapsed() >= Duration::from_secs(3), "the slow server was waited for in the background");
        assert_eq!(sp.used, Some("api"), "{:?}", sp.error);
        let cached: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wav")).collect();
        assert_eq!(cached.len(), 1);
        assert!(matches!(sp.state(), State::Speaking | State::Finished));
        sp.stop();
        assert_eq!(sp.state(), State::Idle);
        // Second time: from the cache, no request.
        *s.mode.lock().unwrap() = "500".into();
        sp.speak("Cached sentence.", &api, sys.clone());
        assert_eq!(s.hits.lock().unwrap().len(), 1);
        assert!(matches!(sp.state(), State::Speaking | State::Finished));
        sp.stop();
        assert_eq!(sp.state(), State::Idle, "pause stops playback");
        // A new text while the service fails: the system voice speaks and the error is kept.
        sp.speak("Hi.", &api, sys.clone());
        let t1 = Instant::now();
        while sp.poll() == State::Fetching && t1.elapsed() < Duration::from_secs(10) {
            sp.beat();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(sp.used, Some("system"));
        assert!(sp.error.as_deref().is_some_and(|e| e.contains("500")), "{:?}", sp.error);
        sp.stop();
        // A fetch abandoned by a scene change never plays later.
        *s.mode.lock().unwrap() = "slow".into();
        sp.speak("Another sentence.", &api, sys);
        sp.stop();
        std::thread::sleep(Duration::from_millis(3500));
        assert_eq!(sp.poll(), State::Idle);
        *TEST_CACHE.lock().unwrap() = None;
    }

    #[test]
    fn elevenlabs_request_sends_xi_api_key_and_wraps_pcm_as_wav() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/elevenlabs/v1", listener.local_addr().unwrap());
        let hits = Arc::new(Mutex::new(Vec::<String>::new()));
        let h = hits.clone();
        std::thread::spawn(move || {
            for (i, conn) in listener.incoming().take(3).enumerate() {
                let Ok(mut c) = conn else { continue };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let (head, body) = loop {
                    let n = c.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break (String::new(), Vec::new());
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..p]).to_string();
                        let len = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0))).unwrap_or(0);
                        while buf.len() < p + 4 + len {
                            let n = c.read(&mut chunk).unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        break (head, buf[p + 4..].to_vec());
                    }
                };
                h.lock().unwrap().push(format!("{head}\n\n{}", String::from_utf8_lossy(&body)));
                let ok_key = head.lines().any(|l| l.eq_ignore_ascii_case("xi-api-key: el-test-key"));
                let send = |c: &mut std::net::TcpStream, code: &str, ty: &str, data: &[u8]| {
                    let _ = write!(c, "HTTP/1.1 {code}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len());
                    let _ = c.write_all(data);
                };
                if !ok_key {
                    send(&mut c, "401 Unauthorized", "application/json", br#"{"detail":{"message":"Invalid xi-api-key"}}"#);
                } else if i == 2 {
                    send(&mut c, "500 Internal Server Error", "application/json", br#"{"detail":"upstream down"}"#);
                } else {
                    // 4800 bytes = 0.1 s of 16-bit mono 24 kHz silence PCM.
                    send(&mut c, "200 OK", "application/octet-stream", &vec![0u8; 4800]);
                }
            }
        });
        let d = temp("eleven");
        let f = d.join("ok.wav");
        fetch(&base, "el-test-key", "Rachel", "Hello ElevenLabs.", &f).unwrap();
        let data = std::fs::read(&f).unwrap();
        assert_eq!(&data[..4], b"RIFF");
        assert_eq!(&data[8..12], b"WAVE");
        assert_eq!(data.len(), 44 + 4800);
        // Wrong key → HTTP 401 with server detail.
        let e401 = fetch(&base, "bad-key", "Rachel", "No.", &d.join("bad.wav")).unwrap_err();
        assert!(e401.contains("HTTP 401") && e401.contains("Invalid xi-api-key"), "{e401}");
        // Server error → HTTP 500 with detail.
        let e500 = fetch(&base, "el-test-key", "Rachel", "Err.", &d.join("err.wav")).unwrap_err();
        assert!(e500.contains("HTTP 500") && e500.contains("upstream down"), "{e500}");
        let hits = hits.lock().unwrap();
        assert_eq!(hits.len(), 3);
        let (head, body) = hits[0].split_once("\n\n").unwrap();
        assert!(head.starts_with("POST /elevenlabs/v1/text-to-speech/Rachel?output_format=pcm_24000 HTTP/1.1"), "{head}");
        assert!(head.to_lowercase().contains("xi-api-key: el-test-key"), "{head}");
        assert!(!body.contains("el-test-key"));
        let j = modeldive_core::Json::parse(body).unwrap();
        assert_eq!(j.get("text").and_then(|v| v.as_str()), Some("Hello ElevenLabs."));
        assert_eq!(j.get("model_id").and_then(|v| v.as_str()), Some("eleven_multilingual_v2"));
    }

    #[test]
    fn voices_are_parsed_for_the_language() {
        let _ = system_voices();
    }

    #[test]
    fn local_url_rejects_prefix_and_userinfo_spoofs() {
        assert!(is_local_url("http://localhost/v1"));
        assert!(is_local_url("http://localhost:8080/v1"));
        assert!(is_local_url("https://127.0.0.1:443/v1"));
        assert!(is_local_url("http://[::1]:8000/v1"));
        assert!(!is_local_url("http://localhost.attacker.example/v1"));
        assert!(!is_local_url("http://localhost@attacker.example/v1"));
        assert!(!is_local_url("http://127.0.0.1.evil.example/v1"));
        assert!(!is_local_url("http://[::1]@evil.example/v1"));
        assert!(!is_local_url("ftp://localhost/v1"));
    }

    #[test]
    fn elevenlabs_voice_is_percent_encoded() {
        assert_eq!(percent_encode_segment("Rachel"), "Rachel");
        assert_eq!(percent_encode_segment("../admin?x=1#frag"), "..%2Fadmin%3Fx%3D1%23frag");
        assert_eq!(percent_encode_segment("my voice"), "my%20voice");
    }

    #[test]
    fn prune_cache_evicts_oldest_over_cap() {
        let d = temp("prune");
        let f1 = d.join("old.wav");
        let f2 = d.join("mid.wav");
        let f3 = d.join("new.wav");
        std::fs::write(&f1, vec![1u8; 60]).unwrap();
        std::thread::sleep(Duration::from_millis(25));
        std::fs::write(&f2, vec![2u8; 60]).unwrap();
        std::thread::sleep(Duration::from_millis(25));
        std::fs::write(&f3, vec![3u8; 60]).unwrap();
        prune_cache(&d, 100);
        let remaining: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(remaining, vec!["new.wav"], "oldest files evicted until <= 100 bytes");
    }
}
