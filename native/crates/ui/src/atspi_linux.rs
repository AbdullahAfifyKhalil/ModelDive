//! The AT-SPI2 connection on Linux: our own D-Bus client (`crate::dbus`) over the unix socket
//! of the accessibility bus. `linux.rs` starts it, polls its socket with the X connection, and
//! hands it each frame's tree; what objects answer is `crate::atspi`.
//!
//! Start-up (on a helper thread, so a missing or slow bus never delays the window):
//! `AT_SPI_BUS_ADDRESS` if set, else the session bus (`DBUS_SESSION_BUS_ADDRESS`) →
//! `org.a11y.Bus.GetAddress` → connect, SASL EXTERNAL, `Hello`, then
//! `org.a11y.atspi.Socket.Embed` on the registry with our root. Any failure leaves screen-reader
//! support off (the app works as before).
//!
//! Written without a Linux machine: checked by the unit tests of `dbus`/`atspi` and by
//! `cargo check --target x86_64-unknown-linux-gnu`, not against a running Orca.

use std::io::{Read, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::mpsc;
use std::time::Duration;

use crate::a11y::{Action, Node};
use crate::atspi::{self, Tree};
use crate::dbus::{self, Message, Value};

extern "C" {
    /// `uid_t getuid(void);`
    fn getuid() -> u32;
}

pub struct Bus {
    stream: UnixStream,
    inbuf: Vec<u8>,
    outbuf: Vec<u8>,
    serial: u32,
    pub name: String,
    desktop: (String, String),
    app_id: i32,
    last: Vec<Node>,
    last_focus: Option<u64>,
}

const MAX_OUTBUF: usize = 4 * 1024 * 1024;
const MAX_INBUF: usize = 16 * 1024 * 1024;

/// What the window tells the bus about itself each time.
pub struct Window<'a> {
    pub nodes: &'a [Node],
    pub focus: Option<u64>,
    pub title: &'a str,
    pub origin: (i32, i32),
    pub scale: f32,
    pub size: (f32, f32),
}

fn open(addr: &str) -> Option<UnixStream> {
    let (path, abstract_ns) = dbus::unix_address(addr)?;
    let stream = if abstract_ns {
        use std::os::linux::net::SocketAddrExt;
        let a = std::os::unix::net::SocketAddr::from_abstract_name(path.as_bytes()).ok()?;
        UnixStream::connect_addr(&a).ok()?
    } else {
        UnixStream::connect(&path).ok()?
    };
    stream.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    let mut s = stream;
    s.write_all(b"\0").ok()?;
    s.write_all(dbus::auth_external(unsafe { getuid() }).as_bytes()).ok()?;
    let line = read_line(&mut s)?;
    dbus::auth_ok(&line)?;
    s.write_all(b"BEGIN\r\n").ok()?;
    Some(s)
}

fn read_line(s: &mut UnixStream) -> Option<String> {
    let mut out = Vec::new();
    let mut b = [0u8; 1];
    while !out.ends_with(b"\r\n") {
        if s.read(&mut b).ok()? == 0 || out.len() > 4096 {
            return None;
        }
        out.push(b[0]);
    }
    String::from_utf8(out).ok()
}

/// Send a call and wait (blocking, with the socket's timeout) for its reply.
/// Any incoming method calls that arrive before our reply are appended to `deferred` so they
/// can be replayed once the main loop starts pumping.
fn call(s: &mut UnixStream, serial: &mut u32, mut m: Message, inbuf: &mut Vec<u8>, mut deferred: Option<&mut Vec<u8>>) -> Option<Message> {
    *serial += 1;
    m.serial = *serial;
    s.write_all(&m.encode()).ok()?;
    loop {
        while let Some(r) = dbus::frame_len(inbuf) {
            let n = r.ok()?;
            let msg = Message::decode(&inbuf[..n]).ok();
            let raw = inbuf[..n].to_vec();
            inbuf.drain(..n);
            if let Some(msg) = msg {
                if msg.reply_serial == Some(*serial) {
                    return (msg.kind == dbus::METHOD_RETURN).then_some(msg);
                }
                if msg.kind == dbus::METHOD_CALL {
                    if let Some(def) = deferred.as_deref_mut() {
                        if def.len().saturating_add(raw.len()) <= MAX_INBUF {
                            def.extend_from_slice(&raw);
                        }
                    }
                }
            }
        }
        let mut buf = [0u8; 4096];
        let n = s.read(&mut buf).ok()?;
        if n == 0 || inbuf.len().saturating_add(n) > MAX_INBUF {
            return None;
        }
        inbuf.extend_from_slice(&buf[..n]);
    }
}

fn hello(s: &mut UnixStream, serial: &mut u32, inbuf: &mut Vec<u8>) -> Option<String> {
    let r = call(s, serial, Message::call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", vec![]), inbuf, None)?;
    r.body.first()?.as_str().map(str::to_string)
}

fn connect() -> Option<Bus> {
    let addr = match std::env::var("AT_SPI_BUS_ADDRESS") {
        Ok(a) if !a.is_empty() => a,
        _ => {
            let session = match std::env::var("DBUS_SESSION_BUS_ADDRESS") {
                Ok(a) if !a.is_empty() => a,
                _ => {
                    let dir = std::env::var("XDG_RUNTIME_DIR").ok()?;
                    format!("unix:path={dir}/bus")
                }
            };
            let mut s = open(&session)?;
            let (mut serial, mut inbuf) = (0, Vec::new());
            hello(&mut s, &mut serial, &mut inbuf)?;
            let r = call(&mut s, &mut serial, Message::call("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress", vec![]), &mut inbuf, None)?;
            r.body.first()?.as_str()?.to_string()
        }
    };
    let mut s = open(&addr)?;
    let (mut serial, mut inbuf) = (0, Vec::new());
    let name = hello(&mut s, &mut serial, &mut inbuf)?;
    // Embed may be answered after (or in the same read chunk as) registry callbacks into us
    // (such as Application.Id Set or initial GetAll). Preserve both deferred calls and any
    // trailing bytes already buffered in `inbuf` for the first pump().
    let mut deferred = Vec::new();
    let r = call(&mut s, &mut serial, atspi::embed(&name), &mut inbuf, Some(&mut deferred))?;
    deferred.extend_from_slice(&inbuf);
    let desktop = match r.body.first() {
        Some(Value::Struct(v)) if v.len() == 2 => (v[0].as_str()?.to_string(), v[1].as_str()?.to_string()),
        _ => ("org.a11y.atspi.Registry".into(), atspi::ROOT.into()),
    };
    s.set_nonblocking(true).ok()?;
    let mut bus = Bus { stream: s, inbuf: deferred, outbuf: Vec::new(), serial, name, desktop, app_id: 0, last: Vec::new(), last_focus: None };
    bus.send(atspi::window_activate(true));
    let _ = bus.flush();
    Some(bus)
}

/// Start connecting in the background; the bus arrives on the channel (or never).
pub fn start() -> mpsc::Receiver<Bus> {
    let (tx, rx) = mpsc::channel();
    let _ = std::thread::Builder::new().name("atspi-connect".into()).spawn(move || {
        if std::env::var_os("MODELDIVE_NO_ATSPI").is_some() {
            return;
        }
        if let Some(b) = connect() {
            let _ = tx.send(b);
        }
    });
    rx
}

impl Bus {
    pub fn fd(&self) -> i32 {
        self.stream.as_raw_fd()
    }
    pub fn wants_write(&self) -> bool {
        !self.outbuf.is_empty()
    }

    fn send(&mut self, mut m: Message) {
        self.serial = self.serial.wrapping_add(1).max(1);
        m.serial = self.serial;
        let encoded = m.encode();
        // Bound the outbound queue so a stalled accessibility daemon cannot grow memory
        // without limit.
        if self.outbuf.len().saturating_add(encoded.len()) > MAX_OUTBUF {
            return;
        }
        self.outbuf.extend_from_slice(&encoded);
    }

    fn flush(&mut self) -> bool {
        while !self.outbuf.is_empty() {
            match self.stream.write(&self.outbuf) {
                Ok(0) => return false,
                Ok(n) => {
                    self.outbuf.drain(..n);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return true,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return false,
            }
        }
        true
    }

    fn tree<'a>(&'a self, w: &Window<'a>) -> Tree<'a> {
        Tree { nodes: w.nodes, focus: w.focus, bus: &self.name, title: w.title, desktop: (&self.desktop.0, &self.desktop.1), origin: w.origin, scale: w.scale, size: w.size, app_id: self.app_id }
    }

    /// Read and answer what arrived. Returns the actions asked for, or None if the bus closed.
    pub fn pump(&mut self, w: &Window) -> Option<Vec<(u64, Action)>> {
        let mut buf = [0u8; 16384];
        loop {
            match self.stream.read(&mut buf) {
                Ok(0) => return None,
                Ok(n) => {
                    if self.inbuf.len().saturating_add(n) > MAX_INBUF {
                        return None;
                    }
                    self.inbuf.extend_from_slice(&buf[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        let mut acts = Vec::new();
        let mut replies = Vec::new();
        while let Some(r) = dbus::frame_len(&self.inbuf) {
            let n = r.ok()?;
            let msg = Message::decode(&self.inbuf[..n]);
            self.inbuf.drain(..n);
            let Ok(msg) = msg else { continue };
            if msg.kind != dbus::METHOD_CALL {
                continue;
            }
            if msg.interface.as_deref() == Some("org.freedesktop.DBus.Properties")
                && msg.member.as_deref() == Some("Set")
                && msg.path.as_deref() == Some(atspi::ROOT)
                && msg.body.first().and_then(Value::as_str) == Some("org.a11y.atspi.Application")
                && msg.body.get(1).and_then(Value::as_str) == Some("Id")
            {
                if let Some(id) = msg.body.get(2).and_then(Value::as_i64) {
                    self.app_id = id as i32;
                }
            }
            let (reply, a) = self.tree(w).handle(&msg);
            acts.extend(a);
            replies.extend(reply);
        }
        for r in replies {
            self.send(r);
        }
        self.flush().then_some(acts)
    }

    /// After a frame: announce what changed. Returns false if the bus closed.
    pub fn after_frame(&mut self, w: &Window) -> bool {
        let ev = atspi::events(&self.tree(w), &self.last, self.last_focus);
        self.last = w.nodes.to_vec();
        self.last_focus = w.focus;
        for e in ev {
            self.send(e);
        }
        self.flush()
    }

    /// Announce window focus activation/deactivation.
    pub fn set_active(&mut self, active: bool) -> bool {
        self.send(atspi::window_activate(active));
        self.flush()
    }
}
