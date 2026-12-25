//! The links a headset can reach the app over, and how to find it: this computer's addresses
//! (Wi-Fi, Ethernet, Thunderbolt Bridge, direct cables), the USB cable (`adb reverse`, so the
//! Quest or Android XR browser opens `http://localhost:PORT`, a secure context with no
//! certificate at all), RDMA status, and mDNS (`_modeldive._tcp` and the computer's `.local`
//! name) so remembered devices find the app again.

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub struct Address {
    pub interface: String,
    pub ip: std::net::Ipv4Addr,
    /// wifi, ethernet, thunderbolt, cable (link-local), vpn, loopback
    pub kind: &'static str,
}

impl Address {
    pub fn label(&self) -> &'static str {
        link_label(self.kind)
    }
}

pub fn link_label(kind: &str) -> &'static str {
    use crate::lang::mark;
    match kind {
        "wifi" => mark("Wi-Fi"),
        "ethernet" => mark("Ethernet"),
        "thunderbolt" => mark("Thunderbolt Bridge"),
        "cable" => mark("Direct cable"),
        "usb" => mark("USB cable"),
        "loopback" => mark("This computer"),
        _ => mark("Network"),
    }
}

pub fn host_name() -> String {
    #[cfg(unix)]
    {
        extern "C" {
            fn gethostname(name: *mut std::ffi::c_char, len: usize) -> std::ffi::c_int;
        }
        let mut b = [0 as std::ffi::c_char; 256];
        // SAFETY: the buffer has room for 255 bytes and a terminator.
        if unsafe { gethostname(b.as_mut_ptr(), 255) } == 0 {
            // SAFETY: gethostname wrote a NUL-terminated string.
            let s = unsafe { std::ffi::CStr::from_ptr(b.as_ptr()) }.to_string_lossy().to_string();
            return s.trim_end_matches(".local").to_string();
        }
        String::from("modeldive")
    }
    #[cfg(not(unix))]
    {
        std::env::var("COMPUTERNAME").unwrap_or_else(|_| "modeldive".into())
    }
}

/// The `.local` name other devices can use (mDNS).
pub fn local_name() -> String {
    // macOS: the Bonjour name (System Settings → Sharing → Local hostname), which may differ from
    // the host name.
    #[cfg(target_os = "macos")]
    {
        static NAME: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        if let Some(n) = NAME.get_or_init(|| Command::new("/usr/sbin/scutil").args(["--get", "LocalHostName"]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())) {
            return format!("{n}.local");
        }
    }
    let h: String = host_name().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).collect();
    format!("{}.local", h.trim_matches('-'))
}

/// macOS: interface → hardware port ("Wi-Fi", "Thunderbolt Bridge", "USB 10/100 LAN"…).
fn hardware_ports() -> BTreeMap<String, String> {
    static PORTS: std::sync::OnceLock<BTreeMap<String, String>> = std::sync::OnceLock::new();
    PORTS
        .get_or_init(|| {
            let mut m = BTreeMap::new();
            if cfg!(target_os = "macos") {
                if let Ok(o) = Command::new("/usr/sbin/networksetup").arg("-listallhardwareports").output() {
                    let text = String::from_utf8_lossy(&o.stdout).to_string();
                    let mut port = String::new();
                    for l in text.lines() {
                        if let Some(p) = l.strip_prefix("Hardware Port: ") {
                            port = p.to_string();
                        } else if let Some(d) = l.strip_prefix("Device: ") {
                            m.insert(d.trim().to_string(), port.clone());
                        }
                    }
                }
            }
            m
        })
        .clone()
}

pub fn classify(interface: &str, ip: std::net::Ipv4Addr) -> &'static str {
    if ip.is_loopback() {
        return "loopback";
    }
    let ports = hardware_ports();
    let port = ports.get(interface).map(|s| s.to_lowercase()).unwrap_or_default();
    if interface.starts_with("bridge") || port.contains("thunderbolt") {
        return "thunderbolt";
    }
    if ip.is_link_local() {
        return "cable";
    }
    if port.contains("wi-fi") || interface.starts_with("wl") {
        return "wifi";
    }
    if interface.starts_with("utun") || interface.starts_with("tun") || interface.starts_with("wg") || interface.starts_with("ppp") {
        return "vpn";
    }
    if !port.is_empty() || interface.starts_with("en") || interface.starts_with("eth") {
        return "ethernet";
    }
    "network"
}

/// This computer's IPv4 addresses that a headset could reach (no loopback, no VPN tunnels).
pub fn addresses() -> Vec<Address> {
    let mut out = Vec::new();
    for (name, ip) in raw_addresses() {
        let kind = classify(&name, ip);
        if matches!(kind, "loopback" | "vpn") || name.starts_with("awdl") || name.starts_with("llw") || name.starts_with("anpi") {
            continue;
        }
        out.push(Address { interface: name, ip, kind });
    }
    // Wi-Fi and Ethernet first (what a headset uses), then cables and bridges.
    out.sort_by_key(|a| match a.kind {
        "wifi" => 0,
        "ethernet" => 1,
        "thunderbolt" => 2,
        "cable" => 3,
        _ => 4,
    });
    out
}

#[cfg(unix)]
fn raw_addresses() -> Vec<(String, std::net::Ipv4Addr)> {
    use std::ffi::{c_char, c_void, CStr};
    #[repr(C)]
    struct IfAddrs {
        next: *mut IfAddrs,
        name: *const c_char,
        flags: u32,
        addr: *const u8,
        netmask: *const c_void,
        dst: *const c_void,
        data: *const c_void,
    }
    extern "C" {
        fn getifaddrs(out: *mut *mut IfAddrs) -> i32;
        fn freeifaddrs(p: *mut IfAddrs);
    }
    let mut v = Vec::new();
    let mut head: *mut IfAddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills a list we walk and free once; sockaddr_in keeps the IPv4 address at
    // bytes 4..8 on both BSD (len, family) and Linux (family as u16) layouts.
    unsafe {
        if getifaddrs(&mut head) != 0 {
            return v;
        }
        let mut p = head;
        while !p.is_null() {
            let a = &*p;
            const UP: u32 = 1;
            if !a.addr.is_null() && a.flags & UP != 0 {
                let family = if cfg!(any(target_os = "macos", target_os = "ios", target_os = "freebsd")) { *a.addr.add(1) as u16 } else { u16::from_ne_bytes([*a.addr, *a.addr.add(1)]) };
                if family == 2 {
                    let ip = std::net::Ipv4Addr::new(*a.addr.add(4), *a.addr.add(5), *a.addr.add(6), *a.addr.add(7));
                    let name = CStr::from_ptr(a.name).to_string_lossy().to_string();
                    v.push((name, ip));
                }
            }
            p = a.next;
        }
        freeifaddrs(head);
    }
    v
}

#[cfg(not(unix))]
fn raw_addresses() -> Vec<(String, std::net::Ipv4Addr)> {
    // The address of the default route (no packet is sent by connecting a UDP socket).
    let s = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("192.0.2.1:9").map(|_| s));
    match s.and_then(|s| s.local_addr()) {
        Ok(std::net::SocketAddr::V4(a)) => vec![("lan".into(), *a.ip())],
        _ => Vec::new(),
    }
}

/// Which link a connection arrived over, from the address it reached us at.
pub fn link_of(local: std::net::IpAddr, usb: bool) -> &'static str {
    match local {
        std::net::IpAddr::V4(ip) if ip.is_loopback() => {
            if usb {
                "usb"
            } else {
                "loopback"
            }
        }
        std::net::IpAddr::V4(ip) => raw_addresses().into_iter().find(|(_, a)| *a == ip).map(|(n, a)| classify(&n, a)).unwrap_or("network"),
        std::net::IpAddr::V6(ip) if ip.is_loopback() => {
            if usb {
                "usb"
            } else {
                "loopback"
            }
        }
        _ => "network",
    }
}

/// RDMA over Thunderbolt (macOS 26.2+): present / enabled. Read only (`rdma_ctl status`).
pub fn rdma_status() -> Option<bool> {
    if !cfg!(target_os = "macos") || !std::path::Path::new("/usr/bin/rdma_ctl").exists() {
        return None;
    }
    let o = Command::new("/usr/bin/rdma_ctl").arg("status").output().ok()?;
    Some(String::from_utf8_lossy(&o.stdout).trim() == "enabled")
}

// ---------------------------------------------------------------------------------------------
// USB: adb reverse

#[derive(Clone, Debug, PartialEq)]
pub struct UsbDevice {
    pub serial: String,
    pub model: String,
    /// device, unauthorized, offline…
    pub state: String,
    pub forwarded: bool,
    pub error: Option<String>,
}

/// Find `adb` for the USB cable link, unless `MODELDIVE_ADB=0` turns it off. An executable path
/// names one; `1` also forwards devices that are not known headsets (see [`is_headset`]).
pub fn find_adb() -> Option<std::path::PathBuf> {
    let raw = std::env::var_os("MODELDIVE_ADB").unwrap_or_default();
    let val = raw.to_string_lossy();
    let trimmed = val.trim();
    if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") || trimmed.eq_ignore_ascii_case("off") {
        return None;
    }
    if !trimmed.is_empty() && !adb_for_all(trimmed) {
        let p = std::path::PathBuf::from(raw);
        return p.is_file().then_some(p);
    }
    let exe = if cfg!(windows) { "adb.exe" } else { "adb" };
    let mut dirs: Vec<std::path::PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    for v in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(h) = std::env::var_os(v) {
            dirs.push(std::path::PathBuf::from(h).join("platform-tools"));
        }
    }
    if let Some(h) = std::env::var_os("HOME") {
        dirs.push(std::path::PathBuf::from(&h).join("Library/Android/sdk/platform-tools"));
        dirs.push(std::path::PathBuf::from(&h).join("Android/Sdk/platform-tools"));
    }
    // Opened from the Finder or a desktop menu, the app gets a short PATH.
    if cfg!(unix) {
        dirs.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(std::path::PathBuf::from));
    }
    // The one the user downloaded with the Headset page's button.
    dirs.push(tools_dir());
    dirs.into_iter().map(|d| d.join(exe)).find(|p| p.is_file())
}

/// Google's page for the tool. Its licence is the user's to accept, so the app opens the page and
/// does not download it itself.
pub const ADB_PAGE: &str = "https://developer.android.com/tools/releases/platform-tools#downloads";

fn tools_dir() -> std::path::PathBuf {
    crate::settings::dir().join("platform-tools")
}

fn downloads_dir() -> Option<std::path::PathBuf> {
    if cfg!(target_os = "linux") {
        // The folder has a translated name on many desktops.
        if let Ok(o) = Command::new("xdg-user-dir").arg("DOWNLOAD").output() {
            let p = std::path::PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
            if o.status.success() && p.is_dir() {
                return Some(p);
            }
        }
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })?;
    Some(std::path::PathBuf::from(home).join("Downloads"))
}

/// The platform tools in `downloads`: the unpacked folder, or else the newest archive that is
/// whole (a browser keeps an empty or differently named file until the download ends).
fn downloaded_tools(downloads: &std::path::Path) -> Option<std::path::PathBuf> {
    let folder = downloads.join("platform-tools");
    if folder.join(if cfg!(windows) { "adb.exe" } else { "adb" }).is_file() {
        return Some(folder);
    }
    std::fs::read_dir(downloads)
        .ok()?
        .flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_ascii_lowercase();
            n.starts_with("platform-tools") && n.ends_with(".zip")
        })
        .filter_map(|e| e.metadata().ok().filter(|m| m.is_file() && m.len() > 1 << 20).map(|m| (m.modified().ok(), e.path())))
        .max()
        .map(|x| x.1)
}

/// Copy the tool out of what was downloaded into `to`. `Ok(false)`: not there, or not whole, yet.
/// An error: it is there, and is not to be run.
fn take_tools(from: &std::path::Path, to: &std::path::Path) -> Result<bool, String> {
    let work = to.with_extension(format!("new-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let done = take_tools_in(from, to, &work);
    let _ = std::fs::remove_dir_all(&work);
    done
}

fn take_tools_in(from: &std::path::Path, to: &std::path::Path, work: &std::path::Path) -> Result<bool, String> {
    let out = work.join("out");
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let folder = if from.is_dir() {
        from.to_path_buf()
    } else {
        let mut c = if cfg!(target_os = "macos") {
            let mut c = Command::new("/usr/bin/ditto");
            c.arg("-xk").arg(from).arg(work);
            c
        } else if cfg!(windows) {
            let mut c = Command::new("tar");
            c.arg("-xf").arg(from).arg("-C").arg(work);
            c
        } else {
            let mut c = Command::new("unzip");
            c.arg("-q").arg(from).arg("-d").arg(work);
            c
        };
        if !c.output().is_ok_and(|o| o.status.success()) {
            return Ok(false);
        }
        work.join("platform-tools")
    };
    let exe = if cfg!(windows) { "adb.exe" } else { "adb" };
    for f in [exe, "AdbWinApi.dll", "AdbWinUsbApi.dll", "NOTICE.txt"] {
        if folder.join(f).is_file() {
            std::fs::copy(folder.join(f), out.join(f)).map_err(|e| e.to_string())?;
        }
    }
    let adb = out.join(exe);
    if !adb.is_file() {
        return Ok(false);
    }
    // Something in Downloads is not run on its name alone where its maker can be checked.
    if cfg!(target_os = "macos") {
        let google = "=anchor apple generic and certificate leaf[subject.OU] = \"EQHXZ8M8AV\"";
        if !Command::new("/usr/bin/codesign").args(["--verify", "--strict", "-R", google]).arg(&adb).output().is_ok_and(|o| o.status.success()) {
            return Err("not signed by Google".into());
        }
    }
    if !Command::new(&adb).arg("version").output().is_ok_and(|o| o.status.success()) {
        return Err("it does not run".into());
    }
    let _ = std::fs::remove_dir_all(to);
    std::fs::rename(&out, to).map_err(|e| e.to_string())?;
    Ok(true)
}

/// How far the user is with getting the tool.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum GetTool {
    #[default]
    Idle,
    /// The page was opened; the Downloads folder is watched.
    Waiting,
    /// What was downloaded is not Google's tool, or does not run.
    Refused,
}

fn adb_for_all(v: &str) -> bool {
    v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
}

/// A headset by its adb model name. Only these are given the cable link on their own: a phone or
/// another device on USB is left alone.
pub fn is_headset(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    ["quest", "pico", "vive", "galaxy xr", "sm-i610"].iter().any(|k| m.contains(k))
}

/// Parse `adb devices -l`.
pub fn parse_adb_devices(text: &str) -> Vec<UsbDevice> {
    text.lines()
        .skip_while(|l| !l.starts_with("List of devices"))
        .skip(1)
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let serial = parts.next()?.to_string();
            let state = parts.next()?.to_string();
            let model = l.split_whitespace().find_map(|p| p.strip_prefix("model:")).unwrap_or("").replace('_', " ");
            Some(UsbDevice { serial, model, state, forwarded: false, error: None })
        })
        .collect()
}

/// Watches for headsets on USB and forwards `port` on each (`adb reverse tcp:P tcp:P`), again
/// whenever one is plugged in. Runs until dropped.
pub struct UsbWatch {
    pub devices: Arc<Mutex<Vec<UsbDevice>>>,
    pub adb: Arc<Mutex<Option<std::path::PathBuf>>>,
    pub getting: Arc<Mutex<GetTool>>,
    stop: Arc<AtomicBool>,
}

impl UsbWatch {
    pub fn start(port: u16) -> UsbWatch {
        let devices: Arc<Mutex<Vec<UsbDevice>>> = Default::default();
        let stop = Arc::new(AtomicBool::new(false));
        let found = find_adb();
        let off = found.is_none() && std::env::var("MODELDIVE_ADB").is_ok_and(|v| !v.trim().is_empty() && !adb_for_all(v.trim()));
        let adb = Arc::new(Mutex::new(found));
        let getting: Arc<Mutex<GetTool>> = Default::default();
        if !off {
            let (d, s, a, g) = (devices.clone(), stop.clone(), adb.clone(), getting.clone());
            let any = std::env::var("MODELDIVE_ADB").is_ok_and(|v| adb_for_all(v.trim()));
            let _ = std::thread::Builder::new().name("modeldive-usb".into()).spawn(move || {
                let mut done: Vec<String> = Vec::new();
                while !s.load(Ordering::Relaxed) {
                    let mut tool = a.lock().ok().and_then(|x| x.clone());
                    if tool.is_none() {
                        // Only after the button was pressed is anything taken from Downloads.
                        if g.lock().is_ok_and(|x| *x != GetTool::Idle) {
                            if let Some(from) = downloads_dir().and_then(|x| downloaded_tools(&x)) {
                                let now = if take_tools(&from, &tools_dir()).is_err() { GetTool::Refused } else { GetTool::Waiting };
                                if let Ok(mut x) = g.lock() {
                                    *x = now;
                                }
                            }
                        }
                        tool = find_adb();
                        if let (Some(p), Ok(mut x)) = (&tool, a.lock()) {
                            *x = Some(p.clone());
                        }
                    }
                    if let Some(o) = tool.as_ref().and_then(|adb| Command::new(adb).args(["devices", "-l"]).output().ok()) {
                        let Some(adb) = tool.as_ref() else { continue };
                        let mut list = parse_adb_devices(&String::from_utf8_lossy(&o.stdout));
                        done.retain(|x| list.iter().any(|l| &l.serial == x && l.state == "device"));
                        for dev in list.iter_mut().filter(|l| l.state == "device" && (any || is_headset(&l.model))) {
                            if done.contains(&dev.serial) {
                                dev.forwarded = true;
                                continue;
                            }
                            let spec = format!("tcp:{port}");
                            match Command::new(adb).args(["-s", &dev.serial, "reverse", &spec, &spec]).output() {
                                Ok(o) if o.status.success() => {
                                    dev.forwarded = true;
                                    done.push(dev.serial.clone());
                                }
                                Ok(o) => dev.error = Some(String::from_utf8_lossy(&o.stderr).trim().to_string()),
                                Err(e) => dev.error = Some(e.to_string()),
                            }
                        }
                        if let Ok(mut d) = d.lock() {
                            *d = list;
                        }
                    }
                    for _ in 0..30 {
                        if s.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            });
        }
        UsbWatch { devices, adb, getting, stop }
    }

    pub fn has_adb(&self) -> bool {
        self.adb.lock().is_ok_and(|a| a.is_some())
    }

    /// The button on the Headset page: from now on the tool is looked for in Downloads.
    pub fn get_tool(&self) {
        if let Ok(mut g) = self.getting.lock() {
            *g = GetTool::Waiting;
        }
    }

    pub fn any_forwarded(&self) -> bool {
        self.devices.lock().map(|d| d.iter().any(|x| x.forwarded)).unwrap_or(false)
    }
}

impl Drop for UsbWatch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------------------------
// mDNS

/// Announces `_modeldive._tcp` on the local network while alive. macOS: the system's
/// mDNSResponder (`DNSServiceRegister`, libSystem), which also answers for the computer's
/// `.local` name. Linux: our own minimal responder (PTR/SRV/TXT/A answers to queries for the
/// service and the host name). Windows: not yet.
pub struct Mdns {
    #[cfg(target_os = "macos")]
    reference: *mut std::ffi::c_void,
    #[cfg(target_os = "linux")]
    stop: Arc<AtomicBool>,
    pub active: bool,
    pub note: String,
}
// SAFETY: the DNS-SD reference is only deallocated (once, in Drop).
unsafe impl Send for Mdns {}

impl Mdns {
    pub fn announce(name: &str, port: u16, txt: &[(&str, &str)]) -> Mdns {
        let rec = txt_record(txt);
        #[cfg(target_os = "macos")]
        {
            use std::ffi::{c_char, c_void, CString};
            extern "C" {
                fn DNSServiceRegister(sd: *mut *mut c_void, flags: u32, iface: u32, name: *const c_char, regtype: *const c_char, domain: *const c_char, host: *const c_char, port: u16, txt_len: u16, txt: *const c_void, cb: *const c_void, ctx: *mut c_void) -> i32;
            }
            let n = CString::new(name.replace('\0', "")).unwrap_or_default();
            let t = CString::new("_modeldive._tcp").unwrap_or_default();
            let mut r: *mut c_void = std::ptr::null_mut();
            // SAFETY: strings live through the call; the reference is kept and freed in Drop. A null
            // callback is allowed (no registration replies wanted).
            let e = unsafe { DNSServiceRegister(&mut r, 0, 0, n.as_ptr(), t.as_ptr(), std::ptr::null(), std::ptr::null(), port.to_be(), rec.len() as u16, rec.as_ptr() as *const c_void, std::ptr::null(), std::ptr::null_mut()) };
            if e == 0 {
                Mdns { reference: r, active: true, note: format!("_modeldive._tcp · {}", local_name()) }
            } else {
                Mdns { reference: std::ptr::null_mut(), active: false, note: format!("DNSServiceRegister failed ({e})") }
            }
        }
        #[cfg(target_os = "linux")]
        {
            let stop = Arc::new(AtomicBool::new(false));
            match linux_responder(name, port, rec, stop.clone()) {
                Ok(()) => Mdns { stop, active: true, note: format!("_modeldive._tcp · {}", local_name()) },
                Err(e) => Mdns { stop, active: false, note: e },
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = (name, port, rec);
            Mdns { active: false, note: "mDNS announcing is not available on this system yet".into() }
        }
    }
}

impl Drop for Mdns {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn DNSServiceRefDeallocate(sd: *mut std::ffi::c_void);
            }
            if !self.reference.is_null() {
                // SAFETY: made by DNSServiceRegister, freed once.
                unsafe { DNSServiceRefDeallocate(self.reference) }
            }
        }
        #[cfg(target_os = "linux")]
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// DNS TXT record bytes: length-prefixed "key=value" strings.
pub fn txt_record(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut v = Vec::new();
    for (k, val) in pairs {
        let s = format!("{k}={val}");
        let b = &s.as_bytes()[..s.len().min(255)];
        v.push(b.len() as u8);
        v.extend_from_slice(b);
    }
    v
}

/// DNS names as labels.
pub fn dns_name(name: &str) -> Vec<u8> {
    let mut v = Vec::new();
    for l in name.trim_end_matches('.').split('.') {
        let b = &l.as_bytes()[..l.len().min(63)];
        v.push(b.len() as u8);
        v.extend_from_slice(b);
    }
    v.push(0);
    v
}

/// The question names in an mDNS query (no compression pointers followed beyond the packet).
pub fn query_names(p: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    if p.len() < 12 || p[2] & 0x80 != 0 {
        return out;
    }
    let qd = u16::from_be_bytes([p[4], p[5]]) as usize;
    let mut at = 12;
    for _ in 0..qd.min(16) {
        let (name, next) = read_name(p, at);
        out.push(name.to_lowercase());
        at = next + 4;
        if at > p.len() {
            break;
        }
    }
    out
}

fn read_name(p: &[u8], mut at: usize) -> (String, usize) {
    let mut labels = Vec::new();
    let mut end = None;
    let mut hops = 0;
    while at < p.len() && hops < 32 {
        let n = p[at] as usize;
        if n == 0 {
            at += 1;
            break;
        }
        if n & 0xc0 == 0xc0 {
            if at + 1 >= p.len() {
                break;
            }
            end.get_or_insert(at + 2);
            at = ((n & 0x3f) << 8) | p[at + 1] as usize;
            hops += 1;
            continue;
        }
        if at + 1 + n > p.len() {
            break;
        }
        labels.push(String::from_utf8_lossy(&p[at + 1..at + 1 + n]).to_string());
        at += 1 + n;
    }
    (labels.join("."), end.unwrap_or(at))
}

/// An mDNS answer (authoritative response) with the given records.
pub fn answer(records: &[(Vec<u8>, u16, Vec<u8>)]) -> Vec<u8> {
    let mut v = vec![0, 0, 0x84, 0, 0, 0];
    v.extend_from_slice(&(records.len() as u16).to_be_bytes());
    v.extend_from_slice(&[0, 0, 0, 0]);
    for (name, kind, data) in records {
        v.extend_from_slice(name);
        v.extend_from_slice(&kind.to_be_bytes());
        // Class IN with cache-flush for unique records (A, SRV, TXT).
        let class: u16 = if *kind == 12 { 1 } else { 0x8001 };
        v.extend_from_slice(&class.to_be_bytes());
        v.extend_from_slice(&120u32.to_be_bytes());
        v.extend_from_slice(&(data.len() as u16).to_be_bytes());
        v.extend_from_slice(data);
    }
    v
}

#[cfg(target_os = "linux")]
fn linux_responder(name: &str, port: u16, txt: Vec<u8>, stop: Arc<AtomicBool>) -> Result<(), String> {
    use std::os::fd::FromRawFd;
    extern "C" {
        fn socket(d: i32, t: i32, p: i32) -> i32;
        fn setsockopt(fd: i32, level: i32, name: i32, val: *const std::ffi::c_void, len: u32) -> i32;
        fn bind(fd: i32, addr: *const u8, len: u32) -> i32;
        fn close(fd: i32) -> i32;
    }
    // SAFETY: a UDP socket with SO_REUSEADDR/SO_REUSEPORT (Avahi may hold 5353 too), bound to
    // 0.0.0.0:5353, then owned by a UdpSocket.
    let sock = unsafe {
        let fd = socket(2, 2, 0);
        if fd < 0 {
            return Err("mDNS socket".into());
        }
        let one: i32 = 1;
        setsockopt(fd, 1, 2, &one as *const i32 as *const _, 4);
        setsockopt(fd, 1, 15, &one as *const i32 as *const _, 4);
        let mut sa = [0u8; 16];
        sa[0..2].copy_from_slice(&2u16.to_ne_bytes());
        sa[2..4].copy_from_slice(&5353u16.to_be_bytes());
        if bind(fd, sa.as_ptr(), 16) != 0 {
            close(fd);
            return Err("mDNS port 5353 is busy".into());
        }
        std::net::UdpSocket::from_raw_fd(fd)
    };
    let group = std::net::Ipv4Addr::new(224, 0, 0, 251);
    sock.join_multicast_v4(&group, &std::net::Ipv4Addr::UNSPECIFIED).map_err(|e| e.to_string())?;
    let _ = sock.set_read_timeout(Some(Duration::from_millis(500)));
    let instance = format!("{name}._modeldive._tcp.local");
    let host = local_name();
    std::thread::Builder::new()
        .name("modeldive-mdns".into())
        .spawn(move || {
            let mut buf = [0u8; 1500];
            while !stop.load(Ordering::Relaxed) {
                let Ok((n, _)) = sock.recv_from(&mut buf) else { continue };
                let names = query_names(&buf[..n]);
                let ip = addresses().first().map(|a| a.ip);
                let mut rec: Vec<(Vec<u8>, u16, Vec<u8>)> = Vec::new();
                let mut push_unique = |r: (Vec<u8>, u16, Vec<u8>)| {
                    if !rec.contains(&r) {
                        rec.push(r);
                    }
                };
                for q in names {
                    if q == "_modeldive._tcp.local" {
                        push_unique((dns_name("_modeldive._tcp.local"), 12, dns_name(&instance)));
                    }
                    if q == "_modeldive._tcp.local" || q == instance.to_lowercase() {
                        let mut srv = vec![0, 0, 0, 0];
                        srv.extend_from_slice(&port.to_be_bytes());
                        srv.extend(dns_name(&host));
                        push_unique((dns_name(&instance), 33, srv));
                        push_unique((dns_name(&instance), 16, txt.clone()));
                    }
                    if q == host.to_lowercase() || q == "_modeldive._tcp.local" {
                        if let Some(ip) = ip {
                            push_unique((dns_name(&host), 1, ip.octets().to_vec()));
                        }
                    }
                }
                if !rec.is_empty() {
                    let _ = sock.send_to(&answer(&rec), (group, 5353));
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adb_list() {
        let t = "List of devices attached\n1WMHH000000000 device usb:1-1 product:eureka model:Quest_3 device:eureka transport_id:2\nZX1 unauthorized usb:2\n\n";
        let d = parse_adb_devices(t);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].model, "Quest 3");
        assert_eq!(d[0].state, "device");
        assert_eq!(d[1].state, "unauthorized");
    }

    #[test]
    fn finds_what_was_downloaded() {
        let root = std::env::temp_dir().join(format!("modeldive-tools-{}", std::process::id()));
        let exe = if cfg!(windows) { "adb.exe" } else { "adb" };
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(downloaded_tools(&root), None);
        // An archive still being written is not taken, and neither is another file.
        std::fs::write(root.join("platform-tools-latest-darwin.zip"), b"").unwrap();
        std::fs::write(root.join("other.zip"), vec![0u8; 2 << 20]).unwrap();
        assert_eq!(downloaded_tools(&root), None);
        let zip = root.join("platform-tools-latest-darwin (1).zip");
        std::fs::write(&zip, vec![0u8; 2 << 20]).unwrap();
        assert_eq!(downloaded_tools(&root), Some(zip.clone()));
        // Not an archive at all: nothing is set up, and nothing is left behind.
        let to = root.join("set/platform-tools");
        assert_eq!(take_tools(&zip, &to), Ok(false));
        // An unpacked folder comes first; a program that is not Google's is refused.
        let folder = root.join("platform-tools");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(exe), b"not a program").unwrap();
        assert_eq!(downloaded_tools(&root), Some(folder.clone()));
        assert!(take_tools(&folder, &to).is_err());
        assert!(!to.exists() && std::fs::read_dir(root.join("set")).unwrap().next().is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn mdns_packets() {
        // A query for _modeldive._tcp.local PTR.
        let mut q = vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        q.extend(dns_name("_modeldive._tcp.local"));
        q.extend_from_slice(&[0, 12, 0, 1]);
        assert_eq!(query_names(&q), vec!["_modeldive._tcp.local".to_string()]);
        let a = answer(&[(dns_name("x.local"), 1, vec![10, 0, 0, 2])]);
        assert_eq!(&a[2..4], &[0x84, 0]);
        assert_eq!(u16::from_be_bytes([a[6], a[7]]), 1);
        assert_eq!(&a[a.len() - 4..], &[10, 0, 0, 2]);
        assert_eq!(txt_record(&[("v", "1")]), vec![3, b'v', b'=', b'1']);
    }

    #[test]
    fn classifies_links() {
        assert_eq!(classify("lo0", std::net::Ipv4Addr::LOCALHOST), "loopback");
        assert_eq!(classify("bridge0", "10.0.0.2".parse().unwrap()), "thunderbolt");
        assert_eq!(classify("en9", "169.254.3.4".parse().unwrap()), "cable");
        assert_eq!(classify("utun3", "10.8.0.2".parse().unwrap()), "vpn");
        assert!(!addresses().iter().any(|a| a.ip.is_loopback()));
    }
}
