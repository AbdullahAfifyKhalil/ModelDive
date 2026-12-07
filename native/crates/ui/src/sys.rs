//! Small facts about the computer and this process: memory in use, memory installed, and
//! opening files or folders with the system.

/// Bytes of memory this process is using now (its footprint, as Activity Monitor counts it).
pub fn memory_in_use() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        // task_vm_info: phys_footprint sits after 18 64-bit counters and a few 32-bit ones; ask
        // for the whole structure and read it at its documented offset.
        extern "C" {
            static mach_task_self_: u32;
            fn task_info(task: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
        }
        const TASK_VM_INFO: i32 = 22;
        let mut info = [0i32; 128];
        let mut count: u32 = 128;
        if task_info(mach_task_self_, TASK_VM_INFO, info.as_mut_ptr(), &mut count) != 0 {
            return None;
        }
        // Layout (natural_t = 4 bytes): virtual_size u64, region_count i32, page_size i32,
        // resident_size u64, resident_size_peak u64, device u64, device_peak u64, internal u64,
        // internal_peak u64, external u64, external_peak u64, reusable u64, reusable_peak u64,
        // purgeable_volatile_pmap u64, purgeable_volatile_resident u64,
        // purgeable_volatile_virtual u64, compressed u64, compressed_peak u64,
        // compressed_lifetime u64, phys_footprint u64 …
        let words = |i: usize| -> u64 { (info[i] as u32 as u64) | ((info[i + 1] as u32 as u64) << 32) };
        // virtual_size(0..2) region_count(2) page_size(3) then 16 u64 values from word 4.
        let phys_footprint = words(4 + 2 * 16);
        if phys_footprint > 0 {
            return Some(phys_footprint);
        }
        Some(words(4))
    }
    #[cfg(target_os = "linux")]
    {
        // Resident pages (second field), in pages of the system's size.
        let text = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
        Some(pages * linux_page_size())
    }
    #[cfg(target_os = "windows")]
    unsafe {
        // `typedef struct _PROCESS_MEMORY_COUNTERS { DWORD cb; DWORD PageFaultCount; SIZE_T PeakWorkingSetSize;
        // SIZE_T WorkingSetSize; SIZE_T QuotaPeakPagedPoolUsage; SIZE_T QuotaPagedPoolUsage;
        // SIZE_T QuotaPeakNonPagedPoolUsage; SIZE_T QuotaNonPagedPoolUsage; SIZE_T PagefileUsage;
        // SIZE_T PeakPagefileUsage; } PROCESS_MEMORY_COUNTERS;`
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set: usize,
            working_set: usize,
            quota_peak_paged: usize,
            quota_paged: usize,
            quota_peak_non_paged: usize,
            quota_non_paged: usize,
            pagefile: usize,
            peak_pagefile: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            // `BOOL K32GetProcessMemoryInfo(HANDLE Process, PPROCESS_MEMORY_COUNTERS ppsmemCounters, DWORD cb);`
            fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
            // `HANDLE GetCurrentProcess(void);`
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, page_fault_count: 0, peak_working_set: 0, working_set: 0, quota_peak_paged: 0, quota_paged: 0, quota_peak_non_paged: 0, quota_non_paged: 0, pagefile: 0, peak_pagefile: 0 };
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return None;
        }
        Some(c.working_set as u64)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Bytes of memory installed in the computer.
pub fn memory_installed() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn sysctlbyname(name: *const i8, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *const std::ffi::c_void, newlen: usize) -> i32;
        }
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = c"hw.memsize";
        if sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut _, &mut len, std::ptr::null(), 0) == 0 {
            return Some(v);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        // "MemTotal:       16384000 kB"
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
        let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
    #[cfg(target_os = "windows")]
    unsafe {
        // `typedef struct _MEMORYSTATUSEX { DWORD dwLength; DWORD dwMemoryLoad; DWORDLONG ullTotalPhys;
        // DWORDLONG ullAvailPhys; DWORDLONG ullTotalPageFile; DWORDLONG ullAvailPageFile;
        // DWORDLONG ullTotalVirtual; DWORDLONG ullAvailVirtual; DWORDLONG ullAvailExtendedVirtual; } MEMORYSTATUSEX;`
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            // `BOOL GlobalMemoryStatusEx(LPMEMORYSTATUSEX lpBuffer);`
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: std::mem::size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, total_page: 0, avail_page: 0, total_virtual: 0, avail_virtual: 0, avail_extended: 0 };
        if GlobalMemoryStatusEx(&mut s) == 0 {
            return None;
        }
        Some(s.total_phys)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// The kernel's page size, from `sysconf(_SC_PAGESIZE)`; 4096 if that fails.
#[cfg(target_os = "linux")]
fn linux_page_size() -> u64 {
    extern "C" {
        // `long sysconf(int name);` _SC_PAGESIZE is 30 on Linux.
        fn sysconf(name: i32) -> i64;
    }
    let n = unsafe { sysconf(30) };
    if n > 0 { n as u64 } else { 4096 }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RevealTarget {
    Url(String),
    Local(String),
}

/// Validate and normalize a target passed to `reveal()`.
/// Allows only `http://`/`https://` URLs or non-UNC local filesystem paths without control chars.
fn validate_reveal_target(path: &str) -> Option<RevealTarget> {
    if path.is_empty() || path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return None;
    }
    let lower = path.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        // Reject whitespace or quotes inside URLs passed to system launchers.
        if path.bytes().any(|b| b.is_ascii_whitespace() || b == b'"' || b == b'\'') {
            return None;
        }
        return Some(RevealTarget::Url(path.to_string()));
    }
    // Reject all other URI schemes (file://, smb://, javascript:, ms-msdt:, etc.).
    if path.contains("://") {
        return None;
    }
    // Reject scheme:foo (colon before first path separator), except Windows drive letters like C:\ or C:/.
    let first_sep = path.find(['/', '\\']).unwrap_or(path.len());
    if let Some(colon) = path[..first_sep].find(':') {
        let bytes = path.as_bytes();
        let is_win_drive = colon == 1
            && bytes[0].is_ascii_alphabetic()
            && (bytes.len() == 2 || matches!(bytes[2], b'\\' | b'/'));
        if !is_win_drive {
            return None;
        }
    }
    // Reject UNC and network share paths (`\\server\share`, `//server/share`, `\\?\UNC\...`).
    if path.starts_with("\\\\") || path.starts_with("//") {
        return None;
    }
    // Reject embedded double quotes (illegal on Windows and dangerous in explorer /select,).
    #[cfg(target_os = "windows")]
    if path.contains('"') {
        return None;
    }
    let normalized = if path.starts_with('-') {
        format!("./{path}")
    } else {
        path.to_string()
    };
    Some(RevealTarget::Local(normalized))
}

/// Show a file in Finder (or open a folder or link) with the system.
pub fn reveal(path: &str) {
    let Some(target) = validate_reveal_target(path) else {
        return;
    };
    let spawn_reaped = |mut cmd: std::process::Command| {
        if let Ok(mut child) = cmd.spawn() {
            let _ = std::thread::Builder::new().name("reveal-reap".into()).spawn(move || {
                let _ = child.wait();
            });
        }
    };
    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("/usr/bin/open");
        match target {
            RevealTarget::Url(url) => {
                cmd.args(["--", &url]);
            }
            RevealTarget::Local(p) => {
                if std::path::Path::new(&p).is_file() {
                    cmd.args(["-R", "--", &p]);
                } else {
                    cmd.args(["--", &p]);
                }
            }
        }
        spawn_reaped(cmd);
    }
    #[cfg(target_os = "linux")]
    {
        let _ = spawn_reaped;
        let _ = std::thread::Builder::new().name("reveal-linux".into()).spawn(move || {
            let open_fallback = |arg: &str| {
                // `gio open -- <arg>` handles `--`; fall back to `xdg-open <arg>` (never starts with `-`).
                if let Ok(mut child) = std::process::Command::new("gio").args(["open", "--", arg]).spawn() {
                    let _ = child.wait();
                    return;
                }
                if let Ok(mut child) = std::process::Command::new("xdg-open").arg(arg).spawn() {
                    let _ = child.wait();
                }
            };
            match target {
                RevealTarget::Url(url) => open_fallback(&url),
                RevealTarget::Local(p) => {
                    let path_obj = std::path::Path::new(&p);
                    let abs = std::fs::canonicalize(path_obj).unwrap_or_else(|_| {
                        if path_obj.is_absolute() {
                            path_obj.to_path_buf()
                        } else {
                            std::env::current_dir().map(|d| d.join(path_obj)).unwrap_or_else(|_| path_obj.to_path_buf())
                        }
                    });
                    let is_file = abs.is_file();
                    let abs_str = abs.to_string_lossy().into_owned();
                    let uri = crate::dbus::file_uri(&abs_str);
                    if let Some(mut bus) = crate::dbus::session::SessionBus::connect(Some(std::time::Duration::from_secs(2))) {
                        let method = if is_file { "ShowItems" } else { "ShowFolders" };
                        let ok = bus
                            .call(crate::dbus::Message::call(
                                "org.freedesktop.FileManager1",
                                "/org/freedesktop/FileManager1",
                                "org.freedesktop.FileManager1",
                                method,
                                vec![
                                    crate::dbus::Value::Array("s".into(), vec![crate::dbus::Value::str(&uri)]),
                                    crate::dbus::Value::str(""),
                                ],
                            ))
                            .is_some();
                        if ok {
                            return;
                        }
                    }
                    let fallback_path = if is_file {
                        abs.parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or(abs_str)
                    } else {
                        abs_str
                    };
                    let safe = if fallback_path.starts_with('-') {
                        format!("./{fallback_path}")
                    } else {
                        fallback_path
                    };
                    open_fallback(&safe);
                }
            }
        });
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        match target {
            RevealTarget::Url(url) => {
                #[link(name = "shell32")]
                extern "system" {
                    fn ShellExecuteW(
                        hwnd: *mut std::ffi::c_void,
                        op: *const u16,
                        file: *const u16,
                        params: *const u16,
                        dir: *const u16,
                        show: i32,
                    ) -> isize;
                }
                let op: Vec<u16> = "open\0".encode_utf16().collect();
                let file: Vec<u16> = url.encode_utf16().chain(std::iter::once(0)).collect();
                unsafe {
                    ShellExecuteW(std::ptr::null_mut(), op.as_ptr(), file.as_ptr(), std::ptr::null(), std::ptr::null(), 5);
                }
            }
            RevealTarget::Local(p) => {
                let win_p = p.replace('/', "\\");
                let mut cmd = std::process::Command::new("explorer.exe");
                if std::path::Path::new(&p).is_file() {
                    cmd.raw_arg(format!("/select,\"{win_p}\""));
                } else {
                    cmd.arg(&win_p);
                }
                spawn_reaped(cmd);
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (target, spawn_reaped);
    }
}

/// Memory the system could give a new allocation right now (free, inactive, and purgeable pages),
/// in bytes. Note: on macOS `free_count` already includes `speculative_count`.
pub fn memory_available() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            static mach_task_self_: u32;
            fn mach_host_self() -> u32;
            fn mach_port_deallocate(task: u32, name: u32) -> i32;
            fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
            fn host_page_size(host: u32, out: *mut usize) -> i32;
        }
        const HOST_VM_INFO64: i32 = 4;
        let mut info = [0i32; 64];
        let mut count: u32 = 38;
        let host = mach_host_self();
        let ok = host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count) == 0;
        let mut page = 0usize;
        if ok && (host_page_size(host, &mut page) != 0 || page == 0) {
            page = 16384;
        }
        mach_port_deallocate(mach_task_self_, host);
        if !ok {
            return None;
        }
        // vm_statistics64: free(0) active(1) inactive(2) wire(3), nine u64 counters (words 4–21),
        // purgeable(22). `free_count` already includes `speculative_count`.
        let (free, inactive, purgeable) = (info[0] as u32 as u64, info[2] as u32 as u64, info[22] as u32 as u64);
        Some((free + inactive + purgeable) * page as u64)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = text.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
    #[cfg(target_os = "windows")]
    unsafe {
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: std::mem::size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, total_page: 0, avail_page: 0, total_virtual: 0, avail_virtual: 0, avail_extended: 0 };
        if GlobalMemoryStatusEx(&mut s) == 0 {
            return None;
        }
        Some(s.avail_phys)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

/// Memory pressure as the system reports it: 0 normal, 1 warning, 2 critical.
pub fn memory_pressure() -> u8 {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn sysctlbyname(name: *const i8, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *const std::ffi::c_void, newlen: usize) -> i32;
        }
        let mut v: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        if sysctlbyname(c"kern.memorystatus_vm_pressure_level".as_ptr(), &mut v as *mut i32 as *mut _, &mut len, std::ptr::null(), 0) == 0 {
            return match v {
                4 => 2,
                2 => 1,
                _ => 0,
            };
        }
        0
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// CPU seconds this process has used (user + system), for a usage rate between two calls.
pub fn cpu_seconds() -> f64 {
    #[cfg(unix)]
    unsafe {
        #[repr(C)]
        struct Timeval {
            sec: i64,
            #[cfg(target_os = "macos")]
            usec: i32,
            #[cfg(not(target_os = "macos"))]
            usec: isize,
        }
        #[repr(C)]
        struct Rusage {
            utime: Timeval,
            stime: Timeval,
            rest: [i64; 14],
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut r = Rusage { utime: Timeval { sec: 0, usec: 0 }, stime: Timeval { sec: 0, usec: 0 }, rest: [0; 14] };
        if getrusage(0, &mut r) == 0 {
            return r.utime.sec as f64 + r.utime.usec as f64 * 1e-6 + r.stime.sec as f64 + r.stime.usec as f64 * 1e-6;
        }
        0.0
    }
    #[cfg(target_os = "windows")]
    unsafe {
        #[repr(C)]
        #[derive(Default, Copy, Clone)]
        struct FileTime {
            low: u32,
            high: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn GetProcessTimes(
                process: *mut std::ffi::c_void,
                creation: *mut FileTime,
                exit: *mut FileTime,
                kernel: *mut FileTime,
                user: *mut FileTime,
            ) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
        if GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) != 0 {
            let ticks = |ft: FileTime| ((ft.high as u64) << 32) | (ft.low as u64);
            return (ticks(k) + ticks(u)) as f64 * 1e-7;
        }
        0.0
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        0.0
    }
}

/// A string from sysctl (the chip's name, for instance).
pub fn sysctl_string(name: &str) -> Option<String> {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn sysctlbyname(name: *const i8, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *const std::ffi::c_void, newlen: usize) -> i32;
        }
        let key = format!("{name}\0");
        let mut buf = [0u8; 256];
        let mut len = buf.len();
        if sysctlbyname(key.as_ptr() as *const i8, buf.as_mut_ptr() as *mut _, &mut len, std::ptr::null(), 0) == 0 && len > 1 {
            return Some(String::from_utf8_lossy(&buf[..len - 1]).into_owned());
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = name;
        None
    }
}

pub fn sysctl_u64(name: &str) -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn sysctlbyname(name: *const i8, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *const std::ffi::c_void, newlen: usize) -> i32;
        }
        let key = format!("{name}\0");
        let mut v: u64 = 0;
        let mut len = 8usize;
        if sysctlbyname(key.as_ptr() as *const i8, &mut v as *mut u64 as *mut _, &mut len, std::ptr::null(), 0) == 0 {
            return Some(if len == 4 { v & 0xFFFF_FFFF } else { v });
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = name;
        None
    }
}

/// Facts about this computer that do not change while the app runs.
pub struct Machine {
    pub chip: String,
    pub cores: usize,
    pub performance_cores: usize,
    pub efficiency_cores: usize,
    pub memory: u64,
    /// Rough memory bandwidth in GB/s, from a table of known chips (None if unknown).
    pub bandwidth: Option<f64>,
}

pub fn machine() -> Machine {
    let chip = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let perf = sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(cores as u64) as usize;
    let eff = sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
    let memory = memory_installed().unwrap_or(0);
    // Unified-memory bandwidth published by Apple for each chip (GB/s).
    let table: [(&str, f64); 16] = [("M4 Ultra", 1092.0), ("M4 Max", 546.0), ("M4 Pro", 273.0), ("M4", 120.0), ("M3 Ultra", 819.0), ("M3 Max", 400.0), ("M3 Pro", 150.0), ("M3", 100.0), ("M2 Ultra", 800.0), ("M2 Max", 400.0), ("M2 Pro", 200.0), ("M2", 100.0), ("M1 Ultra", 800.0), ("M1 Max", 400.0), ("M1 Pro", 200.0), ("M1", 68.0)];
    let bandwidth = table.iter().find(|(n, _)| chip.contains(n)).map(|(_, b)| *b);
    Machine { chip, cores, performance_cores: perf, efficiency_cores: eff, memory, bandwidth }
}

/// Live GPU / VRAM telemetry across macOS (Metal), Linux (DRM sysfs / NVIDIA), and Windows (NVIDIA).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    /// Recommended GPU working-set limit (Apple Silicon unified memory) or dedicated VRAM total.
    pub vram_total: u64,
    /// Current GPU allocation (Apple Silicon Metal allocated bytes) or VRAM in use.
    pub vram_used: Option<u64>,
    pub unified: bool,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod bg_gpu {
    use super::GpuInfo;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    struct State {
        info: Option<GpuInfo>,
        last_probe: Option<Instant>,
        nvidia_missing: bool,
    }

    static CACHE: OnceLock<Mutex<State>> = OnceLock::new();
    static PROBING: AtomicBool = AtomicBool::new(false);

    fn cache() -> &'static Mutex<State> {
        CACHE.get_or_init(|| Mutex::new(State { info: None, last_probe: None, nvidia_missing: false }))
    }

    fn nvidia_smi_gpu(nvidia_missing: &mut bool) -> Option<GpuInfo> {
        if *nvidia_missing {
            return None;
        }
        let mut cmd = std::process::Command::new("nvidia-smi");
        cmd.args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) => {
                if e.kind() == std::io::ErrorKind::NotFound {
                    *nvidia_missing = true;
                }
                return None;
            }
        };
        if !out.status.success() {
            return None;
        }
        let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
        let mut parts = line.split(',').map(str::trim);
        let name = parts.next()?.to_string();
        let total_mib = parts.next()?.parse::<u64>().ok()?;
        let used_mib = parts.next().and_then(|s| s.parse::<u64>().ok());
        Some(GpuInfo {
            name,
            vram_total: total_mib.saturating_mul(1024 * 1024),
            vram_used: used_mib.map(|u| u.saturating_mul(1024 * 1024)),
            unified: false,
        })
    }

    #[cfg(target_os = "linux")]
    fn drm_sysfs_gpu() -> Option<GpuInfo> {
        let entries = std::fs::read_dir("/sys/class/drm").ok()?;
        for entry in entries.flatten() {
            let dev = entry.path().join("device");
            let total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(vram_total) = total.filter(|&v| v > 0) {
                let vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let name = std::fs::read_to_string(dev.join("product_name"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "GPU".to_string());
                return Some(GpuInfo { name, vram_total, vram_used, unified: false });
            }
        }
        None
    }

    fn probe_once(nvidia_missing: &mut bool) -> Option<GpuInfo> {
        #[cfg(target_os = "linux")]
        if let Some(g) = drm_sysfs_gpu() {
            return Some(g);
        }
        nvidia_smi_gpu(nvidia_missing)
    }

    pub fn trigger_refresh() {
        if PROBING.swap(true, Ordering::AcqRel) {
            return;
        }
        let missing = cache().lock().ok().map(|s| s.nvidia_missing).unwrap_or(false);
        let spawned = std::thread::Builder::new().name("gpu-probe".into()).spawn(move || {
            let mut m = missing;
            let info = probe_once(&mut m);
            if let Ok(mut st) = cache().lock() {
                st.info = info;
                st.last_probe = Some(Instant::now());
                st.nvidia_missing = m;
            }
            PROBING.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            PROBING.store(false, Ordering::Release);
        }
    }

    pub fn info() -> Option<GpuInfo> {
        let (cached, stale) = match cache().lock() {
            Ok(st) => {
                let interval = if st.info.is_some() { Duration::from_secs(2) } else { Duration::from_secs(30) };
                let stale = match st.last_probe {
                    None => true,
                    Some(t) => t.elapsed() >= interval,
                };
                (st.info.clone(), stale)
            }
            Err(_) => (None, false),
        };
        if stale {
            trigger_refresh();
        }
        cached
    }
}

#[cfg(target_os = "macos")]
mod mac_gpu {
    use std::ffi::{c_char, c_void, CStr};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }
    #[link(name = "objc")]
    extern "C" {
        fn sel_registerName(name: *const c_char) -> *const c_void;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(p: *mut c_void);
    }

    struct CachedGpu {
        dev: usize,
        name: String,
        vram_total: u64,
        unified: bool,
        sel_alloc: usize,
    }

    static GPU: OnceLock<Option<CachedGpu>> = OnceLock::new();
    static WARMING: AtomicBool = AtomicBool::new(false);

    fn init_once() -> Option<CachedGpu> {
        let dev = unsafe { MTLCreateSystemDefaultDevice() };
        if dev.is_null() {
            return None;
        }
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let send_id: unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_u64: unsafe extern "C" fn(*mut c_void, *const c_void) -> u64 = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_bool: unsafe extern "C" fn(*mut c_void, *const c_void) -> bool = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_cstr: unsafe extern "C" fn(*mut c_void, *const c_void) -> *const c_char = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let ns_name = send_id(dev, sel_registerName(c"name".as_ptr()));
            let name = if ns_name.is_null() {
                "Apple GPU".to_string()
            } else {
                let cptr = send_cstr(ns_name, sel_registerName(c"UTF8String".as_ptr()));
                if cptr.is_null() {
                    "Apple GPU".to_string()
                } else {
                    CStr::from_ptr(cptr).to_string_lossy().into_owned()
                }
            };
            let vram_total = send_u64(dev, sel_registerName(c"recommendedMaxWorkingSetSize".as_ptr()));
            let unified = send_bool(dev, sel_registerName(c"hasUnifiedMemory".as_ptr()));
            let sel_alloc = sel_registerName(c"currentAllocatedSize".as_ptr()) as usize;
            objc_autoreleasePoolPop(pool);
            Some(CachedGpu { dev: dev as usize, name, vram_total, unified, sel_alloc })
        }
    }

    pub fn prewarm() {
        if GPU.get().is_some() || WARMING.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = std::thread::Builder::new().name("gpu-probe".into()).spawn(|| {
            let _ = GPU.get_or_init(init_once);
        });
    }

    pub fn info() -> Option<super::GpuInfo> {
        let Some(entry) = GPU.get() else {
            prewarm();
            return None;
        };
        let g = entry.as_ref()?;
        let vram_used = unsafe {
            let send_u64: unsafe extern "C" fn(*mut c_void, *const c_void) -> u64 = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            Some(send_u64(g.dev as *mut c_void, g.sel_alloc as *const c_void))
        };
        Some(super::GpuInfo {
            name: g.name.clone(),
            vram_total: g.vram_total,
            vram_used,
            unified: g.unified,
        })
    }
}

/// Start one-time GPU discovery off the main thread so Frame 1 never stalls waiting for
/// `MTLCreateSystemDefaultDevice()` or `nvidia-smi`.
pub fn prewarm_gpu() {
    #[cfg(target_os = "macos")]
    mac_gpu::prewarm();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    bg_gpu::trigger_refresh();
}

/// Query the primary GPU name and VRAM capacity / live allocation without blocking the UI thread.
pub fn gpu_info() -> Option<GpuInfo> {
    #[cfg(target_os = "macos")]
    {
        mac_gpu::info()
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        bg_gpu::info()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reveal_target_validation_rejects_dangerous_inputs() {
        assert_eq!(
            validate_reveal_target("https://afify.co/modeldive"),
            Some(RevealTarget::Url("https://afify.co/modeldive".into()))
        );
        assert_eq!(
            validate_reveal_target("http://localhost:8080/health"),
            Some(RevealTarget::Url("http://localhost:8080/health".into()))
        );
        assert_eq!(validate_reveal_target("file:///etc/passwd"), None);
        assert_eq!(validate_reveal_target("smb://evil/share"), None);
        assert_eq!(validate_reveal_target("javascript:alert(1)"), None);
        assert_eq!(validate_reveal_target("ms-msdt:/id"), None);
        assert_eq!(validate_reveal_target("\\\\evil\\share\\a"), None);
        assert_eq!(validate_reveal_target("//evil/share/a"), None);
        assert_eq!(validate_reveal_target(""), None);
        assert_eq!(validate_reveal_target("/tmp/foo\nbar"), None);
        assert_eq!(validate_reveal_target("/tmp/foo\0bar"), None);
        assert_eq!(
            validate_reveal_target("-leading-dash.txt"),
            Some(RevealTarget::Local("./-leading-dash.txt".into()))
        );
        assert_eq!(
            validate_reveal_target("C:\\Users\\demo\\file.gguf"),
            Some(RevealTarget::Local("C:\\Users\\demo\\file.gguf".into()))
        );
    }
}
