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
    #[cfg(target_os = "linux")]
    {
        if let Ok(psi) = std::fs::read_to_string("/proc/pressure/memory") {
            if let Some(avg10) = psi
                .lines()
                .find(|l| l.starts_with("some "))
                .and_then(|l| l.split_whitespace().find_map(|tok| tok.strip_prefix("avg10=")))
                .and_then(|v| v.parse::<f32>().ok())
            {
                if avg10 >= 25.0 {
                    return 2;
                }
                if avg10 >= 5.0 {
                    return 1;
                }
            }
        }
        if let (Some(total), Some(avail)) = (memory_installed(), memory_available()) {
            if total > 0 {
                let free_pct = avail as f64 / total as f64;
                if free_pct < 0.08 {
                    return 2;
                }
                if free_pct < 0.16 {
                    return 1;
                }
            }
        }
        0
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
        if GlobalMemoryStatusEx(&mut s) != 0 {
            if s.load >= 92 {
                return 2;
            }
            if s.load >= 82 {
                return 1;
            }
        }
        0
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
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

/// Classification of an individual physical CPU core across heterogeneous & homogeneous CPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKind {
    /// High-performance big core (Apple P-core, Intel P-core, ARM Cortex-X/A7xx).
    Performance,
    /// Power-efficient core (Apple E-core, Intel E-core, ARM Cortex-A5xx).
    Efficiency,
    /// Ultra-low-power island / LP-E core (Intel Core Ultra LP-E, ARM tri-cluster little core).
    LowPower,
    /// Homogeneous general-purpose core (AMD Ryzen/EPYC, Intel Xeon, non-hybrid desktop/server CPUs).
    Standard,
}

impl CoreKind {
    pub fn badge(self) -> &'static str {
        match self {
            CoreKind::Performance => "P",
            CoreKind::Efficiency => "E",
            CoreKind::LowPower => "LP",
            CoreKind::Standard => "C",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CoreKind::Performance => "Performance",
            CoreKind::Efficiency => "Efficiency",
            CoreKind::LowPower => "Low-Power",
            CoreKind::Standard => "Standard",
        }
    }
}

/// Hardware details for a single physical CPU core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCoreInfo {
    /// Zero-based physical core index (`0..physical_cores`).
    pub id: usize,
    /// Core architectural tier (Performance / Efficiency / Low-Power / Standard).
    pub kind: CoreKind,
    /// Cluster, L2 domain, or processor group index (`0`, `1`, ...).
    pub cluster: u16,
    /// Logical hardware threads on this physical core (`1`, or `2` with SMT / Hyper-Threading).
    pub logical_threads: u8,
    /// Maximum reported clock frequency in MHz (`None` when the OS does not expose per-core clocks).
    pub max_mhz: Option<u32>,
    /// L2 cache size in KiB shared by or dedicated to this core (`None` if unavailable).
    pub l2_kb: Option<u32>,
}

/// Facts about this computer that do not change while the app runs.
pub struct Machine {
    pub chip: String,
    /// Logical CPU thread count (`available_parallelism`).
    pub cores: usize,
    /// Physical core count across all tiers.
    pub physical_cores: usize,
    pub performance_cores: usize,
    pub efficiency_cores: usize,
    pub low_power_cores: usize,
    /// Individual physical CPU cores with type, cluster, SMT thread count, and optional clock/cache.
    pub core_list: Vec<CpuCoreInfo>,
    pub os_name: &'static str,
    pub arch: &'static str,
    pub memory: u64,
    /// Rough memory bandwidth in GB/s, from a table of known chips (None if unknown).
    pub bandwidth: Option<f64>,
}

#[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows")))]
fn x86_cpu_brand() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0004 {
        return None;
    }
    let mut bytes = [0u8; 48];
    for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004].into_iter().enumerate() {
        let r = __cpuid(leaf);
        let off = i * 16;
        bytes[off..off + 4].copy_from_slice(&r.eax.to_le_bytes());
        bytes[off + 4..off + 8].copy_from_slice(&r.ebx.to_le_bytes());
        bytes[off + 8..off + 12].copy_from_slice(&r.ecx.to_le_bytes());
        bytes[off + 12..off + 16].copy_from_slice(&r.edx.to_le_bytes());
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let clean = String::from_utf8_lossy(&bytes[..end]).split_whitespace().collect::<Vec<_>>().join(" ");
    (!clean.is_empty()).then_some(clean)
}

#[cfg(target_os = "linux")]
fn detect_cpu_name() -> Option<String> {
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        for prefix in ["model name", "Model", "Hardware", "Processor"] {
            if let Some(val) = text.lines().find_map(|line| {
                let (k, v) = line.split_once(':')?;
                if k.trim().eq_ignore_ascii_case(prefix) {
                    let s = v.split_whitespace().collect::<Vec<_>>().join(" ");
                    (!s.is_empty()).then_some(s)
                } else {
                    None
                }
            }) {
                return Some(val);
            }
        }
    }
    if let Ok(dt) = std::fs::read("/proc/device-tree/model") {
        let end = dt.iter().position(|&b| b == 0).unwrap_or(dt.len());
        let s = String::from_utf8_lossy(&dt[..end]).trim().to_string();
        if !s.is_empty() {
            return Some(s);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(b) = x86_cpu_brand() {
        return Some(b);
    }
    None
}

#[cfg(target_os = "windows")]
fn detect_cpu_name() -> Option<String> {
    // Registry works on both x86_64 and ARM64 Windows (e.g. Snapdragon X).
    unsafe {
        #[link(name = "advapi32")]
        extern "system" {
            fn RegGetValueW(
                hkey: *mut std::ffi::c_void,
                subkey: *const u16,
                value: *const u16,
                flags: u32,
                ty: *mut u32,
                data: *mut std::ffi::c_void,
                pcb_data: *mut u32,
            ) -> i32;
        }
        const HKEY_LOCAL_MACHINE: *mut std::ffi::c_void = 0x8000_0002usize as *mut std::ffi::c_void;
        const RRF_RT_REG_SZ: u32 = 0x0000_0002;
        let subkey: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0".encode_utf16().collect();
        let val: Vec<u16> = "ProcessorNameString\0".encode_utf16().collect();
        let mut buf = [0u16; 256];
        let mut cb = (buf.len() * 2) as u32;
        if RegGetValueW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), val.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr() as *mut std::ffi::c_void, &mut cb) == 0 && cb >= 2 {
            let n = (cb as usize / 2).min(buf.len());
            let end = buf[..n].iter().position(|&w| w == 0).unwrap_or(n);
            let clean = String::from_utf16_lossy(&buf[..end]).split_whitespace().collect::<Vec<_>>().join(" ");
            if !clean.is_empty() {
                return Some(clean);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(b) = x86_cpu_brand() {
        return Some(b);
    }
    None
}

#[cfg(target_os = "macos")]
fn detect_cpu_name() -> Option<String> {
    sysctl_string("machdep.cpu.brand_string")
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn detect_cpu_name() -> Option<String> {
    None
}

/// Parse a Linux kernel cpulist string such as `"0-7,16-19"` or `"0,2,4-6"` into sorted CPU IDs.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cpulist(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                if lo <= hi && hi.saturating_sub(lo) <= 4096 {
                    out.extend(lo..=hi);
                }
            }
        } else if let Ok(v) = p.parse::<usize>() {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Classify Windows `EfficiencyClass` byte values across physical cores into `CoreKind` tiers.
/// On homogeneous CPUs all cores share the same `EfficiencyClass` → `CoreKind::Standard`.
/// On 2-tier hybrid CPUs (Intel 12th–14th gen, Snapdragon) highest = `Performance`, lower = `Efficiency`.
/// On 3+-tier hybrid CPUs (Intel Core Ultra P/E/LP-E, tri-cluster ARM) highest = `Performance`,
/// lowest = `LowPower`, intermediate = `Efficiency`.
#[cfg(any(target_os = "windows", test))]
pub(crate) fn classify_efficiency_classes(classes: &[u8]) -> Vec<CoreKind> {
    let mut distinct: Vec<u8> = classes.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() <= 1 {
        return vec![CoreKind::Standard; classes.len()];
    }
    let hi = *distinct.last().unwrap_or(&0);
    let lo = *distinct.first().unwrap_or(&0);
    classes
        .iter()
        .map(|&c| {
            if c == hi {
                CoreKind::Performance
            } else if distinct.len() >= 3 && c == lo {
                CoreKind::LowPower
            } else {
                CoreKind::Efficiency
            }
        })
        .collect()
}

/// Classify Linux physical cores using optional Intel hybrid PMU sets (`cpu_core` / `cpu_atom` /
/// `cpu_lowpower`), ARM `cpu_capacity` values, or `max_mhz` frequency heterogeneity.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn classify_linux_core_tiers(
    first_logical_id: &[usize],
    capacities: &[Option<u32>],
    max_mhz: &[Option<u32>],
    pmu_perf: &[usize],
    pmu_eff: &[usize],
    pmu_lp: &[usize],
) -> Vec<CoreKind> {
    let n = first_logical_id.len();
    if n == 0 {
        return Vec::new();
    }
    if !pmu_perf.is_empty() && (!pmu_eff.is_empty() || !pmu_lp.is_empty()) {
        return first_logical_id
            .iter()
            .map(|id| {
                if pmu_perf.contains(id) {
                    CoreKind::Performance
                } else if pmu_lp.contains(id) {
                    CoreKind::LowPower
                } else if pmu_eff.contains(id) {
                    CoreKind::Efficiency
                } else {
                    CoreKind::Standard
                }
            })
            .collect();
    }
    // ARM big.LITTLE / Asahi / Snapdragon: `cpu_capacity` (typically 0..1024).
    let caps: Vec<u32> = capacities.iter().filter_map(|&c| c.filter(|&v| v > 0)).collect();
    if caps.len() == n {
        let max_c = *caps.iter().max().unwrap_or(&1);
        let min_c = *caps.iter().min().unwrap_or(&max_c);
        if max_c > 0 && (max_c - min_c) * 100 >= max_c * 15 {
            return caps
                .into_iter()
                .map(|c| {
                    let pct = c * 100 / max_c;
                    if pct >= 80 {
                        CoreKind::Performance
                    } else if pct < 45 {
                        CoreKind::LowPower
                    } else {
                        CoreKind::Efficiency
                    }
                })
                .collect();
        }
    }
    // Frequency heterogeneity fallback (Intel/AMD/ARM hybrid without PMU mask or capacity files).
    let freqs: Vec<u32> = max_mhz.iter().filter_map(|&f| f.filter(|&v| v > 0)).collect();
    if freqs.len() == n {
        let max_f = *freqs.iter().max().unwrap_or(&1);
        let min_f = *freqs.iter().min().unwrap_or(&max_f);
        if max_f > 0 && (max_f - min_f) * 100 >= max_f * 18 {
            return freqs
                .into_iter()
                .map(|f| {
                    let pct = f * 100 / max_f;
                    if pct >= 85 {
                        CoreKind::Performance
                    } else if pct < 62 {
                        CoreKind::LowPower
                    } else {
                        CoreKind::Efficiency
                    }
                })
                .collect();
        }
    }
    vec![CoreKind::Standard; n]
}

#[cfg(target_os = "macos")]
fn detect_cpu_cores(logical_total: usize) -> Vec<CpuCoreInfo> {
    let nlevels = sysctl_u64("hw.nperflevels").unwrap_or(0) as usize;
    let mut out = Vec::new();
    let mut next_cluster = 0u16;
    if nlevels >= 2 {
        for lvl in 0..nlevels {
            let phys = sysctl_u64(&format!("hw.perflevel{lvl}.physicalcpu")).unwrap_or(0) as usize;
            if phys == 0 {
                continue;
            }
            let logi = sysctl_u64(&format!("hw.perflevel{lvl}.logicalcpu")).unwrap_or(phys as u64) as usize;
            let threads = ((logi / phys).max(1)).min(u8::MAX as usize) as u8;
            let per_l2 = sysctl_u64(&format!("hw.perflevel{lvl}.cpusperl2")).unwrap_or(phys as u64).max(1) as usize;
            let l2_kb = sysctl_u64(&format!("hw.perflevel{lvl}.l2cachesize"))
                .filter(|&b| b >= 1024)
                .map(|b| (b / 1024) as u32);
            let name = sysctl_string(&format!("hw.perflevel{lvl}.name")).unwrap_or_default().to_ascii_lowercase();
            let kind = if name.contains("low") {
                CoreKind::LowPower
            } else if name.contains("eff") {
                CoreKind::Efficiency
            } else if name.contains("perf") || lvl == 0 {
                CoreKind::Performance
            } else {
                CoreKind::Efficiency
            };
            let clusters_here = phys.div_ceil(per_l2).max(1);
            for i in 0..phys {
                let cluster = next_cluster.saturating_add((i / per_l2) as u16);
                let id = out.len();
                out.push(CpuCoreInfo { id, kind, cluster, logical_threads: threads, max_mhz: None, l2_kb });
            }
            next_cluster = next_cluster.saturating_add(clusters_here as u16);
        }
    }
    if out.is_empty() {
        let phys = sysctl_u64("hw.physicalcpu").unwrap_or(logical_total as u64).max(1) as usize;
        let logi = sysctl_u64("hw.logicalcpu").unwrap_or(logical_total as u64).max(phys as u64) as usize;
        let threads = ((logi / phys).max(1)).min(u8::MAX as usize) as u8;
        let max_mhz = sysctl_u64("hw.cpufrequency_max")
            .or_else(|| sysctl_u64("hw.cpufrequency"))
            .filter(|&hz| hz >= 1_000_000)
            .map(|hz| (hz / 1_000_000) as u32);
        let l2_kb = sysctl_u64("hw.l2cachesize").filter(|&b| b >= 1024).map(|b| (b / 1024) as u32);
        for id in 0..phys {
            out.push(CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: threads, max_mhz, l2_kb });
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn parse_linux_cache_kb(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(m) = t.strip_suffix('M').or_else(|| t.strip_suffix('m')) {
        m.trim().parse::<u32>().ok().map(|v| v.saturating_mul(1024))
    } else if let Some(k) = t.strip_suffix('K').or_else(|| t.strip_suffix('k')) {
        k.trim().parse::<u32>().ok()
    } else {
        t.parse::<u32>().ok().map(|b| b / 1024)
    }
}

#[cfg(target_os = "linux")]
fn detect_cpu_cores(logical_total: usize) -> Vec<CpuCoreInfo> {
    let cpu_ids = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .or_else(|_| std::fs::read_to_string("/sys/devices/system/cpu/present"))
        .map(|s| parse_cpulist(&s))
        .unwrap_or_else(|_| (0..logical_total).collect());
    let pmu_perf = std::fs::read_to_string("/sys/devices/cpu_core/cpus").map(|s| parse_cpulist(&s)).unwrap_or_default();
    let pmu_eff = std::fs::read_to_string("/sys/devices/cpu_atom/cpus").map(|s| parse_cpulist(&s)).unwrap_or_default();
    let pmu_lp = std::fs::read_to_string("/sys/devices/cpu_lowpower/cpus").map(|s| parse_cpulist(&s)).unwrap_or_default();

    // Group logical CPUs into physical cores by `(package_id, core_id)` (or first sibling ID).
    struct RawCore {
        key: (u32, u32),
        first_cpu: usize,
        cluster: u16,
        threads: u8,
        cap: Option<u32>,
        max_mhz: Option<u32>,
        l2_kb: Option<u32>,
    }
    let mut raw: Vec<RawCore> = Vec::new();
    for cpu in cpu_ids {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let pkg = std::fs::read_to_string(format!("{base}/topology/physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let core_id = std::fs::read_to_string(format!("{base}/topology/core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(cpu as u32);
        let cluster = std::fs::read_to_string(format!("{base}/topology/cluster_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .filter(|&c| c != u16::MAX)
            .unwrap_or(pkg as u16);
        let cap = std::fs::read_to_string(format!("{base}/cpu_capacity"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok());
        let max_mhz = std::fs::read_to_string(format!("{base}/cpufreq/cpuinfo_max_freq"))
            .or_else(|_| std::fs::read_to_string(format!("{base}/cpufreq/scaling_max_freq")))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&khz| khz >= 1000)
            .map(|khz| khz / 1000);
        let l2_kb = std::fs::read_to_string(format!("{base}/cache/index2/size"))
            .ok()
            .and_then(|s| parse_linux_cache_kb(&s));

        if let Some(existing) = raw.iter_mut().find(|c| c.key == (pkg, core_id)) {
            existing.threads = existing.threads.saturating_add(1);
            if existing.max_mhz.is_none() {
                existing.max_mhz = max_mhz;
            }
            if existing.cap.is_none() {
                existing.cap = cap;
            }
            if existing.l2_kb.is_none() {
                existing.l2_kb = l2_kb;
            }
        } else {
            raw.push(RawCore { key: (pkg, core_id), first_cpu: cpu, cluster, threads: 1, cap, max_mhz, l2_kb });
        }
    }
    if raw.is_empty() {
        return (0..logical_total.max(1))
            .map(|id| CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: 1, max_mhz: None, l2_kb: None })
            .collect();
    }
    let firsts: Vec<usize> = raw.iter().map(|c| c.first_cpu).collect();
    let caps: Vec<Option<u32>> = raw.iter().map(|c| c.cap).collect();
    let freqs: Vec<Option<u32>> = raw.iter().map(|c| c.max_mhz).collect();
    let kinds = classify_linux_core_tiers(&firsts, &caps, &freqs, &pmu_perf, &pmu_eff, &pmu_lp);
    raw.into_iter()
        .zip(kinds)
        .enumerate()
        .map(|(id, (c, kind))| CpuCoreInfo {
            id,
            kind,
            cluster: c.cluster,
            logical_threads: c.threads.max(1),
            max_mhz: c.max_mhz,
            l2_kb: c.l2_kb,
        })
        .collect()
}

#[cfg(target_os = "windows")]
fn windows_nominal_mhz() -> Option<u32> {
    unsafe {
        #[link(name = "advapi32")]
        extern "system" {
            fn RegGetValueW(
                hkey: *mut std::ffi::c_void,
                subkey: *const u16,
                value: *const u16,
                flags: u32,
                ty: *mut u32,
                data: *mut std::ffi::c_void,
                pcb_data: *mut u32,
            ) -> i32;
        }
        const HKEY_LOCAL_MACHINE: *mut std::ffi::c_void = 0x8000_0002usize as *mut std::ffi::c_void;
        const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
        let subkey: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0".encode_utf16().collect();
        let val: Vec<u16> = "~MHz\0".encode_utf16().collect();
        let mut mhz: u32 = 0;
        let mut cb: u32 = 4;
        if RegGetValueW(HKEY_LOCAL_MACHINE, subkey.as_ptr(), val.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), &mut mhz as *mut u32 as *mut _, &mut cb) == 0 && mhz > 0 {
            Some(mhz)
        } else {
            None
        }
    }
}

#[cfg(target_os = "windows")]
fn detect_cpu_cores(logical_total: usize) -> Vec<CpuCoreInfo> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, returned_len: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let nominal_mhz = windows_nominal_mhz();
    let mut len: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 || len > 4 * 1024 * 1024 {
        return (0..logical_total.max(1))
            .map(|id| CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: 1, max_mhz: nominal_mhz, l2_kb: None })
            .collect();
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return (0..logical_total.max(1))
            .map(|id| CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: 1, max_mhz: nominal_mhz, l2_kb: None })
            .collect();
    }
    // Parse variable-length SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX records.
    // Layout on 64-bit Windows:
    //   0..4:  Relationship (u32, 0 = RelationProcessorCore)
    //   4..8:  Size (u32)
    //   8:     Flags (u8)
    //   9:     EfficiencyClass (u8)
    //   10..30: Reserved ([u8; 20])
    //   30..32: GroupCount (u16)
    //   32..:  GroupMask[GroupCount] (each GROUP_AFFINITY: Mask usize, Group u16, Reserved [u16; 3])
    let ga_size = std::mem::size_of::<usize>() + 8;
    let total = (len as usize).min(buf.len());
    let mut off = 0usize;
    let mut raw: Vec<(u8, u16, u8)> = Vec::new();
    while off + 32 <= total {
        let rel = u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let sz = u32::from_ne_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]) as usize;
        if sz < 32 || off + sz > total {
            break;
        }
        if rel == RELATION_PROCESSOR_CORE {
            let eff_class = buf[off + 9];
            let group_count = u16::from_ne_bytes([buf[off + 30], buf[off + 31]]) as usize;
            let mut threads = 0u32;
            let mut first_group = 0u16;
            for g in 0..group_count {
                let goff = off + 32 + g * ga_size;
                if goff + ga_size > off + sz {
                    break;
                }
                let mask = if std::mem::size_of::<usize>() == 8 {
                    u64::from_ne_bytes([
                        buf[goff], buf[goff + 1], buf[goff + 2], buf[goff + 3],
                        buf[goff + 4], buf[goff + 5], buf[goff + 6], buf[goff + 7],
                    ])
                } else {
                    u32::from_ne_bytes([buf[goff], buf[goff + 1], buf[goff + 2], buf[goff + 3]]) as u64
                };
                let grp_off = goff + std::mem::size_of::<usize>();
                let grp = u16::from_ne_bytes([buf[grp_off], buf[grp_off + 1]]);
                if g == 0 {
                    first_group = grp;
                }
                threads = threads.saturating_add(mask.count_ones());
            }
            raw.push((eff_class, first_group, (threads.max(1)).min(u8::MAX as u32) as u8));
        }
        off += sz;
    }
    if raw.is_empty() {
        return (0..logical_total.max(1))
            .map(|id| CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: 1, max_mhz: nominal_mhz, l2_kb: None })
            .collect();
    }
    let classes: Vec<u8> = raw.iter().map(|r| r.0).collect();
    let kinds = classify_efficiency_classes(&classes);
    raw.into_iter()
        .zip(kinds)
        .enumerate()
        .map(|(id, ((_, cluster, logical_threads), kind))| CpuCoreInfo {
            id,
            kind,
            cluster,
            logical_threads,
            max_mhz: nominal_mhz,
            l2_kb: None,
        })
        .collect()
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn detect_cpu_cores(logical_total: usize) -> Vec<CpuCoreInfo> {
    (0..logical_total.max(1))
        .map(|id| CpuCoreInfo { id, kind: CoreKind::Standard, cluster: 0, logical_threads: 1, max_mhz: None, l2_kb: None })
        .collect()
}

/// Stateful per-CPU utilization sampler (`0.0..=100.0` per logical CPU) using native OS counters
/// (Mach `host_processor_info` on macOS, `/proc/stat` on Linux, `NtQuerySystemInformation` on Windows).
#[derive(Default)]
pub struct CpuLoadSampler {
    prev: Vec<(u64, u64)>, // (busy_ticks, total_ticks) per logical CPU
}

impl CpuLoadSampler {
    /// Sample current system-wide per-CPU utilization percentages (`0.0..=100.0`).
    /// The first call seeds the baseline and returns an empty vector; subsequent calls return
    /// exact delta utilization per logical CPU.
    pub fn sample(&mut self) -> Vec<f32> {
        let cur = read_cpu_ticks();
        if cur.is_empty() {
            return Vec::new();
        }
        if self.prev.len() != cur.len() {
            self.prev = cur;
            return Vec::new();
        }
        let out: Vec<f32> = cur
            .iter()
            .zip(&self.prev)
            .map(|(&(b1, t1), &(b0, t0))| {
                let dt = t1.saturating_sub(t0);
                let db = b1.saturating_sub(b0);
                if dt == 0 {
                    0.0
                } else {
                    ((db as f64 / dt as f64) * 100.0).clamp(0.0, 100.0) as f32
                }
            })
            .collect();
        self.prev = cur;
        out
    }
}

#[cfg(target_os = "macos")]
fn read_cpu_ticks() -> Vec<(u64, u64)> {
    unsafe {
        extern "C" {
            static mach_task_self_: u32;
            fn mach_host_self() -> u32;
            fn mach_port_deallocate(task: u32, name: u32) -> i32;
            fn host_processor_info(
                host: u32,
                flavor: i32,
                out_processor_count: *mut u32,
                out_processor_info: *mut *mut i32,
                out_processor_info_cnt: *mut u32,
            ) -> i32;
            fn vm_deallocate(target_task: u32, address: usize, size: usize) -> i32;
        }
        const PROCESSOR_CPU_LOAD_INFO: i32 = 2;
        const CPU_STATE_MAX: usize = 4;
        let host = mach_host_self();
        let mut ncpu: u32 = 0;
        let mut info_ptr: *mut i32 = std::ptr::null_mut();
        let mut info_cnt: u32 = 0;
        let kr = host_processor_info(host, PROCESSOR_CPU_LOAD_INFO, &mut ncpu, &mut info_ptr, &mut info_cnt);
        mach_port_deallocate(mach_task_self_, host);
        if kr != 0 || info_ptr.is_null() || ncpu == 0 {
            return Vec::new();
        }
        let slice = std::slice::from_raw_parts(info_ptr as *const u32, info_cnt as usize);
        let mut out = Vec::with_capacity(ncpu as usize);
        for i in 0..ncpu as usize {
            let base = i * CPU_STATE_MAX;
            if base + 3 >= slice.len() {
                break;
            }
            let user = slice[base] as u64;
            let sys = slice[base + 1] as u64;
            let idle = slice[base + 2] as u64;
            let nice = slice[base + 3] as u64;
            let busy = user + sys + nice;
            let total = busy + idle;
            out.push((busy, total));
        }
        vm_deallocate(mach_task_self_, info_ptr as usize, (info_cnt as usize) * std::mem::size_of::<i32>());
        out
    }
}

#[cfg(target_os = "linux")]
fn read_cpu_ticks() -> Vec<(u64, u64)> {
    let Ok(text) = std::fs::read_to_string("/proc/stat") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("cpu") else { continue };
        if !rest.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
            continue;
        }
        let mut nums = rest.split_whitespace().skip(1).filter_map(|t| t.parse::<u64>().ok());
        let user = nums.next().unwrap_or(0);
        let nice = nums.next().unwrap_or(0);
        let sys = nums.next().unwrap_or(0);
        let idle = nums.next().unwrap_or(0);
        let iowait = nums.next().unwrap_or(0);
        let irq = nums.next().unwrap_or(0);
        let softirq = nums.next().unwrap_or(0);
        let steal = nums.next().unwrap_or(0);
        let busy = user + nice + sys + irq + softirq + steal;
        let total = busy + idle + iowait;
        out.push((busy, total));
    }
    out
}

#[cfg(target_os = "windows")]
fn read_cpu_ticks() -> Vec<(u64, u64)> {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SysProcPerfInfo {
        idle_time: i64,
        kernel_time: i64, // includes idle_time
        user_time: i64,
        dpc_time: i64,
        interrupt_time: i64,
        interrupt_count: u32,
        _pad: u32,
    }
    #[link(name = "ntdll")]
    extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            info: *mut std::ffi::c_void,
            len: u32,
            ret_len: *mut u32,
        ) -> i32;
    }
    const SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION: u32 = 8;
    let n = std::thread::available_parallelism().map_or(1, |v| v.get()).clamp(1, 512);
    let mut buf = vec![SysProcPerfInfo::default(); n];
    let mut ret_len: u32 = 0;
    let status = unsafe {
        NtQuerySystemInformation(
            SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION,
            buf.as_mut_ptr() as *mut std::ffi::c_void,
            (buf.len() * std::mem::size_of::<SysProcPerfInfo>()) as u32,
            &mut ret_len,
        )
    };
    if status < 0 {
        return Vec::new();
    }
    let count = ((ret_len as usize) / std::mem::size_of::<SysProcPerfInfo>()).min(buf.len());
    buf[..count]
        .iter()
        .map(|p| {
            let idle = p.idle_time.max(0) as u64;
            let kern = p.kernel_time.max(0) as u64;
            let user = p.user_time.max(0) as u64;
            let busy = kern.saturating_sub(idle).saturating_add(user);
            let total = kern.saturating_add(user);
            (busy, total)
        })
        .collect()
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn read_cpu_ticks() -> Vec<(u64, u64)> {
    Vec::new()
}

pub fn machine() -> Machine {
    let chip = detect_cpu_name().unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let core_list = detect_cpu_cores(cores);
    let physical_cores = core_list.len().max(1);
    let p_cnt = core_list.iter().filter(|c| c.kind == CoreKind::Performance).count();
    let e_cnt = core_list.iter().filter(|c| c.kind == CoreKind::Efficiency).count();
    let lp_cnt = core_list.iter().filter(|c| c.kind == CoreKind::LowPower).count();
    let (perf, eff) = if p_cnt > 0 || e_cnt > 0 || lp_cnt > 0 {
        (p_cnt, e_cnt)
    } else {
        (physical_cores, 0)
    };
    let memory = memory_installed().unwrap_or(0);
    // Unified-memory bandwidth published by Apple for each chip (GB/s).
    let table: [(&str, f64); 20] = [
        ("M5 Ultra", 1200.0), ("M5 Max", 600.0), ("M5 Pro", 300.0), ("M5", 153.0),
        ("M4 Ultra", 1092.0), ("M4 Max", 546.0), ("M4 Pro", 273.0), ("M4", 120.0),
        ("M3 Ultra", 819.0), ("M3 Max", 400.0), ("M3 Pro", 150.0), ("M3", 100.0),
        ("M2 Ultra", 800.0), ("M2 Max", 400.0), ("M2 Pro", 200.0), ("M2", 100.0),
        ("M1 Ultra", 800.0), ("M1 Max", 400.0), ("M1 Pro", 200.0), ("M1", 68.0),
    ];
    let bandwidth = if chip.contains("Apple") {
        table.iter().find(|(n, _)| chip.contains(n)).map(|(_, b)| *b)
    } else {
        estimate_cpu_memory_bandwidth(&chip)
    };
    let os_name = match std::env::consts::OS {
        "macos" => "macOS",
        "windows" => "Windows",
        "linux" => "Linux",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "aarch64" => "ARM64",
        "x86_64" => "x86_64",
        other => other,
    };
    Machine {
        chip,
        cores,
        physical_cores,
        performance_cores: perf,
        efficiency_cores: eff,
        low_power_cores: lp_cnt,
        core_list,
        os_name,
        arch,
        memory,
        bandwidth,
    }
}

/// Rough system memory bandwidth (GB/s) for widely used x86_64 & Windows ARM64 CPU families
/// when direct memory-controller telemetry isn't exposed by the OS.
fn estimate_cpu_memory_bandwidth(chip: &str) -> Option<f64> {
    let c = chip.to_ascii_lowercase();
    if c.contains("epyc") {
        return Some(460.0);
    }
    if c.contains("threadripper") {
        return Some(256.0);
    }
    if c.contains("xeon") {
        return Some(204.8);
    }
    if c.contains("snapdragon x") {
        return Some(135.0);
    }
    if c.contains("core(tm) ultra") || c.contains("core ultra") {
        return Some(102.4);
    }
    if c.contains("ryzen ai") || c.contains("ryzen 9 9") || c.contains("ryzen 7 9") || c.contains("ryzen 5 9")
        || c.contains("ryzen 9 8") || c.contains("ryzen 7 8") || c.contains("ryzen 9 7") || c.contains("ryzen 7 7")
    {
        return Some(89.6);
    }
    if c.contains("ryzen") {
        return Some(51.2);
    }
    if c.contains("14th gen") || c.contains("13th gen") || c.contains("12th gen")
        || c.contains("i9-14") || c.contains("i7-14") || c.contains("i5-14")
        || c.contains("i9-13") || c.contains("i7-13") || c.contains("i5-13") || c.contains("i3-13")
        || c.contains("i9-12") || c.contains("i7-12") || c.contains("i5-12") || c.contains("i3-12")
    {
        return Some(76.8);
    }
    if c.contains("intel(r) core") || c.contains("intel core") {
        return Some(51.2);
    }
    None
}


mod accel;
mod gpu;
#[cfg(test)]
mod tests;

pub use accel::*;
pub use gpu::*;
