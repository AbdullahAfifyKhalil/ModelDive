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

pub fn machine() -> Machine {
    let chip = detect_cpu_name().unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let perf = sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(cores as u64) as usize;
    let eff = sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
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
        None
    };
    Machine { chip, cores, performance_cores: perf, efficiency_cores: eff, memory, bandwidth }
}

/// Live GPU / VRAM telemetry across macOS (Metal), Linux (NVML / CUDA / nvidia-smi / DRM / PCI),
/// and Windows (NVML / CUDA / nvidia-smi / DXGI).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    /// Vendor display label (`"NVIDIA"`, `"AMD"`, `"Intel"`, `"Apple"`, etc.).
    pub vendor: String,
    /// Recommended GPU working-set limit (Apple Silicon unified memory) or dedicated VRAM total.
    pub vram_total: u64,
    /// Current GPU allocation (Apple Silicon Metal allocated bytes) or VRAM in use.
    pub vram_used: Option<u64>,
    pub unified: bool,
    /// Typical VRAM bandwidth in GB/s for known GPUs (`None` if unknown).
    pub bandwidth_gb_s: Option<f64>,
}

impl GpuInfo {
    pub fn is_nvidia(&self) -> bool {
        self.vendor.eq_ignore_ascii_case("nvidia") || self.name.to_ascii_lowercase().contains("nvidia") || self.name.to_ascii_lowercase().contains("geforce") || self.name.to_ascii_lowercase().contains("quadro") || self.name.to_ascii_lowercase().contains("tesla")
    }
}

fn infer_vendor(name: &str) -> &'static str {
    let low = name.to_ascii_lowercase();
    if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx ") || low.contains("gtx ") || low.contains("quadro") || low.contains("tesla") || low.contains("orin") {
        "NVIDIA"
    } else if low.contains("amd") || low.contains("radeon") || low.contains("instinct") {
        "AMD"
    } else if low.contains("intel") || low.contains("arc ") || low.contains("iris") || low.contains("uhd graphics") {
        "Intel"
    } else if low.contains("apple") {
        "Apple"
    } else if low.contains("qualcomm") || low.contains("adreno") {
        "Qualcomm"
    } else {
        ""
    }
}

/// Whole-token substring match (bounded by non-alphanumeric chars or string edges) so `"t4"`
/// never matches `"t400"` and `"a10"` never matches `"a1000"`.
fn has_token(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let idx = start + pos;
        let left_ok = idx == 0 || !hb[idx - 1].is_ascii_alphanumeric();
        let right_ok = idx + nb >= hb.len() || !hb[idx + nb].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Rough memory bandwidth (GB/s) for widely used discrete & workstation desktop/datacenter GPUs.
pub fn gpu_bandwidth_gb_s(name: &str) -> Option<f64> {
    let low = name.to_ascii_lowercase();
    // Mobile / Laptop SKUs use narrower buses & lower clocks than their desktop namesakes.
    if has_token(&low, "laptop") || has_token(&low, "mobile") || has_token(&low, "max-q") {
        return None;
    }
    const TABLE: &[(&str, f64)] = &[
        // NVIDIA Blackwell & Hopper / Ada / Ampere / Turing
        ("b200", 8000.0), ("b100", 8000.0), ("h200", 4800.0), ("h100", 3350.0),
        ("a100", 2039.0), ("l40s", 864.0), ("l40", 864.0), ("l4", 300.0), ("a6000", 768.0), ("a5000", 768.0), ("a4000", 448.0), ("a10g", 600.0), ("a10", 600.0), ("t4", 300.0),
        ("rtx 5090", 1792.0), ("rtx 5080", 960.0), ("rtx 5070 ti", 896.0), ("rtx 5070", 672.0), ("rtx 5060", 448.0),
        ("rtx 4090", 1008.0), ("rtx 4080 super", 736.0), ("rtx 4080", 717.0), ("rtx 4070 ti super", 672.0), ("rtx 4070 ti", 504.0), ("rtx 4070 super", 504.0), ("rtx 4070", 504.0), ("rtx 4060 ti", 288.0), ("rtx 4060", 272.0),
        ("rtx 3090 ti", 1008.0), ("rtx 3090", 936.0), ("rtx 3080 ti", 912.0), ("rtx 3080", 760.0), ("rtx 3070 ti", 608.0), ("rtx 3070", 448.0), ("rtx 3060 ti", 448.0), ("rtx 3060", 360.0), ("rtx 3050", 224.0),
        ("rtx 2080 ti", 616.0), ("rtx 2080", 448.0), ("rtx 2070", 448.0), ("rtx 2060", 336.0), ("gtx 1660", 336.0), ("gtx 1080 ti", 484.0), ("gtx 1080", 320.0),
        // AMD Radeon & Instinct
        ("mi300", 5300.0), ("mi250", 3277.0), ("rx 9070 xt", 640.0), ("rx 9070", 640.0),
        ("rx 7900 xtx", 960.0), ("rx 7900 xt", 800.0), ("rx 7900 gre", 576.0), ("rx 7800 xt", 624.0), ("rx 7700 xt", 432.0), ("rx 7600", 288.0),
        ("rx 6950 xt", 576.0), ("rx 6900 xt", 512.0), ("rx 6800", 512.0), ("rx 6700 xt", 384.0),
        // Intel Arc
        ("arc b580", 456.0), ("arc b570", 380.0), ("arc a770", 560.0), ("arc a750", 512.0), ("arc a580", 512.0), ("arc a380", 186.0),
    ];
    TABLE.iter().find(|(pat, _)| has_token(&low, pat)).map(|(_, bw)| *bw)
}

/// Parse all lines from `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits`.
/// Handles multi-GPU setups and `[N/A]` / `[Not Supported]` memory fields without dropping the card.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuInfo> {
    let mut out = Vec::new();
    for raw in stdout.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(',').map(str::trim);
        let Some(name) = parts.next().filter(|s| !s.is_empty()) else { continue };
        let parse_mib = |s: Option<&str>| -> Option<u64> {
            let v = s?.trim();
            if v.is_empty() || v.starts_with('[') || v.eq_ignore_ascii_case("n/a") {
                return None;
            }
            v.parse::<u64>().ok().or_else(|| v.parse::<f64>().ok().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.round() as u64))
        };
        let total_mib = parse_mib(parts.next()).unwrap_or(0);
        let used_mib = parse_mib(parts.next());
        let name_s = name.to_string();
        let bw = gpu_bandwidth_gb_s(&name_s);
        out.push(GpuInfo {
            name: name_s,
            vendor: "NVIDIA".into(),
            vram_total: total_mib.saturating_mul(1024 * 1024),
            vram_used: used_mib.map(|u| u.saturating_mul(1024 * 1024)),
            unified: false,
            bandwidth_gb_s: bw,
        });
    }
    out
}

/// Deduplicate multi-source GPU discoveries while preserving distinct identical cards from the
/// same source (e.g. dual RTX 4090 workstations), and rank discrete / NVIDIA / highest-VRAM GPUs
/// first so an integrated GPU (e.g. 512 MB AMD/Intel iGPU) never shadows a discrete NVIDIA card.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn merge_gpu_sources(sources: Vec<Vec<GpuInfo>>) -> Vec<GpuInfo> {
    let is_generic = |s: &str| matches!(s, "gpu" | "nvidia gpu" | "amd radeon gpu" | "intel graphics");
    let strip_vendor = |s: &str| -> String {
        let mut t = s.to_ascii_lowercase().replace("(r)", "").replace("(tm)", "");
        t = t.split_whitespace().collect::<Vec<_>>().join(" ");
        for pref in ["nvidia ", "amd ", "intel ", "qualcomm "] {
            if let Some(rest) = t.strip_prefix(pref) {
                t = rest.to_string();
                break;
            }
        }
        t
    };
    let same_gpu = |m: &GpuInfo, g: &GpuInfo| -> bool {
        let m_norm = m.name.to_ascii_lowercase();
        let g_norm = g.name.to_ascii_lowercase();
        if m_norm == g_norm {
            return true;
        }
        if !m.vendor.is_empty() && m.vendor.eq_ignore_ascii_case(&g.vendor) && (is_generic(&m_norm) || is_generic(&g_norm)) {
            return true;
        }
        // Match e.g. "NVIDIA GeForce RTX 4070" with "GeForce RTX 4070" without falsely merging
        // distinct SKUs like "RTX 4070" and "RTX 4070 Ti" or "RX 7900 XT" and "RX 7900 XTX".
        let ms = strip_vendor(&m.name);
        let gs = strip_vendor(&g.name);
        if ms == gs && (m.vram_total == 0 || g.vram_total == 0 || m.vram_total.abs_diff(g.vram_total) <= (512u64 << 20)) {
            return true;
        }
        false
    };

    let mut merged: Vec<GpuInfo> = Vec::new();
    for src in sources {
        let mut matched = vec![false; merged.len()];
        for g in src {
            let same_idx = merged.iter().enumerate().position(|(i, m)| !matched[i] && same_gpu(m, &g));
            if let Some(idx) = same_idx {
                matched[idx] = true;
                let m = &mut merged[idx];
                let m_gen = is_generic(&m.name.to_ascii_lowercase());
                let g_gen = is_generic(&g.name.to_ascii_lowercase());
                if (m_gen && !g_gen) || (!g_gen && g.name.len() > m.name.len()) {
                    m.name = g.name;
                }
                if m.vendor.is_empty() {
                    m.vendor = g.vendor;
                }
                if g.vram_total > m.vram_total {
                    m.vram_total = g.vram_total;
                }
                if m.vram_used.is_none() && g.vram_used.is_some() {
                    m.vram_used = g.vram_used;
                }
                if m.unified && !g.unified {
                    m.unified = false;
                }
                if m.bandwidth_gb_s.is_none() {
                    m.bandwidth_gb_s = g.bandwidth_gb_s.or_else(|| gpu_bandwidth_gb_s(&m.name));
                }
            } else {
                merged.push(g);
                matched.push(true);
            }
        }
    }
    merged.sort_by(|a, b| {
        let score = |g: &GpuInfo| -> (u8, u8, u64) {
            let discrete = u8::from(!g.unified);
            let nvidia = u8::from(g.is_nvidia());
            (discrete, nvidia, g.vram_total)
        };
        score(b).cmp(&score(a))
    });
    merged
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod bg_gpu {
    use super::{gpu_bandwidth_gb_s, infer_vendor, merge_gpu_sources, parse_nvidia_smi_csv, GpuInfo};
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    struct State {
        gpus: Vec<GpuInfo>,
        last_probe: Option<Instant>,
    }

    static CACHE: OnceLock<Mutex<State>> = OnceLock::new();
    static PROBING: AtomicBool = AtomicBool::new(false);

    fn cache() -> &'static Mutex<State> {
        CACHE.get_or_init(|| Mutex::new(State { gpus: Vec::new(), last_probe: None }))
    }

    // ---- Dynamic library helpers (zero dependencies, cross-OS Linux & Windows) ----

    #[cfg(target_os = "linux")]
    unsafe fn dl_open(path: &CStr) -> *mut c_void {
        extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        }
        const RTLD_LAZY: c_int = 1;
        const RTLD_LOCAL: c_int = 0;
        dlopen(path.as_ptr(), RTLD_LAZY | RTLD_LOCAL)
    }

    #[cfg(target_os = "linux")]
    unsafe fn dl_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        if handle.is_null() {
            return None;
        }
        let ptr = dlsym(handle, name.as_ptr());
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }

    #[cfg(target_os = "linux")]
    unsafe fn dl_close(handle: *mut c_void) {
        extern "C" {
            fn dlclose(handle: *mut c_void) -> c_int;
        }
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_open(path: &CStr) -> *mut c_void {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        }
        LoadLibraryA(path.as_ptr())
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_close(handle: *mut c_void) {
        #[link(name = "kernel32")]
        extern "system" {
            fn FreeLibrary(module: *mut c_void) -> i32;
        }
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
        }
    }

    #[cfg(target_os = "windows")]
    unsafe fn dl_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
        }
        if handle.is_null() {
            return None;
        }
        let ptr = GetProcAddress(handle, name.as_ptr() as *const u8);
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*const c_void, T>(&ptr))
    }

    // ---- Source 1: Direct NVML (nvml.dll / libnvidia-ml.so.1) — zero subprocesses! ----

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[derive(Clone, Copy)]
    struct NvmlApi {
        get_count: unsafe extern "C" fn(*mut u32) -> c_int,
        get_handle: unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int,
        get_name: unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> c_int,
        get_mem: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    }
    unsafe impl Send for NvmlApi {}
    unsafe impl Sync for NvmlApi {}

    static NVML_API: OnceLock<Mutex<Option<NvmlApi>>> = OnceLock::new();

    fn nvml_api() -> Option<NvmlApi> {
        let lock = NVML_API.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if let Some(api) = *guard {
            return Some(api);
        }
        let loaded = unsafe {
            #[cfg(target_os = "windows")]
            const PATHS: &[&str] = &[
                "nvml.dll",
                "C:\\Windows\\System32\\nvml.dll",
                "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll",
            ];
            #[cfg(target_os = "linux")]
            const PATHS: &[&str] = &[
                "libnvidia-ml.so.1",
                "libnvidia-ml.so",
                "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
                "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
                "/usr/lib64/libnvidia-ml.so.1",
                "/usr/lib/libnvidia-ml.so.1",
                "/usr/lib/wsl/lib/libnvidia-ml.so.1",
                "/run/opengl-driver/lib/libnvidia-ml.so.1",
            ];
            let mut handle = std::ptr::null_mut();
            for p in PATHS {
                if let Ok(cs) = CString::new(*p) {
                    let h = dl_open(&cs);
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
            }
            if handle.is_null() {
                None
            } else {
                let syms = (
                    dl_sym::<unsafe extern "C" fn() -> c_int>(handle, c"nvmlInit_v2").or_else(|| dl_sym(handle, c"nvmlInit")),
                    dl_sym(handle, c"nvmlDeviceGetCount_v2").or_else(|| dl_sym(handle, c"nvmlDeviceGetCount")),
                    dl_sym(handle, c"nvmlDeviceGetHandleByIndex_v2").or_else(|| dl_sym(handle, c"nvmlDeviceGetHandleByIndex")),
                    dl_sym(handle, c"nvmlDeviceGetName"),
                    dl_sym(handle, c"nvmlDeviceGetMemoryInfo"),
                );
                match syms {
                    (Some(init), Some(get_count), Some(get_handle), Some(get_name), Some(get_mem)) if init() == 0 => {
                        Some(NvmlApi { get_count, get_handle, get_name, get_mem })
                    }
                    _ => {
                        dl_close(handle);
                        None
                    }
                }
            }
        };
        if let Some(api) = loaded {
            *guard = Some(api);
        }
        loaded
    }

    fn nvml_gpus() -> Vec<GpuInfo> {
        let Some(api) = nvml_api() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        unsafe {
            let mut count = 0u32;
            if (api.get_count)(&mut count) != 0 || count == 0 {
                return out;
            }
            for i in 0..count.min(32) {
                let mut dev = std::ptr::null_mut();
                if (api.get_handle)(i, &mut dev) != 0 || dev.is_null() {
                    continue;
                }
                let mut buf = [0u8; 128];
                let name = if (api.get_name)(dev, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) == 0 {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                    if s.is_empty() { "NVIDIA GPU".into() } else { s }
                } else {
                    "NVIDIA GPU".into()
                };
                let mut mem = NvmlMemory { total: 0, free: 0, used: 0 };
                let (vram_total, vram_used) = if (api.get_mem)(dev, &mut mem) == 0 {
                    (mem.total, Some(mem.used))
                } else {
                    (0, None)
                };
                let bw = gpu_bandwidth_gb_s(&name);
                out.push(GpuInfo { name, vendor: "NVIDIA".into(), vram_total, vram_used, unified: false, bandwidth_gb_s: bw });
            }
        }
        out
    }

    // ---- Source 2: Direct NVIDIA CUDA Driver API (nvcuda.dll / libcuda.so.1) ----

    #[derive(Clone, Copy)]
    struct CudaDriverApi {
        get_count: unsafe extern "system" fn(*mut c_int) -> c_int,
        get_dev: unsafe extern "system" fn(*mut c_int, c_int) -> c_int,
        get_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int,
        total_mem: unsafe extern "system" fn(*mut usize, c_int) -> c_int,
    }
    unsafe impl Send for CudaDriverApi {}
    unsafe impl Sync for CudaDriverApi {}

    static CUDA_API: OnceLock<Mutex<Option<CudaDriverApi>>> = OnceLock::new();

    fn cuda_driver_api() -> Option<CudaDriverApi> {
        let lock = CUDA_API.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().ok()?;
        if let Some(api) = *guard {
            return Some(api);
        }
        let loaded = unsafe {
            #[cfg(target_os = "windows")]
            const PATHS: &[&str] = &["nvcuda.dll", "C:\\Windows\\System32\\nvcuda.dll"];
            #[cfg(target_os = "linux")]
            const PATHS: &[&str] = &[
                "libcuda.so.1",
                "libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
                "/usr/lib64/libcuda.so.1",
                "/usr/lib/libcuda.so.1",
                "/usr/lib/wsl/lib/libcuda.so.1",
                "/run/opengl-driver/lib/libcuda.so.1",
            ];
            let mut handle = std::ptr::null_mut();
            for p in PATHS {
                if let Ok(cs) = CString::new(*p) {
                    let h = dl_open(&cs);
                    if !h.is_null() {
                        handle = h;
                        break;
                    }
                }
            }
            if handle.is_null() {
                None
            } else {
                let syms = (
                    dl_sym::<unsafe extern "system" fn(u32) -> c_int>(handle, c"cuInit"),
                    dl_sym(handle, c"cuDeviceGetCount"),
                    dl_sym(handle, c"cuDeviceGet"),
                    dl_sym(handle, c"cuDeviceGetName"),
                    dl_sym(handle, c"cuDeviceTotalMem_v2").or_else(|| dl_sym(handle, c"cuDeviceTotalMem")),
                );
                match syms {
                    (Some(init), Some(get_count), Some(get_dev), Some(get_name), Some(total_mem)) if init(0) == 0 => {
                        Some(CudaDriverApi { get_count, get_dev, get_name, total_mem })
                    }
                    _ => {
                        dl_close(handle);
                        None
                    }
                }
            }
        };
        if let Some(api) = loaded {
            *guard = Some(api);
        }
        loaded
    }

    fn cuda_driver_gpus() -> Vec<GpuInfo> {
        let Some(api) = cuda_driver_api() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        unsafe {
            let mut count = 0i32;
            if (api.get_count)(&mut count) != 0 || count <= 0 {
                return out;
            }
            for i in 0..count.min(32) {
                let mut dev = 0i32;
                if (api.get_dev)(&mut dev, i) != 0 {
                    continue;
                }
                let mut buf = [0u8; 128];
                let name = if (api.get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) == 0 {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
                    if s.is_empty() { "NVIDIA GPU".into() } else { s }
                } else {
                    "NVIDIA GPU".into()
                };
                let mut bytes = 0usize;
                let vram_total = if (api.total_mem)(&mut bytes, dev) == 0 { bytes as u64 } else { 0 };
                let bw = gpu_bandwidth_gb_s(&name);
                out.push(GpuInfo { name, vendor: "NVIDIA".into(), vram_total, vram_used: None, unified: false, bandwidth_gb_s: bw });
            }
        }
        out
    }

    // ---- Source 3: nvidia-smi across all standard Windows & Linux installation paths ----

    fn nvidia_smi_gpus() -> Vec<GpuInfo> {
        #[cfg(target_os = "windows")]
        const CANDIDATES: &[&str] = &[
            "C:\\Windows\\System32\\nvidia-smi.exe",
            "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe",
            "nvidia-smi.exe",
        ];
        #[cfg(target_os = "linux")]
        const CANDIDATES: &[&str] = &[
            "/usr/bin/nvidia-smi",
            "/usr/local/bin/nvidia-smi",
            "/usr/lib/wsl/lib/nvidia-smi",
            "/run/opengl-driver/bin/nvidia-smi",
            "/opt/nvidia/bin/nvidia-smi",
            "nvidia-smi",
        ];
        for bin in CANDIDATES {
            let is_path = bin.contains('/') || bin.contains('\\');
            if is_path && !Path::new(bin).is_file() {
                continue;
            }
            let mut cmd = std::process::Command::new(bin);
            cmd.args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]);
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    let gpus = parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout));
                    if !gpus.is_empty() {
                        return gpus;
                    }
                }
            }
        }
        Vec::new()
    }

    // ---- Source 4 (Windows): Direct DXGI (dxgi.dll) — sees ALL NVIDIA, AMD, Intel, Qualcomm GPUs ----

    #[cfg(target_os = "windows")]
    fn dxgi_gpus() -> Vec<GpuInfo> {
        #[repr(C)]
        struct Guid {
            d1: u32,
            d2: u16,
            d3: u16,
            d4: [u8; 8],
        }
        #[repr(C)]
        struct DxgiAdapterDesc1 {
            description: [u16; 128],
            vendor_id: u32,
            device_id: u32,
            sub_sys_id: u32,
            revision: u32,
            dedicated_video_memory: usize,
            dedicated_system_memory: usize,
            shared_system_memory: usize,
            adapter_luid_low: u32,
            adapter_luid_high: i32,
            flags: u32,
        }
        type CreateFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;

        static CREATE_FACTORY: OnceLock<Option<CreateFactory1Fn>> = OnceLock::new();
        let Some(create_factory) = *CREATE_FACTORY.get_or_init(|| unsafe {
            let h = dl_open(c"dxgi.dll");
            dl_sym(h, c"CreateDXGIFactory1")
        }) else {
            return Vec::new();
        };

        const IID_IDXGIFACTORY1: Guid = Guid {
            d1: 0x770a_ae78,
            d2: 0xf26f,
            d3: 0x4dba,
            d4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
        };
        const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

        let mut out = Vec::new();
        unsafe {
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
                return out;
            }
            let f_vtbl = *(factory as *const *const *const c_void);
            let f_release: ReleaseFn = std::mem::transmute(*f_vtbl.add(2));
            let f_enum1: EnumAdapters1Fn = std::mem::transmute(*f_vtbl.add(12));
            for i in 0..16u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if f_enum1(factory, i, &mut adapter) < 0 || adapter.is_null() {
                    break;
                }
                let a_vtbl = *(adapter as *const *const *const c_void);
                let a_release: ReleaseFn = std::mem::transmute(*a_vtbl.add(2));
                let a_desc1: GetDesc1Fn = std::mem::transmute(*a_vtbl.add(10));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if a_desc1(adapter, &mut desc) >= 0 {
                    let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 || desc.vendor_id == 0x1414;
                    if !is_sw {
                        let end = desc.description.iter().position(|&w| w == 0).unwrap_or(desc.description.len());
                        let name = String::from_utf16_lossy(&desc.description[..end]).trim().to_string();
                        if !name.is_empty() && !name.to_ascii_lowercase().contains("basic render driver") {
                            let vendor = match desc.vendor_id {
                                0x10DE => "NVIDIA",
                                0x1002 | 0x1022 => "AMD",
                                0x8086 => "Intel",
                                0x5143 | 0x4D4F => "Qualcomm",
                                _ => infer_vendor(&name),
                            };
                            let dedicated = desc.dedicated_video_memory as u64;
                            let shared = desc.shared_system_memory as u64;
                            let unified = dedicated < (512u64 << 20);
                            let vram_total = if unified { dedicated.max(shared) } else { dedicated };
                            let bw = gpu_bandwidth_gb_s(&name);
                            out.push(GpuInfo {
                                name,
                                vendor: vendor.to_string(),
                                vram_total,
                                vram_used: None,
                                unified,
                                bandwidth_gb_s: bw,
                            });
                        }
                    }
                }
                a_release(adapter);
            }
            f_release(factory);
        }
        out
    }

    // ---- Source 4 (Linux): /proc/driver/nvidia + /sys/class/drm + lspci fallback ----

    #[cfg(target_os = "linux")]
    fn proc_nvidia_gpus() -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir("/proc/driver/nvidia/gpus") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let Ok(text) = std::fs::read_to_string(entry.path().join("information")) else { continue };
            if let Some(model) = text.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim().eq_ignore_ascii_case("Model").then(|| v.trim().to_string())
            }) {
                if !model.is_empty() {
                    let bw = gpu_bandwidth_gb_s(&model);
                    out.push(GpuInfo { name: model, vendor: "NVIDIA".into(), vram_total: 0, vram_used: None, unified: false, bandwidth_gb_s: bw });
                }
            }
        }
        out
    }

    #[cfg(target_os = "linux")]
    fn pci_vendor_name(hex: &str) -> &'static str {
        match hex.trim().to_ascii_lowercase().as_str() {
            "0x10de" => "NVIDIA",
            "0x1002" | "0x1022" => "AMD",
            "0x8086" => "Intel",
            _ => "",
        }
    }

    #[cfg(target_os = "linux")]
    fn lspci_name_for_slot(slot: &str) -> Option<String> {
        use std::collections::HashMap;
        static SLOT_CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
        let cache = SLOT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(map) = cache.lock() {
            if let Some(hit) = map.get(slot) {
                return hit.clone();
            }
        }
        let short = slot.strip_prefix("0000:").unwrap_or(slot);
        let parsed = std::process::Command::new("lspci").args(["-s", short]).output().ok().and_then(|out| {
            if !out.status.success() {
                return None;
            }
            let line = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
            let after_class = line.split_once(": ")?.1.trim();
            let clean = after_class.split(" (rev ").next().unwrap_or(after_class).trim();
            (!clean.is_empty()).then(|| clean.to_string())
        });
        if let Ok(mut map) = cache.lock() {
            map.insert(slot.to_string(), parsed.clone());
        }
        parsed
    }

    #[cfg(target_os = "linux")]
    fn drm_sysfs_gpus() -> Vec<GpuInfo> {
        let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else { continue };
            // Only top-level card devices (`card0`, `card1`, …), skip connectors (`card0-DP-1`).
            let Some(rest) = s.strip_prefix("card") else { continue };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let dev = entry.path().join("device");
            let vendor_hex = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
            let vendor = pci_vendor_name(&vendor_hex);
            let vram_total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|t| t.trim().parse::<u64>().ok());
            if vendor.is_empty() && vram_total == 0 {
                continue;
            }
            let slot = std::fs::read_link(&dev)
                .ok()
                .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string));
            let name = std::fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .or_else(|| slot.as_deref().and_then(lspci_name_for_slot))
                .unwrap_or_else(|| match vendor {
                    "NVIDIA" => "NVIDIA GPU".into(),
                    "AMD" => "AMD Radeon GPU".into(),
                    "Intel" => "Intel Graphics".into(),
                    _ => "GPU".into(),
                });
            let vendor_final = if vendor.is_empty() { infer_vendor(&name) } else { vendor };
            let low = name.to_ascii_lowercase();
            // Intel iGPUs (`i915`/`xe`) don't expose `mem_info_vram_total`, and small AMD/Intel
            // carveouts (<512 MiB) are integrated GPUs rather than discrete VRAM cards.
            let unified = if vendor_final == "NVIDIA" {
                false
            } else if vram_total == 0 {
                match vendor_final {
                    "Intel" => !low.contains("arc"),
                    "AMD" => !low.contains("rx ") && !low.contains("instinct") && !low.contains("pro w"),
                    _ => false,
                }
            } else {
                vram_total < (512u64 << 20)
            };
            let bw = gpu_bandwidth_gb_s(&name);
            out.push(GpuInfo {
                name,
                vendor: vendor_final.to_string(),
                vram_total,
                vram_used,
                unified,
                bandwidth_gb_s: bw,
            });
        }
        out
    }

    fn probe_all() -> Vec<GpuInfo> {
        let mut sources: Vec<Vec<GpuInfo>> = Vec::new();
        // 1. Direct NVML (fast, zero-subprocess, live VRAM used for all NVIDIA cards).
        let nvml = nvml_gpus();
        let has_nvidia_live = !nvml.is_empty();
        let mut nvidia_missing_vram = nvml.iter().any(|g| g.vram_total == 0);
        if has_nvidia_live {
            sources.push(nvml);
        }
        // 2. If NVML wasn't available (or returned 0 VRAM on Tegra/WSL2), try `nvidia-smi`
        //    across all OS installation paths and direct CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`).
        if !has_nvidia_live {
            let smi = nvidia_smi_gpus();
            if !smi.is_empty() {
                nvidia_missing_vram = smi.iter().any(|g| g.vram_total == 0);
                sources.push(smi);
            } else {
                nvidia_missing_vram = true;
            }
        }
        if nvidia_missing_vram {
            let cuda = cuda_driver_gpus();
            if !cuda.is_empty() {
                sources.push(cuda);
            }
        }
        // 3. OS-wide GPU enumeration (catches AMD, Intel, Qualcomm, and NVIDIA cards even when
        //    NVML / nvidia-smi aren't reachable).
        #[cfg(target_os = "windows")]
        {
            let dxgi = dxgi_gpus();
            if !dxgi.is_empty() {
                sources.push(dxgi);
            }
        }
        #[cfg(target_os = "linux")]
        {
            let has_nvidia = sources.iter().flatten().any(|g| g.is_nvidia());
            if !has_nvidia {
                let proc_nv = proc_nvidia_gpus();
                if !proc_nv.is_empty() {
                    sources.push(proc_nv);
                }
            }
            let drm = drm_sysfs_gpus();
            if !drm.is_empty() {
                sources.push(drm);
            }
        }
        merge_gpu_sources(sources)
    }

    pub fn trigger_refresh() {
        if PROBING.swap(true, Ordering::AcqRel) {
            return;
        }
        let spawned = std::thread::Builder::new().name("gpu-probe".into()).spawn(move || {
            let gpus = probe_all();
            if let Ok(mut st) = cache().lock() {
                st.gpus = gpus;
                st.last_probe = Some(Instant::now());
            }
            PROBING.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            PROBING.store(false, Ordering::Release);
        }
    }

    pub fn all() -> Vec<GpuInfo> {
        let (cached, stale) = match cache().lock() {
            Ok(st) => {
                let interval = if !st.gpus.is_empty() { Duration::from_secs(2) } else { Duration::from_secs(15) };
                let stale = match st.last_probe {
                    None => true,
                    Some(t) => t.elapsed() >= interval,
                };
                (st.gpus.clone(), stale)
            }
            Err(_) => (Vec::new(), false),
        };
        if stale {
            trigger_refresh();
        }
        cached
    }

    pub fn info() -> Option<GpuInfo> {
        all().into_iter().next()
    }
}

#[cfg(target_os = "macos")]
mod mac_gpu {
    use std::ffi::{c_char, c_void, CStr};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
        fn MTLCopyAllDevices() -> *mut c_void;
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
        vendor: String,
        vram_total: u64,
        unified: bool,
        bandwidth_gb_s: Option<f64>,
        sel_alloc: usize,
    }

    static GPUS: OnceLock<Mutex<Option<Vec<CachedGpu>>>> = OnceLock::new();
    static WARMING: AtomicBool = AtomicBool::new(false);

    fn cache() -> &'static Mutex<Option<Vec<CachedGpu>>> {
        GPUS.get_or_init(|| Mutex::new(None))
    }

    unsafe fn inspect_device(dev: *mut c_void, mach_bw: Option<f64>) -> CachedGpu {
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
        let inferred = super::infer_vendor(&name);
        let vendor = if inferred.is_empty() { "Apple".to_string() } else { inferred.to_string() };
        let bandwidth_gb_s = if unified {
            mach_bw.or_else(|| super::gpu_bandwidth_gb_s(&name))
        } else {
            super::gpu_bandwidth_gb_s(&name)
        };
        CachedGpu { dev: dev as usize, name, vendor, vram_total, unified, bandwidth_gb_s, sel_alloc }
    }

    fn probe_devices() -> Vec<CachedGpu> {
        let mach_bw = super::machine().bandwidth;
        let mut out = Vec::new();
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let send_usize: unsafe extern "C" fn(*mut c_void, *const c_void) -> usize = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_obj_at: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_void: unsafe extern "C" fn(*mut c_void, *const c_void) = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let send_id: unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let sel_retain = sel_registerName(c"retain".as_ptr());
            let sel_release = sel_registerName(c"release".as_ptr());

            let arr = MTLCopyAllDevices();
            if !arr.is_null() {
                let count = send_usize(arr, sel_registerName(c"count".as_ptr()));
                let sel_at = sel_registerName(c"objectAtIndex:".as_ptr());
                for i in 0..count.min(16) {
                    let dev = send_obj_at(arr, sel_at, i);
                    if !dev.is_null() {
                        let _ = send_id(dev, sel_retain);
                        out.push(inspect_device(dev, mach_bw));
                    }
                }
                send_void(arr, sel_release);
            }
            if out.is_empty() {
                let dev = MTLCreateSystemDefaultDevice();
                if !dev.is_null() {
                    out.push(inspect_device(dev, mach_bw));
                }
            }
            objc_autoreleasePoolPop(pool);
        }
        // Rank discrete / highest-VRAM GPUs first (relevant on Intel Macs with eGPU / dGPU).
        out.sort_by(|a, b| (u8::from(!b.unified), b.vram_total).cmp(&(u8::from(!a.unified), a.vram_total)));
        out
    }

    pub fn refresh() {
        if WARMING.swap(true, Ordering::AcqRel) {
            return;
        }
        let spawned = std::thread::Builder::new().name("gpu-probe".into()).spawn(|| {
            let devs = probe_devices();
            if let Ok(mut guard) = cache().lock() {
                // Release previously retained MTLDevice handles on refresh.
                if let Some(old) = guard.replace(devs) {
                    unsafe {
                        let send_void: unsafe extern "C" fn(*mut c_void, *const c_void) = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                        let sel_release = sel_registerName(c"release".as_ptr());
                        for g in old {
                            send_void(g.dev as *mut c_void, sel_release);
                        }
                    }
                }
            }
            WARMING.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            WARMING.store(false, Ordering::Release);
        }
    }

    pub fn prewarm() {
        if cache().lock().ok().is_some_and(|g| g.is_some()) {
            return;
        }
        refresh();
    }

    pub fn all() -> Vec<super::GpuInfo> {
        let Ok(guard) = cache().lock() else {
            return Vec::new();
        };
        let Some(devs) = guard.as_ref() else {
            drop(guard);
            prewarm();
            return Vec::new();
        };
        devs.iter()
            .map(|g| {
                let vram_used = unsafe {
                    let send_u64: unsafe extern "C" fn(*mut c_void, *const c_void) -> u64 = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                    Some(send_u64(g.dev as *mut c_void, g.sel_alloc as *const c_void))
                };
                super::GpuInfo {
                    name: g.name.clone(),
                    vendor: g.vendor.clone(),
                    vram_total: g.vram_total,
                    vram_used,
                    unified: g.unified,
                    bandwidth_gb_s: g.bandwidth_gb_s,
                }
            })
            .collect()
    }

    pub fn info() -> Option<super::GpuInfo> {
        all().into_iter().next()
    }
}

/// Start one-time GPU discovery off the main thread so Frame 1 never stalls waiting for
/// `MTLCopyAllDevices()`, NVML, DXGI, or `nvidia-smi`.
pub fn prewarm_gpu() {
    #[cfg(target_os = "macos")]
    mac_gpu::prewarm();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    bg_gpu::trigger_refresh();
}

/// Force an asynchronous re-probe of all GPUs (useful after waking a hybrid laptop dGPU or
/// attaching an eGPU / installing drivers). Never blocks the UI thread.
pub fn refresh_gpu() {
    #[cfg(target_os = "macos")]
    mac_gpu::refresh();
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    bg_gpu::trigger_refresh();
}

/// Query the primary GPU name and VRAM capacity / live allocation without blocking the UI thread.
/// On hybrid-graphics laptops (e.g. Intel/AMD iGPU + NVIDIA dGPU), discrete / NVIDIA cards rank first.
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

/// Query all detected GPUs sorted with discrete / NVIDIA / highest-VRAM cards first.
pub fn all_gpus() -> Vec<GpuInfo> {
    #[cfg(target_os = "macos")]
    {
        mac_gpu::all()
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        bg_gpu::all()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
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

    #[test]
    fn nvidia_smi_csv_parses_multi_gpu_and_na_fields() {
        let sample = "\
NVIDIA GeForce RTX 4090, 24564, 1024\n\
NVIDIA GeForce RTX 3060 Laptop GPU, 6144, [N/A]\n\
NVIDIA Orin, [Not Supported], [N/A]\n";
        let gpus = parse_nvidia_smi_csv(sample);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vendor, "NVIDIA");
        assert_eq!(gpus[0].vram_total, 24564 * 1024 * 1024);
        assert_eq!(gpus[0].vram_used, Some(1024 * 1024 * 1024));
        assert_eq!(gpus[0].bandwidth_gb_s, Some(1008.0));
        assert!(gpus[0].is_nvidia());

        assert_eq!(gpus[1].name, "NVIDIA GeForce RTX 3060 Laptop GPU");
        assert_eq!(gpus[1].vram_total, 6144 * 1024 * 1024);
        assert_eq!(gpus[1].vram_used, None);

        // Even when nvidia-smi reports [Not Supported] for memory, the GPU must still be kept.
        assert_eq!(gpus[2].name, "NVIDIA Orin");
        assert_eq!(gpus[2].vram_total, 0);
        assert_eq!(gpus[2].vram_used, None);
    }

    #[test]
    fn hybrid_graphics_ranks_discrete_nvidia_above_igpu_and_merges_generic_drm() {
        let nvml_src = vec![GpuInfo {
            name: "NVIDIA GeForce RTX 4070 Laptop GPU".into(),
            vendor: "NVIDIA".into(),
            vram_total: 8 << 30,
            vram_used: Some(1 << 30),
            unified: false,
            bandwidth_gb_s: Some(504.0),
        }];
        let drm_src = vec![
            GpuInfo {
                name: "AMD Radeon 780M Graphics".into(),
                vendor: "AMD".into(),
                vram_total: 512 << 20,
                vram_used: Some(128 << 20),
                unified: true,
                bandwidth_gb_s: None,
            },
            GpuInfo {
                name: "NVIDIA GPU".into(),
                vendor: "NVIDIA".into(),
                vram_total: 0,
                vram_used: None,
                unified: false,
                bandwidth_gb_s: None,
            },
        ];
        let merged = merge_gpu_sources(vec![drm_src, nvml_src]);
        assert_eq!(merged.len(), 2, "generic NVIDIA DRM node must merge into the NVML RTX entry");
        assert_eq!(merged[0].name, "NVIDIA GeForce RTX 4070 Laptop GPU");
        assert_eq!(merged[0].vram_total, 8 << 30);
        assert_eq!(merged[0].vram_used, Some(1 << 30));
        assert_eq!(merged[1].name, "AMD Radeon 780M Graphics");
        assert!(merged[1].unified);
    }

    #[test]
    fn dual_identical_gpus_preserved_across_sources() {
        let mk = |used: Option<u64>| GpuInfo {
            name: "NVIDIA GeForce RTX 4090".into(),
            vendor: "NVIDIA".into(),
            vram_total: 24 << 30,
            vram_used: used,
            unified: false,
            bandwidth_gb_s: Some(1008.0),
        };
        let nvml = vec![mk(Some(2 << 30)), mk(Some(4 << 30))];
        let dxgi = vec![mk(None), mk(None)];
        let merged = merge_gpu_sources(vec![nvml, dxgi]);
        assert_eq!(merged.len(), 2, "two physical identical GPUs must stay 2 entries");
        assert_eq!(merged[0].vram_used, Some(2 << 30));
        assert_eq!(merged[1].vram_used, Some(4 << 30));
    }

    #[test]
    fn machine_reports_real_hardware() {
        let m = machine();
        assert!(!m.chip.is_empty());
        assert!(m.cores >= 1);
        assert!(m.memory > 0);
    }
}
