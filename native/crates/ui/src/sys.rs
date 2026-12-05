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

/// Show a file in Finder (or open a folder or link) with the system.
pub fn reveal(path: &str) {
    let target = if path.starts_with('-') && !path.contains("://") {
        format!("./{path}")
    } else {
        path.to_string()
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
        if std::path::Path::new(&target).is_file() {
            cmd.args(["-R", "--", &target]);
        } else {
            cmd.args(["--", &target]);
        }
        spawn_reaped(cmd);
    }
    #[cfg(target_os = "linux")]
    {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(&target);
        spawn_reaped(cmd);
    }
    #[cfg(target_os = "windows")]
    {
        let mut cmd = std::process::Command::new("explorer");
        cmd.arg(&target);
        spawn_reaped(cmd);
    }
}

/// Memory the system could give a new allocation right now (free, inactive, purgeable and
/// speculative pages), in bytes.
pub fn memory_available() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn mach_host_self() -> u32;
            fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
            fn host_page_size(host: u32, out: *mut usize) -> i32;
        }
        const HOST_VM_INFO64: i32 = 4;
        let mut info = [0i32; 64];
        let mut count: u32 = 38;
        let host = mach_host_self();
        if host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count) != 0 {
            return None;
        }
        let mut page = 0usize;
        if host_page_size(host, &mut page) != 0 || page == 0 {
            page = 16384;
        }
        // vm_statistics64: free(0) active(1) inactive(2) wire(3), nine u64 counters (words 4–21),
        // purgeable(22) speculative(23)…
        let (free, inactive, purgeable, speculative) = (info[0] as u32 as u64, info[2] as u32 as u64, info[22] as u32 as u64, info[23] as u32 as u64);
        Some((free + inactive + purgeable + speculative) * page as u64)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = text.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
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
    #[cfg(not(unix))]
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
