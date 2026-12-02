//! CPU time of the calling thread, for frame benchmarks that stay meaningful when other
//! processes load the machine (wall-clock time then includes waiting for a core).

/// Milliseconds of CPU time this thread has used so far (user + system); None when unknown.
#[cfg(unix)]
pub fn thread_cpu_ms() -> Option<f64> {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "macos")]
    const CLOCK_THREAD_CPUTIME_ID: i32 = 16;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: clock_gettime writes one timespec into the struct we own.
    let ok = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0;
    ok.then(|| ts.sec as f64 * 1000.0 + ts.nsec as f64 / 1e6)
}

#[cfg(windows)]
pub fn thread_cpu_ms() -> Option<f64> {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(thread: isize, creation: *mut FileTime, exit: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: GetThreadTimes fills four FILETIMEs we own for the current-thread pseudo handle.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } != 0;
    let ticks = |f: FileTime| ((f.high as u64) << 32 | f.low as u64) as f64;
    ok.then(|| (ticks(k) + ticks(u)) / 10_000.0)
}

#[cfg(not(any(unix, windows)))]
pub fn thread_cpu_ms() -> Option<f64> {
    None
}
