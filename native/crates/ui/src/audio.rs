//! Plays one piece of 16-bit stereo sound, with exact pause, seek and mute.
//!
//! The operating system pulls sound in small blocks (about 12 ms each) through its own API:
//! AudioToolbox on macOS, `waveOut` on Windows, PulseAudio or ALSA (opened at run time) on Linux.
//! Everything else happens in `Source`, which is the same everywhere: it hands out the samples,
//! keeps the place, fades over a few milliseconds when the sound is paused, muted or closed (so
//! nothing clicks), and falls silent without losing its place when the window stops drawing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Frames (left + right pairs) in one block.
const BLOCK: usize = 512;
/// Blocks queued ahead of what is heard.
const BLOCKS: usize = if cfg!(target_os = "windows") {
    8
} else if cfg!(target_os = "linux") {
    6
} else {
    4
};
/// No `beat` for this long: the window is gone or hidden, so the sound waits.
const STALE_MS: u64 = 1500;

/// Sound to play: interleaved left/right samples.
#[derive(Clone, Default)]
pub struct Pcm {
    pub rate: u32,
    pub samples: Arc<Vec<i16>>,
}

impl Pcm {
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }
    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.rate.max(1) as f64
    }
}

struct Place {
    /// The next frame to hand out.
    cursor: usize,
    /// When the last block was handed out, and the position is never before `floor` (a seek).
    filled: Option<Instant>,
    floor: usize,
    paused: bool,
    muted: bool,
    closed: bool,
    /// Loudness now (0 to 1), moving towards what `paused` and `muted` ask for.
    gain: f32,
}

/// The samples and the place in them, shared with the system's audio thread.
pub struct Source {
    pcm: Pcm,
    place: Mutex<Place>,
    beat: AtomicU64,
}

fn now_ms() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_millis() as u64
}

impl Source {
    fn new(pcm: Pcm) -> Source {
        Source { pcm, place: Mutex::new(Place { cursor: 0, filled: None, floor: 0, paused: true, muted: false, closed: false, gain: 0.0 }), beat: AtomicU64::new(now_ms()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Place> {
        self.place.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Write the next block. False once the sound was closed.
    fn fill(&self, out: &mut [i16]) -> bool {
        let stale = now_ms().saturating_sub(self.beat.load(Ordering::Relaxed)) > STALE_MS;
        let mut p = self.lock();
        let step = 1.0 / (self.pcm.rate.max(1) as f32 * 0.006);
        let halt = p.paused || p.closed || stale;
        let want = if halt || p.muted { 0.0 } else { 1.0 };
        let data = &self.pcm.samples;
        for f in out.chunks_exact_mut(2) {
            // Halted and faded out: silence, and the place stays.
            if halt && p.gain <= 0.0 {
                f.fill(0);
                continue;
            }
            p.gain = if p.gain < want { (p.gain + step).min(want) } else { (p.gain - step).max(want) };
            let at = p.cursor * 2;
            if at + 1 < data.len() {
                f[0] = (data[at] as f32 * p.gain) as i16;
                f[1] = (data[at + 1] as f32 * p.gain) as i16;
                p.cursor += 1;
            } else {
                f.fill(0);
            }
        }
        p.filled = Some(Instant::now());
        !p.closed
    }

    /// The second that is heard now.
    fn position(&self) -> f64 {
        let p = self.lock();
        let rate = self.pcm.rate.max(1) as f64;
        if p.paused {
            return p.cursor as f64 / rate;
        }
        let ahead = (BLOCK * BLOCKS) as f64 / rate;
        let since = p.filled.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0).min(ahead);
        (p.cursor as f64 / rate - ahead + since).max(p.floor as f64 / rate)
    }
}

/// An open sound. Dropping it stops the sound at once.
pub struct Player {
    source: Arc<Source>,
    device: Option<device::Device>,
}

impl Player {
    /// Open the default output for `pcm`, paused at the start. None: no way to play sound here.
    /// May take a moment (the device wakes up), so call it off the window's thread.
    pub fn open(pcm: Pcm) -> Option<Player> {
        if pcm.rate == 0 || pcm.samples.is_empty() {
            return None;
        }
        let source = Arc::new(Source::new(pcm));
        let device = device::Device::open(source.clone())?;
        Some(Player { source, device: Some(device) })
    }

    /// Say "I am still on screen": call every frame. Without it the sound waits.
    pub fn beat(&self) {
        self.source.beat.store(now_ms(), Ordering::Relaxed);
    }

    pub fn play(&self) {
        self.beat();
        let mut p = self.source.lock();
        if p.paused {
            p.floor = p.cursor;
            p.filled = None;
            p.paused = false;
        }
    }

    pub fn pause(&self) {
        self.source.lock().paused = true;
    }

    pub fn mute(&self, on: bool) {
        self.source.lock().muted = on;
    }

    pub fn seek(&self, seconds: f64) {
        let rate = self.source.pcm.rate as f64;
        let at = ((seconds.max(0.0) * rate) as usize).min(self.source.pcm.frames());
        let mut p = self.source.lock();
        p.cursor = at;
        p.floor = at;
        p.gain = 0.0;
    }

    /// The second of the sound that is heard now.
    pub fn position(&self) -> f64 {
        self.source.position()
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.source.lock().closed = true;
        drop(self.device.take());
    }
}

/// How many sounds are open now (for tests: nothing may be left behind).
pub fn open_devices() -> usize {
    OPEN.load(Ordering::SeqCst) as usize
}
static OPEN: AtomicU64 = AtomicU64::new(0);

/// Counts an open device for as long as it lives.
struct Count;
impl Count {
    fn new() -> Count {
        OPEN.fetch_add(1, Ordering::SeqCst);
        Count
    }
}
impl Drop for Count {
    fn drop(&mut self) {
        OPEN.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(target_os = "macos")]
mod device {
    use super::*;
    use std::ffi::c_void;

    #[repr(C)]
    struct Format {
        rate: f64,
        id: u32,
        flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels: u32,
        bits: u32,
        reserved: u32,
    }

    #[repr(C)]
    struct Buffer {
        capacity: u32,
        data: *mut c_void,
        size: u32,
        user: *mut c_void,
        packet_capacity: u32,
        packets: *mut c_void,
        packet_count: u32,
    }

    type Queue = *mut c_void;
    type Callback = unsafe extern "C" fn(*mut c_void, Queue, *mut Buffer);

    #[link(name = "AudioToolbox", kind = "framework")]
    extern "C" {
        fn AudioQueueNewOutput(format: *const Format, callback: Callback, user: *mut c_void, run_loop: *const c_void, mode: *const c_void, flags: u32, out: *mut Queue) -> i32;
        fn AudioQueueAllocateBuffer(queue: Queue, bytes: u32, out: *mut *mut Buffer) -> i32;
        fn AudioQueueEnqueueBuffer(queue: Queue, buffer: *mut Buffer, packets: u32, descriptions: *const c_void) -> i32;
        fn AudioQueueStart(queue: Queue, at: *const c_void) -> i32;
        fn AudioQueueStop(queue: Queue, now: u8) -> i32;
        fn AudioQueueDispose(queue: Queue, now: u8) -> i32;
    }

    unsafe extern "C" fn next(user: *mut c_void, queue: Queue, buffer: *mut Buffer) {
        // SAFETY: `user` is the `Source` kept alive by `Device` until the queue is disposed, and
        // `buffer` is one this queue allocated with room for a whole block.
        unsafe {
            let source = &*(user as *const Source);
            let b = &mut *buffer;
            let out = std::slice::from_raw_parts_mut(b.data as *mut i16, BLOCK * 2);
            b.size = (BLOCK * 4) as u32;
            if source.fill(out) {
                AudioQueueEnqueueBuffer(queue, buffer, 0, std::ptr::null());
            }
        }
    }

    pub struct Device {
        queue: Queue,
        source: Option<Arc<Source>>,
        count: Option<Count>,
    }
    // SAFETY: AudioQueue calls may be made from any thread.
    unsafe impl Send for Device {}

    impl Device {
        pub fn open(source: Arc<Source>) -> Option<Device> {
            let format = Format { rate: source.pcm.rate as f64, id: 0x6c70_636d, flags: 4 | 8, bytes_per_packet: 4, frames_per_packet: 1, bytes_per_frame: 4, channels: 2, bits: 16, reserved: 0 };
            let mut queue: Queue = std::ptr::null_mut();
            // SAFETY: the format is valid 16-bit stereo; `source` outlives the queue (see Drop).
            unsafe {
                if AudioQueueNewOutput(&format, next, Arc::as_ptr(&source) as *mut c_void, std::ptr::null(), std::ptr::null(), 0, &mut queue) != 0 || queue.is_null() {
                    return None;
                }
                let device = Device { queue, source: Some(source), count: Some(Count::new()) };
                for _ in 0..BLOCKS {
                    let mut b: *mut Buffer = std::ptr::null_mut();
                    if AudioQueueAllocateBuffer(queue, (BLOCK * 4) as u32, &mut b) != 0 || b.is_null() {
                        return None;
                    }
                    next(Arc::as_ptr(device.source.as_ref()?) as *mut c_void, queue, b);
                }
                (AudioQueueStart(queue, std::ptr::null()) == 0).then_some(device)
            }
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            let (queue, source, count) = (self.queue as usize, self.source.take(), self.count.take());
            // `closed` has already made the sound silent; giving the device back can block for a
            // while, so it is done aside. The source is released after the last callback.
            let done = move || {
                // SAFETY: the queue is used nowhere else once its `Device` is dropped.
                unsafe {
                    AudioQueueStop(queue as Queue, 1);
                    AudioQueueDispose(queue as Queue, 1);
                }
                drop(source);
                drop(count);
            };
            let _ = std::thread::Builder::new().name("audio-close".into()).spawn(done);
        }
    }
}

#[cfg(target_os = "windows")]
mod device {
    use super::*;
    use std::ffi::c_void;

    #[repr(C, packed)]
    struct Format {
        tag: u16,
        channels: u16,
        rate: u32,
        bytes_per_second: u32,
        block: u16,
        bits: u16,
        extra: u16,
    }

    #[repr(C)]
    struct Header {
        data: *mut u8,
        bytes: u32,
        recorded: u32,
        user: usize,
        flags: u32,
        loops: u32,
        next: *mut Header,
        reserved: usize,
    }
    const DONE: u32 = 1;

    #[link(name = "winmm")]
    extern "system" {
        fn waveOutOpen(out: *mut *mut c_void, device: u32, format: *const Format, callback: usize, user: usize, flags: u32) -> u32;
        fn waveOutPrepareHeader(h: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveOutUnprepareHeader(h: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveOutWrite(h: *mut c_void, header: *mut Header, size: u32) -> u32;
        fn waveOutReset(h: *mut c_void) -> u32;
        fn waveOutClose(h: *mut c_void) -> u32;
    }

    /// The feeder thread ends by itself once the source is closed.
    pub struct Device;

    impl Device {
        pub fn open(source: Arc<Source>) -> Option<Device> {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new().name("audio".into()).spawn(move || run(&source, &tx)).ok()?;
            rx.recv().ok()?.then_some(Device)
        }
    }

    fn run(source: &Source, opened: &std::sync::mpsc::Sender<bool>) {
        let rate = source.pcm.rate;
        let format = Format { tag: 1, channels: 2, rate, bytes_per_second: rate * 4, block: 4, bits: 16, extra: 0 };
        let mut h: *mut c_void = std::ptr::null_mut();
        // SAFETY: plain winmm calls; headers and their data are boxed and outlive the device,
        // which is reset (all blocks returned) before they are freed.
        unsafe {
            if waveOutOpen(&mut h, u32::MAX, &format, 0, 0, 0) != 0 {
                let _ = opened.send(false);
                return;
            }
            let _count = Count::new();
            let _ = opened.send(true);
            let size = std::mem::size_of::<Header>() as u32;
            let mut data: Vec<Box<[i16; BLOCK * 2]>> = (0..BLOCKS).map(|_| Box::new([0i16; BLOCK * 2])).collect();
            let mut headers: Vec<Box<Header>> = data
                .iter_mut()
                .map(|d| Box::new(Header { data: d.as_mut_ptr() as *mut u8, bytes: (BLOCK * 4) as u32, recorded: 0, user: 0, flags: 0, loops: 0, next: std::ptr::null_mut(), reserved: 0 }))
                .collect();
            for (hd, d) in headers.iter_mut().zip(&mut data) {
                source.fill(&mut d[..]);
                waveOutPrepareHeader(h, &mut **hd, size);
                waveOutWrite(h, &mut **hd, size);
            }
            let mut at = 0;
            loop {
                if std::ptr::read_volatile(&headers[at].flags) & DONE == 0 {
                    if source.lock().closed {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(3));
                    continue;
                }
                if !source.fill(&mut data[at][..]) {
                    break;
                }
                if waveOutWrite(h, &mut *headers[at], size) != 0 {
                    // The device went away (unplugged): the film goes on without sound.
                    break;
                }
                at = (at + 1) % BLOCKS;
            }
            waveOutReset(h);
            for hd in &mut headers {
                waveOutUnprepareHeader(h, &mut **hd, size);
            }
            waveOutClose(h);
        }
    }
}

#[cfg(target_os = "linux")]
mod device {
    use super::*;
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr};

    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Look up `$name` in `$lib` as a function of type `$ty`, or leave the function with None.
    macro_rules! sym {
        ($lib:expr, $name:literal, $ty:ty) => {{
            let p = dlsym($lib, $name.as_ptr());
            if p.is_null() {
                return None;
            }
            std::mem::transmute::<*mut c_void, $ty>(p)
        }};
    }

    unsafe fn library(names: &[&CStr]) -> Option<*mut c_void> {
        names.iter().map(|n| unsafe { dlopen(n.as_ptr(), 2) }).find(|p| !p.is_null())
    }

    #[repr(C)]
    struct Spec {
        format: c_int,
        rate: u32,
        channels: u8,
    }

    #[repr(C)]
    struct Attr {
        max: u32,
        target: u32,
        prebuf: u32,
        minreq: u32,
        fragment: u32,
    }

    type PaNew = unsafe extern "C" fn(*const c_char, *const c_char, c_int, *const c_char, *const c_char, *const Spec, *const c_void, *const Attr, *mut c_int) -> *mut c_void;
    type PaWrite = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_int) -> c_int;
    type PaFlush = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
    type PaFree = unsafe extern "C" fn(*mut c_void);

    type AlsaOpen = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
    type AlsaParams = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
    type AlsaWrite = unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long;
    type AlsaRecover = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
    type AlsaEnd = unsafe extern "C" fn(*mut c_void) -> c_int;

    enum Output {
        Pulse { h: *mut c_void, write: PaWrite, flush: PaFlush, free: PaFree },
        Alsa { h: *mut c_void, write: AlsaWrite, recover: AlsaRecover, drop: AlsaEnd, close: AlsaEnd },
    }

    impl Output {
        unsafe fn pulse(rate: u32) -> Option<Output> {
            unsafe {
                let lib = library(&[c"libpulse-simple.so.0", c"libpulse-simple.so"])?;
                let new = sym!(lib, c"pa_simple_new", PaNew);
                let write = sym!(lib, c"pa_simple_write", PaWrite);
                let flush = sym!(lib, c"pa_simple_flush", PaFlush);
                let free = sym!(lib, c"pa_simple_free", PaFree);
                let spec = Spec { format: 3, rate, channels: 2 };
                let block = (BLOCK * 4) as u32;
                let attr = Attr { max: u32::MAX, target: block * (BLOCKS as u32 - 1), prebuf: u32::MAX, minreq: block, fragment: u32::MAX };
                let mut err = 0;
                let h = new(std::ptr::null(), c"ModelDive".as_ptr(), 1, std::ptr::null(), c"Film".as_ptr(), &spec, std::ptr::null(), &attr, &mut err);
                (!h.is_null()).then_some(Output::Pulse { h, write, flush, free })
            }
        }

        unsafe fn alsa(rate: u32) -> Option<Output> {
            unsafe {
                let lib = library(&[c"libasound.so.2", c"libasound.so"])?;
                let open = sym!(lib, c"snd_pcm_open", AlsaOpen);
                let params = sym!(lib, c"snd_pcm_set_params", AlsaParams);
                let write = sym!(lib, c"snd_pcm_writei", AlsaWrite);
                let recover = sym!(lib, c"snd_pcm_recover", AlsaRecover);
                let drop = sym!(lib, c"snd_pcm_drop", AlsaEnd);
                let close = sym!(lib, c"snd_pcm_close", AlsaEnd);
                let mut h: *mut c_void = std::ptr::null_mut();
                if open(&mut h, c"default".as_ptr(), 0, 0) < 0 || h.is_null() {
                    return None;
                }
                let latency = (BLOCK * BLOCKS) as u64 * 1_000_000 / rate.max(1) as u64;
                // 16-bit little-endian, interleaved, resampling allowed.
                if params(h, 2, 3, 2, rate, 1, latency as c_uint) < 0 {
                    close(h);
                    return None;
                }
                Some(Output::Alsa { h, write, recover, drop, close })
            }
        }

        /// Hand over one block (waits while the queue is full). False when the output is gone.
        unsafe fn write(&self, block: &[i16]) -> bool {
            unsafe {
                match self {
                    Output::Pulse { h, write, .. } => {
                        let mut err = 0;
                        write(*h, block.as_ptr() as *const c_void, block.len() * 2, &mut err) >= 0
                    }
                    Output::Alsa { h, write, recover, .. } => {
                        let n = write(*h, block.as_ptr() as *const c_void, (block.len() / 2) as c_ulong);
                        n >= 0 || recover(*h, n as c_int, 1) >= 0
                    }
                }
            }
        }

        unsafe fn end(self) {
            unsafe {
                match self {
                    Output::Pulse { h, flush, free, .. } => {
                        let mut err = 0;
                        flush(h, &mut err);
                        free(h);
                    }
                    Output::Alsa { h, drop, close, .. } => {
                        drop(h);
                        close(h);
                    }
                }
            }
        }
    }

    /// The feeder thread ends by itself once the source is closed.
    pub struct Device;

    impl Device {
        pub fn open(source: Arc<Source>) -> Option<Device> {
            let (tx, rx) = std::sync::mpsc::channel();
            let feed = move || {
                // SAFETY: the library functions have the types their headers give, and the
                // handle stays on this thread.
                unsafe {
                    let rate = source.pcm.rate;
                    let Some(out) = Output::pulse(rate).or_else(|| Output::alsa(rate)) else {
                        let _ = tx.send(false);
                        return;
                    };
                    let _count = Count::new();
                    let _ = tx.send(true);
                    let mut block = [0i16; BLOCK * 2];
                    while source.fill(&mut block) && out.write(&block) {}
                    out.end();
                }
            };
            std::thread::Builder::new().name("audio".into()).spawn(feed).ok()?;
            rx.recv().ok()?.then_some(Device)
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
mod device {
    use super::*;
    pub struct Device;
    impl Device {
        pub fn open(_: Arc<Source>) -> Option<Device> {
            let _ = Count::new;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f32) -> Pcm {
        let n = (44100.0 * seconds) as usize;
        Pcm { rate: 44100, samples: Arc::new((0..n).flat_map(|i| [((i % 100) as i16 - 50) * 100; 2]).collect()) }
    }

    #[test]
    fn pause_keeps_the_place_and_fades() {
        let s = Source::new(tone(1.0));
        let mut b = [0i16; BLOCK * 2];
        assert!(s.fill(&mut b));
        assert!(b.iter().all(|&v| v == 0), "paused at first");
        assert_eq!(s.lock().cursor, 0);
        s.lock().paused = false;
        s.fill(&mut b);
        assert_eq!(s.lock().cursor, BLOCK);
        assert!(b.iter().any(|&v| v != 0));
        s.lock().paused = true;
        s.fill(&mut b);
        let at = s.lock().cursor;
        assert!(at > BLOCK && at < 2 * BLOCK, "a short fade, then it holds: {at}");
        assert_eq!(b[b.len() - 1], 0);
        s.fill(&mut b);
        assert_eq!(s.lock().cursor, at);
        // Muted: silent, but the place moves on so the picture stays in step.
        s.lock().paused = false;
        s.lock().muted = true;
        s.fill(&mut b);
        assert_eq!(s.lock().cursor, at + BLOCK);
        assert!(b.iter().all(|&v| v == 0));
        s.lock().closed = true;
        assert!(!s.fill(&mut b));
    }

    #[test]
    fn the_end_is_silent_and_never_out_of_bounds() {
        let s = Source::new(tone(0.02));
        s.lock().paused = false;
        let mut b = [0i16; BLOCK * 2];
        for _ in 0..5 {
            s.fill(&mut b);
        }
        assert_eq!(s.lock().cursor, s.pcm.frames());
        assert!(b.iter().all(|&v| v == 0));
    }

    /// Opens the real output, muted (no sound is heard): the clock runs, holds and is given back.
    #[test]
    #[ignore]
    fn real_output_keeps_time_muted() {
        let p = Player::open(tone(5.0)).expect("an audio device");
        p.mute(true);
        p.play();
        let began = Instant::now();
        while began.elapsed().as_secs_f64() < 1.5 {
            p.beat();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (at, wall) = (p.position(), began.elapsed().as_secs_f64());
        assert!((at - wall).abs() < 0.25, "{at} {wall}");
        p.pause();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let held = p.position();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert_eq!(held, p.position());
        p.seek(3.0);
        p.play();
        p.beat();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!((p.position() - 3.2).abs() < 0.15, "{}", p.position());
        drop(p);
        std::thread::sleep(std::time::Duration::from_millis(1500));
        assert_eq!(open_devices(), 0);
    }
}
