//! The macOS window: AppKit through the Objective-C runtime, with no wrapper libraries.
//!
//! One view fills the window. AppKit calls it for drawing and for every mouse and key event; the
//! view turns those into an `Input`, asks the app to draw a frame onto our canvas, and blits the
//! canvas to the screen.

#![allow(non_upper_case_globals)]

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};

use crate::canvas::Canvas;
use crate::text::Text;
use crate::ui::{Cursor, Input, Key, Theme, Ui, UiState};
use crate::App;

type Id = *mut c_void;
type Sel = *const c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Point {
    x: f64,
    y: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Size {
    w: f64,
    h: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NsRect {
    origin: Point,
    size: Size,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NsRange {
    location: usize,
    length: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CAFrameRateRange {
    minimum: f32,
    maximum: f32,
    preferred: f32,
}

#[repr(C)]
struct ObjcSuper {
    receiver: Id,
    super_class: Id,
}

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn objc_getProtocol(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_msgSendSuper();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
    fn objc_allocateClassPair(superclass: Id, name: *const c_char, extra: usize) -> Id;
    fn objc_registerClassPair(cls: Id);
    fn class_addMethod(cls: Id, sel: Sel, imp: *const c_void, types: *const c_char) -> bool;
    fn class_addProtocol(cls: Id, protocol: Id) -> bool;
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

struct Pool(*mut c_void);
impl Pool {
    fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}
#[link(name = "AppKit", kind = "framework")]
extern "C" {}
#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(v: *const c_void);
    static kCFRunLoopCommonModes: Id;
}
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    static kCGColorSpaceSRGB: Id;
}
#[link(name = "QuartzCore", kind = "framework")]
extern "C" {
    static kCAGravityTopLeft: Id;
    static kCAGravityBottomLeft: Id;
}
#[link(name = "IOSurface", kind = "framework")]
extern "C" {
    fn IOSurfaceCreate(properties: Id) -> Id;
    fn IOSurfaceLock(surface: Id, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: Id, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceIsInUse(surface: Id) -> bool;
    fn IOSurfaceGetBaseAddress(surface: Id) -> *mut u8;
    fn IOSurfaceGetBytesPerRow(surface: Id) -> usize;
    fn IOSurfaceGetHeight(surface: Id) -> usize;
    fn IOSurfaceSetValue(surface: Id, key: Id, value: Id);
    static kIOSurfaceWidth: Id;
    static kIOSurfaceHeight: Id;
    static kIOSurfaceBytesPerElement: Id;
    static kIOSurfaceBytesPerRow: Id;
    static kIOSurfaceAllocSize: Id;
    static kIOSurfacePixelFormat: Id;
    static kIOSurfaceColorSpace: Id;
}

fn sel(name: &str) -> Sel {
    let bytes = name.as_bytes();
    if bytes.len() < 128 && !bytes.contains(&0) {
        let mut buf = [0u8; 128];
        buf[..bytes.len()].copy_from_slice(bytes);
        return unsafe { sel_registerName(buf.as_ptr() as *const c_char) };
    }
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}

fn class(name: &str) -> Id {
    let bytes = name.as_bytes();
    if bytes.len() < 128 && !bytes.contains(&0) {
        let mut buf = [0u8; 128];
        buf[..bytes.len()].copy_from_slice(bytes);
        return unsafe { objc_getClass(buf.as_ptr() as *const c_char) };
    }
    let c = CString::new(name).unwrap();
    unsafe { objc_getClass(c.as_ptr()) }
}

/// Resolve an ObjC selector with a per-call-site atomic cache for string literals (zero heap
/// allocations and a single relaxed load after first use).
macro_rules! sel_of {
    ($s:literal) => {{
        static CACHE: std::sync::atomic::AtomicPtr<c_void> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
        let p = CACHE.load(std::sync::atomic::Ordering::Relaxed);
        if !p.is_null() {
            p as Sel
        } else {
            let s = unsafe { sel_registerName(concat!($s, "\0").as_ptr() as *const c_char) };
            CACHE.store(s as *mut c_void, std::sync::atomic::Ordering::Relaxed);
            s
        }
    }};
    ($s:expr) => {
        sel($s)
    };
}

/// Send a message: `msg!(ret; obj, "selector:", arg => Type, ...)`.
/// Objective-C `BOOL` is `signed char` (`i8`) on x86_64 and can return non-0/1 truthy bytes, so
/// `msg!(bool; ...)` receives `i8` and converts via `!= 0` to avoid Rust `bool` UB.
macro_rules! msg {
    (bool; $obj:expr, $sel:literal $(, $arg:expr => $t:ty)*) => {{
        #[allow(clippy::missing_transmute_annotations)]
        #[allow(unused_unsafe)]
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> i8 = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        #[allow(unused_unsafe)]
        let r: bool = unsafe { f($obj as Id, sel_of!($sel) $(, $arg)*) != 0 };
        r
    }};
    (bool; $obj:expr, $sel:expr $(, $arg:expr => $t:ty)*) => {{
        #[allow(clippy::missing_transmute_annotations)]
        #[allow(unused_unsafe)]
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> i8 = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        #[allow(unused_unsafe)]
        let r: bool = unsafe { f($obj as Id, sel($sel) $(, $arg)*) != 0 };
        r
    }};
    ($ret:ty; $obj:expr, $sel:literal $(, $arg:expr => $t:ty)*) => {{
        #[allow(clippy::missing_transmute_annotations)]
        #[allow(unused_unsafe)]
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> $ret = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        #[allow(unused_unsafe)]
        unsafe { f($obj as Id, sel_of!($sel) $(, $arg)*) }
    }};
    ($ret:ty; $obj:expr, $sel:expr $(, $arg:expr => $t:ty)*) => {{
        #[allow(clippy::missing_transmute_annotations)]
        #[allow(unused_unsafe)]
        let f: unsafe extern "C" fn(Id, Sel $(, $t)*) -> $ret = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        #[allow(unused_unsafe)]
        unsafe { f($obj as Id, sel($sel) $(, $arg)*) }
    }};
}

/// Send a message returning `NsRect` (uses `objc_msgSend_stret` on x86_64 where >16B structs use sret).
macro_rules! msg_rect {
    ($obj:expr, $sel:literal $(, $arg:expr => $t:ty)*) => {{
        #[cfg(target_arch = "x86_64")]
        {
            let mut out = NsRect::default();
            #[allow(clippy::missing_transmute_annotations)]
            #[allow(unused_unsafe)]
            let f: unsafe extern "C" fn(*mut NsRect, Id, Sel $(, $t)*) = unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
            #[allow(unused_unsafe)]
            unsafe { f(&mut out, $obj as Id, sel_of!($sel) $(, $arg)*) };
            out
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            msg!(NsRect; $obj, $sel $(, $arg => $t)*)
        }
    }};
    ($obj:expr, $sel:expr $(, $arg:expr => $t:ty)*) => {{
        #[cfg(target_arch = "x86_64")]
        {
            let mut out = NsRect::default();
            #[allow(clippy::missing_transmute_annotations)]
            #[allow(unused_unsafe)]
            let f: unsafe extern "C" fn(*mut NsRect, Id, Sel $(, $t)*) = unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
            #[allow(unused_unsafe)]
            unsafe { f(&mut out, $obj as Id, sel($sel) $(, $arg)*) };
            out
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            msg!(NsRect; $obj, $sel $(, $arg => $t)*)
        }
    }};
}

fn ns_string(s: &str) -> Id {
    let alloc = msg!(Id; class("NSString"), "alloc");
    let ns = msg!(Id; alloc, "initWithBytes:length:encoding:", s.as_ptr() as *const c_void => *const c_void, s.len() => usize, 4usize => usize);
    msg!(Id; ns, "autorelease")
}

fn rust_string(ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }
    let p = msg!(*const c_char; ns, "UTF8String");
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// A small ping-pong pool of bucketed `IOSurface`s presented directly as `CALayer.contents`.
/// Resizing within a 256 px bucket allocates nothing; WindowServer samples the surface directly
/// on the GPU with zero `CGImage` / `CABackingStore` copies and zero stretching.
struct SurfaceSlot {
    surf: Id,
    w: usize,
    h: usize,
}

struct PresentTiming {
    hash_us: f64,
    copy_us: f64,
    commit_us: f64,
    skipped: bool,
}

fn frame_profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MODELDIVE_FRAME_PROFILE").is_some_and(|v| !v.is_empty() && v != "0"))
}

#[derive(Default)]
struct FrameProf {
    last_ts: Option<std::time::Instant>,
    w: usize,
    h: usize,
    scale: f64,
    skipped: usize,
    dt_ms: Vec<f64>,
    pre_us: Vec<f64>,
    app_us: Vec<f64>,
    hash_us: Vec<f64>,
    copy_us: Vec<f64>,
    commit_us: Vec<f64>,
    post_us: Vec<f64>,
    total_us: Vec<f64>,
}

impl FrameProf {
    fn pct(v: &[f64], p: f64) -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let idx = ((s.len() - 1) as f64 * p).round() as usize;
        s[idx.min(s.len() - 1)]
    }

    fn dump(&self) {
        if self.total_us.is_empty() {
            return;
        }
        let n = self.total_us.len();
        let mean_dt = if self.dt_ms.is_empty() { 0.0 } else { self.dt_ms.iter().sum::<f64>() / self.dt_ms.len() as f64 };
        let fps = if mean_dt > 0.0 { 1000.0 / mean_dt } else { 0.0 };
        let ax = AX_ACTIVE.with(|a| a.get());
        let f0_ms = self.total_us.first().copied().unwrap_or(0.0) / 1000.0;
        let f1_ms = self.total_us.get(1).copied().unwrap_or(0.0) / 1000.0;
        let steady_max = self.total_us.get(2..).and_then(|s| s.iter().copied().reduce(f64::max)).unwrap_or(0.0) / 1000.0;
        eprintln!(
            "{{\"profile\":{{\"frames\":{n},\"w\":{},\"h\":{},\"scale\":{:.1},\"ax\":{ax},\"skipped\":{},\"fps\":{fps:.1},\"dt_p50_ms\":{:.2},\"dt_p95_ms\":{:.2},\"f0_ms\":{f0_ms:.2},\"f1_ms\":{f1_ms:.2},\"steady_max_ms\":{steady_max:.3},\"total_p50_ms\":{:.3},\"total_p95_ms\":{:.3},\"total_max_ms\":{:.3},\"pre_p50_ms\":{:.3},\"app_p50_ms\":{:.3},\"app_p95_ms\":{:.3},\"hash_p50_ms\":{:.3},\"copy_p50_ms\":{:.3},\"commit_p50_ms\":{:.3},\"post_p50_ms\":{:.3}}}}}",
            self.w,
            self.h,
            self.scale,
            self.skipped,
            Self::pct(&self.dt_ms, 0.50),
            Self::pct(&self.dt_ms, 0.95),
            Self::pct(&self.total_us, 0.50) / 1000.0,
            Self::pct(&self.total_us, 0.95) / 1000.0,
            Self::pct(&self.total_us, 1.0) / 1000.0,
            Self::pct(&self.pre_us, 0.50) / 1000.0,
            Self::pct(&self.app_us, 0.50) / 1000.0,
            Self::pct(&self.app_us, 0.95) / 1000.0,
            Self::pct(&self.hash_us, 0.50) / 1000.0,
            Self::pct(&self.copy_us, 0.50) / 1000.0,
            Self::pct(&self.commit_us, 0.50) / 1000.0,
            Self::pct(&self.post_us, 0.50) / 1000.0,
        );
    }
}

thread_local! {
    static FRAME_PROF: RefCell<FrameProf> = RefCell::new(FrameProf::default());
}

struct SurfacePool {
    slots: Vec<SurfaceSlot>,
    last: Id,
    last_layer_props: Option<(Id, u64, Id, bool)>,
}

impl SurfacePool {
    fn new() -> Self {
        Self {
            slots: Vec::with_capacity(3),
            last: std::ptr::null_mut(),
            last_layer_props: None,
        }
    }

    fn invalidate(&mut self) {
        self.last_layer_props = None;
    }

    fn bucket(n: usize) -> usize {
        ((n.max(1) + 255) & !255).max(256)
    }

    fn make(w: usize, h: usize) -> Id {
        let bw = Self::bucket(w);
        let bh = Self::bucket(h);
        // 64-byte row alignment matches Apple Silicon GPU tile/cache lines.
        let Some(row_bytes) = bw.checked_mul(4).and_then(|v| v.checked_add(63)) else {
            return std::ptr::null_mut();
        };
        let stride = row_bytes & !63;
        let Some(alloc) = stride.checked_mul(bh) else {
            return std::ptr::null_mut();
        };
        let num = |v: i64| msg!(Id; class("NSNumber"), "numberWithLongLong:", v => i64);
        let d = msg!(Id; class("NSMutableDictionary"), "dictionary");
        unsafe {
            msg!((); d, "setObject:forKey:", num(bw as i64) => Id, kIOSurfaceWidth => Id);
            msg!((); d, "setObject:forKey:", num(bh as i64) => Id, kIOSurfaceHeight => Id);
            msg!((); d, "setObject:forKey:", num(4) => Id, kIOSurfaceBytesPerElement => Id);
            msg!((); d, "setObject:forKey:", num(stride as i64) => Id, kIOSurfaceBytesPerRow => Id);
            msg!((); d, "setObject:forKey:", num(alloc as i64) => Id, kIOSurfaceAllocSize => Id);
            // 'BGRA' = 0x42475241, premultiplied 32-bit little-endian matching Canvas::px.
            msg!((); d, "setObject:forKey:", num(0x4247_5241) => Id, kIOSurfacePixelFormat => Id);
            let surf = IOSurfaceCreate(d);
            if !surf.is_null() {
                IOSurfaceSetValue(surf, kIOSurfaceColorSpace, kCGColorSpaceSRGB);
            }
            surf
        }
    }

    fn acquire(&mut self, w: usize, h: usize) -> Id {
        let fits = |s: &SurfaceSlot| s.w >= w && s.h >= h && s.w <= w + 768 && s.h <= h + 768;
        if let Some(s) = self.slots.iter().find(|s| s.surf != self.last && fits(s) && unsafe { !IOSurfaceIsInUse(s.surf) }) {
            return s.surf;
        }
        let surf = Self::make(w, h);
        if !surf.is_null() {
            let entry = SurfaceSlot { surf, w: Self::bucket(w), h: Self::bucket(h) };
            if self.slots.len() < 3 {
                self.slots.push(entry);
                return surf;
            }
            // Replace an idle non-front slot (never release `self.last`, which WindowServer holds).
            if let Some(idx) = self
                .slots
                .iter()
                .position(|s| s.surf != self.last && unsafe { !IOSurfaceIsInUse(s.surf) })
                .or_else(|| self.slots.iter().position(|s| s.surf != self.last))
            {
                let old = self.slots[idx].surf;
                if !old.is_null() {
                    unsafe { CFRelease(old) };
                }
                self.slots[idx] = entry;
                return surf;
            }
            self.slots.push(entry);
            return surf;
        }
        // Allocation failed: only fall back to an existing slot large enough to avoid OOB writes.
        self.slots
            .iter()
            .find(|s| s.surf != self.last && s.w >= w && s.h >= h)
            .or_else(|| self.slots.iter().find(|s| s.w >= w && s.h >= h))
            .map_or(std::ptr::null_mut(), |s| s.surf)
    }

    /// Acquire a free `IOSurface` and lock it for direct CPU rasterisation, returning
    /// `(surface, base_u32_ptr, stride_in_u32_pixels)`. Caller MUST unlock before `commit_surface`.
    fn lock_direct(&mut self, w: usize, h: usize) -> Option<(Id, *mut u32, usize)> {
        if w == 0 || h == 0 {
            return None;
        }
        let surf = self.acquire(w, h);
        if surf.is_null() {
            return None;
        }
        unsafe {
            if IOSurfaceLock(surf, 0, std::ptr::null_mut()) != 0 {
                return None;
            }
            let base = IOSurfaceGetBaseAddress(surf);
            let dst_stride = IOSurfaceGetBytesPerRow(surf);
            let dst_h = IOSurfaceGetHeight(surf);
            let min_stride = w.checked_mul(4)?;
            if base.is_null() || !(base as usize).is_multiple_of(4) || !dst_stride.is_multiple_of(4) || dst_stride < min_stride || dst_h < h {
                IOSurfaceUnlock(surf, 0, std::ptr::null_mut());
                return None;
            }
            Some((surf, base as *mut u32, dst_stride / 4))
        }
    }

    /// Attach an already-rendered & unlocked `IOSurface` directly to `layer` with implicit
    /// animations disabled and top-left 1:1 placement (zero CPU copy, zero pixel hash).
    fn commit_surface(&mut self, layer: Id, surf: Id, scale: f64, opaque: bool) -> PresentTiming {
        let mut timing = PresentTiming { hash_us: 0.0, copy_us: 0.0, commit_us: 0.0, skipped: false };
        if layer.is_null() || surf.is_null() {
            return timing;
        }
        let prof = frame_profiling();
        let t_commit = prof.then(std::time::Instant::now);
        let flipped = msg!(bool; layer, "contentsAreFlipped");
        let gravity = unsafe { if flipped { kCAGravityBottomLeft } else { kCAGravityTopLeft } };
        let layer_props = (layer, scale.to_bits(), gravity, opaque);
        let props_changed = self.last_layer_props != Some(layer_props);
        msg!((); class("CATransaction"), "begin");
        msg!((); class("CATransaction"), "setDisableActions:", true => bool);
        if props_changed {
            msg!((); layer, "setContentsScale:", scale => f64);
            msg!((); layer, "setContentsGravity:", gravity => Id);
            msg!((); layer, "setMasksToBounds:", true => bool);
            msg!((); layer, "setNeedsDisplayOnBoundsChange:", true => bool);
            msg!((); layer, "setOpaque:", opaque => bool);
            self.last_layer_props = Some(layer_props);
        }
        if surf == self.last {
            msg!((); layer, "setContents:", std::ptr::null_mut::<c_void>() => Id);
        }
        msg!((); layer, "setContents:", surf => Id);
        msg!((); class("CATransaction"), "commit");
        if let Some(t) = t_commit {
            timing.commit_us = t.elapsed().as_secs_f64() * 1e6;
        }
        self.last = surf;
        timing
    }

    /// Fallback copy-present path if `lock_direct` ever fails (never used on healthy frames).
    fn present_fallback(&mut self, layer: Id, px: &[u32], w: usize, h: usize, scale: f64, opaque: bool) -> PresentTiming {
        let mut timing = PresentTiming { hash_us: 0.0, copy_us: 0.0, commit_us: 0.0, skipped: false };
        let Some(total) = w.checked_mul(h) else { return timing };
        if layer.is_null() || w == 0 || h == 0 || px.len() < total {
            return timing;
        }
        let prof = frame_profiling();
        let t_copy = prof.then(std::time::Instant::now);
        let Some((surf, base, stride_px)) = self.lock_direct(w, h) else {
            return timing;
        };
        unsafe {
            let src = px.as_ptr();
            if stride_px == w {
                std::ptr::copy_nonoverlapping(src, base, total);
            } else {
                for y in 0..h {
                    std::ptr::copy_nonoverlapping(src.add(y * w), base.add(y * stride_px), w);
                }
            }
            IOSurfaceUnlock(surf, 0, std::ptr::null_mut());
        }
        if let Some(t) = t_copy {
            timing.copy_us = t.elapsed().as_secs_f64() * 1e6;
        }
        let c = self.commit_surface(layer, surf, scale, opaque);
        timing.commit_us = c.commit_us;
        timing
    }

    /// Release oversized surfaces after a large shrink finishes.
    fn trim(&mut self, w: usize, h: usize) {
        self.invalidate();
        let last = self.last;
        self.slots.retain(|s| {
            let keep = s.surf == last || (s.w <= w + 768 && s.h <= h + 768);
            if !keep && !s.surf.is_null() {
                unsafe { CFRelease(s.surf) };
            }
            keep
        });
    }
}

impl Drop for SurfacePool {
    fn drop(&mut self) {
        for s in self.slots.drain(..) {
            if !s.surf.is_null() {
                unsafe { CFRelease(s.surf) };
            }
        }
    }
}

struct Platform {
    app: Box<dyn App>,
    canvas: Canvas,
    text: Text,
    state: UiState,
    input: Input,
    window: Id,
    view: Id,
    /// Retained unified `NSToolbar`: detached while entering native Full Screen so macOS does not
    /// peel the top 66 pt off into `NSToolbarFullScreenWindow`, and restored on exit.
    toolbar: Id,
    /// Retained `CADisplayLink` or `NSTimer` driving animations / background polling.
    ticker: Id,
    ticker_is_link: bool,
    ticker_paused: bool,
    /// One-shot `NSTimer` scheduled for `UiState::next_wake` so idle caret/toast waits use 0% CPU.
    wake_timer: Id,
    surfaces: SurfacePool,
    started: std::time::Instant,
    title: String,
    last_bg: Option<[u8; 3]>,
    last_cursor: Option<&'static str>,
    last_presented: (usize, usize),
    last_render: Option<std::time::Instant>,
    dirty: bool,
}

impl Drop for Platform {
    fn drop(&mut self) {
        if !self.wake_timer.is_null() {
            msg!((); self.wake_timer, "invalidate");
            msg!((); self.wake_timer, "release");
            self.wake_timer = std::ptr::null_mut();
        }
        if !self.ticker.is_null() {
            msg!((); self.ticker, "invalidate");
            msg!((); self.ticker, "release");
            self.ticker = std::ptr::null_mut();
        }
        if !self.toolbar.is_null() {
            msg!((); self.toolbar, "release");
            self.toolbar = std::ptr::null_mut();
        }
    }
}

thread_local! {
    static PLATFORM: RefCell<Option<Platform>> = const { RefCell::new(None) };
    static REQUESTS: RefCell<Vec<Request>> = const { RefCell::new(Vec::new()) };
    /// Non-draggable `NSControl` subviews placed over interactive topbar controls (and any excess
    /// unified toolbar band below our drawn topbar) so WindowServer builds a crisp native drag
    /// region across the empty titlebar while interactive buttons remain directly clickable.
    static CARVEOUTS: RefCell<(Id, Vec<Id>, Vec<crate::canvas::Rect>)> = const { RefCell::new((std::ptr::null_mut(), Vec::new(), Vec::new())) };
    /// Desired carveout rects queued during `render_frame` and applied outside `updateLayer`.
    static PENDING_CARVEOUTS: RefCell<Option<Vec<crate::canvas::Rect>>> = const { RefCell::new(None) };
    /// Active empty-titlebar drag region `(bounds, excluded_rects)` in flipped view coordinates,
    /// consulted by `hitTest:` on both `ModelDiveView` and `ModelDiveContainer` so clicks in the
    /// empty titlebar pass straight through to `NSThemeFrame` (enabling macOS top-edge drag-to-Fill
    /// and Window Tiling).
    static ACTIVE_TITLEBAR: RefCell<Option<(crate::canvas::Rect, Vec<crate::canvas::Rect>)>> = const { RefCell::new(None) };
    /// Re-entrancy guard while a modal NSOpenPanel / NSSavePanel is open.
    static IN_MODAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Re-entrancy guard while `render_frame` is executing (prevents recursive renders from synthetic events).
    static IN_RENDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Cached system dark-mode state `(is_dark, last_checked)` so `render_frame` avoids ObjC/NSString allocs every frame.
    static DARK_CACHE: std::cell::Cell<Option<(bool, std::time::Instant)>> = const { std::cell::Cell::new(None) };
    /// Cached OS accessibility display preferences `(high_contrast, reduced_motion, last_checked)`.
    static A11Y_PREFS_CACHE: std::cell::Cell<Option<(bool, bool, std::time::Instant)>> = const { std::cell::Cell::new(None) };
    /// IME composition state for `NSTextInputClient` (dead keys, CJK/Arabic/accent composition).
    static IME_MARKED: RefCell<String> = const { RefCell::new(String::new()) };
    static IME_HANDLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tracks interactive titlebar drags for bulletproof macOS top-edge expand-to-Fill & pull-down restore.
    static MOVE_STATE: RefCell<MoveState> = const { RefCell::new(MoveState::new()) };
}

struct MoveState {
    dragging: bool,
    start_frame: Option<NsRect>,
    was_filled: bool,
    restore_frame: Option<NsRect>,
    hit_top_edge: bool,
    suppress_until: Option<std::time::Instant>,
}

impl MoveState {
    const fn new() -> Self {
        Self {
            dragging: false,
            start_frame: None,
            was_filled: false,
            restore_frame: None,
            hit_top_edge: false,
            suppress_until: None,
        }
    }
}

static GESTURES_ALIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn in_titlebar_drag_zone(x: f32, y: f32) -> bool {
    ACTIVE_TITLEBAR.with(|tb| {
        let Ok(tb) = tb.try_borrow() else { return false };
        let Some((bounds, exclude)) = tb.as_ref() else { return false };
        bounds.contains(x, y) && !exclude.iter().any(|r| r.contains(x, y))
    })
}

fn schedule_wake(view: Id, secs: f64) {
    let secs = secs.clamp(0.05, 10.0);
    let old = with(|p| {
        let prev = p.wake_timer;
        p.wake_timer = std::ptr::null_mut();
        prev
    })
    .unwrap_or(std::ptr::null_mut());
    if !old.is_null() {
        msg!((); old, "invalidate");
        msg!((); old, "release");
    }
    let timer = msg!(Id; class("NSTimer"), "timerWithTimeInterval:target:selector:userInfo:repeats:",
        secs => f64, view => Id, sel("wakeTimer:") => Sel, std::ptr::null_mut::<c_void>() => Id, false => bool);
    if !timer.is_null() {
        let run_loop = msg!(Id; class("NSRunLoop"), "mainRunLoop");
        let common = unsafe { kCFRunLoopCommonModes };
        msg!((); run_loop, "addTimer:forMode:", timer => Id, common => Id);
        msg!(Id; timer, "retain");
        with(|p| p.wake_timer = timer);
    }
}

extern "C" fn wake_timer_fired(this: Id, _: Sel, _timer: Id) {
    let _pool = Pool::new();
    let old = with(|p| {
        p.dirty = true;
        let prev = p.wake_timer;
        p.wake_timer = std::ptr::null_mut();
        prev
    })
    .unwrap_or(std::ptr::null_mut());
    if !old.is_null() {
        msg!((); old, "release");
    }
    redraw(this);
    msg!((); this, "displayIfNeeded");
}

enum Request {
    Open { files: bool, folders: bool },
    Save(String),
}

fn wake_ticker() {
    let ticker = with(|p| {
        if p.ticker_paused && !p.ticker.is_null() {
            p.ticker_paused = false;
            Some((p.ticker, p.ticker_is_link))
        } else {
            None
        }
    })
    .flatten();
    if let Some((ticker, is_link)) = ticker {
        if is_link {
            msg!((); ticker, "setPaused:", false => bool);
        } else {
            let soon = msg!(Id; class("NSDate"), "dateWithTimeIntervalSinceNow:", 1.0f64 / 60.0 => f64);
            msg!((); ticker, "setFireDate:", soon => Id);
        }
    }
}

fn pause_ticker_if_idle() {
    let ticker = with(|p| {
        if !p.ticker_paused && !p.ticker.is_null() {
            p.ticker_paused = true;
            Some((p.ticker, p.ticker_is_link))
        } else {
            None
        }
    })
    .flatten();
    if let Some((ticker, is_link)) = ticker {
        if is_link {
            msg!((); ticker, "setPaused:", true => bool);
        } else {
            let far = msg!(Id; class("NSDate"), "distantFuture");
            msg!((); ticker, "setFireDate:", far => Id);
        }
    }
}

/// Ask for a file or folder; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open(folders: bool) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Open { files: true, folders }));
    wake_ticker();
}

/// Ask for a folder only; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open_dir() {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Open { files: false, folders: true }));
    wake_ticker();
}

/// Ask where to save; the chosen path arrives prefixed with "save:" in `Input::dropped`.
pub fn request_save(name: &str) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Save(name.to_string())));
    wake_ticker();
}

fn with<R>(f: impl FnOnce(&mut Platform) -> R) -> Option<R> {
    PLATFORM.with(|p| p.try_borrow_mut().ok().and_then(|mut p| p.as_mut().map(f)))
}

fn location(view: Id, event: Id) -> (f32, f32) {
    let p = msg!(Point; event, "locationInWindow");
    let q = msg!(Point; view, "convertPoint:fromView:", p => Point, std::ptr::null_mut::<c_void>() => Id);
    (q.x as f32, q.y as f32)
}

fn modifiers(p: &mut Platform, event: Id) {
    let flags = msg!(usize; event, "modifierFlags");
    p.input.shift = flags & (1 << 17) != 0;
    p.input.option = flags & (1 << 19) != 0;
    p.input.command = flags & (1 << 20) != 0;
}

fn redraw(view: Id) {
    wake_ticker();
    if !view.is_null() {
        msg!((); view, "setNeedsDisplay:", true => bool);
    }
}

/// Render immediately on discrete user actions (clicks, keys, IME) without waiting for AppKit's
/// next `setNeedsDisplay:` pass or colliding with `CADisplayLink` for a double-render.
fn flush_input(view: Id) {
    if !with(|p| p.dirty).unwrap_or(false) {
        return;
    }
    if view.is_null() || IN_RENDER.with(|r| r.get()) || IN_MODAL.with(|m| m.get()) {
        wake_ticker();
        return;
    }
    let window = msg!(Id; view, "window");
    if !window.is_null() && msg!(bool; window, "isVisible") {
        render_frame(view, true);
    } else {
        redraw(view);
    }
}

/// Coalesce high-rate continuous events (mouse motion, scroll, pinch) onto `CADisplayLink` at
/// native 120 Hz. When waking from idle (`ticker_paused`), render the very first frame right away
/// so cold-start trackpad scroll / hover latency is < 2 ms instead of waiting 1–2 vsyncs.
fn schedule_vsync(view: Id) {
    let (has_link, cold_start) = with(|p| {
        let link = p.ticker_is_link && !p.ticker.is_null();
        let cold = p.ticker_paused
            && p.last_render
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(6));
        (link, cold)
    })
    .unwrap_or((false, false));
    if has_link {
        wake_ticker();
        if cold_start && !view.is_null() && !IN_RENDER.with(|r| r.get()) && !IN_MODAL.with(|m| m.get()) {
            let window = msg!(Id; view, "window");
            if !window.is_null() && msg!(bool; window, "isVisible") {
                render_frame(view, true);
            }
        }
    } else {
        redraw(view);
    }
}

extern "C" fn titlebar_btn_mouse_down(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        let win = msg!(Id; parent, "window");
        if !win.is_null() {
            msg!(bool; win, "makeFirstResponder:", parent => Id);
        }
        msg!((); parent, "mouseDown:", event => Id);
    }
}

extern "C" fn titlebar_btn_mouse_up(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        msg!((); parent, "mouseUp:", event => Id);
    }
}

extern "C" fn titlebar_btn_mouse_dragged(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        msg!((); parent, "mouseDragged:", event => Id);
    }
}

extern "C" fn titlebar_btn_right_down(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        msg!((); parent, "rightMouseDown:", event => Id);
    }
}

extern "C" fn titlebar_btn_scroll(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        msg!((); parent, "scrollWheel:", event => Id);
    }
}

extern "C" fn titlebar_btn_magnify(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let parent = msg!(Id; this, "superview");
    if !parent.is_null() {
        msg!((); parent, "magnifyWithEvent:", event => Id);
    }
}

extern "C" fn noop_draw_rect(_this: Id, _: Sel, _dirty: NsRect) {}

/// Pass empty-titlebar clicks through `ModelDiveView` so `NSThemeFrame` owns the native
/// WindowServer drag / top-edge Fill / Window Tiling / double-click zoom gesture.
extern "C" fn view_hit_test(this: Id, _: Sel, point: Point) -> Id {
    let sup_view = msg!(Id; this, "superview");
    let local = msg!(Point; this, "convertPoint:fromView:", point => Point, sup_view => Id);
    if in_titlebar_drag_zone(local.x as f32, local.y as f32) {
        return std::ptr::null_mut();
    }
    let sup = ObjcSuper { receiver: this, super_class: class("NSView") };
    #[allow(clippy::missing_transmute_annotations)]
    let f: unsafe extern "C" fn(*const ObjcSuper, Sel, Point) -> Id = unsafe { std::mem::transmute(objc_msgSendSuper as *const c_void) };
    unsafe { f(&sup, sel("hitTest:"), point) }
}

/// Pass empty-titlebar clicks through `ModelDiveContainer` (non-flipped `window.contentView`)
/// directly to `NSThemeFrame`.
extern "C" fn container_hit_test(this: Id, _: Sel, point: Point) -> Id {
    let sup_view = msg!(Id; this, "superview");
    let local = msg!(Point; this, "convertPoint:fromView:", point => Point, sup_view => Id);
    let bounds = msg_rect!(this, "bounds");
    let flipped_y = (bounds.size.h - local.y) as f32;
    if in_titlebar_drag_zone(local.x as f32, flipped_y) {
        return std::ptr::null_mut();
    }
    let sup = ObjcSuper { receiver: this, super_class: class("NSView") };
    #[allow(clippy::missing_transmute_annotations)]
    let f: unsafe extern "C" fn(*const ObjcSuper, Sel, Point) -> Id = unsafe { std::mem::transmute(objc_msgSendSuper as *const c_void) };
    unsafe { f(&sup, sel("hitTest:"), point) }
}

extern "C" fn sync_carveouts_deferred(this: Id, _: Sel, _: Id) {
    let _pool = Pool::new();
    let desired = PENDING_CARVEOUTS.with(|p| p.borrow_mut().take());
    if let Some(rects) = desired {
        sync_titlebar_carveouts(this, rects);
    }
}

fn sync_titlebar_carveouts(view: Id, desired: Vec<crate::canvas::Rect>) {
    CARVEOUTS.with(|c| {
        let Ok(mut c) = c.try_borrow_mut() else { return };
        if c.0.is_null() || c.2 == desired {
            return;
        }
        // Remove previous NSControl carveout subviews cleanly so AppKit immediately refreshes
        // WindowServer's CGS titlebar drag region via `viewDidMoveToWindow`.
        for sub in c.1.drain(..) {
            if !sub.is_null() {
                msg!((); sub, "removeFromSuperview");
            }
        }
        let cls = c.0;
        for r in &desired {
            let frame = NsRect {
                origin: Point { x: r.x as f64, y: r.y as f64 },
                size: Size { w: r.w as f64, h: r.h as f64 },
            };
            let sub = msg!(Id; msg!(Id; cls, "alloc"), "initWithFrame:", frame => NsRect);
            msg!((); view, "addSubview:", sub => Id);
            msg!((); sub, "release");
            c.1.push(sub);
        }
        c.2 = desired;
    });
}

extern "C" fn mouse_down(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let pos = location(this, event);
    let clicks = msg!(isize; event, "clickCount");
    // Belt-and-suspenders fallback: if an empty-titlebar click ever reaches `ModelDiveView`,
    // hand it straight to AppKit's native window drag (enabling macOS top-edge Fill / Tiling).
    if clicks == 1 && in_titlebar_drag_zone(pos.0, pos.1) {
        let win = msg!(Id; this, "window");
        if !win.is_null() {
            msg!((); win, "performWindowDragWithEvent:", event => Id);
            return;
        }
    }
    with(|p| {
        p.input.event_time = msg!(f64; event, "timestamp");
        p.input.mouse = pos;
        p.input.down = true;
        p.input.pressed = true;
        p.input.double = clicks >= 2;
        modifiers(p, event);
        p.dirty = true;
    });
    flush_input(this);
}

extern "C" fn mouse_up(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    with(|p| {
        p.input.mouse = location(this, event);
        p.input.down = false;
        p.input.released = true;
        p.dirty = true;
    });
    flush_input(this);
}

extern "C" fn mouse_moved(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let pos = location(this, event);
    let moved = with(|p| {
        let (ox, oy) = p.input.mouse;
        if (pos.0 - ox).abs() < 0.01 && (pos.1 - oy).abs() < 0.01 {
            return false;
        }
        p.input.mouse = pos;
        p.dirty = true;
        true
    })
    .unwrap_or(false);
    if moved {
        schedule_vsync(this);
    }
}

extern "C" fn right_down(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    with(|p| {
        p.input.mouse = location(this, event);
        p.input.right = true;
        p.dirty = true;
    });
    flush_input(this);
}

extern "C" fn scroll_wheel(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    with(|p| {
        let precise = msg!(bool; event, "hasPreciseScrollingDeltas");
        let k = if precise { 1.0 } else { 16.0 };
        p.input.scroll.0 += msg!(f64; event, "scrollingDeltaX") as f32 * k;
        p.input.scroll.1 += msg!(f64; event, "scrollingDeltaY") as f32 * k;
        p.input.scroll_precise = precise;
        p.input.mouse = location(this, event);
        p.dirty = true;
    });
    schedule_vsync(this);
}

extern "C" fn magnify(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    with(|p| {
        p.input.zoom += msg!(f64; event, "magnification") as f32;
        p.input.mouse = location(this, event);
        p.dirty = true;
    });
    schedule_vsync(this);
}

fn ime_string(obj: Id) -> String {
    if obj.is_null() {
        return String::new();
    }
    if msg!(bool; obj, "isKindOfClass:", class("NSAttributedString") => Id) {
        rust_string(msg!(Id; obj, "string"))
    } else {
        rust_string(obj)
    }
}

extern "C" fn ime_insert_text(this: Id, _: Sel, string: Id, _replacement: NsRange) {
    let _pool = Pool::new();
    let text = ime_string(string);
    IME_MARKED.with(|m| m.borrow_mut().clear());
    IME_HANDLED.with(|h| h.set(true));
    with(|p| {
        for c in text.chars() {
            if c >= ' ' && c != '\u{7f}' && !('\u{F700}'..='\u{F8FF}').contains(&c) {
                p.input.text.push(c);
            }
        }
        p.dirty = true;
    });
    flush_input(this);
}

extern "C" fn ime_set_marked_text(this: Id, _: Sel, string: Id, _selected: NsRange, _replacement: NsRange) {
    let _pool = Pool::new();
    let text = ime_string(string);
    IME_MARKED.with(|m| *m.borrow_mut() = text);
    IME_HANDLED.with(|h| h.set(true));
    with(|p| p.dirty = true);
    flush_input(this);
}

extern "C" fn ime_unmark_text(this: Id, _: Sel) {
    let _pool = Pool::new();
    IME_MARKED.with(|m| m.borrow_mut().clear());
    with(|p| p.dirty = true);
    redraw(this);
}

extern "C" fn ime_has_marked_text(_this: Id, _: Sel) -> bool {
    IME_MARKED.with(|m| !m.borrow().is_empty())
}

extern "C" fn ime_marked_range(_this: Id, _: Sel) -> NsRange {
    IME_MARKED.with(|m| {
        let s = m.borrow();
        if s.is_empty() {
            NsRange { location: usize::MAX, length: 0 }
        } else {
            NsRange { location: 0, length: s.encode_utf16().count() }
        }
    })
}

extern "C" fn ime_selected_range(_this: Id, _: Sel) -> NsRange {
    let marked_len = IME_MARKED.with(|m| m.borrow().encode_utf16().count());
    if marked_len > 0 {
        return NsRange { location: marked_len, length: 0 };
    }
    // Report the focused text field's real UTF-16 caret/selection range from AX_TEXT so macOS
    // CJK reconversion and dictation have accurate surrounding context.
    let focused = AX_LAST.with(|l| l.try_borrow().ok().and_then(|g| g.1));
    if let Some(fid) = focused {
        if let Some(range) = AX_TEXT.with(|t| {
            t.try_borrow().ok().and_then(|m| {
                let (text, caret, sel) = m.get(&fid)?;
                let utf16_of = |byte_idx: usize| -> usize {
                    let b = byte_idx.min(text.len());
                    text.get(..b).map_or(0, |s| s.encode_utf16().count())
                };
                if let Some((a, b)) = *sel {
                    let lo = utf16_of(a.min(b));
                    let hi = utf16_of(a.max(b));
                    Some(NsRange { location: lo, length: hi.saturating_sub(lo) })
                } else {
                    (*caret).map(|c| NsRange { location: utf16_of(c), length: 0 })
                }
            })
        }) {
            return range;
        }
    }
    NsRange { location: 0, length: 0 }
}

extern "C" fn ime_valid_attributes(_this: Id, _: Sel) -> Id {
    msg!(Id; class("NSArray"), "array")
}

extern "C" fn ime_attributed_substring(_this: Id, _: Sel, _range: NsRange, actual: *mut NsRange) -> Id {
    if !actual.is_null() {
        unsafe { *actual = NsRange { location: usize::MAX, length: 0 } };
    }
    std::ptr::null_mut()
}

extern "C" fn ime_character_index(_this: Id, _: Sel, _point: Point) -> usize {
    0
}

extern "C" fn ime_first_rect(this: Id, _: Sel, range: NsRange, actual: *mut NsRange) -> NsRect {
    let _pool = Pool::new();
    if !actual.is_null() {
        unsafe { *actual = range };
    }
    let rect = with(|p| {
        p.state.focus_rect.or_else(|| {
            p.state
                .focus
                .and_then(|f| p.state.a11y_tree.iter().find(|n| n.id == f).map(|n| n.rect))
        })
    })
    .flatten();
    if let Some(r) = rect {
        return screen_rect(this, r);
    }
    let bounds = msg_rect!(this, "bounds");
    screen_rect(this, crate::canvas::Rect::new(bounds.size.w as f32 * 0.5, bounds.size.h as f32 * 0.5, 1.0, 20.0))
}

extern "C" fn ime_do_command(this: Id, _: Sel, cmd: Sel) {
    let _pool = Pool::new();
    let key = if cmd == sel("cancelOperation:") {
        Some(Key::Escape)
    } else if cmd == sel("deleteBackward:") {
        Some(Key::Backspace)
    } else if cmd == sel("insertNewline:") {
        Some(Key::Enter)
    } else {
        None
    };
    if let Some(k) = key {
        IME_MARKED.with(|m| m.borrow_mut().clear());
        with(|p| {
            p.input.keys.push(k);
            p.dirty = true;
        });
        redraw(this);
    }
}

/// Physical macOS ANSI keycode -> ASCII shortcut key for non-Latin keyboard layouts when Cmd is held.
fn ansi_keycode_char(code: u16) -> Option<char> {
    Some(match code {
        0 => 'a',
        11 => 'b',
        8 => 'c',
        2 => 'd',
        14 => 'e',
        3 => 'f',
        5 => 'g',
        4 => 'h',
        34 => 'i',
        38 => 'j',
        40 => 'k',
        37 => 'l',
        46 => 'm',
        45 => 'n',
        31 => 'o',
        35 => 'p',
        12 => 'q',
        15 => 'r',
        1 => 's',
        17 => 't',
        32 => 'u',
        9 => 'v',
        13 => 'w',
        7 => 'x',
        16 => 'y',
        6 => 'z',
        29 => '0',
        18 => '1',
        19 => '2',
        20 => '3',
        21 => '4',
        23 => '5',
        22 => '6',
        26 => '7',
        28 => '8',
        25 => '9',
        24 => '=',
        27 => '-',
        33 => '[',
        30 => ']',
        42 => '\\',
        41 => ';',
        39 => '\'',
        43 => ',',
        47 => '.',
        44 => '/',
        50 => '`',
        _ => return None,
    })
}

extern "C" fn key_down(this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    let code = msg!(u16; event, "keyCode");
    let chars = rust_string(msg!(Id; event, "characters"));
    let raw_chars = rust_string(msg!(Id; event, "charactersIgnoringModifiers"));
    let flags = msg!(usize; event, "modifierFlags");
    let ctrl = flags & (1 << 18) != 0;
    let cmd = flags & (1 << 20) != 0;
    let func = flags & (1 << 23) != 0;
    let has_marked = IME_MARKED.with(|m| !m.borrow().is_empty());
    if has_marked && !cmd && !ctrl {
        let events = msg!(Id; class("NSArray"), "arrayWithObject:", event => Id);
        msg!((); this, "interpretKeyEvents:", events => Id);
        redraw(this);
        return;
    }
    let key = match code {
        36 | 76 => Some(Key::Enter),
        51 => Some(Key::Backspace),
        117 => Some(Key::Delete),
        123 => Some(Key::Left),
        124 => Some(Key::Right),
        125 => Some(Key::Down),
        126 => Some(Key::Up),
        115 => Some(Key::Home),
        119 => Some(Key::End),
        48 => Some(Key::Tab),
        53 => Some(Key::Escape),
        116 => Some(Key::PageUp),
        121 => Some(Key::PageDown),
        _ => None,
    };
    if let Some(k) = key {
        with(|p| {
            modifiers(p, event);
            p.input.keys.push(k);
            p.dirty = true;
        });
        flush_input(this);
        return;
    }
    if cmd {
        let shift = flags & (1 << 17) != 0;
        let mut cmd_chars: Vec<char> = raw_chars
            .chars()
            .filter(|&c| c.is_ascii_graphic())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        // Non-Latin keyboard layouts (Arabic, Russian, Hebrew, Thai, Greek, etc.): map physical ANSI keycode.
        if cmd_chars.is_empty() {
            if let Some(c) = ansi_keycode_char(code) {
                cmd_chars.push(c);
            } else {
                cmd_chars.extend(
                    raw_chars
                        .chars()
                        .filter(|&c| !('\u{F700}'..='\u{F8FF}').contains(&c))
                        .map(|c| c.to_ascii_lowercase()),
                );
            }
        }
        let pasted = (cmd_chars.len() == 1 && cmd_chars[0] == 'v' && !shift).then(paste);
        with(|p| {
            modifiers(p, event);
            for ch in cmd_chars {
                p.input.shortcuts.push((ch, shift));
            }
            if let Some(s) = pasted {
                p.input.paste = Some(s);
            }
            p.dirty = true;
        });
        flush_input(this);
        return;
    }
    if !ctrl && !func {
        with(|p| modifiers(p, event));
        IME_HANDLED.with(|h| h.set(false));
        let events = msg!(Id; class("NSArray"), "arrayWithObject:", event => Id);
        msg!((); this, "interpretKeyEvents:", events => Id);
        // Synthetic test NSEvents (e.g. MODELDIVE_GESTURES `type`) may bypass NSTextInputContext.
        let handled = IME_HANDLED.with(|h| h.get()) || IME_MARKED.with(|m| !m.borrow().is_empty());
        if !handled && !chars.is_empty() {
            with(|p| {
                for c in chars.chars() {
                    if c >= ' ' && c != '\u{7f}' && !('\u{F700}'..='\u{F8FF}').contains(&c) {
                        p.input.text.push(c);
                    }
                }
                p.dirty = true;
            });
        }
        flush_input(this);
    }
}

extern "C" fn flags_changed(_this: Id, _: Sel, event: Id) {
    let _pool = Pool::new();
    with(|p| modifiers(p, event));
}

/// Command-key presses arrive here first; take the ones the app handles so AppKit does not beep.
extern "C" fn key_equivalent(this: Id, s: Sel, event: Id) -> bool {
    let _pool = Pool::new();
    let flags = msg!(usize; event, "modifierFlags");
    if flags & (1 << 20) == 0 {
        return false;
    }
    let ctrl = flags & (1 << 18) != 0;
    let opt = flags & (1 << 19) != 0;
    let code = msg!(u16; event, "keyCode");
    let chars = rust_string(msg!(Id; event, "charactersIgnoringModifiers")).to_ascii_lowercase();
    // Let system App/Window shortcuts (Cmd+Q/W/M/H and Cmd+` window cycling; plus physical ANSI
    // keyCode fallback for non-Latin layouts so Dvorak/Colemak/AZERTY ASCII layouts keep their
    // logical characters) reach the menu bar / AppKit.
    let non_ascii = chars.is_empty() || !chars.is_ascii();
    if ctrl || opt || matches!(chars.as_str(), "q" | "w" | "m" | "h" | "`" | "~") || (non_ascii && matches!(code, 12 | 13 | 46 | 4 | 50)) {
        return false;
    }
    key_down(this, s, event);
    true
}

fn clear_transient_input(view: Id) {
    IME_MARKED.with(|m| m.borrow_mut().clear());
    with(|p| {
        p.input.mouse = (-1e4, -1e4);
        p.input.command = false;
        p.input.shift = false;
        p.input.option = false;
        p.input.down = false;
        p.last_cursor = None;
        p.dirty = true;
    });
    redraw(view);
}

extern "C" fn window_did_resign_key(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    clear_transient_input(this);
}

extern "C" fn app_did_resign_active(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    clear_transient_input(this);
}

extern "C" fn view_did_change_backing_properties(this: Id, _: Sel) {
    let _pool = Pool::new();
    let mut sup = ObjcSuper { receiver: this, super_class: class("NSView") };
    unsafe {
        let f: unsafe extern "C" fn(*mut ObjcSuper, Sel) = std::mem::transmute(objc_msgSendSuper as *const c_void);
        f(&mut sup, sel("viewDidChangeBackingProperties"));
    }
    let bounds = msg_rect!(this, "bounds");
    let window = msg!(Id; this, "window");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let (w, h) = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    with(|p| {
        p.surfaces.trim(w, h);
        p.last_presented = (0, 0);
        p.dirty = true;
    });
    redraw(this);
}

extern "C" fn view_did_change_effective_appearance(this: Id, _: Sel) {
    let _pool = Pool::new();
    let mut sup = ObjcSuper { receiver: this, super_class: class("NSView") };
    unsafe {
        let f: unsafe extern "C" fn(*mut ObjcSuper, Sel) = std::mem::transmute(objc_msgSendSuper as *const c_void);
        f(&mut sup, sel("viewDidChangeEffectiveAppearance"));
    }
    DARK_CACHE.with(|c| c.set(None));
    A11Y_PREFS_CACHE.with(|c| c.set(None));
    with(|p| {
        p.last_bg = None;
        p.dirty = true;
    });
    redraw(this);
}

extern "C" fn accessibility_options_changed(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    A11Y_PREFS_CACHE.with(|c| c.set(None));
    with(|p| {
        p.last_bg = None;
        p.dirty = true;
    });
    redraw(this);
}

extern "C" fn window_should_close(_this: Id, _: Sel, _sender: Id) -> bool {
    let _pool = Pool::new();
    with(|p| p.app.should_close()).unwrap_or(true)
}

fn send_cmd_char(view: Id, ch: char, shift: bool) {
    let pasted = (ch == 'v' && !shift).then(paste);
    with(|p| {
        p.input.shortcuts.push((ch, shift));
        if let Some(s) = pasted {
            p.input.paste = Some(s);
        }
        p.dirty = true;
    });
    redraw(view);
}

extern "C" fn menu_open(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'o', false);
}

extern "C" fn menu_import(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'i', true);
}

extern "C" fn menu_export(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'e', true);
}

extern "C" fn menu_fill(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    let window = msg!(Id; this, "window");
    if window.is_null() || (msg!(usize; window, "styleMask") & (1 << 14)) != 0 {
        return;
    }
    let screen = msg!(Id; window, "screen");
    if screen.is_null() {
        MOVE_STATE.with(|m| {
            if let Ok(mut m) = m.try_borrow_mut() {
                m.dragging = false;
                m.hit_top_edge = false;
            }
        });
        return;
    }
    let vis = msg_rect!(screen, "visibleFrame");
    let wf = msg_rect!(window, "frame");
    let already_filled = wf.size.w >= vis.size.w - 40.0 && wf.size.h >= vis.size.h - 40.0;
    let target = MOVE_STATE.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else { return vis };
        m.suppress_until = Some(std::time::Instant::now() + std::time::Duration::from_millis(450));
        if already_filled {
            if let Some(prev) = m.restore_frame.take() {
                return prev;
            }
        } else {
            m.restore_frame = Some(wf);
        }
        vis
    });
    msg!((); window, "setFrame:display:animate:", target => NsRect, true => bool, true => bool);
}

extern "C" fn menu_settings(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, ',', false);
}

extern "C" fn menu_undo(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'z', false);
}

extern "C" fn menu_redo(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'z', true);
}

extern "C" fn menu_cut(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'x', false);
}

extern "C" fn menu_copy(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'c', false);
}

extern "C" fn menu_paste(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'v', false);
}

extern "C" fn menu_select_all(this: Id, _: Sel, _sender: Id) {
    let _pool = Pool::new();
    send_cmd_char(this, 'a', false);
}

extern "C" fn window_will_enter_full_screen(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    // Detach the unified NSToolbar before macOS spawns NSToolbarFullScreenWindow, which would
    // otherwise peel the top 66 pt off the window and clip our custom 52 pt top bar.
    let window = msg!(Id; this, "window");
    if !window.is_null() {
        msg!((); window, "setToolbar:", std::ptr::null_mut::<c_void>() => Id);
    }
    sync_titlebar_carveouts(this, Vec::new());
    with(|p| {
        p.surfaces.invalidate();
        p.last_presented = (0, 0);
        p.last_cursor = None;
        p.dirty = true;
    });
    redraw(this);
}

extern "C" fn window_did_enter_full_screen(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    let bounds = msg_rect!(this, "bounds");
    let window = msg!(Id; this, "window");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let (w, h) = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    CARVEOUTS.with(|c| {
        if let Ok(mut c) = c.try_borrow_mut() {
            c.2.clear();
        }
    });
    with(|p| {
        p.surfaces.trim(w, h);
        p.last_presented = (0, 0);
        p.last_cursor = None;
        p.dirty = true;
    });
    ax_after_frame(this);
    redraw(this);
    msg!((); this, "displayIfNeeded");
}

extern "C" fn window_will_exit_full_screen(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    with(|p| {
        p.surfaces.invalidate();
        p.last_presented = (0, 0);
        p.last_cursor = None;
        p.dirty = true;
    });
    redraw(this);
}

extern "C" fn window_did_exit_full_screen(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    let window = msg!(Id; this, "window");
    let toolbar = with(|p| p.toolbar).unwrap_or(std::ptr::null_mut());
    if !window.is_null() && !toolbar.is_null() {
        msg!((); window, "setToolbar:", toolbar => Id);
        if msg!(bool; window, "respondsToSelector:", sel("setToolbarStyle:") => Sel) {
            msg!((); window, "setToolbarStyle:", 3isize => isize);
        }
        if msg!(bool; window, "respondsToSelector:", sel("setTitlebarSeparatorStyle:") => Sel) {
            msg!((); window, "setTitlebarSeparatorStyle:", 1isize => isize);
        }
    }
    let bounds = msg_rect!(this, "bounds");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let (w, h) = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    CARVEOUTS.with(|c| {
        if let Ok(mut c) = c.try_borrow_mut() {
            c.2.clear();
        }
    });
    with(|p| {
        p.surfaces.trim(w, h);
        p.last_presented = (0, 0);
        p.last_cursor = None;
        p.dirty = true;
    });
    ax_after_frame(this);
    redraw(this);
    msg!((); this, "displayIfNeeded");
}

fn screen_above(screen: Id, mouse_x: f64) -> bool {
    if screen.is_null() {
        return false;
    }
    let sf = msg_rect!(screen, "frame");
    let top = sf.origin.y + sf.size.h;
    let screens = msg!(Id; class("NSScreen"), "screens");
    if screens.is_null() {
        return false;
    }
    let n = msg!(usize; screens, "count");
    for i in 0..n {
        let other = msg!(Id; screens, "objectAtIndex:", i => usize);
        if other.is_null() || other == screen {
            continue;
        }
        let of = msg_rect!(other, "frame");
        if of.origin.y >= top - 4.0 && mouse_x >= of.origin.x && mouse_x <= of.origin.x + of.size.w {
            return true;
        }
    }
    false
}

fn schedule_top_edge_check(view: Id) {
    if view.is_null() {
        return;
    }
    msg!((); class("NSObject"), "cancelPreviousPerformRequestsWithTarget:selector:object:",
        view => Id, sel("checkTopEdgeSnap:") => Sel, std::ptr::null_mut::<c_void>() => Id);
    msg!((); view, "performSelector:withObject:afterDelay:",
        sel("checkTopEdgeSnap:") => Sel, std::ptr::null_mut::<c_void>() => Id, 0.06f64 => f64);
}

extern "C" fn window_will_use_standard_frame(_this: Id, _: Sel, window: Id, default_frame: NsRect) -> NsRect {
    let _pool = Pool::new();
    if !window.is_null() {
        let screen = msg!(Id; window, "screen");
        if !screen.is_null() {
            return msg_rect!(screen, "visibleFrame");
        }
    }
    default_frame
}

extern "C" fn window_will_move(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    let window = msg!(Id; this, "window");
    if window.is_null() || (msg!(usize; window, "styleMask") & (1 << 14)) != 0 || msg!(bool; this, "inLiveResize") {
        return;
    }
    let buttons = msg!(usize; class("NSEvent"), "pressedMouseButtons");
    if buttons & 1 == 0 {
        return;
    }
    let wf = msg_rect!(window, "frame");
    let screen = msg!(Id; window, "screen");
    let vis = if screen.is_null() { NsRect::default() } else { msg_rect!(screen, "visibleFrame") };
    let filled = vis.size.w > 1.0 && wf.size.w >= vis.size.w - 40.0 && wf.size.h >= vis.size.h - 40.0;
    MOVE_STATE.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.suppress_until.is_some_and(|t| std::time::Instant::now() < t) {
                return;
            }
            m.dragging = true;
            m.start_frame = Some(wf);
            m.was_filled = filled;
            m.hit_top_edge = false;
        }
    });
}

extern "C" fn window_did_move(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    if AX_ACTIVE.with(|a| a.get()) {
        let (nodes, focus) = ax_tree(this);
        ax_sync(this, &nodes, focus);
    }
    let window = msg!(Id; this, "window");
    if window.is_null() || (msg!(usize; window, "styleMask") & (1 << 14)) != 0 || msg!(bool; this, "inLiveResize") {
        return;
    }
    let screen = msg!(Id; window, "screen");
    if screen.is_null() {
        MOVE_STATE.with(|m| {
            if let Ok(mut m) = m.try_borrow_mut() {
                m.dragging = false;
                m.hit_top_edge = false;
            }
        });
        return;
    }
    let vis = msg_rect!(screen, "visibleFrame");
    let wf = msg_rect!(window, "frame");
    let mouse = msg!(Point; class("NSEvent"), "mouseLocation");
    let buttons = msg!(usize; class("NSEvent"), "pressedMouseButtons");
    let vis_top = vis.origin.y + vis.size.h;
    let win_top = wf.origin.y + wf.size.h;
    let has_above = screen_above(screen, mouse.x);
    let mut restore_now: Option<NsRect> = None;
    let mut schedule = false;

    MOVE_STATE.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            if m.suppress_until.is_some_and(|t| std::time::Instant::now() < t) {
                return;
            }
            if buttons & 1 != 0 {
                if !m.dragging {
                    m.dragging = true;
                    m.start_frame = Some(wf);
                    m.was_filled = wf.size.w >= vis.size.w - 40.0 && wf.size.h >= vis.size.h - 40.0;
                }
                // Pulling a filled window downward restores its pre-fill normal dimensions.
                if m.was_filled && wf.size.w >= vis.size.w - 40.0 && win_top < vis_top - 28.0 {
                    if let Some(prev) = m.restore_frame.take() {
                        let nw = prev.size.w.clamp(680.0, vis.size.w);
                        let nh = prev.size.h.clamp(500.0, vis.size.h);
                        let nx = (mouse.x - nw * 0.5).clamp(vis.origin.x, (vis.origin.x + vis.size.w - nw).max(vis.origin.x));
                        let ny = (win_top - nh).clamp(vis.origin.y, (vis_top - nh).max(vis.origin.y));
                        m.was_filled = false;
                        m.hit_top_edge = false;
                        m.suppress_until = Some(std::time::Instant::now() + std::time::Duration::from_millis(180));
                        restore_now = Some(NsRect { origin: Point { x: nx, y: ny }, size: Size { w: nw, h: nh } });
                        return;
                    }
                }
                // Cursor pushed into the top menu bar edge (with no monitor stacked above).
                m.hit_top_edge = !has_above && (mouse.y >= vis_top - 4.0 || (win_top >= vis_top - 2.0 && mouse.y >= vis_top - 10.0));
                schedule = true;
            } else if m.dragging {
                schedule = true;
            }
        }
    });

    if let Some(r) = restore_now {
        msg!((); window, "setFrame:display:", r => NsRect, true => bool);
        return;
    }
    if schedule {
        schedule_top_edge_check(this);
    }
}

extern "C" fn check_top_edge_snap(this: Id, _: Sel, _: Id) {
    let _pool = Pool::new();
    let window = msg!(Id; this, "window");
    if window.is_null() || (msg!(usize; window, "styleMask") & (1 << 14)) != 0 || msg!(bool; this, "inLiveResize") {
        MOVE_STATE.with(|m| {
            if let Ok(mut m) = m.try_borrow_mut() {
                m.dragging = false;
                m.hit_top_edge = false;
            }
        });
        return;
    }
    let buttons = msg!(usize; class("NSEvent"), "pressedMouseButtons");
    if buttons & 1 != 0 {
        // Still holding mouse button during a CGS drag; re-check shortly.
        let screen = msg!(Id; window, "screen");
        if !screen.is_null() {
            let vis = msg_rect!(screen, "visibleFrame");
            let wf = msg_rect!(window, "frame");
            let mouse = msg!(Point; class("NSEvent"), "mouseLocation");
            let vis_top = vis.origin.y + vis.size.h;
            let win_top = wf.origin.y + wf.size.h;
            let has_above = screen_above(screen, mouse.x);
            MOVE_STATE.with(|m| {
                if let Ok(mut m) = m.try_borrow_mut() {
                    m.hit_top_edge = !has_above && (mouse.y >= vis_top - 4.0 || (win_top >= vis_top - 2.0 && mouse.y >= vis_top - 10.0));
                }
            });
        }
        schedule_top_edge_check(this);
        return;
    }

    let screen = msg!(Id; window, "screen");
    if screen.is_null() {
        MOVE_STATE.with(|m| {
            if let Ok(mut m) = m.try_borrow_mut() {
                m.dragging = false;
                m.hit_top_edge = false;
            }
        });
        return;
    }
    let vis = msg_rect!(screen, "visibleFrame");
    let wf = msg_rect!(window, "frame");
    let mouse = msg!(Point; class("NSEvent"), "mouseLocation");
    let vis_top = vis.origin.y + vis.size.h;
    let has_above = screen_above(screen, mouse.x);
    let already_filled = wf.size.w >= vis.size.w - 40.0 && wf.size.h >= vis.size.h - 40.0;

    let should_fill = MOVE_STATE.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else { return false };
        let was_dragging = m.dragging;
        let hit = m.hit_top_edge;
        let start = m.start_frame.take();
        m.dragging = false;
        m.hit_top_edge = false;
        if !was_dragging || already_filled || has_above {
            return false;
        }
        if hit || mouse.y >= vis_top - 4.0 {
            if let Some(sf) = start {
                if sf.size.w < vis.size.w - 40.0 || sf.size.h < vis.size.h - 40.0 {
                    m.restore_frame = Some(sf);
                }
            }
            m.suppress_until = Some(std::time::Instant::now() + std::time::Duration::from_millis(450));
            true
        } else {
            false
        }
    });

    if should_fill {
        msg!((); window, "setFrame:display:animate:", vis => NsRect, true => bool, true => bool);
    }
}

fn teardown_platform() {
    GESTURES_ALIVE.store(false, std::sync::atomic::Ordering::Release);
    MOVE_STATE.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            *m = MoveState::new();
        }
    });
    ACTIVE_TITLEBAR.with(|tb| {
        if let Ok(mut tb) = tb.try_borrow_mut() {
            *tb = None;
        }
    });
    PENDING_CARVEOUTS.with(|p| {
        if let Ok(mut p) = p.try_borrow_mut() {
            *p = None;
        }
    });
    let (window, view, ns_app) = with(|p| (p.window, p.view, msg!(Id; class("NSApplication"), "sharedApplication")))
        .unwrap_or((std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()));
    if !view.is_null() {
        msg!((); class("NSObject"), "cancelPreviousPerformRequestsWithTarget:", view => Id);
        let ws = msg!(Id; class("NSWorkspace"), "sharedWorkspace");
        if !ws.is_null() {
            let nc = msg!(Id; ws, "notificationCenter");
            if !nc.is_null() {
                msg!((); nc, "removeObserver:", view => Id);
            }
        }
    }
    if !window.is_null() {
        msg!((); window, "setDelegate:", std::ptr::null_mut::<c_void>() => Id);
    }
    if !ns_app.is_null() {
        msg!((); ns_app, "setDelegate:", std::ptr::null_mut::<c_void>() => Id);
    }
    CARVEOUTS.with(|c| {
        if let Ok(mut c) = c.try_borrow_mut() {
            for sub in c.1.drain(..) {
                if !sub.is_null() {
                    msg!((); sub, "removeFromSuperview");
                }
            }
            c.2.clear();
        }
    });
    AX.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            for (_, el) in m.drain() {
                if !el.is_null() {
                    msg!((); el, "release");
                }
            }
        }
    });
    AX_TEXT.with(|t| {
        if let Ok(mut t) = t.try_borrow_mut() {
            t.clear();
        }
    });
    AX_LAST.with(|l| {
        if let Ok(mut l) = l.try_borrow_mut() {
            l.0.clear();
            l.1 = None;
        }
    });
    AX_ACTIVE.with(|a| a.set(false));
    IME_MARKED.with(|m| {
        if let Ok(mut m) = m.try_borrow_mut() {
            m.clear();
        }
    });
    surface::reset();
    PLATFORM.with(|p| {
        if let Ok(mut guard) = p.try_borrow_mut() {
            *guard = None;
        }
    });
}

extern "C" fn window_will_close(_this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    teardown_platform();
}

extern "C" fn app_will_terminate(_this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    teardown_platform();
}

extern "C" fn yes(_: Id, _: Sel) -> bool {
    true
}

extern "C" fn no(_: Id, _: Sel) -> bool {
    false
}

extern "C" fn yes1(_: Id, _: Sel, _: Id) -> bool {
    true
}

fn paste() -> String {
    let board = msg!(Id; class("NSPasteboard"), "generalPasteboard");
    rust_string(msg!(Id; board, "stringForType:", ns_string("public.utf8-plain-text") => Id))
}

fn copy(s: &str) {
    let board = msg!(Id; class("NSPasteboard"), "generalPasteboard");
    msg!(isize; board, "clearContents");
    msg!(bool; board, "setString:forType:", ns_string(s) => Id, ns_string("public.utf8-plain-text") => Id);
}

fn dark_mode() -> bool {
    let now = std::time::Instant::now();
    if let Some((cached, at)) = DARK_CACHE.with(|c| c.get()) {
        if now.duration_since(at) < std::time::Duration::from_millis(500) {
            return cached;
        }
    }
    let app = msg!(Id; class("NSApplication"), "sharedApplication");
    let appearance = msg!(Id; app, "effectiveAppearance");
    let dark = if appearance.is_null() {
        false
    } else {
        rust_string(msg!(Id; appearance, "name")).contains("Dark")
    };
    DARK_CACHE.with(|c| c.set(Some((dark, now))));
    dark
}

/// System High-Contrast (`Increase Contrast`) and Reduced-Motion preferences from `NSWorkspace`.
fn a11y_display_prefs() -> (bool, bool) {
    let now = std::time::Instant::now();
    if let Some((hc, rm, at)) = A11Y_PREFS_CACHE.with(|c| c.get()) {
        if now.duration_since(at) < std::time::Duration::from_millis(1000) {
            return (hc, rm);
        }
    }
    let ws = msg!(Id; class("NSWorkspace"), "sharedWorkspace");
    let (hc, rm) = if ws.is_null() {
        (false, false)
    } else {
        let hc = msg!(bool; ws, "accessibilityDisplayShouldIncreaseContrast");
        let rm = msg!(bool; ws, "accessibilityDisplayShouldReduceMotion");
        (hc, rm)
    };
    A11Y_PREFS_CACHE.with(|c| c.set(Some((hc, rm, now))));
    (hc, rm)
}

extern "C" fn update_layer(this: Id, _: Sel) {
    let _pool = Pool::new();
    render_frame(this, true);
}

extern "C" fn window_did_resize(this: Id, _: Sel, _note: Id) {
    let _pool = Pool::new();
    let bounds = msg_rect!(this, "bounds");
    let window = msg!(Id; this, "window");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let size = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    let stale = with(|p| p.last_presented != size).unwrap_or(false);
    if stale {
        redraw(this);
        msg!((); this, "displayIfNeeded");
    }
}

extern "C" fn did_end_live_resize(this: Id, _: Sel) {
    let _pool = Pool::new();
    let bounds = msg_rect!(this, "bounds");
    let window = msg!(Id; this, "window");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let (w, h) = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    with(|p| {
        p.surfaces.trim(w, h);
        p.last_cursor = None;
        p.dirty = true;
    });
    ax_after_frame(this);
    redraw(this);
}

fn render_frame(this: Id, displaying: bool) {
    struct RenderGuard;
    impl Drop for RenderGuard {
        fn drop(&mut self) {
            IN_RENDER.with(|r| r.set(false));
        }
    }
    if IN_RENDER.with(|r| r.replace(true)) {
        return;
    }
    let _render_guard = RenderGuard;
    let prof = displaying && frame_profiling();
    let t_frame = prof.then(std::time::Instant::now);
    crate::drawn_frame();
    debug_hooks(this);
    // In AppKit's display pass (the frame reaches the screen) a view may composite GPU content
    // straight into the window (`surface::layer`); frames drawn by the verification hooks only
    // fill the canvas.
    surface::begin_frame(displaying);
    let bounds = msg_rect!(this, "bounds");
    let window = msg!(Id; this, "window");
    let scale = if window.is_null() { 2.0 } else { msg!(f64; window, "backingScaleFactor").max(1.0) };
    let (w, h) = ((bounds.size.w * scale).ceil() as usize, (bounds.size.h * scale).ceil() as usize);
    if w == 0 || h == 0 {
        return;
    }
    let fullscreen = !window.is_null() && (msg!(usize; window, "styleMask") & (1 << 14)) != 0;
    let live_resize = msg!(bool; this, "inLiveResize");
    let titlebar_h = if !window.is_null() && !fullscreen {
        let wf = msg_rect!(window, "frame");
        let clr = msg_rect!(window, "contentLayoutRect");
        (wf.size.h - clr.size.h).max(0.0) as f32
    } else {
        0.0
    };
    let layer = if displaying { msg!(Id; this, "layer") } else { std::ptr::null_mut() };
    let dark = dark_mode();
    let (high_contrast, reduced_motion) = a11y_display_prefs();
    let pre_us = t_frame.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
    let effects = with(|p| {
        let dark = p.app.appearance().unwrap_or(dark);
        // Zero-copy direct-to-IOSurface rendering: lock a free surface from the triple-buffered
        // ring and rasterise directly into it, skipping both the 20+ MB shadow buffer copy and
        // full-screen pixel hashing. Falls back to `p.canvas.px` when not displaying or on lock failure.
        let direct = if displaying && !layer.is_null() { p.surfaces.lock_direct(w, h) } else { None };
        let direct_surf = direct.map(|(s, _, _)| s);
        if let Some((_, base, stride_px)) = direct {
            unsafe { p.canvas.attach_external(base, stride_px, w, h, scale as f32) };
        } else {
            p.canvas.resize(w, h, scale as f32);
        }
        struct DirectUnlock<'a> {
            canvas: &'a mut Canvas,
            surf: Option<Id>,
        }
        impl Drop for DirectUnlock<'_> {
            fn drop(&mut self) {
                if let Some(surf) = self.surf.take() {
                    self.canvas.detach_external();
                    unsafe { IOSurfaceUnlock(surf, 0, std::ptr::null_mut()) };
                }
            }
        }
        p.input.time = p.started.elapsed().as_secs_f64();
        p.input.preedit = IME_MARKED.with(|m| {
            let s = m.borrow();
            if s.is_empty() { None } else { Some(s.clone()) }
        });
        let theme = Theme::for_frame_with(dark, high_contrast);
        // Match the native NSWindow backing color to the page so ultra-fast drags never flash.
        let bg = [(theme.page.r * 255.0).round() as u8, (theme.page.g * 255.0).round() as u8, (theme.page.b * 255.0).round() as u8];
        let set_bg = if p.last_bg != Some(bg) && !p.window.is_null() {
            p.last_bg = Some(bg);
            Some((p.window, theme.page.r as f64, theme.page.g as f64, theme.page.b as f64))
        } else {
            None
        };
        p.state.high_contrast = high_contrast;
        p.state.reduced_motion = reduced_motion;
        p.state.fullscreen = fullscreen;
        p.state.titlebar = None;
        p.state.modal_active = false;
        p.state.cursor = None;
        p.state.animating = false;
        p.state.next_wake = None;
        p.state.focus_rect = None;
        p.state.focus_is_text = false;
        p.state.focus_at_frame_start = Some(p.state.focus);
        p.state.popup_alive = false;
        p.state.window_action = None;
        p.state.a11y_skip = !AX_ACTIVE.with(|a| a.get());
        p.text.next_frame();
        let input = std::mem::take(&mut p.input);
        let began = std::time::Instant::now();
        {
            let guard = DirectUnlock { canvas: &mut p.canvas, surf: direct_surf };
            let mut ui = Ui { canvas: guard.canvas, text: &mut p.text, input: &input, theme: &theme, state: &mut p.state, blocked: None };
            ui.blocked = ui.state.popup.as_ref().map(|_| crate::canvas::Rect::new(-1e6, -1e6, 2e6, 2e6));
            p.app.frame(&mut ui);
            ui.finish();
        }
        let app_us = began.elapsed().as_secs_f64() * 1e6;
        p.state.frame_ms = (app_us / 1000.0) as f32;
        surface::end_frame(displaying);
        // Keep what lasts: pointer position, mouse button, and held modifiers.
        p.input = Input { mouse: input.mouse, down: input.down, command: input.command, shift: input.shift, option: input.option, ..Default::default() };
        let clip_out = p.state.clipboard_out.take();
        let title = p.app.title();
        let set_title = if title != p.title {
            p.title = title.clone();
            Some((p.window, title))
        } else {
            None
        };
        // Never stomp macOS's window-edge, corner resize, or traffic-light cursor.
        let (mx, my) = p.input.mouse;
        let over_traffic_lights = !fullscreen && my < 52.0 && mx < 92.0;
        let in_interior = !over_traffic_lights && mx >= 5.0 && mx <= bounds.size.w as f32 - 5.0 && my >= 5.0 && my <= bounds.size.h as f32 - 5.0;
        let set_cursor = if !live_resize && in_interior {
            let cursor = match p.state.cursor.unwrap_or(Cursor::Arrow) {
                Cursor::Arrow => "arrowCursor",
                Cursor::Hand => "pointingHandCursor",
                Cursor::Text => "IBeamCursor",
                Cursor::ResizeH => "resizeLeftRightCursor",
                Cursor::Grab => "openHandCursor",
            };
            if p.last_cursor != Some(cursor) {
                p.last_cursor = Some(cursor);
                Some(cursor)
            } else {
                None
            }
        } else {
            p.last_cursor = None;
            None
        };
        // Keep the empty titlebar draggable (and eligible for native macOS top-edge Fill/Tiling)
        // even while centered modals (Intro, Tour, Palette, Import/Export) are open; only block
        // if a dropdown popup physically overlaps the titlebar band.
        let popup_over_tb = p.state.popup.as_ref().is_some_and(|pop| pop.rect.y < titlebar_h.max(52.0));
        let active_tb = if !fullscreen && !popup_over_tb {
            p.state.titlebar.clone()
        } else {
            None
        };
        ACTIVE_TITLEBAR.with(|tb| {
            if let Ok(mut tb) = tb.try_borrow_mut() {
                *tb = active_tb;
            }
        });
        let carveouts = if !live_resize && !window.is_null() {
            let mut rects = Vec::new();
            let bw = bounds.size.w as f32;
            if !fullscreen && titlebar_h > 1.0 {
                let band = crate::canvas::Rect::new(0.0, 0.0, bw, titlebar_h);
                if !popup_over_tb {
                    if let Some((tb_bounds, exclude)) = &p.state.titlebar {
                        for r in exclude {
                            let clipped = r.intersect(&band);
                            if clipped.w > 0.5 && clipped.h > 0.5 {
                                rects.push(clipped);
                            }
                        }
                        if titlebar_h > tb_bounds.bottom() + 0.5 {
                            rects.push(crate::canvas::Rect::new(0.0, tb_bounds.bottom(), bw, titlebar_h - tb_bounds.bottom()));
                        }
                    } else {
                        rects.push(band);
                    }
                } else {
                    rects.push(band);
                }
            }
            Some(rects)
        } else {
            None
        };
        let next_wake = p.state.next_wake;
        p.dirty = p.state.animating || p.app.busy() || crate::probing();
        let present_t = if displaying {
            let opaque = !surface::is_shown();
            let t = if let Some(surf) = direct_surf {
                p.surfaces.commit_surface(layer, surf, scale, opaque)
            } else {
                p.surfaces.present_fallback(layer, &p.canvas.px, p.canvas.w, p.canvas.h, scale, opaque)
            };
            p.last_presented = (w, h);
            p.last_render = Some(std::time::Instant::now());
            t
        } else {
            PresentTiming { hash_us: 0.0, copy_us: 0.0, commit_us: 0.0, skipped: false }
        };
        (set_bg, clip_out, set_title, set_cursor, carveouts, next_wake, app_us, present_t)
    });
    let t_post = prof.then(std::time::Instant::now);
    let mut prof_sample: Option<(f64, PresentTiming)> = None;
    if let Some((set_bg, clip_out, set_title, set_cursor, carveouts, next_wake, app_us, present_t)) = effects {
        if prof {
            prof_sample = Some((app_us, present_t));
        }
        if let Some((win, r, g, b)) = set_bg {
            let col = msg!(Id; class("NSColor"), "colorWithSRGBRed:green:blue:alpha:", r => f64, g => f64, b => f64, 1.0f64 => f64);
            msg!((); win, "setBackgroundColor:", col => Id);
        }
        if let Some(s) = clip_out {
            copy(&s);
        }
        if let Some((win, title)) = set_title {
            if !win.is_null() {
                msg!((); win, "setTitle:", ns_string(&title) => Id);
            }
        }
        if let Some(cursor) = set_cursor {
            msg!((); msg!(Id; class("NSCursor"), cursor), "set");
        }
        if let Some(rects) = carveouts {
            let needs_sync = CARVEOUTS.with(|c| c.try_borrow().is_ok_and(|c| c.2 != rects));
            if needs_sync {
                PENDING_CARVEOUTS.with(|p| {
                    if let Ok(mut p) = p.try_borrow_mut() {
                        *p = Some(rects);
                    }
                });
                // Defer subview mutation cleanly outside CoreAnimation's `updateLayer` commit.
                msg!((); this, "performSelectorOnMainThread:withObject:waitUntilDone:",
                    sel("syncCarveouts:") => Sel, std::ptr::null_mut::<c_void>() => Id, false => bool);
            }
        }
        if let Some(secs) = next_wake {
            if !with(|p| p.dirty).unwrap_or(false) {
                schedule_wake(this, secs);
            }
        }
        if with(|p| p.dirty || p.app.busy()).unwrap_or(false) {
            wake_ticker();
        }
    }
    if !live_resize {
        ax_after_frame(this);
    }
    if let (Some(t0), Some((app_us, pt))) = (t_frame, prof_sample) {
        let now = std::time::Instant::now();
        let total_us = t0.elapsed().as_secs_f64() * 1e6;
        let post_us = t_post.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        FRAME_PROF.with(|fp| {
            let mut fp = fp.borrow_mut();
            if let Some(prev) = fp.last_ts {
                fp.dt_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
            }
            fp.last_ts = Some(now);
            fp.w = w;
            fp.h = h;
            fp.scale = scale;
            if pt.skipped {
                fp.skipped += 1;
            }
            fp.pre_us.push(pre_us);
            fp.app_us.push(app_us);
            fp.hash_us.push(pt.hash_us);
            fp.copy_us.push(pt.copy_us);
            fp.commit_us.push(pt.commit_us);
            fp.post_us.push(post_us);
            fp.total_us.push(total_us);
        });
    }
    if displaying && crate::shown_frame() {
        if prof {
            FRAME_PROF.with(|fp| fp.borrow().dump());
        }
        let ns_app = msg!(Id; class("NSApplication"), "sharedApplication");
        msg!((); ns_app, "terminate:", std::ptr::null_mut::<c_void>() => Id);
    }
}

extern "C" fn tick(this: Id, _: Sel, _timer: Id) {
    let _pool = Pool::new();
    if IN_MODAL.with(|m| m.get()) {
        return;
    }
    let requests: Vec<Request> = REQUESTS.with(|r| r.borrow_mut().drain(..).collect());
    if !requests.is_empty() {
        IN_MODAL.with(|m| m.set(true));
        pause_ticker_if_idle();
    }
    for req in requests {
        let picked = match req {
            // Real-window tests: answer the panel with a fixed path (the click, the request and
            // the delivery through `Input::dropped` still take the real route).
            Request::Open { .. } if std::env::var_os("MODELDIVE_OPEN_ANSWER").is_some() => std::env::var("MODELDIVE_OPEN_ANSWER").ok().filter(|s| !s.is_empty()),
            Request::Open { files, folders } => {
                let panel = msg!(Id; class("NSOpenPanel"), "openPanel");
                msg!((); panel, "setCanChooseFiles:", files => bool);
                msg!((); panel, "setCanChooseDirectories:", folders => bool);
                msg!((); panel, "setAllowsMultipleSelection:", false => bool);
                if msg!(isize; panel, "runModal") == 1 {
                    let urls = msg!(Id; panel, "URLs");
                    let url = msg!(Id; urls, "firstObject");
                    let path = rust_string(msg!(Id; url, "path"));
                    (!path.is_empty()).then_some(path)
                } else {
                    None
                }
            }
            Request::Save(name) => {
                let panel = msg!(Id; class("NSSavePanel"), "savePanel");
                msg!((); panel, "setNameFieldStringValue:", ns_string(&name) => Id);
                if msg!(isize; panel, "runModal") == 1 {
                    let url = msg!(Id; panel, "URL");
                    let path = rust_string(msg!(Id; url, "path"));
                    (!path.is_empty()).then(|| format!("save:{path}"))
                } else {
                    None
                }
            }
        };
        if let Some(path) = picked {
            with(|p| {
                p.input.dropped.push(path);
                p.dirty = true;
            });
        } else {
            with(|p| {
                p.input.dialog_cancelled = true;
                p.dirty = true;
            });
        }
    }
    IN_MODAL.with(|m| m.set(false));
    debug_hooks(this);
    let active = with(|p| p.dirty || p.app.busy()).unwrap_or(false);
    if active && !this.is_null() {
        // Render directly once per display-link vsync into the IOSurface layer (avoids the
        // duplicate `updateLayer` pass caused by `setNeedsDisplay:` + `displayIfNeeded`).
        render_frame(this, true);
    }
    // Keep ProMotion CADisplayLink warm for 200 ms after the last active frame so trackpad scroll
    // bursts, hover sweeps, and rapid typing stay locked at 120 Hz without ProMotion ramp-down
    // stutter, then pause completely for 0.0% idle CPU.
    let keep_warm = with(|p| {
        p.dirty
            || p.app.busy()
            || p.last_render
                .is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(200))
    })
    .unwrap_or(false);
    let still_needed = keep_warm
        || REQUESTS.with(|r| !r.borrow().is_empty())
        || std::env::var_os("MODELDIVE_GESTURES").is_some()
        || std::env::var_os("MODELDIVE_WINDOW_INFO").is_some();
    if !still_needed {
        pause_ticker_if_idle();
    }
}

// ---------------------------------------------------------------------------------------------
// Verification hooks (debug environment variables; inert otherwise)

thread_local! {
    /// What the stand-in gesture event answers: (location in the window, scroll dx, dy, magnification).
    static FAKE: std::cell::Cell<(Point, f64, f64, f64)> = const { std::cell::Cell::new((Point { x: 0.0, y: 0.0 }, 0.0, 0.0, 0.0)) };
    static INFO_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

extern "C" fn fake_location(_: Id, _: Sel) -> Point {
    FAKE.with(|f| f.get().0)
}
extern "C" fn fake_dx(_: Id, _: Sel) -> f64 {
    FAKE.with(|f| f.get().1)
}
extern "C" fn fake_dy(_: Id, _: Sel) -> f64 {
    FAKE.with(|f| f.get().2)
}
extern "C" fn fake_magnification(_: Id, _: Sel) -> f64 {
    FAKE.with(|f| f.get().3)
}
extern "C" fn fake_zero(_: Id, _: Sel) -> usize {
    0
}

/// An object that answers the NSEvent messages our gesture handlers send. AppKit offers no public
/// way to make a magnify (pinch) event, so `MODELDIVE_GESTURES` hands this to the view's real
/// `magnifyWithEvent:` / `scrollWheel:` methods through the Objective-C runtime.
fn fake_event() -> Id {
    thread_local!(static CLS: std::cell::Cell<Id> = const { std::cell::Cell::new(std::ptr::null_mut()) });
    let cls = CLS.with(|c| {
        if c.get().is_null() {
            let name = CString::new("ModelDiveFakeGesture").unwrap();
            let cls = unsafe { objc_allocateClassPair(class("NSObject"), name.as_ptr(), 0) };
            add(cls, "locationInWindow", fake_location as *const c_void, "{CGPoint=dd}@:");
            add(cls, "scrollingDeltaX", fake_dx as *const c_void, "d@:");
            add(cls, "scrollingDeltaY", fake_dy as *const c_void, "d@:");
            add(cls, "magnification", fake_magnification as *const c_void, "d@:");
            add(cls, "hasPreciseScrollingDeltas", yes as *const c_void, "B@:");
            add(cls, "modifierFlags", fake_zero as *const c_void, "Q@:");
            unsafe { objc_registerClassPair(cls) };
            c.set(cls);
        }
        c.get()
    });
    msg!(Id; msg!(Id; cls, "alloc"), "init")
}

/// `MODELDIVE_WINDOW_INFO=path`: keep "window-number x y w h" (the content view in global
/// top-left screen points) in that file, for a helper that posts real events and captures the
/// window. `MODELDIVE_GESTURES=path`: when that file appears, play its lines ("pinch X,Y,M" or
/// "scroll X,Y,DX,DY" in view points) through the view's own gesture methods, then delete it.
fn debug_hooks(view: Id) {
    thread_local!(static IN_HOOK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if IN_HOOK.with(|h| h.replace(true)) {
        return;
    }
    hooks(view);
    IN_HOOK.with(|h| h.set(false));
}

fn hooks(view: Id) {
    if let Some(path) = std::env::var_os("MODELDIVE_WINDOW_INFO") {
        let n = INFO_TICK.with(|t| {
            t.set(t.get().wrapping_add(1));
            t.get()
        });
        if n == 1 {
            eprintln!("MODELDIVE_WINDOW_INFO: writing the window's place to {}", std::path::Path::new(&path).display());
        }
        if n % 30 == 1 {
            let window = msg!(Id; view, "window");
            let num = msg!(isize; window, "windowNumber");
            let bounds = msg_rect!(view, "bounds");
            let in_window = msg_rect!(view, "convertRect:toView:", bounds => NsRect, std::ptr::null_mut::<c_void>() => Id);
            let on_screen = msg_rect!(window, "convertRectToScreen:", in_window => NsRect);
            let screens = msg!(Id; class("NSScreen"), "screens");
            let primary = msg_rect!(msg!(Id; screens, "firstObject"), "frame");
            let top = primary.size.h - (on_screen.origin.y + on_screen.size.h);
            let _ = std::fs::write(&path, format!("{num} {} {} {} {}\n", on_screen.origin.x, top, on_screen.size.w, on_screen.size.h));
        }
    }
    let Some(path) = std::env::var_os("MODELDIVE_GESTURES") else { return };
    // Keep checking even while nothing redraws: a thread asks the main thread to tick.
    thread_local!(static TICKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if !view.is_null() && !TICKER.with(|t| t.replace(true)) {
        // Retain `view` across the background thread's lifetime so closing the window can never
        // deallocate the NSView before `performSelectorOnMainThread:` runs.
        msg!(Id; view, "retain");
        let target = view as usize;
        std::thread::spawn(move || {
            let v = target as Id;
            while GESTURES_ALIVE.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(40));
                if !GESTURES_ALIVE.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                msg!((); v, "performSelectorOnMainThread:withObject:waitUntilDone:", sel("tick:") => Sel, std::ptr::null_mut::<c_void>() => Id, false => bool);
            }
            msg!((); v, "performSelectorOnMainThread:withObject:waitUntilDone:", sel("release") => Sel, std::ptr::null_mut::<c_void>() => Id, false => bool);
        });
    }
    let Ok(script) = std::fs::read_to_string(&path) else {
        // Between steps: keep frames coming while the app has something to show (a run in
        // progress, an animation), even when macOS is not drawing the window.
        if with(|p| p.dirty || p.app.busy()).unwrap_or(false) {
            render_frame(view, false);
        }
        return;
    };
    let _ = std::fs::remove_file(&path);
    let height = msg_rect!(view, "bounds").size.h;
    for line in script.lines() {
        // macOS skips drawing a window it does not show (behind Stage Manager, another space),
        // so each step draws a frame itself, as the display pass would for a visible window.
        let frame_now = || render_frame(view, false);
        if let Some(rest) = line.strip_prefix("resize ") {
            let v: Vec<f64> = rest.split(',').filter_map(|a| a.trim().parse().ok()).collect();
            if v.len() >= 2 {
                let window = msg!(Id; view, "window");
                let mut f = msg_rect!(window, "frame");
                f.size = Size { w: v[0], h: v[1] };
                msg!((); window, "setFrame:display:", f => NsRect, true => bool);
            }
            continue;
        }
        if let Some(out) = line.strip_prefix("a11y ") {
            frame_now();
            ax_hook_dump(view, out.trim());
            continue;
        }
        if let Some(label) = line.strip_prefix("axpress ") {
            let pressed = ax_hook_press(view, label.trim());
            frame_now();
            frame_now();
            eprintln!("MODELDIVE_GESTURES: axpress {label}: {pressed}");
            continue;
        }
        if let Some(out) = line.strip_prefix("shot ") {
            frame_now();
            // The frame the window shows now, exactly as drawn (the canvas blitted to the screen).
            let _ = with(|p| std::fs::write(out.trim(), crate::png::encode(&p.canvas.px, p.canvas.w, p.canvas.h)));
            continue;
        }
        // Keys as real key-down events through the window (to the first responder):
        // "key enter", "key cmd+k", "type some text".
        if let Some(rest) = line.strip_prefix("key ").or_else(|| line.strip_prefix("type ")) {
            let typing = line.starts_with("type ");
            let window = msg!(Id; view, "window");
            let num = msg!(isize; window, "windowNumber");
            let send = |chars: &str, code: u16, command: bool| {
                let flags: usize = if command { 1 << 20 } else { 0 };
                let text = ns_string(chars);
                let ev = msg!(Id; class("NSEvent"), "keyEventWithType:location:modifierFlags:timestamp:windowNumber:context:characters:charactersIgnoringModifiers:isARepeat:keyCode:",
                    10usize => usize, Point { x: 0.0, y: 0.0 } => Point, flags => usize, 0.0f64 => f64, num => isize, std::ptr::null_mut::<c_void>() => Id, text => Id, text => Id, false => bool, code => u16);
                if !ev.is_null() {
                    msg!((); window, "sendEvent:", ev => Id);
                }
            };
            if typing {
                for c in rest.chars() {
                    send(&c.to_string(), 0, false);
                }
            } else {
                let (command, name) = match rest.trim().strip_prefix("cmd+") {
                    Some(n) => (true, n),
                    None => (false, rest.trim()),
                };
                let code = match name {
                    "enter" => Some(36),
                    "escape" => Some(53),
                    "down" => Some(125),
                    "up" => Some(126),
                    "left" => Some(123),
                    "right" => Some(124),
                    "backspace" => Some(51),
                    "tab" => Some(48),
                    _ => None,
                };
                match code {
                    Some(c) => send("", c, command),
                    None => send(name, 0, command),
                }
            }
            frame_now();
            eprintln!("MODELDIVE_GESTURES: {line}");
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(kind), Some(args)) = (parts.next(), parts.next()) else { continue };
        let v: Vec<f64> = args.split(',').filter_map(|a| a.trim().parse().ok()).collect();
        if v.len() < 2 || (matches!(kind, "pinch" | "scroll") && v.len() < 3) {
            continue;
        }
        // Window coordinates (bottom-left origin) of a point in the flipped view.
        let local = Point { x: v[0], y: v[1] };
        let flipped = Point { x: local.x, y: height - local.y };
        let in_window = msg!(Point; view, "convertPoint:toView:", local => Point, std::ptr::null_mut::<c_void>() => Id);
        let at = if in_window.x.is_finite() { in_window } else { flipped };
        // "rawdown X,Y" / "rawup X,Y" / "rawmove X,Y": the same NSEvents, stamped with the real
        // time and left to AppKit's own display pass (no frame drawn here), for latency tests.
        let raw = kind.starts_with("raw");
        let kind = kind.trim_start_matches("raw");
        if let Some(t) = match kind {
            // Real NSEvents through the window's own dispatch (sendEvent: → mouseDown: …).
            "move" => Some(5usize),
            "drag" => Some(6),
            "down" => Some(1),
            "up" => Some(2),
            "rdown" => Some(3),
            "rup" => Some(4),
            _ => None,
        } {
            let window = msg!(Id; view, "window");
            let num = msg!(isize; window, "windowNumber");
            let ev = msg!(Id; class("NSEvent"), "mouseEventWithType:location:modifierFlags:timestamp:windowNumber:context:eventNumber:clickCount:pressure:",
                t => usize, at => Point, 0usize => usize, if raw { surface::uptime() } else { 0.0 } => f64, num => isize, std::ptr::null_mut::<c_void>() => Id, 0isize => isize, 1isize => isize, if t == 2 { 0.0f32 } else { 1.0f32 } => f32);
            if !ev.is_null() {
                msg!((); window, "sendEvent:", ev => Id);
            }
            if raw {
                eprintln!("MODELDIVE_GESTURES: raw {kind} at window ({:.0}, {:.0}) t={:.6}", at.x, at.y, surface::uptime());
                continue;
            }
            let seen = with(|p| p.input.mouse);
            frame_now();
            eprintln!("MODELDIVE_GESTURES: {kind} at window ({:.0}, {:.0}) sent: {}; the view now has the pointer at {seen:?}", at.x, at.y, !ev.is_null());
            continue;
        }
        let ev = fake_event();
        match kind {
            "pinch" => {
                FAKE.with(|f| f.set((at, 0.0, 0.0, v[2])));
                msg!((); view, "magnifyWithEvent:", ev => Id);
            }
            "scroll" if v.len() >= 4 => {
                FAKE.with(|f| f.set((at, v[2], v[3], 0.0)));
                msg!((); view, "scrollWheel:", ev => Id);
            }
            _ => {}
        }
        frame_now();
        msg!((); ev, "release");
    }
}

/// Files opened from Finder (Open With, double-click on an associated type, dropped on the Dock
/// icon) arrive as the app delegate's `application:openURLs:`; they take the drop route.
extern "C" fn open_urls(_: Id, _: Sel, _app: Id, urls: Id) {
    let _pool = Pool::new();
    if urls.is_null() {
        return;
    }
    let n = msg!(usize; urls, "count");
    let mut paths = Vec::new();
    for i in 0..n {
        let url = msg!(Id; urls, "objectAtIndex:", i => usize);
        if !url.is_null() && msg!(bool; url, "isFileURL") {
            let p = rust_string(msg!(Id; url, "path"));
            if !p.is_empty() {
                paths.push(p);
            }
        }
    }
    if paths.is_empty() {
        return;
    }
    let view = with(|p| {
        p.input.dropped.extend(paths);
        p.dirty = true;
        p.view
    });
    if let Some(v) = view {
        redraw(v);
    }
}

extern "C" fn dragging_entered(_: Id, _: Sel, _info: Id) -> usize {
    1 // copy
}

extern "C" fn perform_drag(this: Id, _: Sel, info: Id) -> bool {
    let _pool = Pool::new();
    let board = msg!(Id; info, "draggingPasteboard");
    let classes = msg!(Id; class("NSArray"), "arrayWithObject:", class("NSURL") => Id);
    let urls = msg!(Id; board, "readObjectsForClasses:options:", classes => Id, std::ptr::null_mut::<c_void>() => Id);
    if urls.is_null() {
        return false;
    }
    let n = msg!(usize; urls, "count");
    let mut paths = Vec::new();
    for i in 0..n {
        let url = msg!(Id; urls, "objectAtIndex:", i => usize);
        if !url.is_null() && msg!(bool; url, "isFileURL") {
            let p = rust_string(msg!(Id; url, "path"));
            if !p.is_empty() {
                paths.push(p);
            }
        }
    }
    if paths.is_empty() {
        return false;
    }
    let view = with(|p| {
        p.input.dropped.extend(paths);
        p.dirty = true;
        p.view
    })
    .unwrap_or(this);
    redraw(view);
    true
}

fn add(cls: Id, name: &str, imp: *const c_void, types: &str) {
    let t = CString::new(types).unwrap();
    unsafe { class_addMethod(cls, sel(name), imp, t.as_ptr()) };
}

fn menu_item(menu: Id, title: &str, action: &str, key: &str) -> Id {
    let item = msg!(Id; class("NSMenuItem"), "alloc");
    let item = msg!(Id; item, "initWithTitle:action:keyEquivalent:", ns_string(title) => Id, sel(action) => Sel, ns_string(key) => Id);
    msg!((); menu, "addItem:", item => Id);
    msg!(Id; item, "autorelease")
}

fn menu_sep(menu: Id) {
    let sep = msg!(Id; class("NSMenuItem"), "separatorItem");
    msg!((); menu, "addItem:", sep => Id);
}

/// Open the window and run until it is closed.
pub fn run(app: Box<dyn App>, title: &str, width: f64, height: f64) {
    GESTURES_ALIVE.store(true, std::sync::atomic::Ordering::Release);
    let ns_app = msg!(Id; class("NSApplication"), "sharedApplication");
    {
        let _setup_pool = Pool::new();
        msg!(bool; ns_app, "setActivationPolicy:", 0isize => isize);
        if let Some(png) = app.icon() {
            let data = msg!(Id; class("NSData"), "dataWithBytes:length:", png.as_ptr() as *const c_void => *const c_void, png.len() => usize);
            let image = msg!(Id; msg!(Id; class("NSImage"), "alloc"), "initWithData:", data => Id);
            if !image.is_null() {
                msg!((); ns_app, "setApplicationIconImage:", image => Id);
                msg!((); image, "release");
            }
        }

        // Standard native macOS menu bar: App, File, Edit, Window.
        let bar = msg!(Id; msg!(Id; msg!(Id; class("NSMenu"), "alloc"), "init"), "autorelease");
        let add_submenu = |bar: Id, name: &str| -> Id {
            let item = msg!(Id; msg!(Id; msg!(Id; class("NSMenuItem"), "alloc"), "init"), "autorelease");
            msg!((); bar, "addItem:", item => Id);
            let menu = msg!(Id; msg!(Id; msg!(Id; class("NSMenu"), "alloc"), "initWithTitle:", ns_string(name) => Id), "autorelease");
            msg!((); item, "setSubmenu:", menu => Id);
            menu
        };
        let app_menu = add_submenu(bar, title);
        menu_item(app_menu, "Settings…", "menuSettings:", ",");
        menu_sep(app_menu);
        menu_item(app_menu, &format!("Hide {title}"), "hide:", "h");
        let hide_others = menu_item(app_menu, "Hide Others", "hideOtherApplications:", "h");
        msg!((); hide_others, "setKeyEquivalentModifierMask:", (1usize << 19) | (1usize << 20) => usize);
        menu_item(app_menu, "Show All", "unhideAllApplications:", "");
        menu_sep(app_menu);
        menu_item(app_menu, &format!("Quit {title}"), "terminate:", "q");

        let file_menu = add_submenu(bar, "File");
        menu_item(file_menu, "Open…", "menuOpen:", "o");
        menu_sep(file_menu);
        let imp = menu_item(file_menu, "Import…", "menuImport:", "i");
        msg!((); imp, "setKeyEquivalentModifierMask:", (1usize << 17) | (1usize << 20) => usize);
        let exp = menu_item(file_menu, "Export…", "menuExport:", "e");
        msg!((); exp, "setKeyEquivalentModifierMask:", (1usize << 17) | (1usize << 20) => usize);

        let edit_menu = add_submenu(bar, "Edit");
        menu_item(edit_menu, "Undo", "menuUndo:", "z");
        let redo = menu_item(edit_menu, "Redo", "menuRedo:", "z");
        msg!((); redo, "setKeyEquivalentModifierMask:", (1usize << 17) | (1usize << 20) => usize);
        menu_sep(edit_menu);
        menu_item(edit_menu, "Cut", "menuCut:", "x");
        menu_item(edit_menu, "Copy", "menuCopy:", "c");
        menu_item(edit_menu, "Paste", "menuPaste:", "v");
        menu_sep(edit_menu);
        menu_item(edit_menu, "Select All", "menuSelectAll:", "a");

        let view_menu = add_submenu(bar, "View");
        let fs = menu_item(view_menu, "Enter Full Screen", "toggleFullScreen:", "f");
        msg!((); fs, "setKeyEquivalentModifierMask:", (1usize << 18) | (1usize << 20) => usize);

        let win_menu = add_submenu(bar, "Window");
        menu_item(win_menu, "Minimize", "performMiniaturize:", "m");
        menu_item(win_menu, "Zoom", "performZoom:", "");
        menu_item(win_menu, "Fill", "menuFill:", "");
        menu_sep(win_menu);
        menu_item(win_menu, "Bring All to Front", "arrangeInFront:", "");
        menu_sep(win_menu);
        menu_item(win_menu, "Close", "performClose:", "w");
        msg!((); ns_app, "setMainMenu:", bar => Id);
        msg!((); ns_app, "setWindowsMenu:", win_menu => Id);

        // Non-draggable `NSControl` subview placed over interactive buttons inside the unified
        // titlebar so AppKit's `_opaqueRectForWindowMoveWhenInTitlebar` subtracts them cleanly
        // from WindowServer's drag region while the empty titlebar supports native macOS top-edge
        // drag-to-Fill, Window Tiling, and double-click zoom.
        let btn_cls = {
            let existing = class("ModelDiveTitlebarButton");
            if !existing.is_null() {
                existing
            } else {
                let btn_name = CString::new("ModelDiveTitlebarButton").unwrap();
                let btn_cls = unsafe { objc_allocateClassPair(class("NSControl"), btn_name.as_ptr(), 0) };
                add(btn_cls, "drawRect:", noop_draw_rect as *const c_void, "v@:{CGRect={CGPoint=dd}{CGSize=dd}}");
                add(btn_cls, "mouseDownCanMoveWindow", no as *const c_void, "B@:");
                add(btn_cls, "acceptsFirstResponder", yes as *const c_void, "B@:");
                add(btn_cls, "becomeFirstResponder", no as *const c_void, "B@:");
                add(btn_cls, "acceptsFirstMouse:", yes1 as *const c_void, "B@:@");
                add(btn_cls, "isAccessibilityElement", no as *const c_void, "B@:");
                add(btn_cls, "mouseDown:", titlebar_btn_mouse_down as *const c_void, "v@:@");
                add(btn_cls, "mouseUp:", titlebar_btn_mouse_up as *const c_void, "v@:@");
                add(btn_cls, "mouseDragged:", titlebar_btn_mouse_dragged as *const c_void, "v@:@");
                add(btn_cls, "rightMouseDown:", titlebar_btn_right_down as *const c_void, "v@:@");
                add(btn_cls, "scrollWheel:", titlebar_btn_scroll as *const c_void, "v@:@");
                add(btn_cls, "magnifyWithEvent:", titlebar_btn_magnify as *const c_void, "v@:@");
                unsafe { objc_registerClassPair(btn_cls) };
                btn_cls
            }
        };
        CARVEOUTS.with(|c| c.borrow_mut().0 = btn_cls);

        // Content container subclass passing empty-titlebar `hitTest:` directly to `NSThemeFrame`.
        let container_cls = {
            let existing = class("ModelDiveContainer");
            if !existing.is_null() {
                existing
            } else {
                let cname = CString::new("ModelDiveContainer").unwrap();
                let ccls = unsafe { objc_allocateClassPair(class("NSView"), cname.as_ptr(), 0) };
                add(ccls, "hitTest:", container_hit_test as *const c_void, "@@:{CGPoint=dd}");
                unsafe { objc_registerClassPair(ccls) };
                ccls
            }
        };

        // Our view class: layer-updating (IOSurface directly on CALayer.contents) for tear-free,
        // zero-copy live resize without AppKit CABackingStore reallocations or stretching.
        let cls = {
            let existing = class("ModelDiveView");
            if !existing.is_null() {
                existing
            } else {
                let name = CString::new("ModelDiveView").unwrap();
                let cls = unsafe { objc_allocateClassPair(class("NSView"), name.as_ptr(), 0) };
                add(cls, "wantsUpdateLayer", yes as *const c_void, "B@:");
                add(cls, "updateLayer", update_layer as *const c_void, "v@:");
                add(cls, "hitTest:", view_hit_test as *const c_void, "@@:{CGPoint=dd}");
                add(cls, "syncCarveouts:", sync_carveouts_deferred as *const c_void, "v@:@");
                add(cls, "wakeTimer:", wake_timer_fired as *const c_void, "v@:@");
                add(cls, "viewDidEndLiveResize", did_end_live_resize as *const c_void, "v@:");
                add(cls, "viewDidChangeBackingProperties", view_did_change_backing_properties as *const c_void, "v@:");
                add(cls, "viewDidChangeEffectiveAppearance", view_did_change_effective_appearance as *const c_void, "v@:");
                add(cls, "accessibilityOptionsChanged:", accessibility_options_changed as *const c_void, "v@:@");
                add(cls, "windowShouldClose:", window_should_close as *const c_void, "B@:@");
                add(cls, "windowDidResize:", window_did_resize as *const c_void, "v@:@");
                add(cls, "windowWillMove:", window_will_move as *const c_void, "v@:@");
                add(cls, "windowDidMove:", window_did_move as *const c_void, "v@:@");
                add(cls, "checkTopEdgeSnap:", check_top_edge_snap as *const c_void, "v@:@");
                add(cls, "windowWillUseStandardFrame:defaultFrame:", window_will_use_standard_frame as *const c_void, "{CGRect={CGPoint=dd}{CGSize=dd}}@:@{CGRect={CGPoint=dd}{CGSize=dd}}");
                add(cls, "windowWillEnterFullScreen:", window_will_enter_full_screen as *const c_void, "v@:@");
                add(cls, "windowDidEnterFullScreen:", window_did_enter_full_screen as *const c_void, "v@:@");
                add(cls, "windowWillExitFullScreen:", window_will_exit_full_screen as *const c_void, "v@:@");
                add(cls, "windowDidExitFullScreen:", window_did_exit_full_screen as *const c_void, "v@:@");
                add(cls, "windowWillClose:", window_will_close as *const c_void, "v@:@");
                add(cls, "windowDidResignKey:", window_did_resign_key as *const c_void, "v@:@");
                add(cls, "applicationDidResignActive:", app_did_resign_active as *const c_void, "v@:@");
                add(cls, "applicationWillTerminate:", app_will_terminate as *const c_void, "v@:@");
                add(cls, "isFlipped", yes as *const c_void, "B@:");
                add(cls, "mouseDownCanMoveWindow", yes as *const c_void, "B@:");
                add(cls, "acceptsFirstResponder", yes as *const c_void, "B@:");
                add(cls, "acceptsFirstMouse:", yes1 as *const c_void, "B@:@");
                add(cls, "mouseDown:", mouse_down as *const c_void, "v@:@");
                add(cls, "mouseUp:", mouse_up as *const c_void, "v@:@");
                add(cls, "mouseDragged:", mouse_moved as *const c_void, "v@:@");
                add(cls, "mouseMoved:", mouse_moved as *const c_void, "v@:@");
                add(cls, "rightMouseDown:", right_down as *const c_void, "v@:@");
                add(cls, "scrollWheel:", scroll_wheel as *const c_void, "v@:@");
                add(cls, "magnifyWithEvent:", magnify as *const c_void, "v@:@");
                add(cls, "keyDown:", key_down as *const c_void, "v@:@");
                add(cls, "flagsChanged:", flags_changed as *const c_void, "v@:@");
                add(cls, "performKeyEquivalent:", key_equivalent as *const c_void, "B@:@");
                // NSTextInputClient methods for dead keys and CJK/Arabic/accent IME composition.
                add(cls, "insertText:replacementRange:", ime_insert_text as *const c_void, "v@:@{_NSRange=QQ}");
                add(cls, "setMarkedText:selectedRange:replacementRange:", ime_set_marked_text as *const c_void, "v@:@{_NSRange=QQ}{_NSRange=QQ}");
                add(cls, "unmarkText", ime_unmark_text as *const c_void, "v@:");
                add(cls, "hasMarkedText", ime_has_marked_text as *const c_void, "B@:");
                add(cls, "markedRange", ime_marked_range as *const c_void, "{_NSRange=QQ}@:");
                add(cls, "selectedRange", ime_selected_range as *const c_void, "{_NSRange=QQ}@:");
                add(cls, "validAttributesForMarkedText", ime_valid_attributes as *const c_void, "@@:");
                add(cls, "attributedSubstringForProposedRange:actualRange:", ime_attributed_substring as *const c_void, "@@:{_NSRange=QQ}^{_NSRange=QQ}");
                add(cls, "characterIndexForPoint:", ime_character_index as *const c_void, "Q@:{CGPoint=dd}");
                add(cls, "firstRectForCharacterRange:actualRange:", ime_first_rect as *const c_void, "{CGRect={CGPoint=dd}{CGSize=dd}}@:{_NSRange=QQ}^{_NSRange=QQ}");
                add(cls, "doCommandBySelector:", ime_do_command as *const c_void, "v@::");
                let ime_proto = unsafe { objc_getProtocol(c"NSTextInputClient".as_ptr()) };
                if !ime_proto.is_null() {
                    unsafe { class_addProtocol(cls, ime_proto) };
                }
                add(cls, "menuOpen:", menu_open as *const c_void, "v@:@");
                add(cls, "menuImport:", menu_import as *const c_void, "v@:@");
                add(cls, "menuExport:", menu_export as *const c_void, "v@:@");
                add(cls, "menuFill:", menu_fill as *const c_void, "v@:@");
                add(cls, "menuSettings:", menu_settings as *const c_void, "v@:@");
                add(cls, "menuUndo:", menu_undo as *const c_void, "v@:@");
                add(cls, "menuRedo:", menu_redo as *const c_void, "v@:@");
                add(cls, "menuCut:", menu_cut as *const c_void, "v@:@");
                add(cls, "menuCopy:", menu_copy as *const c_void, "v@:@");
                add(cls, "menuPaste:", menu_paste as *const c_void, "v@:@");
                add(cls, "menuSelectAll:", menu_select_all as *const c_void, "v@:@");
                add(cls, "tick:", tick as *const c_void, "v@:@");
                add(cls, "applicationShouldTerminateAfterLastWindowClosed:", yes1 as *const c_void, "B@:@");
                add(cls, "draggingEntered:", dragging_entered as *const c_void, "Q@:@");
                add(cls, "application:openURLs:", open_urls as *const c_void, "v@:@@");
                add(cls, "performDragOperation:", perform_drag as *const c_void, "B@:@");
                add_ax_methods(cls);
                unsafe { objc_registerClassPair(cls) };
                cls
            }
        };

        let frame = NsRect { origin: Point { x: 0.0, y: 0.0 }, size: Size { w: width, h: height } };
        let window = msg!(Id; class("NSWindow"), "alloc");
        // Titled, closable, miniaturisable, resizable, full-size content.
        let style = 1usize | 2 | 4 | 8 | (1 << 15);
        let window = msg!(Id; window, "initWithContentRect:styleMask:backing:defer:", frame => NsRect, style => usize, 2usize => usize, false => bool);
        // FullScreenPrimary (1 << 7) | FullScreenAllowsTiling (1 << 11) | Primary (1 << 16) so
        // Full Screen, Split View, Stage Manager, and macOS Fill/Tile menus treat this window as primary.
        msg!((); window, "setCollectionBehavior:", (1usize << 7) | (1usize << 11) | (1usize << 16) => usize);
        msg!((); window, "setTitle:", ns_string(title) => Id);
        msg!((); window, "setTitlebarAppearsTransparent:", true => bool);
        // The content view draws its own top bar; keep the system title out of it (1 = hidden).
        msg!((); window, "setTitleVisibility:", 1isize => isize);
        msg!((); window, "setMovableByWindowBackground:", false => bool);
        // Attach a unified NSToolbar (owned by Platform so we can detach in Full Screen and restore
        // on exit) so traffic lights centre vertically in our 52pt top bar and WindowServer builds
        // a full native titlebar drag region (enabling edge-drag Fill & Tile).
        let toolbar = msg!(Id; msg!(Id; class("NSToolbar"), "alloc"), "initWithIdentifier:", ns_string("ModelDiveToolbar") => Id);
        msg!((); window, "setToolbar:", toolbar => Id);
        if msg!(bool; window, "respondsToSelector:", sel("setToolbarStyle:") => Sel) {
            msg!((); window, "setToolbarStyle:", 3isize => isize); // NSWindowToolbarStyleUnified
        }
        if msg!(bool; window, "respondsToSelector:", sel("setTitlebarSeparatorStyle:") => Sel) {
            msg!((); window, "setTitlebarSeparatorStyle:", 1isize => isize); // NSTitlebarSeparatorStyleNone
        }
        msg!((); window, "setMinSize:", Size { w: 680.0, h: 500.0 } => Size);
        msg!((); window, "center");
        if std::env::var_os("MODELDIVE_PREFER_RETINA").is_some_and(|v| !v.is_empty() && v != "0") {
            let screens = msg!(Id; class("NSScreen"), "screens");
            let count = msg!(usize; screens, "count");
            let mut best_vis: Option<(f64, NsRect)> = None;
            for i in 0..count {
                let sc = msg!(Id; screens, "objectAtIndex:", i => usize);
                if sc.is_null() {
                    continue;
                }
                let s = msg!(f64; sc, "backingScaleFactor");
                let vis = msg_rect!(sc, "visibleFrame");
                if best_vis.is_none_or(|(bs, _)| s > bs) {
                    best_vis = Some((s, vis));
                }
            }
            if let Some((_, vis)) = best_vis {
                let mut wf = msg_rect!(window, "frame");
                wf.size.w = width.min(vis.size.w);
                wf.size.h = height.min(vis.size.h);
                wf.origin.x = vis.origin.x + (vis.size.w - wf.size.w) * 0.5;
                wf.origin.y = vis.origin.y + (vis.size.h - wf.size.h) * 0.5;
                msg!((); window, "setFrame:display:", wf => NsRect, false => bool);
            }
        }
        msg!((); window, "setAcceptsMouseMovedEvents:", true => bool);
        let view = msg!(Id; msg!(Id; cls, "alloc"), "initWithFrame:", frame => NsRect);
        // The content view is a plain layer-backed container: our view fills it, and a CAMetalLayer
        // view sits below ours for GPU content composited straight into the window (`surface`).
        let container = msg!(Id; msg!(Id; container_cls, "alloc"), "initWithFrame:", frame => NsRect);
        msg!((); container, "setWantsLayer:", true => bool);
        msg!((); container, "setLayerContentsRedrawPolicy:", 0isize => isize); // Never
        msg!((); view, "setWantsLayer:", true => bool);
        msg!((); view, "setLayerContentsRedrawPolicy:", 2isize => isize); // DuringViewResize
        msg!((); view, "setLayerContentsPlacement:", 11isize => isize); // TopLeft (no stretching)
        msg!((); view, "setAutoresizingMask:", 18usize => usize); // width | height sizable
        msg!((); container, "addSubview:", view => Id);
        msg!((); view, "release");
        msg!((); window, "setContentView:", container => Id);
        msg!((); container, "release");
        msg!((); window, "setDelegate:", view => Id);
        let view_layer = msg!(Id; view, "layer");
        if !view_layer.is_null() {
            msg!((); view_layer, "setNeedsDisplayOnBoundsChange:", true => bool);
            msg!((); view_layer, "setMasksToBounds:", true => bool);
        }
        surface::install(container, view);
        msg!((); window, "makeFirstResponder:", view => Id);
        let types = msg!(Id; class("NSArray"), "arrayWithObject:", ns_string("public.file-url") => Id);
        msg!((); view, "registerForDraggedTypes:", types => Id);
        msg!((); window, "registerForDraggedTypes:", types => Id);
        msg!((); ns_app, "setDelegate:", view => Id);
        let ws = msg!(Id; class("NSWorkspace"), "sharedWorkspace");
        if !ws.is_null() {
            let nc = msg!(Id; ws, "notificationCenter");
            if !nc.is_null() {
                msg!((); nc, "addObserver:selector:name:object:",
                    view => Id,
                    sel("accessibilityOptionsChanged:") => Sel,
                    ns_string("NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification") => Id,
                    std::ptr::null_mut::<c_void>() => Id);
            }
        }

        // A tick in step with the display (60 or 120 times a second) for animations and finished
        // background work; paused automatically when idle so idle CPU stays near 0%.
        // IMPORTANT: CoreFoundation compares `kCFRunLoopCommonModes` by pointer identity, so we
        // MUST pass the real framework constant (never a freshly allocated `ns_string(...)`).
        let run_loop = msg!(Id; class("NSRunLoop"), "mainRunLoop");
        let common = unsafe { kCFRunLoopCommonModes };
        let (ticker, ticker_is_link) = if msg!(bool; view, "respondsToSelector:", sel("displayLinkWithTarget:selector:") => Sel) {
            let link = msg!(Id; view, "displayLinkWithTarget:selector:", view => Id, sel("tick:") => Sel);
            if msg!(bool; link, "respondsToSelector:", sel("setPreferredFrameRateRange:") => Sel) {
                let range = CAFrameRateRange { minimum: 60.0, maximum: 120.0, preferred: 120.0 };
                msg!((); link, "setPreferredFrameRateRange:", range => CAFrameRateRange);
            }
            msg!((); link, "addToRunLoop:forMode:", run_loop => Id, common => Id);
            msg!(Id; link, "retain");
            (link, true)
        } else {
            let timer = msg!(Id; class("NSTimer"), "timerWithTimeInterval:target:selector:userInfo:repeats:",
                1.0 / 60.0 => f64, view => Id, sel("tick:") => Sel, std::ptr::null_mut::<c_void>() => Id, true => bool);
            msg!((); run_loop, "addTimer:forMode:", timer => Id, common => Id);
            msg!(Id; timer, "retain");
            (timer, false)
        };

        PLATFORM.with(|p| {
            *p.borrow_mut() = Some(Platform {
                app,
                canvas: Canvas::new(1, 1, 2.0),
                text: Text::new(),
                state: UiState::default(),
                input: Input::default(),
                window,
                view,
                toolbar,
                ticker,
                ticker_is_link,
                ticker_paused: false,
                wake_timer: std::ptr::null_mut(),
                surfaces: SurfacePool::new(),
                started: std::time::Instant::now(),
                title: title.to_string(),
                last_bg: None,
                last_cursor: None,
                last_presented: (0, 0),
                last_render: None,
                dirty: true,
            })
        });

        msg!((); window, "makeKeyAndOrderFront:", std::ptr::null_mut::<c_void>() => Id);
        msg!((); ns_app, "activateIgnoringOtherApps:", true => bool);
    }
    msg!((); ns_app, "run");
}

/// Video recording: frames from the canvas go to an H.264 MP4 through AVFoundation's writer,
/// encoded by the media engine.
pub mod video {
    use super::*;
    use crate::canvas::{Canvas, Rect};

    #[link(name = "AVFoundation", kind = "framework")]
    extern "C" {
        static AVVideoCodecKey: Id;
        static AVVideoCodecTypeH264: Id;
        static AVVideoWidthKey: Id;
        static AVVideoHeightKey: Id;
        static AVVideoCompressionPropertiesKey: Id;
        static AVVideoAverageBitRateKey: Id;
        static AVMediaTypeVideo: Id;
        static AVFileTypeMPEG4: Id;
    }
    #[link(name = "CoreVideo", kind = "framework")]
    extern "C" {
        fn CVPixelBufferPoolCreatePixelBuffer(alloc: *const c_void, pool: Id, out: *mut Id) -> i32;
        fn CVPixelBufferLockBaseAddress(pb: Id, flags: u64) -> i32;
        fn CVPixelBufferUnlockBaseAddress(pb: Id, flags: u64) -> i32;
        fn CVPixelBufferGetBaseAddress(pb: Id) -> *mut u8;
        fn CVPixelBufferGetBytesPerRow(pb: Id) -> usize;
        fn CVPixelBufferGetHeight(pb: Id) -> usize;
        fn CVPixelBufferRelease(pb: Id);
    }
    #[link(name = "CoreMedia", kind = "framework")]
    extern "C" {}
    extern "C" {
        static _NSConcreteGlobalBlock: c_void;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CMTime {
        value: i64,
        timescale: i32,
        flags: u32,
        epoch: i64,
    }

    fn time(ms: i64) -> CMTime {
        CMTime { value: ms, timescale: 1000, flags: 1, epoch: 0 }
    }

    fn number(v: i64) -> Id {
        msg!(Id; class("NSNumber"), "numberWithLongLong:", v => i64)
    }

    fn dict(pairs: &[(Id, Id)]) -> Id {
        let d = msg!(Id; class("NSMutableDictionary"), "dictionary");
        for &(k, v) in pairs {
            msg!((); d, "setObject:forKey:", v => Id, k => Id);
        }
        d
    }

    pub struct Recorder {
        writer: Id,
        input: Id,
        adaptor: Id,
        pub width: usize,
        pub height: usize,
        half: bool,
        started: Option<f64>,
        last: f64,
        fps: f64,
        pub frames: usize,
        pub path: std::path::PathBuf,
    }

    impl Recorder {
        /// Start a recording of `width`×`height` output pixels (made even) at up to `fps`.
        pub fn start(path: &std::path::Path, width: usize, height: usize, fps: usize, half: bool) -> Result<Recorder, String> {
            let _pool = Pool::new();
            super::surface::capturing();
            let (width, height) = (width & !1, height & !1);
            if width < 16 || height < 16 {
                return Err("The area to record is too small.".into());
            }
            let _ = std::fs::remove_file(path);
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            let url = msg!(Id; class("NSURL"), "fileURLWithPath:", ns_string(&path.display().to_string()) => Id);
            let mut err: Id = std::ptr::null_mut();
            let writer = msg!(Id; msg!(Id; class("AVAssetWriter"), "alloc"), "initWithURL:fileType:error:", url => Id, unsafe { AVFileTypeMPEG4 } => Id, &mut err as *mut Id => *mut Id);
            if writer.is_null() {
                return Err("The video writer could not start.".into());
            }
            // About 0.15 bits per pixel per frame: crisp for interface graphics.
            let bitrate = ((width * height) as f64 * fps as f64 * 0.15).max(4e6) as i64;
            let compression = dict(&[(unsafe { AVVideoAverageBitRateKey }, number(bitrate))]);
            let settings = unsafe { dict(&[(AVVideoCodecKey, AVVideoCodecTypeH264), (AVVideoWidthKey, number(width as i64)), (AVVideoHeightKey, number(height as i64)), (AVVideoCompressionPropertiesKey, compression)]) };
            let input = msg!(Id; class("AVAssetWriterInput"), "assetWriterInputWithMediaType:outputSettings:", unsafe { AVMediaTypeVideo } => Id, settings => Id);
            msg!((); input, "setExpectsMediaDataInRealTime:", true => bool);
            let attrs = dict(&[
                (ns_string("PixelFormatType"), number(0x42475241)), // kCVPixelFormatType_32BGRA
                (ns_string("Width"), number(width as i64)),
                (ns_string("Height"), number(height as i64)),
            ]);
            let adaptor = msg!(Id; class("AVAssetWriterInputPixelBufferAdaptor"), "assetWriterInputPixelBufferAdaptorWithAssetWriterInput:sourcePixelBufferAttributes:", input => Id, attrs => Id);
            if !msg!(bool; writer, "canAddInput:", input => Id) {
                msg!((); writer, "release");
                return Err("The video writer refused the video settings.".into());
            }
            msg!((); writer, "addInput:", input => Id);
            if !msg!(bool; writer, "startWriting") {
                msg!((); writer, "release");
                return Err("The video writer could not open the file.".into());
            }
            let f: unsafe extern "C" fn(Id, Sel, CMTime) = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
            unsafe { f(writer, sel("startSessionAtSourceTime:"), time(0)) };
            // `writer` came from `alloc` + `init...` (+1 owned already); `input` and `adaptor` are autoreleased.
            msg!(Id; input, "retain");
            msg!(Id; adaptor, "retain");
            Ok(Recorder { writer, input, adaptor, width, height, half, started: None, last: -1.0, fps: fps as f64, frames: 0, path: path.to_path_buf() })
        }

        /// Add the part of the canvas inside `region` (logical units) as the frame at `seconds`.
        pub fn frame(&mut self, canvas: &Canvas, region: Rect, seconds: f64) {
            let _pool = Pool::new();
            let start = *self.started.get_or_insert(seconds);
            let t = seconds - start;
            if self.frames > 0 && t - self.last < 0.9 / self.fps {
                return;
            }
            if !msg!(bool; self.input, "isReadyForMoreMediaData") {
                return;
            }
            let pool = msg!(Id; self.adaptor, "pixelBufferPool");
            if pool.is_null() {
                return;
            }
            let mut pb: Id = std::ptr::null_mut();
            let appended = unsafe {
                if CVPixelBufferPoolCreatePixelBuffer(std::ptr::null(), pool, &mut pb) != 0 || pb.is_null() {
                    return;
                }
                if CVPixelBufferLockBaseAddress(pb, 0) != 0 {
                    CVPixelBufferRelease(pb);
                    return;
                }
                let base = CVPixelBufferGetBaseAddress(pb);
                let stride = CVPixelBufferGetBytesPerRow(pb);
                let pb_h = CVPixelBufferGetHeight(pb);
                let min_stride = self.width.checked_mul(4);
                let total_bytes = self.height.checked_mul(stride);
                let writable = !base.is_null()
                    && (base as usize).is_multiple_of(4)
                    && stride.is_multiple_of(4)
                    && min_stride.is_some_and(|ms| stride >= ms)
                    && total_bytes.is_some()
                    && pb_h >= self.height;
                if writable {
                    let s = if canvas.scale.is_finite() && canvas.scale > 0.0 { canvas.scale } else { 1.0 };
                    let rx = if region.x.is_finite() { (region.x * s).round().max(0.0) } else { 0.0 };
                    let ry = if region.y.is_finite() { (region.y * s).round().max(0.0) } else { 0.0 };
                    let x0 = (rx as usize).min(canvas.w);
                    let y0 = (ry as usize).min(canvas.h);
                    let k = if self.half { 2usize } else { 1usize };
                    for y in 0..self.height {
                        let row = std::slice::from_raw_parts_mut(base.add(y * stride) as *mut u32, self.width);
                        let sy_opt = y.checked_mul(k).and_then(|dy| y0.checked_add(dy));
                        for (x, out) in row.iter_mut().enumerate() {
                            let sx_opt = x.checked_mul(k).and_then(|dx| x0.checked_add(dx));
                            *out = match (sx_opt, sy_opt) {
                                (Some(sx), Some(sy))
                                    if sx.checked_add(k).is_some_and(|ex| ex <= canvas.w)
                                        && sy.checked_add(k).is_some_and(|ey| ey <= canvas.h) =>
                                {
                                    if k == 1 {
                                        canvas.row(sy)[sx] | 0xFF00_0000
                                    } else {
                                        // Average a 2×2 block.
                                        let mut acc = [0u32; 3];
                                        for dy in 0..2 {
                                            let srow = canvas.row(sy + dy);
                                            for dx in 0..2 {
                                                let v = srow[sx + dx];
                                                acc[0] += (v >> 16) & 255;
                                                acc[1] += (v >> 8) & 255;
                                                acc[2] += v & 255;
                                            }
                                        }
                                        0xFF00_0000 | ((acc[0] / 4) << 16) | ((acc[1] / 4) << 8) | (acc[2] / 4)
                                    }
                                }
                                _ => 0xFF00_0000,
                            };
                        }
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, 0);
                let ok = if writable {
                    let f: unsafe extern "C" fn(Id, Sel, Id, CMTime) -> bool = std::mem::transmute(objc_msgSend as *const c_void);
                    f(self.adaptor, sel("appendPixelBuffer:withPresentationTime:"), pb, time((t * 1000.0).round() as i64))
                } else {
                    false
                };
                CVPixelBufferRelease(pb);
                ok
            };
            if appended {
                self.last = t;
                self.frames += 1;
            }
            super::surface::capturing();
        }

        /// Close the file without blocking the UI thread for multi-second AVFoundation flushes.
        /// On a background thread waits until writing finishes; on the main thread waits up to
        /// 150 ms and hands off any remaining flush to a worker thread that retains the writer
        /// handles until `AVAssetWriter` completes.
        pub fn finish(mut self) -> Result<std::path::PathBuf, String> {
            let _pool = Pool::new();
            self.begin_finish();
            let is_main = msg!(bool; class("NSThread"), "isMainThread");
            let wait_limit = if is_main {
                std::time::Duration::from_millis(150)
            } else {
                std::time::Duration::from_secs(20)
            };
            let t0 = std::time::Instant::now();
            // AVAssetWriterStatusWriting = 1; transitions atomically to 2 (Completed), 3 (Failed), or 4 (Cancelled).
            while msg!(isize; self.writer, "status") == 1 && t0.elapsed() < wait_limit {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let status = msg!(isize; self.writer, "status");
            if is_main && status == 1 && self.frames > 0 {
                // Still flushing: hand ownership of the ObjC handles to a background finalizer
                // thread so the UI thread never freezes while AVFoundation finishes writing moov.
                let w = std::mem::replace(&mut self.writer, std::ptr::null_mut()) as usize;
                let i = std::mem::replace(&mut self.input, std::ptr::null_mut()) as usize;
                let a = std::mem::replace(&mut self.adaptor, std::ptr::null_mut()) as usize;
                let path = std::mem::take(&mut self.path);
                std::thread::spawn(move || {
                    let _pool = Pool::new();
                    let writer = w as Id;
                    let input = i as Id;
                    let adaptor = a as Id;
                    let bg_start = std::time::Instant::now();
                    while !writer.is_null() && msg!(isize; writer, "status") == 1 && bg_start.elapsed().as_secs() < 20 {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    if !adaptor.is_null() {
                        msg!((); adaptor, "release");
                    }
                    if !input.is_null() {
                        msg!((); input, "release");
                    }
                    if !writer.is_null() {
                        msg!((); writer, "release");
                    }
                });
                return Ok(path);
            }
            self.release_handles();
            // AVAssetWriterStatusCompleted = 2
            if status == 2 && self.frames > 0 {
                Ok(std::mem::take(&mut self.path))
            } else {
                Err(format!("The video could not be finished (status {status}, {} frames).", self.frames))
            }
        }

        fn begin_finish(&mut self) {
            extern "C" fn finished(_block: *const c_void) {}
            #[repr(C)]
            struct Descriptor {
                reserved: usize,
                size: usize,
            }
            #[repr(C)]
            struct Block {
                isa: *const c_void,
                flags: i32,
                reserved: i32,
                invoke: extern "C" fn(*const c_void),
                descriptor: *const Descriptor,
            }
            unsafe impl Sync for Block {}
            static DESCRIPTOR: Descriptor = Descriptor { reserved: 0, size: std::mem::size_of::<Block>() };
            // Stateless global block in static storage; completion is polled per-instance via
            // `AVAssetWriter.status` so concurrent or overlapping recorders never share mutable state.
            static BLOCK: Block = Block {
                isa: std::ptr::addr_of!(_NSConcreteGlobalBlock),
                flags: 1 << 28,
                reserved: 0,
                invoke: finished,
                descriptor: &DESCRIPTOR,
            };
            msg!((); self.input, "markAsFinished");
            msg!((); self.writer, "finishWritingWithCompletionHandler:", &BLOCK as *const Block as Id => Id);
        }

        fn release_handles(&mut self) {
            if !self.adaptor.is_null() {
                msg!((); self.adaptor, "release");
                self.adaptor = std::ptr::null_mut();
            }
            if !self.input.is_null() {
                msg!((); self.input, "release");
                self.input = std::ptr::null_mut();
            }
            if !self.writer.is_null() {
                msg!((); self.writer, "release");
                self.writer = std::ptr::null_mut();
            }
        }
    }

    impl Drop for Recorder {
        fn drop(&mut self) {
            self.release_handles();
        }
    }
}

/// Drive a running app window from outside: `script` steps ("move X,Y", "down X,Y", "drag X,Y",
/// "up X,Y", "wheel X,Y,DY", "pinch X,Y,M", "wait MS", "frame PATH" (the app's drawn frame),
/// "capture PATH" (screencapture of the window); points in the content view) are handed to the
/// app one at a time through its `MODELDIVE_GESTURES` file. `info` is its `MODELDIVE_WINDOW_INFO`
/// file. Returns a log line per step.
pub fn post_events(info: &str, _pid: i32, script: &str, gestures: Option<&str>) -> Vec<String> {
    // Real CGEvents posted to the app's process (CGEventPostToPid) were silently dropped on the
    // test machine (no Accessibility grant), so every step goes through the app's
    // MODELDIVE_GESTURES file: mouse steps become NSEvents sent through the window's own
    // dispatch, wheel and pinch go to the view's scrollWheel: / magnifyWithEvent: methods.
    let mut log = Vec::new();
    let Some(g) = gestures else { return vec!["no gesture file given".into()] };
    let num = std::fs::read_to_string(info).ok().and_then(|s| s.split_whitespace().next().map(str::to_string)).unwrap_or_default();
    for step in script.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (kind, rest) = step.split_once(' ').unwrap_or((step, ""));
        let ok = match kind {
            "wait" => {
                std::thread::sleep(std::time::Duration::from_millis(rest.trim().parse().unwrap_or(100)));
                true
            }
            "capture" => std::process::Command::new("screencapture").args(["-x", "-o", "-l", &num, rest.trim()]).status().is_ok_and(|s| s.success()),
            _ => {
                let line = match kind {
                    "frame" => format!("shot {}", rest.trim()),
                    "wheel" => {
                        let v: Vec<&str> = rest.split(',').map(str::trim).collect();
                        format!("scroll {},{},0,{}", v.first().unwrap_or(&"0"), v.get(1).unwrap_or(&"0"), v.get(2).unwrap_or(&"0"))
                    }
                    "type" | "key" => format!("{kind} {rest}"),
                    k => format!("{k} {}", rest.replace(' ', "")),
                };
                let _ = std::fs::write(g, line + "\n");
                // Wait until the app has taken it.
                let mut taken = false;
                for _ in 0..200 {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    if !std::path::Path::new(g).exists() {
                        taken = true;
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(60));
                taken
            }
        };
        log.push(format!("{step}: {}", if ok { "ok" } else { "FAILED" }));
    }
    log
}

// ---------------------------------------------------------------------------------------------
// Accessibility (NSAccessibility): the frame's `a11y::Node`s as `NSAccessibilityElement`s.

use crate::a11y::{Action, Node, Role};

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
}
#[link(name = "AppKit", kind = "framework")]
extern "C" {
    fn NSAccessibilityPostNotification(element: Id, notification: Id);
    static NSAccessibilityFocusedUIElementChangedNotification: Id;
    static NSAccessibilityValueChangedNotification: Id;
    static NSAccessibilitySelectedTextChangedNotification: Id;
}

thread_local! {
    /// One element per node id, kept across frames so VoiceOver's cursor stays on its element.
    static AX: RefCell<std::collections::HashMap<u64, Id>> = RefCell::new(std::collections::HashMap::new());
    /// Per-node text snapshot `(value, caret_char_idx, selection_char_range)` for VoiceOver text APIs.
    static AX_TEXT: RefCell<std::collections::HashMap<u64, (String, Option<usize>, Option<(usize, usize)>)>> =
        RefCell::new(std::collections::HashMap::new());
    /// True while `ax_sync` is pushing state into elements (prevents `setAccessibilityValue:` recursion).
    static AX_SYNCING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The tree the elements were last updated from, and the focus last announced.
    static AX_LAST: RefCell<(Vec<Node>, Option<u64>)> = const { RefCell::new((Vec::new(), None)) };
    static AX_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static AX_FOCUS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static AX_CLASS: std::cell::Cell<Id> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    /// Requests made without a window (tests): drained by `take_ax_actions`.
    static AX_QUEUE: RefCell<Vec<(u64, Action)>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` inside a fresh autorelease pool and return an autoreleased `Id` safely into the caller's pool.
fn ax_autoreleased(f: impl FnOnce() -> Id) -> Id {
    let retained = {
        let _pool = Pool::new();
        let obj = f();
        if !obj.is_null() {
            msg!(Id; obj, "retain");
        }
        obj
    };
    if retained.is_null() {
        retained
    } else {
        msg!(Id; retained, "autorelease")
    }
}

fn ax_id(el: Id) -> Option<u64> {
    rust_string(msg!(Id; el, "accessibilityIdentifier")).strip_prefix("md-").and_then(|s| s.parse().ok())
}

fn ax_queue(el: Id, a: Action) -> bool {
    let Some(id) = ax_id(el) else { return false };
    let view = with(|p| {
        p.state.a11y_actions.push((id, a));
        p.dirty = true;
        p.view
    });
    match view {
        Some(v) => redraw(v),
        None => AX_QUEUE.with(|q| q.borrow_mut().push((id, a))),
    }
    true
}

fn char_idx_to_utf16(s: &str, idx: usize) -> usize {
    s.chars().take(idx).map(char::len_utf16).sum()
}

fn slice_utf16(s: &str, range: NsRange) -> String {
    let units: Vec<u16> = s.encode_utf16().collect();
    let start = range.location.min(units.len());
    let end = start.saturating_add(range.length).min(units.len());
    String::from_utf16_lossy(&units[start..end])
}

/// Requests made through elements while no window runs (for tests).
pub fn take_ax_actions() -> Vec<(u64, Action)> {
    AX_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

extern "C" fn ax_press(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Press)
}
extern "C" fn ax_increment(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Increment)
}
extern "C" fn ax_decrement(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Decrement)
}
extern "C" fn ax_set_focused(this: Id, _: Sel, on: bool) {
    let _pool = Pool::new();
    if on {
        ax_queue(this, Action::Focus);
    }
}
extern "C" fn ax_is_focused(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    let id = ax_id(this);
    id.is_some() && id == AX_FOCUS.with(|f| f.get())
}

extern "C" fn ax_set_value(this: Id, _: Sel, val: Id) {
    let _pool = Pool::new();
    let mut sup = ObjcSuper { receiver: this, super_class: class("NSAccessibilityElement") };
    unsafe {
        let f: unsafe extern "C" fn(*mut ObjcSuper, Sel, Id) = std::mem::transmute(objc_msgSendSuper as *const c_void);
        f(&mut sup, sel("setAccessibilityValue:"), val);
    }
    if AX_SYNCING.with(|s| s.get()) {
        return;
    }
    if !val.is_null() && msg!(bool; val, "isKindOfClass:", class("NSString") => Id) {
        if let Some(id) = ax_id(this) {
            let s = rust_string(val);
            let view = with(|p| {
                p.state.a11y_set_values.push((id, s));
                p.dirty = true;
                p.view
            });
            if let Some(v) = view {
                redraw(v);
            }
        }
    }
}

extern "C" fn ax_num_chars(this: Id, _: Sel) -> isize {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return 0 };
    AX_TEXT.with(|t| {
        t.borrow()
            .get(&id)
            .map_or(0, |(s, _, _)| s.encode_utf16().count() as isize)
    })
}

extern "C" fn ax_selected_text_range(this: Id, _: Sel) -> NsRange {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return NsRange { location: 0, length: 0 } };
    AX_TEXT.with(|t| {
        let map = t.borrow();
        let Some((s, caret, sel_range)) = map.get(&id) else {
            return NsRange { location: 0, length: 0 };
        };
        if let Some((a, b)) = *sel_range {
            let u0 = char_idx_to_utf16(s, a);
            let u1 = char_idx_to_utf16(s, b);
            NsRange { location: u0, length: u1.saturating_sub(u0) }
        } else if let Some(c) = *caret {
            NsRange { location: char_idx_to_utf16(s, c), length: 0 }
        } else {
            NsRange { location: 0, length: 0 }
        }
    })
}

extern "C" fn ax_visible_char_range(this: Id, _: Sel) -> NsRange {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return NsRange { location: 0, length: 0 } };
    AX_TEXT.with(|t| {
        t.borrow()
            .get(&id)
            .map_or(NsRange { location: 0, length: 0 }, |(s, _, _)| NsRange {
                location: 0,
                length: s.encode_utf16().count(),
            })
    })
}

extern "C" fn ax_selected_text(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        let Some(id) = ax_id(this) else { return ns_string("") };
        let s = AX_TEXT.with(|t| {
            let map = t.borrow();
            let Some((text, _, Some((a, b)))) = map.get(&id) else {
                return String::new();
            };
            text.chars().skip(*a).take(b.saturating_sub(*a)).collect()
        });
        ns_string(&s)
    })
}

extern "C" fn ax_string_for_range(this: Id, _: Sel, range: NsRange) -> Id {
    ax_autoreleased(|| {
        let Some(id) = ax_id(this) else { return ns_string("") };
        let s = AX_TEXT.with(|t| {
            let map = t.borrow();
            map.get(&id).map_or_else(String::new, |(text, _, _)| slice_utf16(text, range))
        });
        ns_string(&s)
    })
}

fn ax_class() -> Id {
    AX_CLASS.with(|c| {
        if c.get().is_null() {
            let name = CString::new("ModelDiveAXElement").unwrap();
            let cls = unsafe { objc_allocateClassPair(class("NSAccessibilityElement"), name.as_ptr(), 0) };
            add(cls, "accessibilityPerformPress", ax_press as *const c_void, "B@:");
            add(cls, "accessibilityPerformIncrement", ax_increment as *const c_void, "B@:");
            add(cls, "accessibilityPerformDecrement", ax_decrement as *const c_void, "B@:");
            add(cls, "setAccessibilityFocused:", ax_set_focused as *const c_void, "v@:B");
            add(cls, "isAccessibilityFocused", ax_is_focused as *const c_void, "B@:");
            add(cls, "setAccessibilityValue:", ax_set_value as *const c_void, "v@:@");
            add(cls, "accessibilityNumberOfCharacters", ax_num_chars as *const c_void, "q@:");
            add(cls, "accessibilitySelectedTextRange", ax_selected_text_range as *const c_void, "{_NSRange=QQ}@:");
            add(cls, "accessibilityVisibleCharacterRange", ax_visible_char_range as *const c_void, "{_NSRange=QQ}@:");
            add(cls, "accessibilitySelectedText", ax_selected_text as *const c_void, "@@:");
            add(cls, "accessibilityStringForRange:", ax_string_for_range as *const c_void, "@@:{_NSRange=QQ}");
            unsafe { objc_registerClassPair(cls) };
            c.set(cls);
        }
        c.get()
    })
}

fn ns_array(items: &[Id]) -> Id {
    msg!(Id; class("NSArray"), "arrayWithObjects:count:", items.as_ptr() => *const Id, items.len() => usize)
}

fn set_str(el: Id, setter: &str, s: &str) {
    let ns = ns_string(s);
    msg!((); el, setter, ns => Id);
}

/// Logical rect (y down, in the view) → screen rect (y up), when the view is in a window.
fn screen_rect(view: Id, r: crate::canvas::Rect) -> NsRect {
    let local = NsRect { origin: Point { x: r.x as f64, y: r.y as f64 }, size: Size { w: r.w as f64, h: r.h as f64 } };
    if view.is_null() {
        return local;
    }
    let window = msg!(Id; view, "window");
    if window.is_null() {
        return local;
    }
    let in_window = msg_rect!(view, "convertRect:toView:", local => NsRect, std::ptr::null_mut::<c_void>() => Id);
    msg_rect!(window, "convertRectToScreen:", in_window => NsRect)
}

/// Bring the elements up to date with `nodes` (parents: their parent node's element, else `view`)
/// and return the window-level elements.
fn ax_sync(view: Id, nodes: &[Node], focus: Option<u64>) -> Vec<Id> {
    AX_FOCUS.with(|f| f.set(focus));
    let cls = ax_class();
    // Prepare elements and parent/child wiring while holding `AX.borrow_mut()`, then drop the
    // borrow BEFORE sending ObjC accessibility messages (VoiceOver may synchronously query back).
    let (prepared, top, stale) = AX.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        let live: std::collections::HashSet<u64> = nodes.iter().map(|n| n.id).collect();
        let mut stale = Vec::new();
        m.retain(|k, e| {
            let keep = live.contains(k);
            if !keep {
                stale.push(*e);
            }
            keep
        });
        for n in nodes {
            m.entry(n.id).or_insert_with(|| msg!(Id; msg!(Id; cls, "alloc"), "init"));
        }
        let mut by_parent: std::collections::HashMap<u64, Vec<Id>> = std::collections::HashMap::new();
        let mut top = Vec::new();
        for n in nodes {
            let Some(&el) = m.get(&n.id) else { continue };
            match n.parent {
                Some(p) if live.contains(&p) => by_parent.entry(p).or_default().push(el),
                _ => top.push(el),
            }
        }
        let prepared: Vec<(Id, Id, Vec<Id>, Node)> = nodes
            .iter()
            .filter_map(|n| {
                let el = *m.get(&n.id)?;
                let parent = n.parent.and_then(|p| m.get(&p).copied()).unwrap_or(view);
                let kids = by_parent.remove(&n.id).unwrap_or_default();
                Some((el, parent, kids, n.clone()))
            })
            .collect();
        (prepared, top, stale)
    });
    for el in stale {
        if !el.is_null() {
            msg!((); el, "release");
        }
    }
    AX_TEXT.with(|t| {
        if let Ok(mut t) = t.try_borrow_mut() {
            t.clear();
            for (_, _, _, n) in &prepared {
                if matches!(n.role, Role::TextField | Role::TextArea) {
                    t.insert(n.id, (n.value.clone().unwrap_or_default(), n.caret, n.selection));
                }
            }
        }
    });
    struct SyncGuard;
    impl Drop for SyncGuard {
        fn drop(&mut self) {
            AX_SYNCING.with(|s| s.set(false));
        }
    }
    AX_SYNCING.with(|s| s.set(true));
    let _sync_guard = SyncGuard;
    for (el, parent, kids, n) in prepared {
        let (role, sub) = n.role.ax_role();
        set_str(el, "setAccessibilityRole:", role);
        if let Some(s) = sub {
            set_str(el, "setAccessibilitySubrole:", s);
        } else {
            msg!((); el, "setAccessibilitySubrole:", std::ptr::null_mut::<c_void>() => Id);
        }
        set_str(el, "setAccessibilityIdentifier:", &format!("md-{}", n.id));
        set_str(el, "setAccessibilityLabel:", &n.label);
        match (n.role, &n.value) {
            (Role::Slider, Some(v)) => {
                let num = |x: f64| msg!(Id; class("NSNumber"), "numberWithDouble:", x => f64);
                msg!((); el, "setAccessibilityValue:", num(v.parse().unwrap_or(0.0)) => Id);
                if let Some((lo, hi)) = n.range {
                    msg!((); el, "setAccessibilityMinValue:", num(lo as f64) => Id);
                    msg!((); el, "setAccessibilityMaxValue:", num(hi as f64) => Id);
                }
            }
            (Role::CheckBox, Some(v)) => {
                let num = msg!(Id; class("NSNumber"), "numberWithInteger:", (v == "1") as isize => isize);
                msg!((); el, "setAccessibilityValue:", num => Id);
            }
            (Role::Tab, _) => {
                let num = msg!(Id; class("NSNumber"), "numberWithInteger:", n.selected as isize => isize);
                msg!((); el, "setAccessibilityValue:", num => Id);
            }
            (_, Some(v)) => set_str(el, "setAccessibilityValue:", v),
            (_, None) => msg!((); el, "setAccessibilityValue:", std::ptr::null_mut::<c_void>() => Id),
        }
        msg!((); el, "setAccessibilityEnabled:", n.enabled => bool);
        msg!((); el, "setAccessibilitySelected:", n.selected => bool);
        msg!((); el, "setAccessibilityFrame:", screen_rect(view, n.rect) => NsRect);
        msg!((); el, "setAccessibilityParent:", parent => Id);
        if !kids.is_empty() {
            msg!((); el, "setAccessibilityChildren:", ns_array(&kids) => Id);
        } else {
            msg!((); el, "setAccessibilityChildren:", std::ptr::null_mut::<c_void>() => Id);
        }
    }
    top
}

fn ax_tree(view: Id) -> (Vec<Node>, Option<u64>) {
    let needs_build = with(|p| p.state.a11y_tree.is_empty() && p.state.a11y_skip).unwrap_or(false);
    if needs_build && !view.is_null() {
        render_frame(view, false);
    }
    with(|p| (p.state.a11y_tree.clone(), p.state.focus)).unwrap_or_default()
}

extern "C" fn view_ax_children(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let (nodes, focus) = ax_tree(this);
        let top = ax_sync(this, &nodes, focus);
        AX_LAST.with(|l| *l.borrow_mut() = (nodes, focus));
        ns_array(&top)
    })
}

extern "C" fn view_ax_role(_: Id, _: Sel) -> Id {
    ax_autoreleased(|| ns_string("AXGroup"))
}

extern "C" fn view_ax_label(_: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        let title = with(|p| p.title.clone()).unwrap_or_default();
        ns_string(&title)
    })
}

extern "C" fn view_ax_focused(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let (nodes, focus) = ax_tree(this);
        if AX.with(|m| m.borrow().is_empty()) {
            ax_sync(this, &nodes, focus);
        }
        focus.and_then(|f| AX.with(|m| m.borrow().get(&f).copied())).unwrap_or(this)
    })
}

extern "C" fn view_ax_hit(this: Id, _: Sel, screen: Point) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let window = msg!(Id; this, "window");
        if window.is_null() {
            return this;
        }
        let r = msg_rect!(window, "convertRectFromScreen:", NsRect { origin: screen, size: Size::default() } => NsRect);
        let local = msg!(Point; this, "convertPoint:fromView:", r.origin => Point, std::ptr::null_mut::<c_void>() => Id);
        let (nodes, focus) = ax_tree(this);
        if AX.with(|m| m.borrow().is_empty()) {
            ax_sync(this, &nodes, focus);
        }
        crate::a11y::hit(&nodes, local.x as f32, local.y as f32)
            .and_then(|n| AX.with(|m| m.borrow().get(&n.id).copied()))
            .unwrap_or(this)
    })
}

/// Register the view's NSAccessibility methods.
fn add_ax_methods(cls: Id) {
    add(cls, "accessibilityChildren", view_ax_children as *const c_void, "@@:");
    add(cls, "accessibilityRole", view_ax_role as *const c_void, "@@:");
    add(cls, "accessibilityLabel", view_ax_label as *const c_void, "@@:");
    add(cls, "accessibilityFocusedUIElement", view_ax_focused as *const c_void, "@@:");
    add(cls, "accessibilityHitTest:", view_ax_hit as *const c_void, "@@:{CGPoint=dd}");
    // Container view exposes its child `ModelDiveAXElement`s directly instead of acting as an opaque leaf.
    add(cls, "isAccessibilityElement", no as *const c_void, "B@:");
}

/// After a frame: once a screen reader has asked for the elements, keep them current and announce
/// focus, value, and text-selection changes. Costs nothing while no assistive app is listening.
fn ax_after_frame(view: Id) {
    if !AX_ACTIVE.with(|a| a.get()) {
        return;
    }
    let _pool = Pool::new();
    let (nodes, focus) = ax_tree(view);
    let (changed, focus_moved, value_of, sel_of) = AX_LAST.with(|l| {
        let l = l.borrow();
        let value_changed = focus.and_then(|f| {
            let now = nodes.iter().find(|n| n.id == f)?;
            let was = l.0.iter().find(|n| n.id == f)?;
            (now.value != was.value).then_some(f)
        });
        let sel_changed = focus.and_then(|f| {
            let now = nodes.iter().find(|n| n.id == f)?;
            let was = l.0.iter().find(|n| n.id == f)?;
            (now.caret != was.caret || now.selection != was.selection).then_some(f)
        });
        (l.0 != nodes, l.1 != focus, value_changed, sel_changed)
    });
    if !changed && !focus_moved {
        return;
    }
    ax_sync(view, &nodes, focus);
    AX_LAST.with(|l| *l.borrow_mut() = (nodes, focus));
    let el = |f: u64| AX.with(|m| m.borrow().get(&f).copied());
    if focus_moved {
        if let Some(e) = focus.and_then(el) {
            unsafe { NSAccessibilityPostNotification(e, NSAccessibilityFocusedUIElementChangedNotification) };
        }
    }
    if let Some(e) = value_of.and_then(el) {
        unsafe { NSAccessibilityPostNotification(e, NSAccessibilityValueChangedNotification) };
    }
    if let Some(e) = sel_of.and_then(el) {
        unsafe { NSAccessibilityPostNotification(e, NSAccessibilitySelectedTextChangedNotification) };
    }
}

/// Walk an element through the NSAccessibility protocol, as an assistive app sees it:
/// "AXRole[/AXSubrole] "label" = value" per line, children indented.
pub(crate) fn ax_dump(el: Id, depth: usize, out: &mut String) {
    let s = |sel_name: &str| -> String {
        let v = msg!(Id; el, sel_name);
        if v.is_null() { String::new() } else { rust_string(msg!(Id; v, "description")) }
    };
    let role = s("accessibilityRole");
    let sub = s("accessibilitySubrole");
    out.push_str(&"  ".repeat(depth));
    out.push_str(&role);
    if !sub.is_empty() {
        out.push('/');
        out.push_str(&sub);
    }
    out.push_str(&format!(" {:?}", s("accessibilityLabel")));
    let value = s("accessibilityValue");
    if !value.is_empty() {
        out.push_str(&format!(" = {value:?}"));
    }
    if msg!(bool; el, "isAccessibilityFocused") {
        out.push_str(" [focused]");
    }
    if msg!(bool; el, "respondsToSelector:", sel("accessibilityPerformPress") => Sel) && role != "AXGroup" {
        out.push_str(" [press]");
    }
    out.push('\n');
    let kids = msg!(Id; el, "accessibilityChildren");
    if !kids.is_null() {
        for i in 0..msg!(usize; kids, "count") {
            ax_dump(msg!(Id; kids, "objectAtIndex:", i => usize), depth + 1, out);
        }
    }
}

/// The `a11y OUT` verification hook: the live view's tree through NSAccessibility, plus whether
/// this process could read other apps' trees (AXIsProcessTrusted; never prompts).
fn ax_hook_dump(view: Id, out: &str) {
    let mut s = format!("AXIsProcessTrusted: {}\n", unsafe { AXIsProcessTrusted() });
    ax_dump(view, 0, &mut s);
    let _ = std::fs::write(out, s);
}

/// The `axpress LABEL` hook: press the first element with that label, as VoiceOver's VO-Space.
fn ax_hook_press(view: Id, label: &str) -> bool {
    fn find(el: Id, label: &str) -> Option<Id> {
        let l = msg!(Id; el, "accessibilityLabel");
        if !l.is_null() && rust_string(l) == label && msg!(bool; el, "respondsToSelector:", sel("accessibilityPerformPress") => Sel) {
            return Some(el);
        }
        let kids = msg!(Id; el, "accessibilityChildren");
        if kids.is_null() {
            return None;
        }
        (0..msg!(usize; kids, "count")).find_map(|i| find(msg!(Id; kids, "objectAtIndex:", i => usize), label))
    }
    find(view, label).is_some_and(|e| msg!(bool; e, "accessibilityPerformPress"))
}

#[cfg(test)]
mod ax_tests {
    use super::*;
    use crate::canvas::Rect;

    /// The NSAccessibility side without a window: elements built from a tree answer role, label,
    /// value and children through the protocol, and a press comes back as an action.
    #[test]
    fn elements_answer_the_accessibility_protocol() {
        let pool = msg!(Id; msg!(Id; class("NSAutoreleasePool"), "alloc"), "init");
        let mut ok = Node::new(1, Role::Button, "Open model", Rect::new(10.0, 10.0, 80.0, 24.0));
        ok.focused = true;
        let mut sl = Node::new(2, Role::Slider, "", Rect::new(10.0, 40.0, 100.0, 20.0));
        sl.value = Some("0.25".into());
        sl.range = Some((0.0, 1.0));
        let tabs = Node::new(3, Role::TabGroup, "", Rect::new(10.0, 70.0, 200.0, 24.0));
        let mut t1 = Node::new(4, Role::Tab, "Chat", Rect::new(10.0, 70.0, 100.0, 24.0));
        t1.parent = Some(3);
        t1.selected = true;
        let mut t2 = Node::new(5, Role::Tab, "Look", Rect::new(110.0, 70.0, 100.0, 24.0));
        t2.parent = Some(3);
        let mut tf = Node::new(6, Role::TextField, "Prompt", Rect::new(10.0, 100.0, 200.0, 28.0));
        tf.value = Some("hello 🌍".into());
        tf.caret = Some(7);
        tf.selection = Some((6, 7));
        let top = ax_sync(std::ptr::null_mut(), &[ok, sl, tabs, t1, t2, tf], Some(1));
        assert_eq!(top.len(), 4);
        let mut s = String::new();
        for e in &top {
            ax_dump(*e, 0, &mut s);
        }
        assert!(s.contains("AXButton \"Open model\" [focused] [press]"), "{s}");
        assert!(s.contains("AXSlider \"\" = \"0.25\""), "{s}");
        assert!(s.contains("AXTabGroup") && s.contains("  AXRadioButton/AXTabButton \"Chat\" = \"1\""), "{s}");
        assert!(msg!(bool; top[0], "accessibilityPerformPress"));
        assert_eq!(take_ax_actions(), vec![(1, Action::Press)]);
        // Text range properties use UTF-16 code units ("hello " = 6, 🌍 = 2 -> total 8).
        let tf_el = top[3];
        assert_eq!(msg!(isize; tf_el, "accessibilityNumberOfCharacters"), 8);
        let sel_r = msg!(NsRange; tf_el, "accessibilitySelectedTextRange");
        assert_eq!((sel_r.location, sel_r.length), (6, 2));
        assert_eq!(rust_string(msg!(Id; tf_el, "accessibilitySelectedText")), "🌍");
        assert_eq!(rust_string(msg!(Id; tf_el, "accessibilityStringForRange:", NsRange { location: 0, length: 5 } => NsRange)), "hello");
        assert_eq!(ansi_keycode_char(9), Some('v'));
        assert_eq!(ansi_keycode_char(50), Some('`'));
        msg!((); pool, "drain");
    }
}

/// GPU content composited straight into the window: a `CAMetalLayer` in a view below ours, placed
/// under a rectangle the canvas leaves transparent. The canvas (labels, panels, the rest of the
/// app) is drawn over it by the window server; nothing is read back from the GPU.
pub mod surface {
    use super::*;
    use std::cell::Cell;

    #[link(name = "QuartzCore", kind = "framework")]
    extern "C" {}

    thread_local! {
        static CONTAINER: Cell<Id> = const { Cell::new(std::ptr::null_mut()) };
        static VIEW: Cell<Id> = const { Cell::new(std::ptr::null_mut()) };
        static METAL: Cell<Id> = const { Cell::new(std::ptr::null_mut()) };
        static LAYER: Cell<Id> = const { Cell::new(std::ptr::null_mut()) };
        static DISPLAYING: Cell<bool> = const { Cell::new(false) };
        static USED: Cell<bool> = const { Cell::new(false) };
        static SHOWN: Cell<bool> = const { Cell::new(false) };
        static LAST_RECT: Cell<(f64, f64, f64, f64, f64, usize, usize)> = const { Cell::new((0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)) };
    }
    static CAPTURE_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Seconds since boot: the clock of `NSEvent.timestamp`, `CACurrentMediaTime`, Metal's
    /// `GPUEndTime` and `MTLDrawable.presentedTime`.
    pub fn uptime() -> f64 {
        msg!(f64; msg!(Id; class("NSProcessInfo"), "processInfo"), "systemUptime")
    }

    /// Something reads the canvas pixels (a video recording): GPU content must be in them, so
    /// `layer` answers None for the next half second.
    pub fn capturing() {
        CAPTURE_AT.store((uptime() * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn install(container: Id, view: Id) {
        CONTAINER.with(|c| c.set(container));
        VIEW.with(|c| c.set(view));
        let layer = msg!(Id; class("CAMetalLayer"), "layer");
        if !layer.is_null() {
            msg!((); layer, "setPixelFormat:", 80usize => usize); // BGRA8Unorm
            msg!((); layer, "setFramebufferOnly:", true => bool);
            msg!((); layer, "setPresentsWithTransaction:", true => bool);
            msg!((); layer, "setOpaque:", true => bool);
            let frame = NsRect { origin: Point::default(), size: Size { w: 1.0, h: 1.0 } };
            let metal = msg!(Id; msg!(Id; class("NSView"), "alloc"), "initWithFrame:", frame => NsRect);
            msg!((); metal, "setLayer:", layer => Id);
            msg!((); metal, "setWantsLayer:", true => bool);
            msg!((); metal, "setHidden:", true => bool);
            // Below our view: NSWindowBelow = -1.
            msg!((); container, "addSubview:positioned:relativeTo:", metal => Id, -1isize => isize, view => Id);
            msg!((); metal, "release");
            METAL.with(|c| c.set(metal));
            LAYER.with(|c| c.set(layer));
            SHOWN.with(|s| s.set(false));
        }
    }

    pub(super) fn reset() {
        CONTAINER.with(|c| c.set(std::ptr::null_mut()));
        VIEW.with(|c| c.set(std::ptr::null_mut()));
        METAL.with(|c| c.set(std::ptr::null_mut()));
        LAYER.with(|c| c.set(std::ptr::null_mut()));
        SHOWN.with(|s| s.set(false));
        USED.with(|u| u.set(false));
        LAST_RECT.with(|l| l.set((0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)));
    }

    pub(super) fn begin_frame(displaying: bool) {
        DISPLAYING.with(|d| d.set(displaying));
        USED.with(|u| u.set(false));
    }

    pub(super) fn is_shown() -> bool {
        SHOWN.with(Cell::get)
    }

    /// After the app's frame (display pass only): hide the layer when nobody drew into it.
    pub(super) fn end_frame(displaying: bool) {
        if !displaying {
            return;
        }
        let used = USED.with(Cell::get);
        let metal = METAL.with(Cell::get);
        if !metal.is_null() && used != SHOWN.with(Cell::get) {
            msg!((); class("CATransaction"), "begin");
            msg!((); class("CATransaction"), "setDisableActions:", true => bool);
            msg!((); metal, "setHidden:", !used => bool);
            msg!((); class("CATransaction"), "commit");
            SHOWN.with(|s| s.set(used));
        }
    }

    /// A `CAMetalLayer` covering `r` (view points, y down) with a drawable of `px` pixels, for
    /// this frame; the caller presents into it with `presentsWithTransaction` (so it lands in
    /// the same window update as the canvas) and leaves `r` transparent in the canvas. None
    /// outside AppKit's display pass, while the canvas is being recorded, or with
    /// `MODELDIVE_SCENE_READBACK=1`.
    pub fn layer(r: crate::canvas::Rect, px: (usize, usize)) -> Option<*mut c_void> {
        let container = CONTAINER.with(Cell::get);
        let view = VIEW.with(Cell::get);
        let metal = METAL.with(Cell::get);
        let layer = LAYER.with(Cell::get);
        if container.is_null() || metal.is_null() || layer.is_null() || !DISPLAYING.with(Cell::get) || std::env::var_os("MODELDIVE_SCENE_READBACK").is_some() || px.0 == 0 || px.1 == 0 {
            return None;
        }
        let now_ms = (uptime() * 1000.0) as u64;
        let cap_ms = CAPTURE_AT.load(std::sync::atomic::Ordering::Relaxed);
        if cap_ms > 0 && now_ms.saturating_sub(cap_ms) < 500 {
            return None;
        }
        let container_h = msg_rect!(container, "bounds").size.h;
        let key = (r.x as f64, r.y as f64, r.w as f64, r.h as f64, container_h, px.0, px.1);
        let needs_show = !SHOWN.with(Cell::get);
        let needs_rect = LAST_RECT.with(Cell::get) != key;
        if needs_rect || needs_show {
            msg!((); class("CATransaction"), "begin");
            msg!((); class("CATransaction"), "setDisableActions:", true => bool);
            if needs_rect {
                LAST_RECT.with(|l| l.set(key));
                let local = NsRect { origin: Point { x: r.x as f64, y: r.y as f64 }, size: Size { w: r.w as f64, h: r.h as f64 } };
                let f = msg_rect!(view, "convertRect:toView:", local => NsRect, container => Id);
                msg!((); metal, "setFrame:", f => NsRect);
                let win = msg!(Id; view, "window");
                let scale = if !win.is_null() {
                    msg!(f64; win, "backingScaleFactor").max(1.0)
                } else {
                    px.0 as f64 / (r.w as f64).max(1.0)
                };
                msg!((); layer, "setContentsScale:", scale => f64);
                msg!((); layer, "setDrawableSize:", Size { w: px.0 as f64, h: px.1 as f64 } => Size);
            }
            if needs_show {
                msg!((); metal, "setHidden:", false => bool);
                SHOWN.with(|s| s.set(true));
            }
            msg!((); class("CATransaction"), "commit");
        }
        USED.with(|u| u.set(true));
        Some(layer)
    }
}
