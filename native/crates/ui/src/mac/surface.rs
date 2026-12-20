//! IOSurface / Metal shared-texture helpers.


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
