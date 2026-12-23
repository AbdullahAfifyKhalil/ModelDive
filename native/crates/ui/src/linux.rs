//! The Linux window: native Wayland (`wayland_linux`, tried first when `WAYLAND_DISPLAY` is set
//! and `MODELDIVE_X11 != 1`) with automatic fallback to X11 through Xlib, with no wrapper
//! libraries.
//!
//! One top-level window. Events become an `Input`; a frame is drawn by asking the app to paint
//! onto our canvas and putting it on the window with `XPutImage`. Frames come at 60 Hz while
//! something moves (an animation, a running job, a held button) and only on events otherwise;
//! between frames the process waits on the X connection with `poll`, so it is idle when idle.
//!
//! What is covered: mouse, keyboard (with an input method for composed and non-Latin text),
//! wheel scrolling, Ctrl + wheel zoom, the CLIPBOARD selection both ways, cursors, scale from
//! `Xft.dpi`, dark mode from GNOME/GTK settings, file dialogs through `zenity` or `kdialog`,
//! files dropped from a file manager (XDND, `text/uri-list`) and the `_NET_WM_ICON` icon.
//!
//! Every declaration is annotated with the C prototype it matches. The code cannot be run on
//! the machine that wrote it, so the signatures and structure layouts were checked against the
//! Xlib headers (64-bit layout) rather than by running.

#![allow(non_snake_case, non_upper_case_globals, clippy::upper_case_acronyms)]

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};

use crate::canvas::Canvas;
use crate::text::Text;
use crate::ui::{Cursor, Input, Key, Theme, Ui, UiState};
use crate::App;

// ---------------------------------------------------------------------------------------------
// Xlib types and structures

type Display = c_void;
type Window = c_ulong;
type Drawable = c_ulong;
type Atom = c_ulong;
type Time = c_ulong;
type XCursor = c_ulong;
type KeySym = c_ulong;
type Bool = c_int;
type Status = c_int;
type GC = *mut c_void;
type Visual = c_void;
type XIM = *mut c_void;
type XIC = *mut c_void;

/// `XEvent` is a union of 24 longs; each event kind below is read from the same bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct XEvent {
    data: [c_long; 24],
}

impl XEvent {
    fn kind(&self) -> c_int {
        self.data[0] as c_int
    }
    /// View the union as one of the event structures.
    fn as_<T>(&self) -> &T {
        unsafe { &*(self as *const XEvent as *const T) }
    }
}

/// `typedef struct { int type; Display *display; XID resourceid; unsigned long serial;
/// unsigned char error_code; unsigned char request_code; unsigned char minor_code; } XErrorEvent;`
#[repr(C)]
struct XErrorEvent {
    type_: c_int,
    display: *mut Display,
    resourceid: c_ulong,
    serial: c_ulong,
    error_code: u8,
    request_code: u8,
    minor_code: u8,
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window window;
/// Window root; Window subwindow; Time time; int x, y; int x_root, y_root; unsigned int state;
/// unsigned int keycode; Bool same_screen; } XKeyEvent;`
#[repr(C)]
struct XKeyEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: Time,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    keycode: c_uint,
    same_screen: Bool,
}

/// `XButtonEvent`: as `XKeyEvent` with `unsigned int button` in place of `keycode`.
#[repr(C)]
struct XButtonEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: Time,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: Bool,
}

/// `XMotionEvent`: as `XKeyEvent` with `char is_hint` in place of `keycode`.
#[repr(C)]
struct XMotionEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: Time,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    is_hint: c_char,
    same_screen: Bool,
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window event;
/// Window window; int x, y; int width, height; int border_width; Window above; Bool override_redirect; } XConfigureEvent;`
#[repr(C)]
struct XConfigureEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    event: Window,
    window: Window,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    border_width: c_int,
    above: Window,
    override_redirect: Bool,
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window window;
/// Atom message_type; int format; union { char b[20]; short s[10]; long l[5]; } data; } XClientMessageEvent;`
#[repr(C)]
struct XClientMessageEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    window: Window,
    message_type: Atom,
    format: c_int,
    data: [c_long; 5],
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window owner;
/// Window requestor; Atom selection; Atom target; Atom property; Time time; } XSelectionRequestEvent;`
#[repr(C)]
struct XSelectionRequestEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    owner: Window,
    requestor: Window,
    selection: Atom,
    target: Atom,
    property: Atom,
    time: Time,
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window requestor;
/// Atom selection; Atom target; Atom property; Time time; } XSelectionEvent;`
#[repr(C)]
struct XSelectionEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    requestor: Window,
    selection: Atom,
    target: Atom,
    property: Atom,
    time: Time,
}

/// `typedef struct { int type; unsigned long serial; Bool send_event; Display *display; Window window;
/// Atom atom; Time time; int state; } XPropertyEvent;`
#[repr(C)]
struct XPropertyEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: Bool,
    display: *mut Display,
    window: Window,
    atom: Atom,
    time: Time,
    state: c_int,
}

/// `XSetWindowAttributes` (Xlib.h, 64-bit layout).
#[repr(C)]
#[derive(Default)]
struct XSetWindowAttributes {
    background_pixmap: c_ulong,
    background_pixel: c_ulong,
    border_pixmap: c_ulong,
    border_pixel: c_ulong,
    bit_gravity: c_int,
    win_gravity: c_int,
    backing_store: c_int,
    backing_planes: c_ulong,
    backing_pixel: c_ulong,
    save_under: Bool,
    event_mask: c_long,
    do_not_propagate_mask: c_long,
    override_redirect: Bool,
    colormap: c_ulong,
    cursor: XCursor,
}

/// `typedef struct { long flags; int x, y; int width, height; int min_width, min_height; int max_width, max_height;
/// int width_inc, height_inc; struct { int x; int y; } min_aspect, max_aspect; int base_width, base_height;
/// int win_gravity; } XSizeHints;`
#[repr(C)]
#[derive(Default)]
struct XSizeHints {
    flags: c_long,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    min_width: c_int,
    min_height: c_int,
    max_width: c_int,
    max_height: c_int,
    width_inc: c_int,
    height_inc: c_int,
    min_aspect: [c_int; 2],
    max_aspect: [c_int; 2],
    base_width: c_int,
    base_height: c_int,
    win_gravity: c_int,
}

/// Prefix of `XImage` (Xlib.h, 64-bit layout) up to `data` so we can detach our borrowed pixel
/// buffer before calling `XDestroyImage` (freeing both the struct and any `obdata`).
#[repr(C)]
struct XImage {
    width: c_int,
    height: c_int,
    xoffset: c_int,
    format: c_int,
    data: *mut c_char,
}

/// `typedef struct { short x, y; } XPoint;`
#[repr(C)]
struct XPoint {
    x: i16,
    y: i16,
}

/// `struct pollfd { int fd; short events; short revents; };`
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

#[link(name = "X11")]
extern "C" {
    /// `Display *XOpenDisplay(const char *display_name);`
    fn XOpenDisplay(name: *const c_char) -> *mut Display;
    /// `XErrorHandler XSetErrorHandler(int (*handler)(Display *, XErrorEvent *));`
    fn XSetErrorHandler(handler: Option<extern "C" fn(*mut Display, *mut XErrorEvent) -> c_int>) -> Option<extern "C" fn(*mut Display, *mut XErrorEvent) -> c_int>;
    /// `int XCloseDisplay(Display *);`
    fn XCloseDisplay(d: *mut Display) -> c_int;
    /// `int XDefaultScreen(Display *);`
    fn XDefaultScreen(d: *mut Display) -> c_int;
    /// `Window XRootWindow(Display *, int screen_number);`
    fn XRootWindow(d: *mut Display, screen: c_int) -> Window;
    /// `Visual *XDefaultVisual(Display *, int screen_number);`
    fn XDefaultVisual(d: *mut Display, screen: c_int) -> *mut Visual;
    /// `int XDefaultDepth(Display *, int screen_number);`
    fn XDefaultDepth(d: *mut Display, screen: c_int) -> c_int;
    /// `GC XDefaultGC(Display *, int screen_number);`
    fn XDefaultGC(d: *mut Display, screen: c_int) -> GC;
    /// `int XDisplayWidth(Display *, int screen_number);`
    fn XDisplayWidth(d: *mut Display, screen: c_int) -> c_int;
    /// `int XDisplayWidthMM(Display *, int screen_number);`
    fn XDisplayWidthMM(d: *mut Display, screen: c_int) -> c_int;
    /// `int XConnectionNumber(Display *);`
    fn XConnectionNumber(d: *mut Display) -> c_int;
    /// `char *XResourceManagerString(Display *);`
    fn XResourceManagerString(d: *mut Display) -> *const c_char;
    /// `Window XCreateSimpleWindow(Display *, Window parent, int x, int y, unsigned int width, unsigned int height,
    /// unsigned int border_width, unsigned long border, unsigned long background);`
    fn XCreateSimpleWindow(d: *mut Display, parent: Window, x: c_int, y: c_int, w: c_uint, h: c_uint, border_w: c_uint, border: c_ulong, background: c_ulong) -> Window;
    /// `int XChangeWindowAttributes(Display *, Window, unsigned long valuemask, XSetWindowAttributes *);`
    fn XChangeWindowAttributes(d: *mut Display, w: Window, mask: c_ulong, attrs: *mut XSetWindowAttributes) -> c_int;
    /// `int XDestroyWindow(Display *, Window);`
    fn XDestroyWindow(d: *mut Display, w: Window) -> c_int;
    /// `int XSelectInput(Display *, Window, long event_mask);`
    fn XSelectInput(d: *mut Display, w: Window, mask: c_long) -> c_int;
    /// `int XMapWindow(Display *, Window);`
    fn XMapWindow(d: *mut Display, w: Window) -> c_int;
    /// `int XStoreName(Display *, Window, const char *window_name);`
    fn XStoreName(d: *mut Display, w: Window, name: *const c_char) -> c_int;
    /// `int XNextEvent(Display *, XEvent *event_return);`
    fn XNextEvent(d: *mut Display, e: *mut XEvent) -> c_int;
    /// `int XPending(Display *);`
    fn XPending(d: *mut Display) -> c_int;
    /// `Bool XCheckTypedWindowEvent(Display *, Window, int event_type, XEvent *event_return);`
    fn XCheckTypedWindowEvent(d: *mut Display, w: Window, kind: c_int, e: *mut XEvent) -> Bool;
    /// `int XFlush(Display *);`
    fn XFlush(d: *mut Display) -> c_int;
    /// `int XSync(Display *, Bool discard);`
    fn XSync(d: *mut Display, discard: Bool) -> c_int;
    /// `XImage *XCreateImage(Display *, Visual *, unsigned int depth, int format, int offset, char *data,
    /// unsigned int width, unsigned int height, int bitmap_pad, int bytes_per_line);`
    fn XCreateImage(d: *mut Display, v: *mut Visual, depth: c_uint, format: c_int, offset: c_int, data: *mut c_char, w: c_uint, h: c_uint, pad: c_int, bytes_per_line: c_int) -> *mut XImage;
    /// `int XPutImage(Display *, Drawable, GC, XImage *, int src_x, int src_y, int dest_x, int dest_y,
    /// unsigned int width, unsigned int height);`
    fn XPutImage(d: *mut Display, w: Drawable, gc: GC, img: *mut XImage, sx: c_int, sy: c_int, dx: c_int, dy: c_int, width: c_uint, height: c_uint) -> c_int;
    /// `int XDestroyImage(XImage *);`
    fn XDestroyImage(img: *mut XImage) -> c_int;
    /// `int XFree(void *data);`
    fn XFree(p: *mut c_void) -> c_int;
    /// `Bool XTranslateCoordinates(Display *, Window src_w, Window dest_w, int src_x, int src_y,
    /// int *dest_x_return, int *dest_y_return, Window *child_return);`
    fn XTranslateCoordinates(d: *mut Display, src: Window, dest: Window, x: c_int, y: c_int, dx: *mut c_int, dy: *mut c_int, child: *mut Window) -> Bool;
    /// `Atom XInternAtom(Display *, const char *atom_name, Bool only_if_exists);`
    fn XInternAtom(d: *mut Display, name: *const c_char, only_if_exists: Bool) -> Atom;
    /// `Status XSetWMProtocols(Display *, Window, Atom *protocols, int count);`
    fn XSetWMProtocols(d: *mut Display, w: Window, protocols: *const Atom, count: c_int) -> Status;
    /// `void XSetWMNormalHints(Display *, Window, XSizeHints *hints);`
    fn XSetWMNormalHints(d: *mut Display, w: Window, hints: *const XSizeHints);
    /// `int XChangeProperty(Display *, Window, Atom property, Atom type, int format, int mode,
    /// const unsigned char *data, int nelements);`
    fn XChangeProperty(d: *mut Display, w: Window, property: Atom, kind: Atom, format: c_int, mode: c_int, data: *const u8, n: c_int) -> c_int;
    /// `int XGetWindowProperty(Display *, Window, Atom property, long long_offset, long long_length, Bool delete,
    /// Atom req_type, Atom *actual_type_return, int *actual_format_return, unsigned long *nitems_return,
    /// unsigned long *bytes_after_return, unsigned char **prop_return);`
    fn XGetWindowProperty(d: *mut Display, w: Window, property: Atom, offset: c_long, length: c_long, delete: Bool, req_type: Atom, actual_type: *mut Atom, actual_format: *mut c_int, nitems: *mut c_ulong, bytes_after: *mut c_ulong, prop: *mut *mut u8) -> c_int;
    /// `int XDeleteProperty(Display *, Window, Atom);`
    fn XDeleteProperty(d: *mut Display, w: Window, property: Atom) -> c_int;
    /// `int XSetSelectionOwner(Display *, Atom selection, Window owner, Time);`
    fn XSetSelectionOwner(d: *mut Display, selection: Atom, owner: Window, time: Time) -> c_int;
    /// `Window XGetSelectionOwner(Display *, Atom selection);`
    fn XGetSelectionOwner(d: *mut Display, selection: Atom) -> Window;
    /// `int XConvertSelection(Display *, Atom selection, Atom target, Atom property, Window requestor, Time);`
    fn XConvertSelection(d: *mut Display, selection: Atom, target: Atom, property: Atom, requestor: Window, time: Time) -> c_int;
    /// `Status XSendEvent(Display *, Window, Bool propagate, long event_mask, XEvent *event_send);`
    fn XSendEvent(d: *mut Display, w: Window, propagate: Bool, mask: c_long, e: *mut XEvent) -> Status;
    /// `Cursor XCreateFontCursor(Display *, unsigned int shape);`
    fn XCreateFontCursor(d: *mut Display, shape: c_uint) -> XCursor;
    /// `int XFreeCursor(Display *, Cursor);`
    fn XFreeCursor(d: *mut Display, cursor: XCursor) -> c_int;
    /// `int XDefineCursor(Display *, Window, Cursor);`
    fn XDefineCursor(d: *mut Display, w: Window, cursor: XCursor) -> c_int;
    /// `int XLookupString(XKeyEvent *, char *buffer_return, int bytes_buffer, KeySym *keysym_return, XComposeStatus *);`
    fn XLookupString(e: *const XKeyEvent, buf: *mut c_char, len: c_int, keysym: *mut KeySym, status: *mut c_void) -> c_int;
    /// `KeySym XLookupKeysym(XKeyEvent *, int index);`
    fn XLookupKeysym(e: *const XKeyEvent, index: c_int) -> KeySym;
    /// `Bool XSupportsLocale(void);`
    fn XSupportsLocale() -> Bool;
    /// `char *XSetLocaleModifiers(const char *modifier_list);`
    fn XSetLocaleModifiers(modifiers: *const c_char) -> *mut c_char;
    /// `XIM XOpenIM(Display *, XrmDatabase db, char *res_name, char *res_class);`
    fn XOpenIM(d: *mut Display, db: *mut c_void, name: *mut c_char, class: *mut c_char) -> XIM;
    /// `Status XCloseIM(XIM);`
    fn XCloseIM(im: XIM) -> Status;
    /// `XIC XCreateIC(XIM, ...);` (name/value pairs ending with NULL)
    fn XCreateIC(im: XIM, ...) -> XIC;
    /// `char *XSetICValues(XIC, ...);`
    fn XSetICValues(ic: XIC, ...) -> *mut c_char;
    /// `XVaNestedList XVaCreateNestedList(int unused_arg, ...);`
    fn XVaCreateNestedList(dummy: c_int, ...) -> *mut c_void;
    /// `void XDestroyIC(XIC);`
    fn XDestroyIC(ic: XIC);
    /// `void XSetICFocus(XIC);`
    fn XSetICFocus(ic: XIC);
    /// `void XUnsetICFocus(XIC);`
    fn XUnsetICFocus(ic: XIC);
    /// `Bool XFilterEvent(XEvent *, Window);`
    fn XFilterEvent(e: *mut XEvent, w: Window) -> Bool;
    /// `int Xutf8LookupString(XIC, XKeyPressedEvent *, char *buffer_return, int bytes_buffer, KeySym *keysym_return, Status *status_return);`
    fn Xutf8LookupString(ic: XIC, e: *const XKeyEvent, buf: *mut c_char, len: c_int, keysym: *mut KeySym, status: *mut Status) -> c_int;
}

extern "C" {
    /// `char *setlocale(int category, const char *locale);` (LC_CTYPE is 0 on glibc)
    fn setlocale(category: c_int, locale: *const c_char) -> *mut c_char;
    /// `int poll(struct pollfd *fds, nfds_t nfds, int timeout);`
    fn poll(fds: *mut PollFd, n: c_ulong, timeout: c_int) -> c_int;
    /// `int pipe2(int pipefd[2], int flags);`
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    /// `ssize_t read(int fd, void *buf, size_t count);`
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    /// `ssize_t write(int fd, const void *buf, size_t count);`
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    /// `int close(int fd);`
    fn close(fd: c_int) -> c_int;
}

// Event types, masks and constants from X.h / Xlib.h / Xutil.h.
const KeyPress: c_int = 2;
const KeyRelease: c_int = 3;
const ButtonPress: c_int = 4;
const ButtonRelease: c_int = 5;
const MotionNotify: c_int = 6;
const FocusIn: c_int = 9;
const FocusOut: c_int = 10;
const Expose: c_int = 12;
const ConfigureNotify: c_int = 22;
const PropertyNotify: c_int = 28;
const SelectionClear: c_int = 29;
const SelectionRequest: c_int = 30;
const SelectionNotify: c_int = 31;
const ClientMessage: c_int = 33;

const KeyPressMask: c_long = 1 << 0;
const KeyReleaseMask: c_long = 1 << 1;
const ButtonPressMask: c_long = 1 << 2;
const ButtonReleaseMask: c_long = 1 << 3;
const PointerMotionMask: c_long = 1 << 6;
const ExposureMask: c_long = 1 << 15;
const StructureNotifyMask: c_long = 1 << 17;
const SubstructureNotifyMask: c_long = 1 << 19;
const SubstructureRedirectMask: c_long = 1 << 20;
const FocusChangeMask: c_long = 1 << 21;
const PropertyChangeMask: c_long = 1 << 22;

const CWBitGravity: c_ulong = 1 << 4;
const NorthWestGravity: c_int = 1;

const ShiftMask: c_uint = 1 << 0;
const ControlMask: c_uint = 1 << 2;
const Mod1Mask: c_uint = 1 << 3;

const ZPixmap: c_int = 2;
const PropModeReplace: c_int = 0;
const CurrentTime: Time = 0;
const PMinSize: c_long = 1 << 4;
const XA_ATOM: Atom = 4;
const XA_CARDINAL: Atom = 6;
const XA_STRING: Atom = 31;
const POLLIN: i16 = 1;
const POLLOUT: i16 = 4;
const O_CLOEXEC: c_int = 0x80000;
const O_NONBLOCK: c_int = 0x800;
const PropertyNewValue: c_int = 0;

/// Protocol errors reported so far, so a repeating one cannot flood the log.
static X_ERRORS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const X_ERRORS_LOGGED: usize = 16;

/// Xlib's own handler ends the process on any protocol error. Another program closing its window
/// while we answer its paste or drop is one (`BadWindow`), and is no reason to lose running work.
extern "C" fn on_x_error(_display: *mut Display, event: *mut XErrorEvent) -> c_int {
    let seen = X_ERRORS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if seen < X_ERRORS_LOGGED && !event.is_null() {
        let e = unsafe { &*event };
        // `eprintln!` panics when stderr is closed, which must not happen inside a C callback.
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            format!("X11 error {} on request {}.{} (resource {:#x}), ignored\n", e.error_code, e.request_code, e.minor_code, e.resourceid).as_bytes(),
        );
    }
    0
}

static GLOBAL_WAKE_WFD: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// Wake the Wayland or X11 `poll()` loop immediately from any background thread.
pub fn wake() {
    let wfd = GLOBAL_WAKE_WFD.load(std::sync::atomic::Ordering::Acquire);
    if wfd >= 0 {
        let b = [1u8];
        let _ = unsafe { write(wfd, b.as_ptr() as *const c_void, 1) };
    }
}

/// Non-blocking self-pipe shared by Linux background threads (Portal Settings, Portal FileChooser)
/// so the Wayland / X11 `poll()` loop wakes immediately without periodic polling.
pub(crate) struct WakePipe {
    rfd: c_int,
    wfd: c_int,
}

impl WakePipe {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        let mut fds = [-1 as c_int; 2];
        if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC | O_NONBLOCK) } == 0 {
            GLOBAL_WAKE_WFD.store(fds[1], std::sync::atomic::Ordering::Release);
            std::sync::Arc::new(Self { rfd: fds[0], wfd: fds[1] })
        } else {
            std::sync::Arc::new(Self { rfd: -1, wfd: -1 })
        }
    }

    pub(crate) fn read_fd(&self) -> c_int {
        self.rfd
    }

    pub(crate) fn notify(&self) {
        if self.wfd >= 0 {
            let b = [1u8];
            let _ = unsafe { write(self.wfd, b.as_ptr() as *const c_void, 1) };
        }
    }

    pub(crate) fn drain(&self) {
        if self.rfd >= 0 {
            let mut buf = [0u8; 64];
            while unsafe { read(self.rfd, buf.as_mut_ptr() as *mut c_void, buf.len()) } > 0 {}
        }
    }
}

impl Drop for WakePipe {
    fn drop(&mut self) {
        let _ = GLOBAL_WAKE_WFD.compare_exchange(
            self.wfd,
            -1,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        );
        unsafe {
            if self.rfd >= 0 {
                close(self.rfd);
            }
            if self.wfd >= 0 {
                close(self.wfd);
            }
        }
    }
}

// Input method styles (XIMPreeditNothing | XIMStatusNothing) and lookup status.
const XIMPreeditNothing: c_long = 0x0008;
const XIMStatusNothing: c_long = 0x0400;
const XBufferOverflow: Status = -1;

// Keysyms.
const XK_BackSpace: KeySym = 0xff08;
const XK_Tab: KeySym = 0xff09;
const XK_ISO_Left_Tab: KeySym = 0xfe20;
const XK_Return: KeySym = 0xff0d;
const XK_Escape: KeySym = 0xff1b;
const XK_Home: KeySym = 0xff50;
const XK_Left: KeySym = 0xff51;
const XK_Up: KeySym = 0xff52;
const XK_Right: KeySym = 0xff53;
const XK_Down: KeySym = 0xff54;
const XK_Page_Up: KeySym = 0xff55;
const XK_Page_Down: KeySym = 0xff56;
const XK_End: KeySym = 0xff57;
const XK_KP_Enter: KeySym = 0xff8d;
const XK_KP_Home: KeySym = 0xff95;
const XK_KP_Left: KeySym = 0xff96;
const XK_KP_Up: KeySym = 0xff97;
const XK_KP_Right: KeySym = 0xff98;
const XK_KP_Down: KeySym = 0xff99;
const XK_KP_Page_Up: KeySym = 0xff9a;
const XK_KP_Page_Down: KeySym = 0xff9b;
const XK_KP_End: KeySym = 0xff9c;
const XK_KP_Delete: KeySym = 0xff9f;
const XK_F11: KeySym = 0xffc8;
const XK_Delete: KeySym = 0xffff;

// Cursor shapes from cursorfont.h.
const XC_xterm: c_uint = 152;
const XC_fleur: c_uint = 52;
const XC_hand2: c_uint = 60;
const XC_left_ptr: c_uint = 68;
const XC_sb_h_double_arrow: c_uint = 108;

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// The platform state

/// The atoms the window talks about with the window manager, other clients and the clipboard.
struct Atoms {
    wm_delete: Atom,
    wm_protocols: Atom,
    clipboard: Atom,
    utf8: Atom,
    targets: Atom,
    incr: Atom,
    clip_property: Atom,
    net_wm_icon: Atom,
    net_wm_name: Atom,
    net_wm_state: Atom,
    net_wm_state_fullscreen: Atom,
    xdnd_aware: Atom,
    xdnd_enter: Atom,
    xdnd_position: Atom,
    xdnd_status: Atom,
    xdnd_drop: Atom,
    xdnd_leave: Atom,
    xdnd_finished: Atom,
    xdnd_selection: Atom,
    xdnd_type_list: Atom,
    xdnd_action_copy: Atom,
    uri_list: Atom,
}

struct Platform {
    app: Box<dyn App>,
    canvas: Canvas,
    text: Text,
    state: UiState,
    input: Input,
    display: *mut Display,
    window: Window,
    gc: GC,
    visual: *mut Visual,
    depth: c_uint,
    im: XIM,
    ic: XIC,
    last_ime_spot: Option<(i16, i16)>,
    atoms: Atoms,
    started: std::time::Instant,
    title: String,
    dirty: bool,
    resized: bool,
    fullscreen: bool,
    scale: f32,
    /// Window size in pixels, from the last ConfigureNotify.
    size: (usize, usize),
    /// Cached screen-space origin `(x, y)` in pixels, updated on startup and `ConfigureNotify`.
    origin: (c_int, c_int),
    cursor: Option<Cursor>,
    cursors: [XCursor; 5],
    /// Left/right modifier key bitmask (`Shift_L/R`, `Control_L/R`, `Alt_L/R`).
    mods_held: u8,
    /// What we last put on the clipboard; served to whoever asks while we own the selection.
    clipboard: Option<String>,
    /// The previous button press, to recognise a double click.
    last_click: Option<(Time, c_int, c_int)>,
    /// The source window of a drag in progress, if it offers files.
    drag_source: Option<Window>,
    settings: DesktopSettings,
    settings_rx: Option<std::sync::mpsc::Receiver<DesktopSettings>>,
    dialog_rx: Option<std::sync::mpsc::Receiver<DialogResult>>,
    wake: std::sync::Arc<WakePipe>,
    next_wake_at: Option<std::time::Instant>,
    last_frame: std::time::Instant,
    /// The screen root, to place the window on screen for the screen reader.
    root: Window,
    /// The AT-SPI connection once the helper thread has made it (`atspi_linux`).
    atspi: Option<crate::atspi_linux::Bus>,
    atspi_rx: Option<std::sync::mpsc::Receiver<crate::atspi_linux::Bus>>,
}

thread_local! {
    static PLATFORM: RefCell<Option<Platform>> = const { RefCell::new(None) };
    static REQUESTS: RefCell<Vec<Request>> = const { RefCell::new(Vec::new()) };
}

pub(crate) enum Request {
    Open { folders: bool },
    OpenDir,
    Save(String),
}

pub(crate) fn drain_requests() -> Vec<Request> {
    REQUESTS.with(|r| r.borrow_mut().drain(..).collect())
}

/// Ask for a file or folder; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open(folders: bool) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Open { folders }));
}

/// Ask for a folder only; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open_dir() {
    REQUESTS.with(|r| r.borrow_mut().push(Request::OpenDir));
}

/// Ask where to save; the chosen path arrives prefixed with "save:" in `Input::dropped`.
pub fn request_save(name: &str) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Save(name.to_string())));
}

fn with<R>(f: impl FnOnce(&mut Platform) -> R) -> Option<R> {
    PLATFORM.with(|p| p.try_borrow_mut().ok().and_then(|mut p| p.as_mut().map(f)))
}

// ---------------------------------------------------------------------------------------------
// Frames

/// Ask the app for a frame onto the canvas and put it on the window.
fn paint(p: &mut Platform) {
    let (w, h) = p.size;
    if w == 0 || h == 0 {
        return;
    }
    let dark = p.app.appearance().unwrap_or(p.settings.dark);
    p.canvas.resize(w, h, p.scale);
    p.input.time = p.started.elapsed().as_secs_f64();
    let theme = Theme::for_frame_with(dark, p.settings.high_contrast);
    p.state.high_contrast = p.settings.high_contrast;
    p.state.reduced_motion = p.settings.reduced_motion;
    p.state.fullscreen = p.fullscreen;
    p.state.modal_active = false;
    p.state.cursor = None;
    p.state.animating = false;
    p.state.next_wake = None;
    p.state.focus_rect = None;
    p.state.focus_is_text = false;
    p.state.focus_at_frame_start = Some(p.state.focus);
    p.state.popup_alive = false;
    p.state.window_action = None;
    p.state.a11y_skip = p.atspi.is_none();
    p.text.next_frame();
    let input = std::mem::take(&mut p.input);
    let began = std::time::Instant::now();
    {
        let mut ui = Ui { canvas: &mut p.canvas, text: &mut p.text, input: &input, theme: &theme, state: &mut p.state, blocked: None };
        ui.blocked = ui.state.popup.as_ref().map(|_| crate::canvas::Rect::new(-1e6, -1e6, 2e6, 2e6));
        p.app.frame(&mut ui);
        ui.finish();
    }
    p.state.frame_ms = began.elapsed().as_secs_f32() * 1000.0;
    // Update XIM candidate spot location when a text field is focused.
    if !p.ic.is_null() {
        if let Some(fr) = p.state.focus_rect {
            let sx = (fr.x * p.scale).round().clamp(0.0, i16::MAX as f32) as i16;
            let sy = (fr.bottom() * p.scale).round().clamp(0.0, i16::MAX as f32) as i16;
            if p.last_ime_spot != Some((sx, sy)) {
                p.last_ime_spot = Some((sx, sy));
                let spot = XPoint { x: sx, y: sy };
                unsafe {
                    let list = XVaCreateNestedList(0, c"spotLocation".as_ptr(), &spot as *const XPoint, std::ptr::null::<c_void>());
                    if !list.is_null() {
                        let _ = XSetICValues(p.ic, c"preeditAttributes".as_ptr(), list, std::ptr::null::<c_void>());
                        XFree(list);
                    }
                }
            }
        }
    }
    // Keep what lasts: pointer position and button state.
    p.input = Input { mouse: input.mouse, down: input.down, command: input.command, shift: input.shift, option: input.option, ..Default::default() };
    if let Some(s) = p.state.clipboard_out.take() {
        copy(p, s);
    }
    let title = p.app.title();
    if title != p.title {
        set_title(p, &title);
        p.title = title;
    }
    let cursor = p.state.cursor.unwrap_or(Cursor::Arrow);
    if p.cursor != Some(cursor) {
        let i = match cursor {
            Cursor::Arrow => 0,
            Cursor::Hand => 1,
            Cursor::Text => 2,
            Cursor::ResizeH => 3,
            Cursor::Grab => 4,
        };
        unsafe { XDefineCursor(p.display, p.window, p.cursors[i]) };
        p.cursor = Some(cursor);
    }
    let now = std::time::Instant::now();
    p.dirty = p.state.animating || p.app.busy() || crate::probing();
    p.next_wake_at = p.state.next_wake.map(|secs| now + std::time::Duration::from_secs_f64(secs.clamp(0.01, 10.0)));
    p.resized = false;
    p.last_frame = now;
    blit(p);
    crate::drawn_frame();
    if crate::shown_frame() {
        QUIT.with(|q| q.set(true));
    }
    atspi_after_frame(p);
}

fn sync_origin(p: &mut Platform) {
    let (mut x, mut y, mut child) = (0, 0, 0);
    if unsafe { XTranslateCoordinates(p.display, p.window, p.root, 0, 0, &mut x, &mut y, &mut child) } != 0 {
        p.origin = (x, y);
    }
}

/// The screen reader's view of the window: tree, focus, place.
fn atspi_window(p: &Platform) -> crate::atspi_linux::Window<'_> {
    crate::atspi_linux::Window { nodes: &p.state.a11y_tree, focus: p.state.focus, title: &p.title, origin: p.origin, scale: p.scale, size: (p.size.0 as f32 / p.scale, p.size.1 as f32 / p.scale) }
}

/// Take the AT-SPI connection when it is ready and answer what the screen reader asked.
fn atspi_pump(p: &mut Platform) {
    if let Some(rx) = p.atspi_rx.as_ref() {
        match rx.try_recv() {
            Ok(bus) => {
                p.atspi = Some(bus);
                p.atspi_rx = None;
                p.dirty = true;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                p.atspi_rx = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
    let Some(mut bus) = p.atspi.take() else { return };
    // None: the bus went away; screen-reader support stays off until restart.
    if let Some(acts) = bus.pump(&atspi_window(p)) {
        if !acts.is_empty() {
            p.state.a11y_actions.extend(acts);
            p.dirty = true;
        }
        p.atspi = Some(bus);
    }
}

fn atspi_after_frame(p: &mut Platform) {
    let Some(mut bus) = p.atspi.take() else { return };
    if bus.after_frame(&atspi_window(p)) {
        p.atspi = Some(bus);
    }
}

/// Put the canvas on the window. The canvas holds 0xAARRGGBB words, which on a little-endian
/// machine are the B, G, R, A bytes a 24/32-bit ZPixmap image on a TrueColor visual expects.
/// 16-bit (RGB565) and 30-bit (10-bit RGB) displays are converted on the fly so colors stay
/// accurate and no out-of-bounds read occurs.
fn blit(p: &mut Platform) {
    let (w, h) = (p.canvas.w, p.canvas.h);
    if w == 0 || h == 0 {
        return;
    }
    let mut tmp16: Vec<u16> = Vec::new();
    let mut tmp30: Vec<u32> = Vec::new();
    let (data_ptr, pad, stride) = match p.depth {
        24 | 32 => (p.canvas.px.as_mut_ptr() as *mut c_char, 32, (w * 4) as c_int),
        16 => {
            tmp16.reserve(p.canvas.px.len());
            for &px in &p.canvas.px {
                let r = ((px >> 16) & 0xff) as u16;
                let g = ((px >> 8) & 0xff) as u16;
                let b = (px & 0xff) as u16;
                tmp16.push(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
            }
            (tmp16.as_mut_ptr() as *mut c_char, 16, (w * 2) as c_int)
        }
        30 => {
            tmp30.reserve(p.canvas.px.len());
            for &px in &p.canvas.px {
                let r = (px >> 16) & 0xff;
                let g = (px >> 8) & 0xff;
                let b = px & 0xff;
                let r10 = (r << 2) | (r >> 6);
                let g10 = (g << 2) | (g >> 6);
                let b10 = (b << 2) | (b >> 6);
                tmp30.push((3 << 30) | (r10 << 20) | (g10 << 10) | b10);
            }
            (tmp30.as_mut_ptr() as *mut c_char, 32, (w * 4) as c_int)
        }
        _ => return,
    };
    unsafe {
        let image = XCreateImage(p.display, p.visual, p.depth, ZPixmap, 0, data_ptr, w as c_uint, h as c_uint, pad, stride);
        if image.is_null() {
            return;
        }
        XPutImage(p.display, p.window, p.gc, image, 0, 0, 0, 0, w as c_uint, h as c_uint);
        // Detach our borrowed Rust buffer before `XDestroyImage` so Xlib frees `XImage` and
        // any attached `obdata` without freeing `data_ptr`.
        (*image).data = std::ptr::null_mut();
        XDestroyImage(image);
        XFlush(p.display);
    }
}

fn set_title(p: &Platform, title: &str) {
    let c = cstr(title);
    unsafe {
        XStoreName(p.display, p.window, c.as_ptr());
        XChangeProperty(p.display, p.window, p.atoms.net_wm_name, p.atoms.utf8, 8, PropModeReplace, title.as_ptr(), title.len() as c_int);
    }
}

// ---------------------------------------------------------------------------------------------
// Clipboard: the CLIPBOARD selection, as UTF8_STRING with XA_STRING and INCR fallback

fn copy(p: &mut Platform, s: String) {
    p.clipboard = Some(s);
    unsafe { XSetSelectionOwner(p.display, p.atoms.clipboard, p.window, CurrentTime) };
}

/// Request `target` (e.g. `UTF8_STRING` or `XA_STRING`) and read either direct or `INCR` chunks.
unsafe fn paste_target(p: &mut Platform, target: Atom) -> Option<String> {
    XDeleteProperty(p.display, p.window, p.atoms.clip_property);
    XConvertSelection(p.display, p.atoms.clipboard, target, p.atoms.clip_property, p.window, CurrentTime);
    XFlush(p.display);
    let t0 = std::time::Instant::now();
    let mut e = XEvent { data: [0; 24] };
    while t0.elapsed().as_millis() < 500 {
        if XCheckTypedWindowEvent(p.display, p.window, SelectionNotify, &mut e) != 0 {
            let prop = e.as_::<XSelectionEvent>().property;
            if prop == 0 {
                return None;
            }
            let (kind, bytes) = read_property_typed(p.display, p.window, prop, true);
            if kind == p.atoms.incr {
                // Incremental transfer: deleting the property tells the owner to send chunks.
                let mut acc = Vec::new();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                while std::time::Instant::now() < deadline && acc.len() < 16 * 1024 * 1024 {
                    if XCheckTypedWindowEvent(p.display, p.window, PropertyNotify, &mut e) != 0 {
                        let pe: &XPropertyEvent = e.as_();
                        if pe.atom == prop && pe.state == PropertyNewValue {
                            let (_, chunk) = read_property_typed(p.display, p.window, prop, true);
                            if chunk.is_empty() {
                                break;
                            }
                            acc.extend_from_slice(&chunk);
                        }
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
                return Some(if target == XA_STRING {
                    acc.iter().map(|&b| b as char).collect()
                } else {
                    String::from_utf8_lossy(&acc).into_owned()
                });
            }
            return Some(if target == XA_STRING {
                bytes.iter().map(|&b| b as char).collect()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    None
}

/// Ask the selection owner for text (`UTF8_STRING` first, falling back to `XA_STRING` and `INCR`).
fn paste(p: &mut Platform) -> String {
    unsafe {
        let owner = XGetSelectionOwner(p.display, p.atoms.clipboard);
        if owner == 0 {
            return String::new();
        }
        if owner == p.window {
            return p.clipboard.clone().unwrap_or_default();
        }
        if let Some(s) = paste_target(p, p.atoms.utf8) {
            return s;
        }
        paste_target(p, XA_STRING).unwrap_or_default()
    }
}

/// Read a whole property as bytes alongside its actual `Atom` type, optionally deleting it.
fn read_property_typed(display: *mut Display, window: Window, property: Atom, delete: bool) -> (Atom, Vec<u8>) {
    let mut out = Vec::new();
    let mut kind: Atom = 0;
    unsafe {
        let (mut format, mut n, mut after) = (0 as c_int, 0 as c_ulong, 0 as c_ulong);
        let mut data: *mut u8 = std::ptr::null_mut();
        // Up to 16 MB in one go; AnyPropertyType is 0.
        if XGetWindowProperty(display, window, property, 0, 1 << 22, delete as Bool, 0, &mut kind, &mut format, &mut n, &mut after, &mut data) == 0 && !data.is_null() {
            let bytes = match format {
                8 => n as usize,
                16 => n as usize * 2,
                _ => n as usize * std::mem::size_of::<c_long>(),
            };
            out.extend_from_slice(std::slice::from_raw_parts(data, bytes));
            XFree(data as *mut c_void);
        }
    }
    (kind, out)
}

/// Read a whole property as bytes (8-bit data), optionally deleting it on our own window.
fn read_property(display: *mut Display, window: Window, property: Atom, delete: bool) -> Vec<u8> {
    read_property_typed(display, window, property, delete).1
}

/// Another client asked for our clipboard text.
fn selection_request(p: &Platform, req: &XSelectionRequestEvent) {
    let mut property = req.property;
    if property == 0 {
        property = req.target;
    }
    let served = unsafe {
        if req.target == p.atoms.targets {
            let targets = [p.atoms.targets, p.atoms.utf8, XA_STRING];
            XChangeProperty(p.display, req.requestor, property, XA_ATOM, 32, PropModeReplace, targets.as_ptr() as *const u8, targets.len() as c_int);
            true
        } else if req.target == p.atoms.utf8 || req.target == XA_STRING {
            let text = p.clipboard.clone().unwrap_or_default();
            XChangeProperty(p.display, req.requestor, property, req.target, 8, PropModeReplace, text.as_ptr(), text.len() as c_int);
            true
        } else {
            false
        }
    };
    let mut reply = XEvent { data: [0; 24] };
    let se = unsafe { &mut *(&mut reply as *mut XEvent as *mut XSelectionEvent) };
    se.type_ = SelectionNotify;
    se.display = p.display;
    se.requestor = req.requestor;
    se.selection = req.selection;
    se.target = req.target;
    se.property = if served { property } else { 0 };
    se.time = req.time;
    unsafe {
        XSendEvent(p.display, req.requestor, 0, 0, &mut reply);
        XFlush(p.display);
    }
}

// ---------------------------------------------------------------------------------------------
// Drag and drop (XDND version 5): a file manager drags file URIs onto the window

fn client_message(p: &mut Platform, m: &XClientMessageEvent) {
    let a = &p.atoms;
    if m.message_type == a.wm_protocols {
        if m.data[0] as Atom == a.wm_delete && p.app.should_close() {
            p.dirty = false;
            QUIT.with(|q| q.set(true));
        }
    } else if m.message_type == a.xdnd_enter {
        // data[1] bit 0: more than three types, listed in the XdndTypeList property.
        let source = m.data[0] as Window;
        let types: Vec<Atom> = if m.data[1] & 1 != 0 {
            // Never delete `XdndTypeList` on the foreign drag source window.
            read_property(p.display, source, a.xdnd_type_list, false).chunks(std::mem::size_of::<c_ulong>()).map(|c| {
                let mut b = [0u8; 8];
                b[..c.len()].copy_from_slice(c);
                c_ulong::from_ne_bytes(b)
            }).collect()
        } else {
            m.data[2..5].iter().map(|&v| v as Atom).collect()
        };
        p.drag_source = types.contains(&a.uri_list).then_some(source);
    } else if m.message_type == a.xdnd_position {
        let source = m.data[0] as Window;
        let accept = p.drag_source == Some(source);
        // XdndStatus: data = [our window, flags (bit 0 accept), x/y of no-repeat rectangle, w/h, action].
        send_client(p, source, a.xdnd_status, [p.window as c_long, accept as c_long, 0, 0, if accept { a.xdnd_action_copy as c_long } else { 0 }]);
    } else if m.message_type == a.xdnd_leave {
        p.drag_source = None;
    } else if m.message_type == a.xdnd_drop {
        let source = m.data[0] as Window;
        if p.drag_source == Some(source) {
            let time = m.data[2] as Time;
            unsafe {
                XConvertSelection(p.display, a.xdnd_selection, a.uri_list, a.clip_property, p.window, time);
                XFlush(p.display);
            }
            // The data arrives in a SelectionNotify; see `selection_notify`.
        } else {
            send_client(p, source, a.xdnd_finished, [p.window as c_long, 0, 0, 0, 0]);
        }
    }
}

/// A SelectionNotify that is not a paste reply: the dropped file list.
fn selection_notify(p: &mut Platform, se: &XSelectionEvent) {
    if se.selection != p.atoms.xdnd_selection {
        return;
    }
    let Some(source) = p.drag_source.take() else { return };
    if se.property != 0 {
        let data = read_property(p.display, p.window, se.property, true);
        let text = String::from_utf8_lossy(&data);
        p.input.dropped.extend(crate::wayland::parse_uri_list(&text));
        p.dirty = true;
        send_client(p, source, p.atoms.xdnd_finished, [p.window as c_long, 1, p.atoms.xdnd_action_copy as c_long, 0, 0]);
    } else {
        send_client(p, source, p.atoms.xdnd_finished, [p.window as c_long, 0, 0, 0, 0]);
    }
}

fn send_client(p: &Platform, to: Window, kind: Atom, data: [c_long; 5]) {
    let mut e = XEvent { data: [0; 24] };
    let m = unsafe { &mut *(&mut e as *mut XEvent as *mut XClientMessageEvent) };
    m.type_ = ClientMessage;
    m.display = p.display;
    m.window = to;
    m.message_type = kind;
    m.format = 32;
    m.data = data;
    unsafe {
        XSendEvent(p.display, to, 0, 0, &mut e);
        XFlush(p.display);
    }
}

// ---------------------------------------------------------------------------------------------
// Dialogs (XDG Desktop Portal FileChooser + zenity/kdialog fallback), async Portal Settings

/// Result of a non-blocking file/folder dialog running on a background thread.
pub(crate) struct DialogResult {
    pub path: Option<String>,
    pub is_save: bool,
}

/// Try `org.freedesktop.portal.FileChooser` over the session D-Bus.
/// Returns `Some(Ok(path))` if a path was chosen, `Some(Err(()))` if the user cancelled the portal
/// dialog (so we do not pop up a second zenity/kdialog dialog), or `None` if the portal service is
/// unavailable and we should fall back to `zenity`/`kdialog`.
fn portal_choose(directory: bool, save: Option<&str>, open_title: &str) -> Option<Result<String, ()>> {
    use crate::dbus::{decode_file_uri, session::SessionBus, Message, Value};
    static TOKEN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    let mut bus = SessionBus::connect(Some(std::time::Duration::from_secs(5)))?;
    let seq = TOKEN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let token = format!("modeldive_{}_{seq}", std::process::id());
    let sender = bus.unique_name().trim_start_matches(':').replace('.', "_");
    let expected_path = format!("/org/freedesktop/portal/desktop/request/{sender}/{token}");
    let _ = bus.add_match(&format!(
        "type='signal',interface='org.freedesktop.portal.Request',member='Response',path='{expected_path}'"
    ));

    let entry = |k: &str, v: Value| Value::Entry(Box::new(Value::str(k)), Box::new(Value::variant(v)));
    let mut opts: Vec<Value> = vec![
        entry("handle_token", Value::str(token)),
        entry("modal", Value::Bool(true)),
    ];
    let (method, title) = if let Some(name) = save {
        opts.push(entry("current_name", Value::str(name)));
        ("SaveFile", "Save")
    } else {
        opts.push(entry("directory", Value::Bool(directory)));
        ("OpenFile", if directory { "Choose a folder" } else { open_title })
    };
    let reply = bus.call(Message::call(
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.portal.FileChooser",
        method,
        vec![
            Value::str(""),
            Value::str(title),
            Value::Array("{sv}".into(), opts),
        ],
    ))?;
    let req_path = reply
        .body
        .first()
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or(expected_path.clone());
    if req_path != expected_path {
        let _ = bus.add_match(&format!(
            "type='signal',interface='org.freedesktop.portal.Request',member='Response',path='{req_path}'"
        ));
    }
    let sig = bus.wait_signal(std::time::Duration::from_secs(600), |m| {
        m.interface.as_deref() == Some("org.freedesktop.portal.Request")
            && m.member.as_deref() == Some("Response")
            && m.path.as_deref() == Some(req_path.as_str())
    })?;
    let response = sig.body.first().and_then(|v| v.as_i64()).unwrap_or(2);
    if response != 0 {
        return Some(Err(()));
    }
    let results = sig.body.get(1)?;
    let uris = results.dict_get("uris")?;
    let mut uris_inner = uris;
    while let Value::Variant(inner) = uris_inner {
        uris_inner = inner;
    }
    let first_uri = match uris_inner {
        Value::Array(_, items) => items.first().and_then(|v| v.as_str()),
        _ => None,
    }?;
    let path = decode_file_uri(first_uri)?;
    if path.is_empty() {
        Some(Err(()))
    } else {
        Some(Ok(path))
    }
}

/// Blocking file/folder chooser (always called from a background thread via `spawn_dialog`).
/// Prefers `org.freedesktop.portal.FileChooser` over D-Bus, falling back to `zenity`/`kdialog`.
fn choose_blocking(directory: bool, save: Option<&str>, open_title: &str) -> Option<String> {
    if let Some(res) = portal_choose(directory, save, open_title) {
        return res.ok();
    }
    let has = |name: &str| {
        std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).any(|d| d.join(name).is_file()))
            .unwrap_or(false)
    };
    let output = if has("zenity") {
        let mut c = std::process::Command::new("zenity");
        c.arg("--file-selection").arg(format!("--title={open_title}"));
        if directory && save.is_none() {
            c.arg("--directory");
        }
        if let Some(name) = save {
            c.arg("--save").arg("--confirm-overwrite").arg(format!("--filename={name}"));
        }
        c.output().ok()?
    } else if has("kdialog") {
        let mut c = std::process::Command::new("kdialog");
        c.arg("--title").arg(open_title);
        match (directory, save) {
            (_, Some(name)) => c.arg("--getsavefilename").arg(name),
            (true, None) => c.arg("--getexistingdirectory").arg("."),
            (false, None) => c.arg("--getopenfilename").arg("."),
        };
        c.output().ok()?
    } else {
        eprintln!("No file dialog is available: install xdg-desktop-portal, zenity, or kdialog, or drop the file onto the window.");
        return None;
    };
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

/// Launch a non-blocking file/folder dialog on a worker thread so Wayland `ping`/`pong` and X11
/// `Expose` events stay responsive while the dialog is open.
pub(crate) fn spawn_dialog(req: Request, wake: std::sync::Arc<WakePipe>) -> std::sync::mpsc::Receiver<DialogResult> {
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("md-file-dialog".into()).spawn(move || {
        let (directory, save, is_save, open_title) = match &req {
            // `request_open(true)` opens model files cleanly (never forces `--directory` on Linux).
            Request::Open { folders } => (false, None, false, if *folders { "Choose a model file" } else { "Open" }),
            Request::OpenDir => (true, None, false, "Choose a folder"),
            Request::Save(name) => (false, Some(name.as_str()), true, "Save"),
        };
        let path = choose_blocking(directory, save, open_title);
        let _ = tx.send(DialogResult { path, is_save });
        wake.notify();
    });
    rx
}

fn run_requests(p: &mut Platform) {
    // Check if an in-flight dialog finished.
    if let Some(rx) = p.dialog_rx.as_ref() {
        match rx.try_recv() {
            Ok(res) => {
                p.dialog_rx = None;
                if let Some(path) = res.path.filter(|s| !s.is_empty()) {
                    p.input.dropped.push(if res.is_save { format!("save:{path}") } else { path });
                } else {
                    p.input.dialog_cancelled = true;
                }
                p.dirty = true;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                p.dialog_rx = None;
                p.input.dialog_cancelled = true;
                p.dirty = true;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
        }
    }
    // At most one modal dialog at a time.
    if let Some(req) = drain_requests().into_iter().next() {
        p.dialog_rx = Some(spawn_dialog(req, std::sync::Arc::clone(&p.wake)));
    }
}

/// Desktop appearance & accessibility preferences monitored asynchronously via
/// `org.freedesktop.portal.Settings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DesktopSettings {
    pub dark: bool,
    pub high_contrast: bool,
    pub reduced_motion: bool,
}

/// Fast, file-only initial preference read (zero subprocess fork on the UI thread).
fn gtk_ini_settings() -> DesktopSettings {
    let mut s = DesktopSettings::default();
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default();
    for file in ["gtk-4.0/settings.ini", "gtk-3.0/settings.ini"] {
        if let Ok(text) = std::fs::read_to_string(home.join(".config").join(file)) {
            let lower = text.to_lowercase();
            if lower.contains("gtk-application-prefer-dark-theme=1") || lower.contains("gtk-application-prefer-dark-theme = 1") {
                s.dark = true;
            }
            if lower.lines().any(|l| l.trim_start().starts_with("gtk-theme-name") && l.contains("dark")) {
                s.dark = true;
            }
            if lower.lines().any(|l| l.trim_start().starts_with("gtk-theme-name") && l.contains("highcontrast")) {
                s.high_contrast = true;
            }
            if lower.contains("gtk-enable-animations=0")
                || lower.contains("gtk-enable-animations = 0")
                || lower.contains("gtk-enable-animations=false")
                || lower.contains("gtk-enable-animations = false")
            {
                s.reduced_motion = true;
            }
            break;
        }
    }
    s
}

fn portal_read_setting(bus: &mut crate::dbus::session::SessionBus, ns: &str, key: &str) -> Option<crate::dbus::Value> {
    use crate::dbus::{Message, Value};
    let reply = bus.call(Message::call(
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.portal.Settings",
        "Read",
        vec![Value::str(ns), Value::str(key)],
    ))?;
    // Portal `Read` returns `v` wrapping a `v` (or direct `v`); unwrap variants cleanly.
    let mut v = reply.body.into_iter().next()?;
    while let Value::Variant(inner) = v {
        v = *inner;
    }
    Some(v)
}

fn apply_portal_setting(s: &mut DesktopSettings, ns: &str, key: &str, val: &crate::dbus::Value) -> bool {
    let prev = *s;
    match (ns, key) {
        ("org.freedesktop.appearance", "color-scheme") => {
            if let Some(code) = val.as_i64() {
                // 0 = No preference, 1 = Prefer dark, 2 = Prefer light.
                if code == 1 {
                    s.dark = true;
                } else if code == 2 {
                    s.dark = false;
                }
            }
        }
        ("org.freedesktop.appearance", "contrast") => {
            if let Some(code) = val.as_i64() {
                s.high_contrast = code == 1;
            }
        }
        ("org.freedesktop.appearance", "reduced-motion") => {
            if let Some(code) = val.as_i64() {
                s.reduced_motion = code == 1;
            }
        }
        ("org.gnome.desktop.interface", "enable-animations") => {
            if let Some(en) = val.as_bool() {
                s.reduced_motion = !en;
            }
        }
        ("org.gnome.desktop.interface", "color-scheme") => {
            if let Some(t) = val.as_str() {
                let l = t.to_lowercase();
                if l.contains("prefer-dark") {
                    s.dark = true;
                } else if l.contains("prefer-light") {
                    s.dark = false;
                }
            }
        }
        _ => {}
    }
    *s != prev
}

/// Start an async background monitor on `org.freedesktop.portal.Settings` D-Bus (never forks
/// `gsettings` on the UI thread). Returns an immediate file-only snapshot plus a receiver that
/// delivers live system dark-mode, high-contrast, and reduced-motion updates.
pub(crate) fn start_settings_monitor(wake: std::sync::Arc<WakePipe>) -> (DesktopSettings, std::sync::mpsc::Receiver<DesktopSettings>) {
    let initial = gtk_ini_settings();
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("md-portal-settings".into()).spawn(move || {
        use crate::dbus::session::SessionBus;
        let mut cur = initial;
        if let Some(mut bus) = SessionBus::connect(Some(std::time::Duration::from_secs(3))) {
            let mut portal_ok = false;
            for (ns, key) in [
                ("org.freedesktop.appearance", "color-scheme"),
                ("org.freedesktop.appearance", "contrast"),
                ("org.freedesktop.appearance", "reduced-motion"),
                ("org.gnome.desktop.interface", "enable-animations"),
            ] {
                if let Some(val) = portal_read_setting(&mut bus, ns, key) {
                    portal_ok = true;
                    apply_portal_setting(&mut cur, ns, key, &val);
                }
            }
            if cur != initial {
                if tx.send(cur).is_err() {
                    return;
                }
                wake.notify();
            }
            if portal_ok {
                let _ = bus.add_match("type='signal',interface='org.freedesktop.portal.Settings',member='SettingChanged'");
                bus.set_nonblocking(true);
                let mut pfd = PollFd { fd: bus.fd(), events: POLLIN, revents: 0 };
                loop {
                    let r = unsafe { poll(&mut pfd, 1, 1000) };
                    if r < 0 {
                        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        break;
                    }
                    if r == 0 {
                        // Exit thread cleanly once the window/receiver has been dropped without
                        // queueing redundant updates into the channel.
                        if std::sync::Arc::strong_count(&wake) <= 1 {
                            break;
                        }
                        continue;
                    }
                    let Some(msgs) = bus.poll_signals() else { break };
                    let mut changed = false;
                    for m in msgs {
                        if m.kind == crate::dbus::SIGNAL
                            && m.interface.as_deref() == Some("org.freedesktop.portal.Settings")
                            && m.member.as_deref() == Some("SettingChanged")
                            && m.body.len() >= 3
                        {
                            if let (Some(ns), Some(key)) = (m.body[0].as_str(), m.body[1].as_str()) {
                                let mut val = &m.body[2];
                                while let crate::dbus::Value::Variant(inner) = val {
                                    val = inner;
                                }
                                if apply_portal_setting(&mut cur, ns, key, val) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if changed {
                        if tx.send(cur).is_err() {
                            break;
                        }
                        wake.notify();
                    }
                }
                return;
            }
        }
        // Fallback when Portal Settings D-Bus service is unavailable: one-shot background `gsettings`.
        let gsettings = |key: &str| {
            std::process::Command::new("gsettings")
                .args(["get", "org.gnome.desktop.interface", key])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_lowercase())
        };
        if let Some(scheme) = gsettings("color-scheme") {
            if scheme.contains("prefer-dark") {
                cur.dark = true;
            } else if scheme.contains("prefer-light") {
                cur.dark = false;
            }
        } else if let Some(theme) = gsettings("gtk-theme") {
            if theme.contains("dark") {
                cur.dark = true;
            }
        }
        if let Some(anim) = gsettings("enable-animations") {
            if anim.contains("false") {
                cur.reduced_motion = true;
            }
        }
        if cur != initial {
            let _ = tx.send(cur);
            wake.notify();
        }
    });
    (initial, rx)
}

/// The window scale: `Xft.dpi` from the resource database, else `GDK_SCALE`, else the screen's
/// physical density (only if it is clearly high).
fn display_scale(display: *mut Display, screen: c_int) -> f32 {
    unsafe {
        let rm = XResourceManagerString(display);
        if !rm.is_null() {
            let text = std::ffi::CStr::from_ptr(rm).to_string_lossy();
            for line in text.lines() {
                if let Some(v) = line.strip_prefix("Xft.dpi:") {
                    if let Ok(dpi) = v.trim().parse::<f32>() {
                        if dpi.is_finite() && dpi > 0.0 {
                            return ((dpi / 96.0 * 4.0).round() / 4.0).clamp(0.5, 4.0);
                        }
                    }
                }
            }
        }
        if let Some(s) = std::env::var("GDK_SCALE").ok().and_then(|s| s.parse::<f32>().ok()) {
            if s.is_finite() && s > 0.0 {
                return s.clamp(0.5, 4.0);
            }
        }
        let (px, mm) = (XDisplayWidth(display, screen) as f32, XDisplayWidthMM(display, screen) as f32);
        if mm > 0.0 {
            let dpi = px / (mm / 25.4);
            if dpi >= 160.0 {
                return ((dpi / 96.0 * 2.0).round() / 2.0).clamp(1.0, 4.0);
            }
        }
    }
    1.0
}

/// `_NET_WM_ICON`: width, height, then ARGB pixels (not premultiplied), each in a 32-bit
/// cardinal, which on 64-bit Xlib means one `long` per value. Large icons are box-downscaled to
/// at most 64×64 so `XChangeProperty` stays well below X11's max request size.
fn set_icon(p: &Platform, w: usize, h: usize, px: &[u32]) {
    if w == 0 || h == 0 || px.len() < w.saturating_mul(h) {
        return;
    }
    let (tw, th, src_owned): (usize, usize, Option<Vec<u32>>) = if w > 64 || h > 64 {
        let scale = (w.max(h) as f32) / 64.0;
        let tw = ((w as f32 / scale).round() as usize).clamp(1, 64);
        let th = ((h as f32 / scale).round() as usize).clamp(1, 64);
        let mut small = vec![0u32; tw * th];
        for y in 0..th {
            let sy0 = y * h / th;
            let sy1 = ((y + 1) * h / th).max(sy0 + 1).min(h);
            for x in 0..tw {
                let sx0 = x * w / tw;
                let sx1 = ((x + 1) * w / tw).max(sx0 + 1).min(w);
                let (mut sa, mut sr, mut sg, mut sb, mut n) = (0u64, 0u64, 0u64, 0u64, 0u64);
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let v = px[sy * w + sx] as u64;
                        sa += (v >> 24) & 255;
                        sr += (v >> 16) & 255;
                        sg += (v >> 8) & 255;
                        sb += v & 255;
                        n += 1;
                    }
                }
                let n = n.max(1);
                small[y * tw + x] = (((sa / n) as u32) << 24) | (((sr / n) as u32) << 16) | (((sg / n) as u32) << 8) | ((sb / n) as u32);
            }
        }
        (tw, th, Some(small))
    } else {
        (w, h, None)
    };
    let pixels = src_owned.as_deref().unwrap_or(px);
    let mut data: Vec<c_ulong> = Vec::with_capacity(2 + tw * th);
    data.push(tw as c_ulong);
    data.push(th as c_ulong);
    for &v in &pixels[..tw * th] {
        let a = (v >> 24) & 255;
        let un = |c: u32| (c * 255 + a / 2).checked_div(a).unwrap_or(0).min(255);
        data.push(((a << 24) | (un((v >> 16) & 255) << 16) | (un((v >> 8) & 255) << 8) | un(v & 255)) as c_ulong);
    }
    unsafe { XChangeProperty(p.display, p.window, p.atoms.net_wm_icon, XA_CARDINAL, 32, PropModeReplace, data.as_ptr() as *const u8, data.len() as c_int) };
}

// ---------------------------------------------------------------------------------------------
// Events

thread_local! {
    static QUIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn modifiers(p: &mut Platform, state: c_uint) {
    p.input.shift = state & ShiftMask != 0;
    p.input.command = state & ControlMask != 0;
    p.input.option = state & Mod1Mask != 0;
}

fn key_for(sym: KeySym) -> Option<Key> {
    Some(match sym {
        XK_Return | XK_KP_Enter => Key::Enter,
        XK_BackSpace => Key::Backspace,
        XK_Delete | XK_KP_Delete => Key::Delete,
        XK_Left | XK_KP_Left => Key::Left,
        XK_Right | XK_KP_Right => Key::Right,
        XK_Up | XK_KP_Up => Key::Up,
        XK_Down | XK_KP_Down => Key::Down,
        XK_Home | XK_KP_Home => Key::Home,
        XK_End | XK_KP_End => Key::End,
        XK_Tab | XK_ISO_Left_Tab => Key::Tab,
        XK_Escape => Key::Escape,
        XK_Page_Up | XK_KP_Page_Up => Key::PageUp,
        XK_Page_Down | XK_KP_Page_Down => Key::PageDown,
        _ => return None,
    })
}

fn toggle_fullscreen(p: &Platform) {
    let mut e = XEvent { data: [0; 24] };
    let m = unsafe { &mut *(&mut e as *mut XEvent as *mut XClientMessageEvent) };
    m.type_ = ClientMessage;
    m.display = p.display;
    m.window = p.window;
    m.message_type = p.atoms.net_wm_state;
    m.format = 32;
    // _NET_WM_STATE_TOGGLE = 2, source indication = 1 (normal application).
    m.data = [2, p.atoms.net_wm_state_fullscreen as c_long, 0, 1, 0];
    unsafe {
        XSendEvent(p.display, p.root, 0, SubstructureRedirectMask | SubstructureNotifyMask, &mut e);
        XFlush(p.display);
    }
}

fn sync_fullscreen_state(p: &mut Platform) {
    let mut kind: Atom = 0;
    let mut format: c_int = 0;
    let mut n: c_ulong = 0;
    let mut after: c_ulong = 0;
    let mut data: *mut u8 = std::ptr::null_mut();
    let ok = unsafe { XGetWindowProperty(p.display, p.window, p.atoms.net_wm_state, 0, 64, 0, XA_ATOM, &mut kind, &mut format, &mut n, &mut after, &mut data) };
    let mut fs = false;
    if ok == 0 && !data.is_null() {
        if format == 32 {
            let atoms = unsafe { std::slice::from_raw_parts(data as *const Atom, n as usize) };
            fs = atoms.contains(&p.atoms.net_wm_state_fullscreen);
        }
        unsafe { XFree(data as *mut c_void) };
    }
    if fs != p.fullscreen {
        p.fullscreen = fs;
        p.dirty = true;
    }
}

fn handle(p: &mut Platform, e: &XEvent) {
    match e.kind() {
        Expose => p.dirty = true,
        ConfigureNotify => {
            let c: &XConfigureEvent = e.as_();
            let size = (c.width.max(0) as usize, c.height.max(0) as usize);
            if size != p.size {
                p.size = size;
                p.resized = true;
                p.dirty = true;
            }
            sync_origin(p);
        }
        PropertyNotify => {
            let prop: &XPropertyEvent = e.as_();
            if prop.atom == p.atoms.net_wm_state {
                sync_fullscreen_state(p);
            }
        }
        MotionNotify => {
            let m: &XMotionEvent = e.as_();
            p.input.mouse = (m.x as f32 / p.scale, m.y as f32 / p.scale);
            p.dirty = true;
        }
        ButtonPress => {
            let b: &XButtonEvent = e.as_();
            p.input.mouse = (b.x as f32 / p.scale, b.y as f32 / p.scale);
            modifiers(p, b.state);
            match b.button {
                1 => {
                    p.input.down = true;
                    p.input.pressed = true;
                    let tol = (4.0 * p.scale).round().max(4.0) as c_int;
                    p.input.double = matches!(p.last_click, Some((t, x, y)) if b.time.wrapping_sub(t) < 400 && (x - b.x).abs() < tol && (y - b.y).abs() < tol);
                    p.last_click = if p.input.double { None } else { Some((b.time, b.x, b.y)) };
                }
                3 => p.input.right = true,
                // Wheel: one click is one step; with Ctrl it zooms.
                4 | 5 => {
                    let dir = if b.button == 4 { 1.0 } else { -1.0 };
                    if p.input.command {
                        p.input.zoom += dir * 0.1;
                    } else {
                        p.input.scroll.1 += dir * 40.0;
                    }
                }
                6 | 7 => p.input.scroll.0 += if b.button == 6 { 40.0 } else { -40.0 },
                _ => {}
            }
            p.dirty = true;
        }
        ButtonRelease => {
            let b: &XButtonEvent = e.as_();
            if b.button == 1 {
                p.input.mouse = (b.x as f32 / p.scale, b.y as f32 / p.scale);
                p.input.down = false;
                p.input.released = true;
                p.dirty = true;
            }
        }
        KeyPress => {
            let k: &XKeyEvent = e.as_();
            modifiers(p, k.state);
            let mut sym: KeySym = 0;
            let text = unsafe {
                if p.ic.is_null() {
                    // No input method: Latin-1 from XLookupString.
                    let mut buf = [0 as c_char; 64];
                    let n = XLookupString(k, buf.as_mut_ptr(), buf.len() as c_int, &mut sym, std::ptr::null_mut());
                    buf[..n.max(0) as usize].iter().map(|&c| c as u8 as char).collect::<String>()
                } else {
                    let mut buf = [0 as c_char; 64];
                    let mut status: Status = 0;
                    let n = Xutf8LookupString(p.ic, k, buf.as_mut_ptr(), buf.len() as c_int, &mut sym, &mut status);
                    let raw: Vec<u8> = if status == XBufferOverflow && n > 0 && n <= 65536 {
                        let mut big = vec![0 as c_char; n as usize + 1];
                        let n2 = Xutf8LookupString(p.ic, k, big.as_mut_ptr(), n, &mut sym, &mut status);
                        if status == 3 || n2 <= 0 {
                            Vec::new()
                        } else {
                            big[..n2 as usize].iter().map(|&c| c as u8).collect()
                        }
                    } else if status == 3 || n <= 0 {
                        Vec::new()
                    } else {
                        buf[..(n as usize).min(buf.len())].iter().map(|&c| c as u8).collect()
                    };
                    // XLookupKeySym = 3, XLookupBoth = 4 carry a keysym; XLookupChars = 2 only text.
                    if status != 3 && status != 4 {
                        sym = XLookupKeysym(k, 0);
                    }
                    String::from_utf8_lossy(&raw).into_owned()
                }
            };
            // Reconcile cached modifier bits against X11's authoritative `k.state` mask so a
            // missed KeyRelease (e.g. during window focus loss) can never stick Ctrl/Shift/Alt,
            // then record the key being pressed now.
            if k.state & ShiftMask == 0 {
                p.mods_held &= !0b00_0011;
            }
            if k.state & ControlMask == 0 {
                p.mods_held &= !0b00_1100;
            }
            if k.state & Mod1Mask == 0 {
                p.mods_held &= !0b11_0000;
            }
            let raw_sym = unsafe { XLookupKeysym(k, 0) };
            match raw_sym {
                0xffe1 => p.mods_held |= 1 << 0,
                0xffe2 => p.mods_held |= 1 << 1,
                0xffe3 => p.mods_held |= 1 << 2,
                0xffe4 => p.mods_held |= 1 << 3,
                0xffe9 => p.mods_held |= 1 << 4,
                0xffea => p.mods_held |= 1 << 5,
                _ => {}
            }
            if p.mods_held & 0b00_0011 != 0 {
                p.input.shift = true;
            }
            if p.mods_held & 0b00_1100 != 0 {
                p.input.command = true;
            }
            if p.mods_held & 0b11_0000 != 0 {
                p.input.option = true;
            }
            if sym == XK_F11 {
                toggle_fullscreen(p);
                return;
            }
            match key_for(sym) {
                Some(key) => p.input.keys.push(key),
                None => {
                    if p.input.command {
                        // Ctrl + letter/digit/shortcut punctuation: route into `shortcuts` so
                        // releasing Ctrl before paint can never leak it into text input.
                        // On non-Latin XKB groups, fall back to group-0 base keysym (`raw_sym`).
                        let map_sym = |s: KeySym| match s {
                            0x61..=0x7a | 0x41..=0x5a => Some((s as u8).to_ascii_lowercase() as char),
                            0x30..=0x39 => Some(s as u8 as char),
                            0x2c => Some(','),
                            0x2d => Some('-'),
                            0x2f => Some('/'),
                            0x3d => Some('='),
                            0x5b => Some('['),
                            0x5c => Some('\\'),
                            0x5d => Some(']'),
                            _ => None,
                        };
                        let c = map_sym(sym).or_else(|| map_sym(raw_sym));
                        if let Some(c) = c {
                            if c == 'v' && !p.input.shift {
                                p.input.paste = Some(paste(p));
                            }
                            p.input.shortcuts.push((c, p.input.shift));
                        }
                    } else if text.chars().all(|c| c >= ' ' && c != '\u{7f}') {
                        p.input.text.push_str(&text);
                    }
                }
            }
            p.dirty = true;
        }
        KeyRelease => {
            let k: &XKeyEvent = e.as_();
            modifiers(p, k.state);
            // X11's `k.state` reflects modifiers BEFORE this release; clear only the released side
            // so releasing Shift_L while Shift_R is still held keeps Shift active.
            match unsafe { XLookupKeysym(k, 0) } {
                0xffe1 => {
                    p.mods_held &= !(1 << 0);
                    p.input.shift = (p.mods_held & 0b00_0011) != 0;
                }
                0xffe2 => {
                    p.mods_held &= !(1 << 1);
                    p.input.shift = (p.mods_held & 0b00_0011) != 0;
                }
                0xffe3 => {
                    p.mods_held &= !(1 << 2);
                    p.input.command = (p.mods_held & 0b00_1100) != 0;
                }
                0xffe4 => {
                    p.mods_held &= !(1 << 3);
                    p.input.command = (p.mods_held & 0b00_1100) != 0;
                }
                0xffe9 => {
                    p.mods_held &= !(1 << 4);
                    p.input.option = (p.mods_held & 0b11_0000) != 0;
                }
                0xffea => {
                    p.mods_held &= !(1 << 5);
                    p.input.option = (p.mods_held & 0b11_0000) != 0;
                }
                _ => {}
            }
        }
        FocusIn => {
            if !p.ic.is_null() {
                unsafe { XSetICFocus(p.ic) };
            }
            if let Some(mut bus) = p.atspi.take() {
                if bus.set_active(true) {
                    p.atspi = Some(bus);
                }
            }
        }
        FocusOut => {
            if !p.ic.is_null() {
                unsafe { XUnsetICFocus(p.ic) };
            }
            if let Some(mut bus) = p.atspi.take() {
                if bus.set_active(false) {
                    p.atspi = Some(bus);
                }
            }
            p.mods_held = 0;
            p.input.command = false;
            p.input.shift = false;
            p.input.option = false;
            p.input.down = false;
            p.dirty = true;
        }
        SelectionRequest => selection_request(p, e.as_()),
        SelectionClear => p.clipboard = None,
        SelectionNotify => selection_notify(p, e.as_()),
        ClientMessage => client_message(p, e.as_()),
        _ => {}
    }
}

/// Open the window and run until it is closed.
// Screen readers (Orca): `atspi_linux` connects to the AT-SPI bus on a helper thread; the loop
// polls its socket with the X connection (`atspi_pump`) and each frame announces changes.
pub fn run(app: Box<dyn App>, title: &str, width: f64, height: f64) {
    // Prefer native Wayland when `WAYLAND_DISPLAY` is set (unless `MODELDIVE_X11=1`); fall back
    // seamlessly to X11/XWayland if Wayland is unavailable or lacks a required global.
    let app = match crate::wayland_linux::try_run(app, title, width, height) {
        Ok(()) => return,
        Err(app) => app,
    };
    unsafe {
        // The input method needs the locale from the environment (for UTF-8 text).
        setlocale(0, c"".as_ptr());
        if XSupportsLocale() != 0 {
            XSetLocaleModifiers(c"".as_ptr());
        }
    }
    let display = unsafe { XOpenDisplay(std::ptr::null()) };
    if display.is_null() {
        crate::wayland_linux::log_display_error(
            "cannot open a display",
            "neither Wayland nor X11 is available (check WAYLAND_DISPLAY / DISPLAY, or try `modeldive --x11`). The CLI subcommands work headless.",
        );
        std::process::exit(1);
    }
    let screen = unsafe { XDefaultScreen(display) };
    let root = unsafe { XRootWindow(display, screen) };
    let scale = display_scale(display, screen);
    let size = ((width as f32 * scale) as usize, (height as f32 * scale) as usize);
    let window = unsafe { XCreateSimpleWindow(display, root, 0, 0, size.0 as c_uint, size.1 as c_uint, 0, 0, 0) };
    let atom = |name: &str| unsafe { XInternAtom(display, cstr(name).as_ptr(), 0) };
    let atoms = Atoms {
        wm_delete: atom("WM_DELETE_WINDOW"),
        wm_protocols: atom("WM_PROTOCOLS"),
        clipboard: atom("CLIPBOARD"),
        utf8: atom("UTF8_STRING"),
        targets: atom("TARGETS"),
        incr: atom("INCR"),
        clip_property: atom("MODELDIVE_SELECTION"),
        net_wm_icon: atom("_NET_WM_ICON"),
        net_wm_name: atom("_NET_WM_NAME"),
        net_wm_state: atom("_NET_WM_STATE"),
        net_wm_state_fullscreen: atom("_NET_WM_STATE_FULLSCREEN"),
        xdnd_aware: atom("XdndAware"),
        xdnd_enter: atom("XdndEnter"),
        xdnd_position: atom("XdndPosition"),
        xdnd_status: atom("XdndStatus"),
        xdnd_drop: atom("XdndDrop"),
        xdnd_leave: atom("XdndLeave"),
        xdnd_finished: atom("XdndFinished"),
        xdnd_selection: atom("XdndSelection"),
        xdnd_type_list: atom("XdndTypeList"),
        xdnd_action_copy: atom("XdndActionCopy"),
        uri_list: atom("text/uri-list"),
    };
    unsafe {
        XSelectInput(display, window, KeyPressMask | KeyReleaseMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | ExposureMask | StructureNotifyMask | FocusChangeMask | PropertyChangeMask);
        XSetWMProtocols(display, window, &atoms.wm_delete, 1);
        let hints = XSizeHints { flags: PMinSize, min_width: (680.0 * scale) as c_int, min_height: (500.0 * scale) as c_int, ..Default::default() };
        XSetWMNormalHints(display, window, &hints);
        // Pin existing pixels top-left during live resize so the X server never clears/flashes.
        let mut attrs = XSetWindowAttributes { bit_gravity: NorthWestGravity, ..Default::default() };
        XChangeWindowAttributes(display, window, CWBitGravity, &mut attrs);
        // Accept drags (XDND version 5).
        let version: c_ulong = 5;
        XChangeProperty(display, window, atoms.xdnd_aware, XA_ATOM, 32, PropModeReplace, &version as *const c_ulong as *const u8, 1);
    }
    // Failing to create the window itself stays fatal, so let that surface before taking over.
    unsafe {
        XSync(display, 0);
        XSetErrorHandler(Some(on_x_error));
    }
    // An input context for composed and non-Latin text; without an input method, plain keys.
    let (im, ic) = unsafe {
        let im = XOpenIM(display, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        if im.is_null() {
            (std::ptr::null_mut(), std::ptr::null_mut())
        } else {
            let ic = XCreateIC(im, c"inputStyle".as_ptr(), XIMPreeditNothing | XIMStatusNothing, c"clientWindow".as_ptr(), window, c"focusWindow".as_ptr(), window, std::ptr::null::<c_void>());
            (im, ic)
        }
    };
    let cursors = unsafe { [XCreateFontCursor(display, XC_left_ptr), XCreateFontCursor(display, XC_hand2), XCreateFontCursor(display, XC_xterm), XCreateFontCursor(display, XC_sb_h_double_arrow), XCreateFontCursor(display, XC_fleur)] };
    let wake = WakePipe::new();
    let (settings, settings_rx) = start_settings_monitor(std::sync::Arc::clone(&wake));
    let icon = app.icon_pixels();
    let mut platform = Platform {
        app,
        canvas: Canvas::new(1, 1, scale),
        text: Text::new(),
        state: UiState::default(),
        input: Input::default(),
        display,
        window,
        gc: unsafe { XDefaultGC(display, screen) },
        visual: unsafe { XDefaultVisual(display, screen) },
        depth: unsafe { XDefaultDepth(display, screen) } as c_uint,
        im,
        ic,
        last_ime_spot: None,
        atoms,
        started: std::time::Instant::now(),
        title: title.to_string(),
        dirty: true,
        resized: false,
        fullscreen: false,
        scale,
        size,
        origin: (0, 0),
        cursor: None,
        cursors,
        mods_held: 0,
        clipboard: None,
        last_click: None,
        drag_source: None,
        settings,
        settings_rx: Some(settings_rx),
        dialog_rx: None,
        wake,
        next_wake_at: None,
        last_frame: std::time::Instant::now() - std::time::Duration::from_secs(1),
        root,
        atspi: None,
        atspi_rx: Some(crate::atspi_linux::start()),
    };
    set_title(&platform, title);
    if let Some((w, h, px)) = icon {
        set_icon(&platform, w, h, &px);
    }
    unsafe {
        XMapWindow(display, window);
        XFlush(display);
    }
    sync_origin(&mut platform);
    PLATFORM.with(|p| *p.borrow_mut() = Some(platform));

    // The loop: handle every pending event, draw a frame if one is due, then wait on the X
    // connection, AT-SPI socket, and self-pipe until the next wakeup or event arrives.
    const INTERVAL: std::time::Duration = std::time::Duration::from_micros(16_667);
    let fd = unsafe { XConnectionNumber(display) };
    let mut e = XEvent { data: [0; 24] };
    while !QUIT.with(|q| q.get()) {
        unsafe {
            while XPending(display) > 0 {
                XNextEvent(display, &mut e);
                // The input method takes the keys it composes with.
                if XFilterEvent(&mut e, 0) != 0 {
                    continue;
                }
                with(|p| handle(p, &e));
            }
        }
        let wait_ms = with(|p| {
            p.wake.drain();
            atspi_pump(p);
            run_requests(p);
            if let Some(rx) = p.settings_rx.as_ref() {
                let mut disconnected = false;
                loop {
                    match rx.try_recv() {
                        Ok(s) => {
                            if s != p.settings {
                                p.settings = s;
                                p.dirty = true;
                            }
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if disconnected {
                    p.settings_rx = None;
                }
            }
            let now = std::time::Instant::now();
            if p.next_wake_at.is_some_and(|at| now >= at) {
                p.dirty = true;
                p.next_wake_at = None;
            }
            if !(p.dirty || p.app.busy()) {
                let mut timeout: Option<std::time::Duration> = p.next_wake_at.map(|at| at.saturating_duration_since(now));
                if p.atspi_rx.is_some() {
                    timeout = Some(timeout.map_or(std::time::Duration::from_millis(250), |t| t.min(std::time::Duration::from_millis(250))));
                }
                return match timeout {
                    Some(d) => d.as_millis().clamp(1, 60_000) as c_int,
                    None => -1,
                };
            }
            let since = p.last_frame.elapsed();
            if p.resized || since >= INTERVAL {
                paint(p);
                let still_active = p.dirty || p.app.busy();
                if still_active {
                    INTERVAL.as_millis() as c_int
                } else {
                    let mut timeout = p.next_wake_at.map(|at| at.saturating_duration_since(std::time::Instant::now()));
                    if p.atspi_rx.is_some() {
                        timeout = Some(timeout.map_or(std::time::Duration::from_millis(250), |t| t.min(std::time::Duration::from_millis(250))));
                    }
                    match timeout {
                        Some(d) => d.as_millis().clamp(1, 60_000) as c_int,
                        None => -1,
                    }
                }
            } else {
                (INTERVAL - since).as_millis().max(1) as c_int
            }
        })
        .unwrap_or(16);
        if unsafe { XPending(display) } == 0 {
            let bus = with(|p| p.atspi.as_ref().map(|b| (b.fd(), b.wants_write()))).flatten();
            let wake_fd = with(|p| p.wake.read_fd()).unwrap_or(-1);
            let mut pfd = [
                PollFd { fd, events: POLLIN, revents: 0 },
                PollFd { fd: -1, events: POLLIN, revents: 0 },
                PollFd { fd: wake_fd, events: POLLIN, revents: 0 },
            ];
            if let Some((bfd, w)) = bus {
                pfd[1] = PollFd { fd: bfd, events: POLLIN | if w { POLLOUT } else { 0 }, revents: 0 };
            }
            unsafe { poll(pfd.as_mut_ptr(), 3, wait_ms) };
        }
    }
    let cleanup = PLATFORM.with(|p| p.borrow_mut().take().map(|p| (p.ic, p.im, p.cursors)));
    unsafe {
        if let Some((ic, im, cursors)) = cleanup {
            if !ic.is_null() {
                XDestroyIC(ic);
            }
            if !im.is_null() {
                XCloseIM(im);
            }
            for c in cursors {
                if c != 0 {
                    XFreeCursor(display, c);
                }
            }
        }
        XDestroyWindow(display, window);
        XSync(display, 0);
        XCloseDisplay(display);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x_errors_are_survived_and_do_not_flood_the_log() {
        // BadWindow (3) on ChangeProperty (18): the requestor closed before we answered its paste.
        let mut e = XErrorEvent { type_: 0, display: std::ptr::null_mut(), resourceid: 0x1a0_0001, serial: 7, error_code: 3, request_code: 18, minor_code: 0 };
        for _ in 0..X_ERRORS_LOGGED * 4 {
            assert_eq!(on_x_error(std::ptr::null_mut(), &mut e), 0);
        }
        assert_eq!(on_x_error(std::ptr::null_mut(), std::ptr::null_mut()), 0);
        assert!(X_ERRORS.load(std::sync::atomic::Ordering::Relaxed) > X_ERRORS_LOGGED);
    }
}
