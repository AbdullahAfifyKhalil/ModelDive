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
    fn XCreateImage(d: *mut Display, v: *mut Visual, depth: c_uint, format: c_int, offset: c_int, data: *mut c_char, w: c_uint, h: c_uint, pad: c_int, bytes_per_line: c_int) -> *mut c_void;
    /// `int XPutImage(Display *, Drawable, GC, XImage *, int src_x, int src_y, int dest_x, int dest_y,
    /// unsigned int width, unsigned int height);`
    fn XPutImage(d: *mut Display, w: Drawable, gc: GC, img: *mut c_void, sx: c_int, sy: c_int, dx: c_int, dy: c_int, width: c_uint, height: c_uint) -> c_int;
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

// Input method styles (XIMPreeditNothing | XIMStatusNothing) and lookup status.
const XIMPreeditNothing: c_long = 0x0008;
const XIMStatusNothing: c_long = 0x0400;
const XBufferOverflow: Status = -1;

// Keysyms.
const XK_BackSpace: KeySym = 0xff08;
const XK_Tab: KeySym = 0xff09;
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
    /// What we last put on the clipboard; served to whoever asks while we own the selection.
    clipboard: Option<String>,
    /// The previous button press, to recognise a double click.
    last_click: Option<(Time, c_int, c_int)>,
    /// The source window of a drag in progress, if it offers files.
    drag_source: Option<Window>,
    dark: bool,
    last_dark_check: std::time::Instant,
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
    let dark = p.app.appearance().unwrap_or(p.dark);
    p.canvas.resize(w, h, p.scale);
    p.input.time = p.started.elapsed().as_secs_f64();
    let theme = Theme::for_frame(dark);
    p.state.fullscreen = p.fullscreen;
    p.state.cursor = None;
    p.state.animating = false;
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
    p.dirty = p.state.animating || p.app.busy() || crate::probing();
    p.resized = false;
    p.last_frame = std::time::Instant::now();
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
    if let Some(bus) = p.atspi_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
        p.atspi = Some(bus);
        p.atspi_rx = None;
        p.dirty = true;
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
        // The image borrows our pixels; free only the structure (XDestroyImage would free both).
        XFree(image);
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
// Clipboard: the CLIPBOARD selection, as UTF8_STRING

fn copy(p: &mut Platform, s: String) {
    p.clipboard = Some(s);
    unsafe { XSetSelectionOwner(p.display, p.atoms.clipboard, p.window, CurrentTime) };
}

/// Ask the selection owner for text and wait briefly for the answer.
fn paste(p: &mut Platform) -> String {
    unsafe {
        let owner = XGetSelectionOwner(p.display, p.atoms.clipboard);
        if owner == 0 {
            return String::new();
        }
        if owner == p.window {
            return p.clipboard.clone().unwrap_or_default();
        }
        XDeleteProperty(p.display, p.window, p.atoms.clip_property);
        XConvertSelection(p.display, p.atoms.clipboard, p.atoms.utf8, p.atoms.clip_property, p.window, CurrentTime);
        XFlush(p.display);
        let t0 = std::time::Instant::now();
        let mut e = XEvent { data: [0; 24] };
        while t0.elapsed().as_millis() < 500 {
            if XCheckTypedWindowEvent(p.display, p.window, SelectionNotify, &mut e) != 0 {
                let se: &XSelectionEvent = e.as_();
                if se.property == 0 {
                    return String::new();
                }
                return String::from_utf8_lossy(&read_property(p.display, p.window, se.property, true)).into_owned();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        String::new()
    }
}

/// Read a whole property as bytes (8-bit data), optionally deleting it on our own window.
fn read_property(display: *mut Display, window: Window, property: Atom, delete: bool) -> Vec<u8> {
    let mut out = Vec::new();
    unsafe {
        let (mut kind, mut format, mut n, mut after) = (0 as Atom, 0 as c_int, 0 as c_ulong, 0 as c_ulong);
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
    out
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
        if m.data[0] as Atom == a.wm_delete {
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
    }
    send_client(p, source, p.atoms.xdnd_finished, [p.window as c_long, 1, p.atoms.xdnd_action_copy as c_long, 0, 0]);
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
// Dialogs, appearance and scale

/// A file or folder chooser through `zenity` or `kdialog`, whichever the desktop has.
pub(crate) fn choose(folders: bool, save: Option<&str>) -> Option<String> {
    let has = |name: &str| std::env::var_os("PATH").map(|p| std::env::split_paths(&p).any(|d| d.join(name).is_file())).unwrap_or(false);
    let output = if has("zenity") {
        let mut c = std::process::Command::new("zenity");
        c.arg("--file-selection");
        if folders {
            c.arg("--directory");
        }
        if let Some(name) = save {
            c.arg("--save").arg(format!("--filename={name}"));
        }
        c.output().ok()?
    } else if has("kdialog") {
        let mut c = std::process::Command::new("kdialog");
        match (folders, save) {
            (_, Some(name)) => c.arg("--getsavefilename").arg(name),
            (true, None) => c.arg("--getexistingdirectory").arg("."),
            (false, None) => c.arg("--getopenfilename").arg("."),
        };
        c.output().ok()?
    } else {
        eprintln!("No file dialog is available: install zenity or kdialog, or drop the file onto the window.");
        return None;
    };
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!path.is_empty()).then_some(path)
}

fn run_requests(p: &mut Platform) {
    let requests: Vec<Request> = REQUESTS.with(|r| r.borrow_mut().drain(..).collect());
    for req in requests {
        let picked = match req {
            Request::Open { folders } => choose(folders, None),
            Request::OpenDir => choose(true, None),
            Request::Save(name) => choose(false, Some(&name)).map(|s| format!("save:{s}")),
        };
        if let Some(path) = picked {
            p.input.dropped.push(path);
            p.dirty = true;
        } else {
            p.input.dialog_cancelled = true;
            p.dirty = true;
        }
    }
}

/// Dark mode from the desktop: GNOME's colour scheme, then the GTK theme name, then the GTK
/// settings file.
pub(crate) fn dark_mode() -> bool {
    let gsettings = |key: &str| std::process::Command::new("gsettings").args(["get", "org.gnome.desktop.interface", key]).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).to_lowercase());
    if let Some(scheme) = gsettings("color-scheme") {
        if scheme.contains("prefer-dark") {
            return true;
        }
        if scheme.contains("prefer-light") {
            return false;
        }
    }
    if let Some(theme) = gsettings("gtk-theme") {
        if theme.contains("dark") {
            return true;
        }
    }
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default();
    for file in ["gtk-4.0/settings.ini", "gtk-3.0/settings.ini"] {
        if let Ok(text) = std::fs::read_to_string(home.join(".config").join(file)) {
            let text = text.to_lowercase();
            if text.contains("gtk-application-prefer-dark-theme=1") || text.contains("gtk-application-prefer-dark-theme = 1") {
                return true;
            }
            if text.lines().any(|l| l.trim_start().starts_with("gtk-theme-name") && l.contains("dark")) {
                return true;
            }
        }
    }
    false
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
        XK_Delete => Key::Delete,
        XK_Left => Key::Left,
        XK_Right => Key::Right,
        XK_Up => Key::Up,
        XK_Down => Key::Down,
        XK_Home => Key::Home,
        XK_End => Key::End,
        XK_Tab => Key::Tab,
        XK_Escape => Key::Escape,
        XK_Page_Up => Key::PageUp,
        XK_Page_Down => Key::PageDown,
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
                        let c = match sym {
                            0x61..=0x7a | 0x41..=0x5a => Some((sym as u8).to_ascii_lowercase() as char),
                            0x30..=0x39 => Some(sym as u8 as char),
                            0x2c => Some(','),
                            0x5b => Some('['),
                            0x5d => Some(']'),
                            _ => None,
                        };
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
            // X11's `k.state` reflects modifiers BEFORE this release; clear the released modifier.
            match unsafe { XLookupKeysym(k, 0) } {
                0xffe1 | 0xffe2 => p.input.shift = false,
                0xffe3 | 0xffe4 => p.input.command = false,
                0xffe9 | 0xffea => p.input.option = false,
                _ => {}
            }
        }
        FocusIn => {
            if !p.ic.is_null() {
                unsafe { XSetICFocus(p.ic) };
            }
        }
        FocusOut => {
            if !p.ic.is_null() {
                unsafe { XUnsetICFocus(p.ic) };
            }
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
    let dark = dark_mode();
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
        clipboard: None,
        last_click: None,
        drag_source: None,
        dark,
        last_dark_check: std::time::Instant::now(),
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
    // connection until the next frame is due or an event arrives.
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
        let wait = with(|p| {
            atspi_pump(p);
            run_requests(p);
            if p.last_dark_check.elapsed().as_secs() >= 10 {
                p.last_dark_check = std::time::Instant::now();
                let dark = dark_mode();
                if dark != p.dark {
                    p.dark = dark;
                    p.dirty = true;
                }
            }
            if !(p.dirty || p.app.busy()) {
                return std::time::Duration::from_millis(250);
            }
            let since = p.last_frame.elapsed();
            if p.resized || since >= INTERVAL {
                paint(p);
                INTERVAL
            } else {
                INTERVAL - since
            }
        })
        .unwrap_or(INTERVAL);
        if unsafe { XPending(display) } == 0 {
            // The X connection, and the AT-SPI socket once connected (while it is still
            // connecting, wake every 250 ms to pick it up).
            let bus = with(|p| p.atspi.as_ref().map(|b| (b.fd(), b.wants_write()))).flatten();
            let connecting = with(|p| p.atspi_rx.is_some()).unwrap_or(false);
            let mut pfd = [PollFd { fd, events: POLLIN, revents: 0 }, PollFd { fd: -1, events: POLLIN, revents: 0 }];
            if let Some((bfd, w)) = bus {
                pfd[1] = PollFd { fd: bfd, events: POLLIN | if w { POLLOUT } else { 0 }, revents: 0 };
            }
            let wait = if connecting { wait.min(std::time::Duration::from_millis(250)) } else { wait };
            unsafe { poll(pfd.as_mut_ptr(), 2, wait.as_millis().max(1) as c_int) };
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
