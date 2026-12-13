//! Native Linux Wayland window backend (zero external crates).
//!
//! Speaks the Wayland binary wire protocol (`crate::wayland`) directly over the compositor's
//! `AF_UNIX` socket with `SCM_RIGHTS` file-descriptor passing, double-buffered `wl_shm` memory
//! pools (`memfd_create` with runtime-dir fallback), `xdg_wm_base` / `xdg_surface` /
//! `xdg_toplevel`, `wl_seat` / `wl_pointer` / `wl_keyboard` (`libxkbcommon.so.0` via `dlopen`
//! with an evdev ASCII fallback), `wl_surface.frame` pacing, output/preferred scale factors,
//! `wl_data_device` clipboard and drag-and-drop, `wp_cursor_shape_manager_v1`,
//! `zxdg_decoration_manager_v1`, and AT-SPI2 screen-reader polling (`crate::atspi_linux`).
//!
//! If `WAYLAND_DISPLAY` is unset, `MODELDIVE_X11=1`, or the compositor lacks `wl_compositor` /
//! `wl_shm` / `xdg_wm_base`, `try_run` returns `Err(app)` cleanly so `linux.rs` falls back to
//! X11/XWayland.
//!
//! Written without a Linux machine: the wire protocol and event dispatch are unit-tested on
//! every OS in `crate::wayland`, and this module is cross-checked with
//! `cargo check --release --workspace --target x86_64-unknown-linux-gnu`.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::canvas::Canvas;
use crate::linux::{drain_requests, spawn_dialog, start_settings_monitor, DesktopSettings, DialogResult, WakePipe};
use crate::text::Text;
use crate::ui::{Cursor, Input, Theme, Ui, UiState, WindowAction};
use crate::wayland::{self as wl, Event, ObjectKind, ObjectTable, WireMsg};
use crate::App;

// ---------------------------------------------------------------------------------------------
// Linux libc / socket / shm / XKB FFI declarations (64-bit Linux ABI)

const AF_UNIX: c_int = 1;
const SOCK_STREAM: c_int = 1;
const SOCK_CLOEXEC: c_int = 0x80000;
const SOL_SOCKET: c_int = 1;
const SCM_RIGHTS: c_int = 1;
const MSG_CTRUNC: c_int = 0x08;
const MSG_DONTWAIT: c_int = 0x40;
const MSG_NOSIGNAL: c_int = 0x4000;
const MSG_CMSG_CLOEXEC: c_int = 0x4000_0000;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const O_RDWR: c_int = 2;
const O_CREAT: c_int = 0x40;
const O_EXCL: c_int = 0x80;
const O_CLOEXEC: c_int = 0x80000;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const F_DUPFD_CLOEXEC: c_int = 1030;
const O_NONBLOCK: c_int = 0x800;
const POLLIN: i16 = 1;
const POLLOUT: i16 = 4;
const EAGAIN: c_int = 11;
const EINTR: c_int = 4;
const SIGPIPE: c_int = 13;
const SIG_IGN: usize = 1;
const MFD_CLOEXEC: c_uint = 1;

#[cfg(target_arch = "x86_64")]
const SYS_MEMFD_CREATE: c_long = 319;
#[cfg(target_arch = "aarch64")]
const SYS_MEMFD_CREATE: c_long = 279;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const SYS_MEMFD_CREATE: c_long = -1;

/// `struct sockaddr_un { sa_family_t sun_family; char sun_path[108]; };`
#[repr(C)]
struct SockAddrUn {
    sun_family: u16,
    sun_path: [u8; 108],
}

/// `struct iovec { void *iov_base; size_t iov_len; };`
#[repr(C)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

/// `struct msghdr` on 64-bit Linux glibc.
#[repr(C)]
struct MsgHdr {
    msg_name: *mut c_void,
    msg_namelen: u32,
    msg_iov: *mut IoVec,
    msg_iovlen: usize,
    msg_control: *mut c_void,
    msg_controllen: usize,
    msg_flags: c_int,
}

/// `struct cmsghdr` on 64-bit Linux glibc.
#[repr(C)]
struct CMsgHdr {
    cmsg_len: usize,
    cmsg_level: c_int,
    cmsg_type: c_int,
}

/// `struct pollfd { int fd; short events; short revents; };`
#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

const fn cmsg_align(len: usize) -> usize {
    (len + std::mem::size_of::<usize>() - 1) & !(std::mem::size_of::<usize>() - 1)
}

const CMSG_HDR_LEN: usize = cmsg_align(std::mem::size_of::<CMsgHdr>());

extern "C" {
    /// `int socket(int domain, int type, int protocol);`
    fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
    /// `int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen);`
    fn connect(fd: c_int, addr: *const c_void, addrlen: u32) -> c_int;
    /// `ssize_t sendmsg(int sockfd, const struct msghdr *msg, int flags);`
    fn sendmsg(fd: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
    /// `ssize_t recvmsg(int sockfd, struct msghdr *msg, int flags);`
    fn recvmsg(fd: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
    /// `int close(int fd);`
    fn close(fd: c_int) -> c_int;
    /// `ssize_t read(int fd, void *buf, size_t count);`
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    /// `ssize_t write(int fd, const void *buf, size_t count);`
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    /// `int pipe2(int pipefd[2], int flags);`
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    /// `int open(const char *pathname, int flags, ...);`
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    /// `int unlink(const char *pathname);`
    fn unlink(path: *const c_char) -> c_int;
    /// `int ftruncate(int fd, off_t length);`
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    /// `void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset);`
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    /// `int munmap(void *addr, size_t length);`
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    /// `int fcntl(int fd, int cmd, ...);`
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    /// `int poll(struct pollfd *fds, nfds_t nfds, int timeout);`
    fn poll(fds: *mut PollFd, n: c_ulong, timeout: c_int) -> c_int;
    /// `long syscall(long number, ...);`
    fn syscall(number: c_long, ...) -> c_long;
    /// `int *__errno_location(void);`
    fn __errno_location() -> *mut c_int;
    /// `void *dlopen(const char *filename, int flags);`
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    /// `void *dlsym(void *handle, const char *symbol);`
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    /// `sighandler_t signal(int signum, sighandler_t handler);`
    fn signal(sig: c_int, handler: usize) -> usize;
}

fn last_errno() -> c_int {
    unsafe { *__errno_location() }
}

/// 8-byte aligned ancillary control buffer for `msghdr::msg_control` (`cmsghdr` alignment).
#[repr(C, align(8))]
struct CMsgBuf<const N: usize>([u8; N]);

// ---------------------------------------------------------------------------------------------
// Optional runtime libxkbcommon.so.0 for full international keyboard layout & dead-key support

#[derive(Clone, Copy)]
struct XkbLib {
    context_new: unsafe extern "C" fn(c_int) -> *mut c_void,
    context_unref: unsafe extern "C" fn(*mut c_void),
    keymap_new_from_string: unsafe extern "C" fn(*mut c_void, *const c_char, c_int, c_int) -> *mut c_void,
    keymap_new_from_buffer: Option<unsafe extern "C" fn(*mut c_void, *const c_char, usize, c_int, c_int) -> *mut c_void>,
    keymap_unref: unsafe extern "C" fn(*mut c_void),
    keymap_key_get_syms_by_level: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32, *mut *const u32) -> c_int>,
    state_new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    state_unref: unsafe extern "C" fn(*mut c_void),
    state_update_mask: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32) -> c_int,
    state_key_get_one_sym: unsafe extern "C" fn(*mut c_void, u32) -> u32,
    state_key_get_utf8: unsafe extern "C" fn(*mut c_void, u32, *mut c_char, usize) -> c_int,
    state_mod_name_is_active: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int,
    compose_table_new_from_locale: Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> *mut c_void>,
    compose_table_unref: Option<unsafe extern "C" fn(*mut c_void)>,
    compose_state_new: Option<unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void>,
    compose_state_unref: Option<unsafe extern "C" fn(*mut c_void)>,
    compose_state_feed: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
    compose_state_get_status: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    compose_state_get_utf8: Option<unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int>,
    compose_state_reset: Option<unsafe extern "C" fn(*mut c_void)>,
}

unsafe fn dlsym_fn<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn load_xkb() -> Option<XkbLib> {
    unsafe {
        let mut lib = dlopen(c"libxkbcommon.so.0".as_ptr(), 2);
        if lib.is_null() {
            lib = dlopen(c"libxkbcommon.so".as_ptr(), 2);
        }
        if lib.is_null() {
            return None;
        }
        Some(XkbLib {
            context_new: dlsym_fn(lib, "xkb_context_new")?,
            context_unref: dlsym_fn(lib, "xkb_context_unref")?,
            keymap_new_from_string: dlsym_fn(lib, "xkb_keymap_new_from_string")?,
            keymap_new_from_buffer: dlsym_fn(lib, "xkb_keymap_new_from_buffer"),
            keymap_unref: dlsym_fn(lib, "xkb_keymap_unref")?,
            keymap_key_get_syms_by_level: dlsym_fn(lib, "xkb_keymap_key_get_syms_by_level"),
            state_new: dlsym_fn(lib, "xkb_state_new")?,
            state_unref: dlsym_fn(lib, "xkb_state_unref")?,
            state_update_mask: dlsym_fn(lib, "xkb_state_update_mask")?,
            state_key_get_one_sym: dlsym_fn(lib, "xkb_state_key_get_one_sym")?,
            state_key_get_utf8: dlsym_fn(lib, "xkb_state_key_get_utf8")?,
            state_mod_name_is_active: dlsym_fn(lib, "xkb_state_mod_name_is_active")?,
            compose_table_new_from_locale: dlsym_fn(lib, "xkb_compose_table_new_from_locale"),
            compose_table_unref: dlsym_fn(lib, "xkb_compose_table_unref"),
            compose_state_new: dlsym_fn(lib, "xkb_compose_state_new"),
            compose_state_unref: dlsym_fn(lib, "xkb_compose_state_unref"),
            compose_state_feed: dlsym_fn(lib, "xkb_compose_state_feed"),
            compose_state_get_status: dlsym_fn(lib, "xkb_compose_state_get_status"),
            compose_state_get_utf8: dlsym_fn(lib, "xkb_compose_state_get_utf8"),
            compose_state_reset: dlsym_fn(lib, "xkb_compose_state_reset"),
        })
    }
}

struct XkbState {
    lib: XkbLib,
    ctx: *mut c_void,
    keymap: *mut c_void,
    state: *mut c_void,
    compose_table: *mut c_void,
    compose_state: *mut c_void,
}

impl XkbState {
    fn from_fd(lib: XkbLib, fd: i32, size: u32) -> Option<Self> {
        let len = size as usize;
        if len == 0 {
            return None;
        }
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0);
            if ptr == !0usize as *mut c_void {
                return None;
            }
            let ctx = (lib.context_new)(0);
            if ctx.is_null() {
                munmap(ptr, len);
                return None;
            }
            // XKB_KEYMAP_FORMAT_TEXT_V1 = 1. Prefer bounded `xkb_keymap_new_from_buffer` so a
            // keymap without a trailing NUL byte cannot read past the end of the mmap.
            let keymap = if let Some(from_buf) = lib.keymap_new_from_buffer {
                let slice = std::slice::from_raw_parts(ptr as *const u8, len);
                let eff_len = slice.iter().position(|&b| b == 0).unwrap_or(len);
                from_buf(ctx, ptr as *const c_char, eff_len, 1, 0)
            } else {
                let mut copy = std::slice::from_raw_parts(ptr as *const u8, len).to_vec();
                if copy.last() != Some(&0) {
                    copy.push(0);
                }
                (lib.keymap_new_from_string)(ctx, copy.as_ptr() as *const c_char, 1, 0)
            };
            munmap(ptr, len);
            if keymap.is_null() {
                (lib.context_unref)(ctx);
                return None;
            }
            let state = (lib.state_new)(keymap);
            if state.is_null() {
                (lib.keymap_unref)(keymap);
                (lib.context_unref)(ctx);
                return None;
            }
            // Optional dead-key compose table/state (`libxkbcommon` compose API).
            let mut compose_table = std::ptr::null_mut();
            let mut compose_state = std::ptr::null_mut();
            if let (Some(new_tbl), Some(new_st)) = (lib.compose_table_new_from_locale, lib.compose_state_new) {
                let locale_str = std::env::var("LC_ALL")
                    .or_else(|_| std::env::var("LC_CTYPE"))
                    .or_else(|_| std::env::var("LANG"))
                    .unwrap_or_else(|_| "C".into());
                if let Ok(c_loc) = CString::new(locale_str) {
                    let tbl = new_tbl(ctx, c_loc.as_ptr(), 0);
                    if !tbl.is_null() {
                        let st = new_st(tbl, 0);
                        if !st.is_null() {
                            compose_table = tbl;
                            compose_state = st;
                        } else if let Some(unref_tbl) = lib.compose_table_unref {
                            unref_tbl(tbl);
                        }
                    }
                }
            }
            Some(Self { lib, ctx, keymap, state, compose_table, compose_state })
        }
    }

    fn update_modifiers(&self, depressed: u32, latched: u32, locked: u32, group: u32) {
        unsafe {
            (self.lib.state_update_mask)(self.state, depressed, latched, locked, 0, 0, group);
        }
    }

    fn modifiers(&self) -> (bool, bool, bool) {
        // XKB_STATE_MODS_EFFECTIVE = 1 << 3 = 8
        const EFFECTIVE: c_int = 8;
        unsafe {
            let shift = (self.lib.state_mod_name_is_active)(self.state, c"Shift".as_ptr(), EFFECTIVE) > 0;
            let ctrl = (self.lib.state_mod_name_is_active)(self.state, c"Control".as_ptr(), EFFECTIVE) > 0;
            let alt = (self.lib.state_mod_name_is_active)(self.state, c"Mod1".as_ptr(), EFFECTIVE) > 0;
            (shift, ctrl, alt)
        }
    }

    /// Layout group-0, level-0 keysym for non-Latin `Ctrl` shortcut fallback.
    fn group0_sym(&self, evdev_code: u32) -> Option<u32> {
        let f = self.lib.keymap_key_get_syms_by_level?;
        let kc = evdev_code.saturating_add(8);
        let mut syms: *const u32 = std::ptr::null();
        let n = unsafe { f(self.keymap, kc, 0, 0, &mut syms) };
        if n > 0 && !syms.is_null() {
            Some(unsafe { *syms })
        } else {
            None
        }
    }

    fn translate(&self, evdev_code: u32, ctrl: bool) -> (u32, String) {
        let kc = evdev_code.saturating_add(8);
        unsafe {
            let sym = (self.lib.state_key_get_one_sym)(self.state, kc);
            // Feed dead-key compose state machine when Ctrl is not held.
            if !ctrl && !self.compose_state.is_null() {
                if let (Some(feed), Some(status_fn), Some(get_utf8), Some(reset)) = (
                    self.lib.compose_state_feed,
                    self.lib.compose_state_get_status,
                    self.lib.compose_state_get_utf8,
                    self.lib.compose_state_reset,
                ) {
                    // XKB_COMPOSE_FEED_ACCEPTED = 1
                    if feed(self.compose_state, sym) == 1 {
                        // 0 = NOTHING, 1 = COMPOSING, 2 = COMPOSED, 3 = CANCELLED
                        match status_fn(self.compose_state) {
                            1 => return (sym, String::new()),
                            2 => {
                                let mut buf = [0u8; 64];
                                let n = get_utf8(self.compose_state, buf.as_mut_ptr() as *mut c_char, buf.len());
                                reset(self.compose_state);
                                let text = if n > 0 {
                                    String::from_utf8_lossy(&buf[..(n as usize).min(buf.len() - 1)]).into_owned()
                                } else {
                                    String::new()
                                };
                                return (sym, text);
                            }
                            3 => {
                                reset(self.compose_state);
                                return (sym, String::new());
                            }
                            _ => {}
                        }
                    }
                }
            }
            let mut buf = [0u8; 64];
            let n = (self.lib.state_key_get_utf8)(self.state, kc, buf.as_mut_ptr() as *mut c_char, buf.len());
            let text = if n > 0 { String::from_utf8_lossy(&buf[..(n as usize).min(buf.len() - 1)]).into_owned() } else { String::new() };
            (sym, text)
        }
    }
}

impl Drop for XkbState {
    fn drop(&mut self) {
        unsafe {
            if !self.compose_state.is_null() {
                if let Some(f) = self.lib.compose_state_unref {
                    f(self.compose_state);
                }
            }
            if !self.compose_table.is_null() {
                if let Some(f) = self.lib.compose_table_unref {
                    f(self.compose_table);
                }
            }
            (self.lib.state_unref)(self.state);
            (self.lib.keymap_unref)(self.keymap);
            (self.lib.context_unref)(self.ctx);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Low-level Wayland Unix socket + SCM_RIGHTS + memfd helpers

struct WlConn {
    fd: c_int,
    in_bytes: Vec<u8>,
    in_fds: VecDeque<i32>,
    out_queue: VecDeque<WireMsg>,
    objects: ObjectTable,
}

impl WlConn {
    fn connect(path: &Path) -> Option<Self> {
        let raw = path.as_os_str().as_bytes();
        if raw.is_empty() || raw.len() >= 108 {
            return None;
        }
        unsafe {
            let fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if fd < 0 {
                return None;
            }
            let mut addr = SockAddrUn { sun_family: AF_UNIX as u16, sun_path: [0; 108] };
            addr.sun_path[..raw.len()].copy_from_slice(raw);
            let len = (2 + raw.len() + 1) as u32;
            if connect(fd, &addr as *const SockAddrUn as *const c_void, len) != 0 {
                close(fd);
                return None;
            }
            let flags = fcntl(fd, F_GETFL);
            if flags >= 0 {
                fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            }
            Some(Self { fd, in_bytes: Vec::with_capacity(8192), in_fds: VecDeque::new(), out_queue: VecDeque::new(), objects: ObjectTable::new() })
        }
    }

    fn queue(&mut self, mut msg: WireMsg) {
        // Duplicate every outgoing SCM_RIGHTS fd so `WlConn` owns it independently until
        // `sendmsg` delivers it (callers may close their own fd immediately without causing EBADF).
        let mut owned = Vec::with_capacity(msg.fds.len());
        for fd in msg.fds.drain(..) {
            let dup = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 0) };
            if dup < 0 {
                for d in owned {
                    unsafe { close(d) };
                }
                return;
            }
            owned.push(dup);
        }
        msg.fds = owned;
        self.out_queue.push_back(msg);
    }

    fn flush(&mut self) -> bool {
        while let Some(front) = self.out_queue.front() {
            let mut iov = IoVec { iov_base: front.bytes.as_ptr() as *mut c_void, iov_len: front.bytes.len() };
            let mut cbuf = CMsgBuf([0u8; 128]);
            let mut hdr = MsgHdr { msg_name: std::ptr::null_mut(), msg_namelen: 0, msg_iov: &mut iov, msg_iovlen: 1, msg_control: std::ptr::null_mut(), msg_controllen: 0, msg_flags: 0 };
            if !front.fds.is_empty() {
                let Some(data_len) = front.fds.len().checked_mul(std::mem::size_of::<c_int>()) else {
                    return false;
                };
                let Some(cmsg_len) = CMSG_HDR_LEN.checked_add(data_len) else {
                    return false;
                };
                let space = cmsg_align(cmsg_len);
                if space > cbuf.0.len() {
                    log_display_error("Wayland sendmsg control overflow", &format!("cannot attach {} fds ({space} > {})", front.fds.len(), cbuf.0.len()));
                    return false;
                }
                let cmsg_hdr = CMsgHdr { cmsg_len, cmsg_level: SOL_SOCKET, cmsg_type: SCM_RIGHTS };
                unsafe {
                    std::ptr::write_unaligned(cbuf.0.as_mut_ptr() as *mut CMsgHdr, cmsg_hdr);
                    let dst = cbuf.0.as_mut_ptr().add(CMSG_HDR_LEN);
                    for (i, &fd) in front.fds.iter().enumerate() {
                        std::ptr::write_unaligned(dst.add(i * std::mem::size_of::<c_int>()) as *mut c_int, fd);
                    }
                }
                hdr.msg_control = cbuf.0.as_mut_ptr() as *mut c_void;
                hdr.msg_controllen = space;
            }
            let n = unsafe { sendmsg(self.fd, &hdr, MSG_NOSIGNAL | MSG_DONTWAIT) };
            if n < 0 {
                let err = last_errno();
                if err == EINTR {
                    continue;
                }
                if err == EAGAIN {
                    return true;
                }
                return false;
            }
            let sent = n as usize;
            if sent == 0 {
                return false;
            }
            // Ancillary fds are handed off to the kernel on the first byte written; close our copies now.
            let m = self.out_queue.front_mut().unwrap();
            for fd in m.fds.drain(..) {
                unsafe { close(fd) };
            }
            if sent >= m.bytes.len() {
                self.out_queue.pop_front();
            } else {
                m.bytes.drain(..sent);
            }
        }
        true
    }

    fn read_available(&mut self) -> bool {
        let mut buf = [0u8; 8192];
        let mut cbuf = CMsgBuf([0u8; 512]);
        loop {
            let mut iov = IoVec { iov_base: buf.as_mut_ptr() as *mut c_void, iov_len: buf.len() };
            let mut hdr = MsgHdr { msg_name: std::ptr::null_mut(), msg_namelen: 0, msg_iov: &mut iov, msg_iovlen: 1, msg_control: cbuf.0.as_mut_ptr() as *mut c_void, msg_controllen: cbuf.0.len(), msg_flags: 0 };
            let n = unsafe { recvmsg(self.fd, &mut hdr, MSG_DONTWAIT | MSG_CMSG_CLOEXEC) };
            if n < 0 {
                let err = last_errno();
                if err == EINTR {
                    continue;
                }
                if err == EAGAIN {
                    return true;
                }
                return false;
            }
            if n == 0 {
                return false;
            }
            if hdr.msg_flags & MSG_CTRUNC != 0 {
                // Close any fds that still arrived in the truncated ancillary buffer so they never leak.
                let mut off = 0usize;
                while off + CMSG_HDR_LEN <= hdr.msg_controllen {
                    let cmsg = unsafe { std::ptr::read_unaligned(cbuf.0.as_ptr().add(off) as *const CMsgHdr) };
                    if cmsg.cmsg_len < CMSG_HDR_LEN || off + cmsg.cmsg_len > hdr.msg_controllen {
                        break;
                    }
                    if cmsg.cmsg_level == SOL_SOCKET && cmsg.cmsg_type == SCM_RIGHTS {
                        let count = (cmsg.cmsg_len - CMSG_HDR_LEN) / std::mem::size_of::<c_int>();
                        let ptr = unsafe { cbuf.0.as_ptr().add(off + CMSG_HDR_LEN) };
                        for i in 0..count {
                            let fd = unsafe { std::ptr::read_unaligned(ptr.add(i * std::mem::size_of::<c_int>()) as *const c_int) };
                            if fd >= 0 {
                                unsafe { close(fd) };
                            }
                        }
                    }
                    let step = cmsg_align(cmsg.cmsg_len);
                    if step == 0 {
                        break;
                    }
                    off += step;
                }
                log_display_error("Wayland recvmsg control overflow", "ancillary fd buffer truncated (MSG_CTRUNC)");
                return false;
            }
            self.in_bytes.extend_from_slice(&buf[..n as usize]);
            // Collect any SCM_RIGHTS file descriptors attached to this read.
            let mut off = 0usize;
            while off + CMSG_HDR_LEN <= hdr.msg_controllen {
                let cmsg = unsafe { std::ptr::read_unaligned(cbuf.0.as_ptr().add(off) as *const CMsgHdr) };
                if cmsg.cmsg_len < CMSG_HDR_LEN || off + cmsg.cmsg_len > hdr.msg_controllen {
                    break;
                }
                if cmsg.cmsg_level == SOL_SOCKET && cmsg.cmsg_type == SCM_RIGHTS {
                    let count = (cmsg.cmsg_len - CMSG_HDR_LEN) / std::mem::size_of::<c_int>();
                    let ptr = unsafe { cbuf.0.as_ptr().add(off + CMSG_HDR_LEN) };
                    for i in 0..count {
                        let fd = unsafe { std::ptr::read_unaligned(ptr.add(i * std::mem::size_of::<c_int>()) as *const c_int) };
                        self.in_fds.push_back(fd);
                    }
                }
                let step = cmsg_align(cmsg.cmsg_len);
                if step == 0 {
                    break;
                }
                off += step;
            }
        }
    }

    fn next_event(&mut self) -> Result<Option<Event>, &'static str> {
        let Some(raw) = wl::pop_message(&mut self.in_bytes)? else { return Ok(None) };
        Ok(wl::decode_event(&raw, &self.objects, &mut self.in_fds))
    }

    /// Block briefly until the socket has data (used during initial registry roundtrip).
    fn wait_readable(&self, timeout_ms: c_int) -> bool {
        let mut pfd = PollFd { fd: self.fd, events: POLLIN | if self.out_queue.is_empty() { 0 } else { POLLOUT }, revents: 0 };
        unsafe { poll(&mut pfd, 1, timeout_ms) > 0 }
    }
}

impl Drop for WlConn {
    fn drop(&mut self) {
        while let Some(mut msg) = self.out_queue.pop_front() {
            for fd in msg.fds.drain(..) {
                unsafe { close(fd) };
            }
        }
        while let Some(fd) = self.in_fds.pop_front() {
            unsafe { close(fd) };
        }
        unsafe { close(self.fd) };
    }
}

/// Create an anonymous shared-memory fd sized to `len` bytes (`memfd_create` with `$XDG_RUNTIME_DIR`
/// temp-file fallback).
fn create_shm_fd(len: usize) -> Option<c_int> {
    unsafe {
        let mut fd: c_int = -1;
        if SYS_MEMFD_CREATE >= 0 {
            let r = syscall(SYS_MEMFD_CREATE, c"modeldive-wl".as_ptr(), MFD_CLOEXEC as c_long);
            if r >= 0 {
                fd = r as c_int;
            }
        }
        if fd < 0 {
            let dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let name = format!("{dir}/modeldive-shm-{}-{n}", std::process::id());
            let c = CString::new(name).ok()?;
            fd = open(c.as_ptr(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0o600 as c_int);
            if fd >= 0 {
                unlink(c.as_ptr());
            }
        }
        if fd < 0 {
            return None;
        }
        if ftruncate(fd, len as i64) != 0 {
            close(fd);
            return None;
        }
        Some(fd)
    }
}

/// Double-buffered Wayland shared memory pool, bucketed to 256 px steps so live resize reuses
/// the same `memfd` + `wl_shm_pool` without reallocating shared memory on every drag step.
struct ShmPool {
    pool_id: u32,
    buffers: [u32; 2],
    busy: [bool; 2],
    fd: c_int,
    ptr: *mut u8,
    total: usize,
    px_w: usize,
    px_h: usize,
}

impl ShmPool {
    fn bucket(n: usize) -> usize {
        ((n.max(1) + 255) & !255).max(256)
    }

    fn create(conn: &mut WlConn, shm_id: u32, px_w: usize, px_h: usize) -> Option<Self> {
        let bw = Self::bucket(px_w);
        let bh = Self::bucket(px_h);
        let total = bw.checked_mul(4)?.checked_mul(bh)?.checked_mul(2)?;
        let stride = px_w.checked_mul(4)?;
        let frame = stride.checked_mul(px_h)?;
        if frame == 0 || total == 0 || total > i32::MAX as usize || frame.checked_mul(2)? > total {
            return None;
        }
        let fd = create_shm_fd(total)?;
        let ptr = unsafe { mmap(std::ptr::null_mut(), total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
        if ptr == !0usize as *mut c_void {
            unsafe { close(fd) };
            return None;
        }
        let pool_id = conn.objects.alloc(ObjectKind::ShmPool);
        let b0 = conn.objects.alloc(ObjectKind::Buffer);
        let b1 = conn.objects.alloc(ObjectKind::Buffer);
        conn.queue(wl::req_shm_create_pool(shm_id, pool_id, fd, total as i32));
        conn.queue(wl::req_shm_pool_create_buffer(pool_id, b0, 0, px_w as i32, px_h as i32, stride as i32, wl::WL_SHM_FORMAT_ARGB8888));
        conn.queue(wl::req_shm_pool_create_buffer(pool_id, b1, frame as i32, px_w as i32, px_h as i32, stride as i32, wl::WL_SHM_FORMAT_ARGB8888));
        Some(Self { pool_id, buffers: [b0, b1], busy: [false, false], fd, ptr: ptr as *mut u8, total, px_w, px_h })
    }

    /// Re-slice the existing bucketed `wl_shm_pool` for a new size when both buffers are idle
    /// and the new frame fits comfortably inside `self.total`.
    fn reconfigure(&mut self, conn: &mut WlConn, px_w: usize, px_h: usize) -> bool {
        if self.busy[0] || self.busy[1] {
            return false;
        }
        let Some(stride) = px_w.checked_mul(4) else { return false };
        let Some(frame) = stride.checked_mul(px_h) else { return false };
        let Some(need) = frame.checked_mul(2) else { return false };
        if need == 0 || need > self.total || self.total > need.saturating_mul(4).saturating_add(4 * 1024 * 1024) {
            return false;
        }
        for b in self.buffers {
            conn.queue(wl::req_buffer_destroy(b));
        }
        let b0 = conn.objects.alloc(ObjectKind::Buffer);
        let b1 = conn.objects.alloc(ObjectKind::Buffer);
        conn.queue(wl::req_shm_pool_create_buffer(self.pool_id, b0, 0, px_w as i32, px_h as i32, stride as i32, wl::WL_SHM_FORMAT_ARGB8888));
        conn.queue(wl::req_shm_pool_create_buffer(self.pool_id, b1, frame as i32, px_w as i32, px_h as i32, stride as i32, wl::WL_SHM_FORMAT_ARGB8888));
        self.buffers = [b0, b1];
        self.px_w = px_w;
        self.px_h = px_h;
        true
    }

    fn destroy(self, conn: &mut WlConn) {
        for b in self.buffers {
            conn.queue(wl::req_buffer_destroy(b));
        }
        conn.queue(wl::req_shm_pool_destroy(self.pool_id));
        drop(self);
    }

    fn slot_mut(&mut self, slot: usize) -> &mut [u32] {
        let frame_u32 = self.px_w * self.px_h;
        unsafe { std::slice::from_raw_parts_mut((self.ptr as *mut u32).add(slot * frame_u32), frame_u32) }
    }
}

impl Drop for ShmPool {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut c_void, self.total);
            close(self.fd);
        }
    }
}

/// Fallback `wl_shm` cursor surface when `wp_cursor_shape_manager_v1` is not advertised.
struct ShmCursor {
    surface_id: u32,
    pool_id: u32,
    buffer_id: u32,
    fd: c_int,
    ptr: *mut u32,
    bytes: usize,
}

impl ShmCursor {
    const SIZE: usize = 24;

    fn create(conn: &mut WlConn, compositor_id: u32, shm_id: u32) -> Option<Self> {
        let bytes = Self::SIZE * Self::SIZE * 4;
        let fd = create_shm_fd(bytes)?;
        let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
        if ptr == !0usize as *mut c_void {
            unsafe { close(fd) };
            return None;
        }
        let surface_id = conn.objects.alloc(ObjectKind::Surface);
        let pool_id = conn.objects.alloc(ObjectKind::ShmPool);
        let buffer_id = conn.objects.alloc(ObjectKind::Buffer);
        conn.queue(wl::req_compositor_create_surface(compositor_id, surface_id));
        conn.queue(wl::req_shm_create_pool(shm_id, pool_id, fd, bytes as i32));
        conn.queue(wl::req_shm_pool_create_buffer(
            pool_id,
            buffer_id,
            0,
            Self::SIZE as i32,
            Self::SIZE as i32,
            (Self::SIZE * 4) as i32,
            wl::WL_SHM_FORMAT_ARGB8888,
        ));
        Some(Self { surface_id, pool_id, buffer_id, fd, ptr: ptr as *mut u32, bytes })
    }

    /// Rasterize a clean 24×24 premultiplied ARGB8888 glyph for `shape`, returning `(hotspot_x, hotspot_y)`.
    fn draw(&mut self, shape: u32) -> (i32, i32) {
        const S: usize = ShmCursor::SIZE;
        let px = unsafe { std::slice::from_raw_parts_mut(self.ptr, S * S) };
        px.fill(0);
        let mut dot = |x: i32, y: i32, c: u32| {
            if (0..S as i32).contains(&x) && (0..S as i32).contains(&y) {
                px[y as usize * S + x as usize] = c;
            }
        };
        let white = 0xFFFF_FFFFu32;
        let black = 0xFF18_1818u32;
        match shape {
            wl::WP_CURSOR_SHAPE_TEXT => {
                // Crisp I-beam centered at (12, 12).
                for y in 4..=20 {
                    dot(11, y, white);
                    dot(12, y, black);
                    dot(13, y, white);
                }
                for x in 9..=15 {
                    dot(x, 4, black);
                    dot(x, 5, white);
                    dot(x, 19, white);
                    dot(x, 20, black);
                }
                (12, 12)
            }
            wl::WP_CURSOR_SHAPE_EW_RESIZE => {
                for x in 4..=20 {
                    dot(x, 11, white);
                    dot(x, 12, black);
                    dot(x, 13, white);
                }
                for d in 0..=4 {
                    dot(4 + d, 12 - d, black);
                    dot(4 + d, 12 + d, black);
                    dot(20 - d, 12 - d, black);
                    dot(20 - d, 12 + d, black);
                }
                (12, 12)
            }
            wl::WP_CURSOR_SHAPE_NS_RESIZE => {
                for y in 4..=20 {
                    dot(11, y, white);
                    dot(12, y, black);
                    dot(13, y, white);
                }
                for d in 0..=4 {
                    dot(12 - d, 4 + d, black);
                    dot(12 + d, 4 + d, black);
                    dot(12 - d, 20 - d, black);
                    dot(12 + d, 20 - d, black);
                }
                (12, 12)
            }
            wl::WP_CURSOR_SHAPE_POINTER | wl::WP_CURSOR_SHAPE_GRAB => {
                // Simple outlined diamond/pointer tip at (8, 3).
                for y in 3..=17 {
                    for x in 6..=14 {
                        let finger = y <= 10 && (7..=9).contains(&x);
                        let palm = y > 9 && (6..=14).contains(&x) && y <= 17;
                        if finger || palm {
                            let edge = (finger && (x == 7 || x == 9 || y == 3))
                                || (palm && (x == 6 || x == 14 || y == 17 || (y == 10 && x > 9)));
                            dot(x, y, if edge { black } else { white });
                        }
                    }
                }
                (8, 3)
            }
            _ => {
                // Classic outlined arrow with hotspot at (1, 1).
                for y in 1..=16 {
                    let w = (y - 1).min(11);
                    for x in 1..=(1 + w) {
                        let edge = x == 1 || x == 1 + w || y == 16;
                        dot(x, y, if edge { white } else { black });
                    }
                }
                (1, 1)
            }
        }
    }

    fn destroy(self, conn: &mut WlConn) {
        conn.queue(wl::req_buffer_destroy(self.buffer_id));
        conn.queue(wl::req_shm_pool_destroy(self.pool_id));
        conn.queue(wl::req_surface_destroy(self.surface_id));
        drop(self);
    }
}

impl Drop for ShmCursor {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr as *mut c_void, self.bytes);
            close(self.fd);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Wayland globals and application state

#[derive(Default)]
struct Globals {
    compositor: Option<(u32, u32)>,
    shm: Option<(u32, u32)>,
    xdg_wm_base: Option<(u32, u32)>,
    seat: Option<(u32, u32)>,
    data_device_manager: Option<(u32, u32)>,
    decoration_manager: Option<(u32, u32)>,
    cursor_shape_manager: Option<(u32, u32)>,
    fractional_scale_manager: Option<(u32, u32)>,
    viewporter: Option<(u32, u32)>,
    text_input_manager: Option<(u32, u32)>,
    outputs: Vec<(u32, u32)>,
}

struct WaylandApp {
    conn: WlConn,
    app: Box<dyn App>,
    canvas: Canvas,
    text: Text,
    state: UiState,
    input: Input,
    // Bound object IDs
    registry_id: u32,
    compositor_id: u32,
    compositor_ver: u32,
    shm_id: u32,
    surface_id: u32,
    xdg_wm_base_id: u32,
    xdg_surface_id: u32,
    xdg_toplevel_id: u32,
    decoration_id: Option<u32>,
    seat_id: Option<u32>,
    pointer_id: Option<u32>,
    keyboard_id: Option<u32>,
    data_device_manager_id: Option<u32>,
    ddm_ver: u32,
    data_device_id: Option<u32>,
    cursor_shape_device_id: Option<u32>,
    shm_cursor: Option<ShmCursor>,
    fractional_scale_id: Option<u32>,
    viewport_id: Option<u32>,
    text_input_id: Option<u32>,
    text_input_entered: bool,
    text_input_enabled: bool,
    ti_pending_preedit: Option<String>,
    ti_pending_commit: Option<String>,
    ime_preedit: Option<String>,
    last_cursor_rect: Option<(i32, i32, i32, i32)>,
    output_globals: HashMap<u32, u32>,
    // Sizing, scaling and frame pacing
    logical_size: (usize, usize),
    windowed_size: (usize, usize),
    pending_size: Option<(usize, usize)>,
    pending_states: Option<(bool, bool, bool)>,
    pending_configure_serial: Option<u32>,
    configured: bool,
    server_decorated: bool,
    maximized: bool,
    fullscreen: bool,
    resizing: bool,
    size_changed: bool,
    scale: i32,
    preferred_scale: Option<i32>,
    fractional_scale_120: Option<u32>,
    output_scales: HashMap<u32, i32>,
    surface_outputs: Vec<u32>,
    pool: Option<ShmPool>,
    retired_pools: Vec<ShmPool>,
    frame_cb: Option<u32>,
    // Input and clipboard / DnD
    xkb_lib: Option<XkbLib>,
    xkb: Option<XkbState>,
    repeat_rate: i32,
    repeat_delay: i32,
    held_key: Option<(u32, Instant)>,
    /// Serial from explicit pointer button / keyboard key input only (required by `set_selection`).
    last_input_serial: u32,
    pointer_enter_serial: u32,
    pointer_inside: bool,
    pending_axis: (f32, f32),
    pending_axis_precise: bool,
    last_click: Option<(u32, f32, f32)>,
    cursor_shape: Option<u32>,
    offer_mimes: HashMap<u32, Vec<String>>,
    pending_offers: Vec<u32>,
    selection_offer: Option<u32>,
    dnd_offer: Option<u32>,
    clipboard_source: Option<u32>,
    clipboard_text: Option<String>,
    // Lifecycle, async settings & dialogs
    started: Instant,
    last_frame: Instant,
    next_wake_at: Option<Instant>,
    settings: DesktopSettings,
    settings_rx: Option<std::sync::mpsc::Receiver<DesktopSettings>>,
    dialog_rx: Option<std::sync::mpsc::Receiver<DialogResult>>,
    wake: std::sync::Arc<WakePipe>,
    title: String,
    dirty: bool,
    quit: bool,
    user_closed: bool,
    last_error: Option<String>,
    // Screen reader
    atspi: Option<crate::atspi_linux::Bus>,
    atspi_rx: Option<std::sync::mpsc::Receiver<crate::atspi_linux::Bus>>,
}

/// Emit a clear one-line diagnostic to stderr and best-effort append it to `~/.modeldive/logs/display.log`
/// so failures from desktop launchers (`Terminal=false`) still leave a clear trace.
pub(crate) fn log_display_error(stage: &str, detail: &str) {
    let line = format!("modeldive: {stage}: {detail}");
    eprintln!("{line}");
    if let Some(home) = std::env::var_os("HOME") {
        let dir = std::path::PathBuf::from(home).join(".modeldive").join("logs");
        if std::fs::create_dir_all(&dir).is_ok() {
            use std::io::Write;
            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("display.log")) {
                let _ = writeln!(f, "[{ts}] {line}");
            }
        }
    }
}

/// Drain any already-buffered events looking for a server `wl_display.error` sent right before
/// the compositor closed the socket (so `EPIPE`/EOF never hides the real protocol message).
fn drain_pending_display_error(conn: &mut WlConn) -> Option<String> {
    let _ = conn.read_available();
    while let Ok(Some(ev)) = conn.next_event() {
        if let Event::DisplayError { object, code, message } = ev {
            return Some(format!("wl_display.error object={object} code={code}: {message}"));
        }
    }
    None
}

impl WaylandApp {
    fn scale_f32(&self) -> f32 {
        if let (Some(s120), Some(_)) = (self.fractional_scale_120, self.viewport_id) {
            if s120 >= 60 {
                return s120 as f32 / 120.0;
            }
        }
        self.scale.max(1) as f32
    }

    fn sync_scale(&mut self) {
        let best = if self.compositor_ver < 3 {
            1
        } else if let Some(pref) = self.preferred_scale {
            pref.max(1)
        } else {
            self.surface_outputs.iter().filter_map(|o| self.output_scales.get(o)).copied().max().unwrap_or(1).max(1)
        };
        if best != self.scale {
            self.scale = best;
            self.size_changed = true;
            self.dirty = true;
        }
    }

    fn set_cursor_shape(&mut self, shape: u32) {
        if !self.pointer_inside {
            return;
        }
        if self.cursor_shape != Some(shape) {
            if let Some(dev) = self.cursor_shape_device_id {
                self.conn.queue(wl::req_cursor_shape_set(dev, self.pointer_enter_serial, shape));
            } else if let Some(ptr_id) = self.pointer_id {
                // Fallback wl_shm cursor when wp_cursor_shape_manager_v1 is not advertised.
                if self.shm_cursor.is_none() {
                    self.shm_cursor = ShmCursor::create(&mut self.conn, self.compositor_id, self.shm_id);
                }
                if let Some(cur) = self.shm_cursor.as_mut() {
                    let (hx, hy) = cur.draw(shape);
                    let (surf, buf) = (cur.surface_id, cur.buffer_id);
                    self.conn.queue(wl::req_surface_attach(surf, buf, 0, 0));
                    self.conn.queue(wl::req_surface_damage(surf, 0, 0, ShmCursor::SIZE as i32, ShmCursor::SIZE as i32));
                    self.conn.queue(wl::req_surface_commit(surf));
                    self.conn.queue(wl::req_pointer_set_cursor(ptr_id, self.pointer_enter_serial, surf, hx, hy));
                }
            }
            self.cursor_shape = Some(shape);
        }
    }

    fn destroy_offer(&mut self, offer: u32) {
        if offer == 0 {
            return;
        }
        self.conn.queue(wl::req_data_offer_destroy(offer));
        self.conn.objects.remove_server(offer);
        self.offer_mimes.remove(&offer);
        self.pending_offers.retain(|&o| o != offer);
    }

    fn resize_edges(&self, mx: f32, my: f32) -> u32 {
        if self.server_decorated || self.fullscreen || self.maximized {
            return 0;
        }
        let (w, h) = (self.logical_size.0 as f32, self.logical_size.1 as f32);
        let b = 8.0f32;
        let mut edges = 0u32;
        if mx < b {
            edges |= wl::XDG_TOPLEVEL_RESIZE_EDGE_LEFT;
        } else if mx > w - b {
            edges |= wl::XDG_TOPLEVEL_RESIZE_EDGE_RIGHT;
        }
        if my < b {
            edges |= wl::XDG_TOPLEVEL_RESIZE_EDGE_TOP;
        } else if my > h - b {
            edges |= wl::XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM;
        }
        edges
    }

    fn in_csd_titlebar(&self, mx: f32, my: f32) -> bool {
        if self.server_decorated || self.fullscreen || self.state.popup.is_some() || self.state.modal_active {
            return false;
        }
        let Some((bounds, exclude)) = &self.state.titlebar else { return false };
        bounds.contains(mx, my) && !exclude.iter().any(|r| r.contains(mx, my))
    }

    fn flush_pending_axis(&mut self) {
        let (hx, vy) = self.pending_axis;
        if hx == 0.0 && vy == 0.0 {
            self.pending_axis_precise = false;
            return;
        }
        // Wayland positive vertical axis = scroll down; our canvas expects positive = up.
        // Touchpad/finger scroll arrives in logical pixels (1x); discrete wheel notches need 3x.
        let scale = if self.pending_axis_precise { 1.0 } else { 3.0 };
        self.input.scroll_precise = self.pending_axis_precise;
        if hx != 0.0 {
            self.input.scroll.0 += -hx * scale;
        }
        if vy != 0.0 {
            let delta = -vy * scale;
            if self.input.command {
                self.input.zoom += delta * 0.0025;
            } else {
                self.input.scroll.1 += delta;
            }
        }
        self.pending_axis = (0.0, 0.0);
        self.pending_axis_precise = false;
        self.dirty = true;
    }

    fn toggle_fullscreen(&mut self) {
        if self.fullscreen {
            self.conn.queue(wl::req_xdg_toplevel_unset_fullscreen(self.xdg_toplevel_id));
        } else {
            self.conn.queue(wl::req_xdg_toplevel_set_fullscreen(self.xdg_toplevel_id, 0));
        }
    }

    fn read_offer(&mut self, offer_id: u32, mime: &str) -> Option<String> {
        let mut fds = [-1 as c_int; 2];
        if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
            return None;
        }
        let (rfd, wfd) = (fds[0], fds[1]);
        self.conn.queue(wl::req_data_offer_receive(offer_id, mime, wfd));
        self.conn.flush();
        unsafe { close(wfd) };
        let mut out = Vec::new();
        let deadline = Instant::now() + Duration::from_millis(400);
        let mut buf = [0u8; 4096];
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now()).as_millis().max(1) as c_int;
            let mut pfd = PollFd { fd: rfd, events: POLLIN, revents: 0 };
            let pr = unsafe { poll(&mut pfd, 1, rem) };
            if pr < 0 {
                if last_errno() == EINTR {
                    continue;
                }
                break;
            }
            if pr == 0 {
                break;
            }
            let n = unsafe { read(rfd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
            if n < 0 {
                if last_errno() == EINTR {
                    continue;
                }
                break;
            }
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n as usize]);
            if out.len() >= 16 * 1024 * 1024 {
                break;
            }
        }
        unsafe { close(rfd) };
        Some(String::from_utf8_lossy(&out).into_owned())
    }

    fn copy_clipboard(&mut self, text: String) {
        let (Some(mgr), Some(dev)) = (self.data_device_manager_id, self.data_device_id) else {
            self.clipboard_text = Some(text);
            return;
        };
        if let Some(old) = self.clipboard_source.take() {
            self.conn.queue(wl::req_data_source_destroy(old));
        }
        let src = self.conn.objects.alloc(ObjectKind::DataSource);
        self.conn.queue(wl::req_data_device_manager_create_source(mgr, src));
        self.conn.queue(wl::req_data_source_offer(src, "text/plain;charset=utf-8"));
        self.conn.queue(wl::req_data_source_offer(src, "UTF8_STRING"));
        self.conn.queue(wl::req_data_source_offer(src, "text/plain"));
        self.conn.queue(wl::req_data_device_set_selection(dev, src, self.last_input_serial));
        self.clipboard_source = Some(src);
        self.clipboard_text = Some(text);
    }

    fn paste_clipboard(&mut self) -> String {
        if self.clipboard_source.is_some() {
            return self.clipboard_text.clone().unwrap_or_default();
        }
        let Some(offer) = self.selection_offer else { return String::new() };
        let mimes = self.offer_mimes.get(&offer).cloned().unwrap_or_default();
        let wanted = ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
        let Some(mime) = wanted.into_iter().find(|m| mimes.iter().any(|x| x == m)) else { return String::new() };
        self.read_offer(offer, mime).unwrap_or_default()
    }

    fn handle_event(&mut self, ev: Event) {
        match ev {
            Event::DisplayError { object, code, message } => {
                let detail = format!("object={object} code={code}: {message}");
                log_display_error("Wayland protocol error", &detail);
                self.last_error = Some(detail);
                self.quit = true;
            }
            Event::DisplayDeleteId { id } => {
                self.conn.objects.delete(id);
            }
            Event::RegistryGlobal { name, interface, version } => {
                // Bind hotplugged monitors dynamically so moving windows to newly connected HiDPI
                // outputs picks up their scale factor.
                if interface == "wl_output" && !self.output_globals.contains_key(&name) {
                    let oid = self.conn.objects.alloc(ObjectKind::Output);
                    self.conn.queue(wl::req_registry_bind(self.registry_id, name, "wl_output", version.min(2), oid));
                    self.output_globals.insert(name, oid);
                }
            }
            Event::RegistryGlobalRemove { name } => {
                if let Some(oid) = self.output_globals.remove(&name) {
                    self.output_scales.remove(&oid);
                    self.surface_outputs.retain(|&o| o != oid);
                    self.sync_scale();
                }
            }
            Event::FrameDone { id, .. } => {
                if self.frame_cb == Some(id) {
                    self.frame_cb = None;
                }
                // Do NOT recycle `id` here; the compositor owns it until `DisplayDeleteId`.
            }
            Event::BufferRelease { id } => {
                if let Some(pool) = self.pool.as_mut() {
                    for i in 0..2 {
                        if pool.buffers[i] == id {
                            pool.busy[i] = false;
                        }
                    }
                }
                let mut i = 0;
                while i < self.retired_pools.len() {
                    for s in 0..2 {
                        if self.retired_pools[i].buffers[s] == id {
                            self.retired_pools[i].busy[s] = false;
                        }
                    }
                    if !self.retired_pools[i].busy[0] && !self.retired_pools[i].busy[1] {
                        let done = self.retired_pools.swap_remove(i);
                        done.destroy(&mut self.conn);
                    } else {
                        i += 1;
                    }
                }
            }
            Event::SurfaceEnter { output } => {
                if !self.surface_outputs.contains(&output) {
                    self.surface_outputs.push(output);
                }
                self.sync_scale();
            }
            Event::SurfaceLeave { output } => {
                self.surface_outputs.retain(|&o| o != output);
                self.sync_scale();
            }
            Event::SurfacePreferredScale { scale } => {
                self.preferred_scale = Some(scale.max(1));
                self.sync_scale();
            }
            Event::PreferredFractionalScale { scale_120 } => {
                if scale_120 >= 60 && self.fractional_scale_120 != Some(scale_120) {
                    self.fractional_scale_120 = Some(scale_120);
                    self.size_changed = true;
                    self.dirty = true;
                }
            }
            Event::OutputScale { output, scale } => {
                self.output_scales.insert(output, scale.max(1));
                self.sync_scale();
            }
            Event::XdgWmBasePing { serial } => {
                self.conn.queue(wl::req_xdg_wm_base_pong(self.xdg_wm_base_id, serial));
            }
            Event::XdgToplevelConfigure { width, height, maximized, fullscreen, resizing } => {
                if width > 0 && height > 0 {
                    let sz = (width as usize, height as usize);
                    self.pending_size = Some(sz);
                    if !maximized && !fullscreen {
                        self.windowed_size = sz;
                    }
                } else if !maximized && !fullscreen && (self.maximized || self.fullscreen) {
                    // Compositor asks us to pick our own unmaximized/unfullscreened size.
                    self.pending_size = Some(self.windowed_size);
                }
                self.pending_states = Some((maximized, fullscreen, resizing));
            }
            Event::XdgSurfaceConfigure { serial } => {
                // Defer `ack_configure` until `paint()` commits the matching buffer size.
                self.pending_configure_serial = Some(serial);
                if let Some(sz) = self.pending_size.take() {
                    if sz != self.logical_size {
                        self.logical_size = sz;
                        self.size_changed = true;
                    }
                }
                if let Some((max, fs, res)) = self.pending_states.take() {
                    self.maximized = max;
                    self.fullscreen = fs;
                    self.resizing = res;
                }
                self.configured = true;
                self.dirty = true;
            }
            Event::ToplevelDecorationConfigure { mode } => {
                self.server_decorated = mode == wl::ZXDG_TOPLEVEL_DECORATION_MODE_SERVER_SIDE;
                self.dirty = true;
            }
            Event::XdgToplevelClose => {
                if self.app.should_close() {
                    self.user_closed = true;
                    self.quit = true;
                }
            }
            Event::SeatCapabilities { caps } => {
                if let Some(seat_id) = self.seat_id {
                    if caps & wl::WL_SEAT_CAP_POINTER != 0 && self.pointer_id.is_none() {
                        let p = self.conn.objects.alloc(ObjectKind::Pointer);
                        self.conn.queue(wl::req_seat_get_pointer(seat_id, p));
                        self.pointer_id = Some(p);
                    }
                    if caps & wl::WL_SEAT_CAP_KEYBOARD != 0 && self.keyboard_id.is_none() {
                        let k = self.conn.objects.alloc(ObjectKind::Keyboard);
                        self.conn.queue(wl::req_seat_get_keyboard(seat_id, k));
                        self.keyboard_id = Some(k);
                    }
                }
            }
            Event::PointerEnter { serial, x, y, .. } => {
                self.pointer_enter_serial = serial;
                self.pointer_inside = true;
                self.input.mouse = (x, y);
                self.cursor_shape = None; // re-apply cursor shape on enter
                let edges = self.resize_edges(x, y);
                if edges != 0 {
                    self.set_cursor_shape(wl::resize_edge_cursor_shape(edges));
                } else {
                    self.set_cursor_shape(wl::WP_CURSOR_SHAPE_DEFAULT);
                }
                self.dirty = true;
            }
            Event::PointerLeave { .. } => {
                self.pointer_inside = false;
                self.input.mouse = (-1e4, -1e4);
                self.input.down = false;
                self.cursor_shape = None;
                self.dirty = true;
            }
            Event::KeyboardEnter { .. } => {
                if let Some(mut bus) = self.atspi.take() {
                    if bus.set_active(true) {
                        self.atspi = Some(bus);
                    }
                }
                self.dirty = true;
            }
            Event::KeyboardLeave { .. } => {
                if let Some(mut bus) = self.atspi.take() {
                    if bus.set_active(false) {
                        self.atspi = Some(bus);
                    }
                }
                self.input.command = false;
                self.input.shift = false;
                self.input.option = false;
                self.held_key = None;
                self.ime_preedit = None;
                self.dirty = true;
            }
            Event::TextInputEnter { .. } => {
                self.text_input_entered = true;
                self.dirty = true;
            }
            Event::TextInputLeave { .. } => {
                self.text_input_entered = false;
                self.ti_pending_preedit = None;
                self.ti_pending_commit = None;
                self.ime_preedit = None;
                self.text_input_enabled = false;
                self.last_cursor_rect = None;
                self.dirty = true;
            }
            Event::TextInputPreedit { text, .. } => {
                self.ti_pending_preedit = text.filter(|s| !s.is_empty());
            }
            Event::TextInputCommit { text } => {
                self.ti_pending_commit = text.filter(|s| !s.is_empty());
            }
            Event::TextInputDone { .. } => {
                if let Some(committed) = self.ti_pending_commit.take() {
                    for c in committed.chars() {
                        if c >= ' ' && c != '\u{7f}' {
                            self.input.text.push(c);
                        }
                    }
                }
                self.ime_preedit = self.ti_pending_preedit.take();
                self.dirty = true;
            }
            Event::PointerMotion { x, y, .. } => {
                self.input.mouse = (x, y);
                if !self.input.down {
                    let edges = self.resize_edges(x, y);
                    if edges != 0 {
                        self.set_cursor_shape(wl::resize_edge_cursor_shape(edges));
                    }
                }
                self.dirty = true;
            }
            Event::PointerButton { serial, time, button, pressed } => {
                self.last_input_serial = serial;
                match button {
                    wl::BTN_LEFT => {
                        if pressed {
                            let (mx, my) = self.input.mouse;
                            let double = matches!(self.last_click, Some((t, x, y)) if time.wrapping_sub(t) < 400 && (x - mx).abs() < 4.0 && (y - my).abs() < 4.0);
                            self.last_click = if double { None } else { Some((time, mx, my)) };
                            if let Some(seat) = self.seat_id {
                                let edges = self.resize_edges(mx, my);
                                if edges != 0 {
                                    self.conn.queue(wl::req_xdg_toplevel_resize(self.xdg_toplevel_id, seat, serial, edges));
                                    return;
                                }
                                if self.in_csd_titlebar(mx, my) {
                                    if double {
                                        if self.maximized {
                                            self.conn.queue(wl::req_xdg_toplevel_unset_maximized(self.xdg_toplevel_id));
                                        } else {
                                            self.conn.queue(wl::req_xdg_toplevel_set_maximized(self.xdg_toplevel_id));
                                        }
                                    } else {
                                        self.conn.queue(wl::req_xdg_toplevel_move(self.xdg_toplevel_id, seat, serial));
                                    }
                                    return;
                                }
                            }
                            self.input.down = true;
                            self.input.pressed = true;
                            self.input.double = double;
                        } else {
                            self.input.down = false;
                            self.input.released = true;
                        }
                    }
                    wl::BTN_RIGHT if pressed => {
                        let (mx, my) = self.input.mouse;
                        if let Some(seat) = self.seat_id {
                            if self.in_csd_titlebar(mx, my) {
                                self.conn.queue(wl::req_xdg_toplevel_show_window_menu(self.xdg_toplevel_id, seat, serial, mx as i32, my as i32));
                                return;
                            }
                        }
                        self.input.right = true;
                    }
                    _ => {}
                }
                self.dirty = true;
            }
            Event::PointerAxis { horizontal, value, .. } => {
                if horizontal {
                    self.pending_axis.0 += value;
                } else {
                    self.pending_axis.1 += value;
                }
                self.dirty = true;
            }
            Event::PointerAxisSource { source } => {
                self.pending_axis_precise = matches!(source, wl::WL_POINTER_AXIS_SOURCE_FINGER | wl::WL_POINTER_AXIS_SOURCE_CONTINUOUS);
            }
            Event::PointerFrame => {
                self.flush_pending_axis();
            }
            Event::KeyboardKeymap { format, fd, size } => {
                if format == wl::WL_KEYBOARD_KEYMAP_XKB_V1 {
                    if let Some(lib) = self.xkb_lib {
                        self.xkb = XkbState::from_fd(lib, fd, size);
                    }
                }
                unsafe { close(fd) };
            }
            Event::KeyboardModifiers { depressed, latched, locked, group, .. } => {
                if let Some(xkb) = &self.xkb {
                    xkb.update_modifiers(depressed, latched, locked, group);
                    let (shift, ctrl, alt) = xkb.modifiers();
                    self.input.shift = shift;
                    self.input.command = ctrl;
                    self.input.option = alt;
                } else {
                    // Fallback bit positions matching standard XKB base modifiers.
                    self.input.shift = depressed & (1 << 0) != 0;
                    self.input.command = depressed & (1 << 2) != 0;
                    self.input.option = depressed & (1 << 3) != 0;
                }
            }
            Event::KeyboardRepeatInfo { rate, delay } => {
                self.repeat_rate = rate;
                self.repeat_delay = delay;
                if rate <= 0 {
                    self.held_key = None;
                }
            }
            Event::KeyboardKey { serial, key, pressed, .. } => {
                self.last_input_serial = serial;
                if !pressed {
                    if self.held_key.is_some_and(|(k, _)| k == key) {
                        self.held_key = None;
                    }
                    return;
                }
                if self.dispatch_key(key, false) {
                    let is_modifier = matches!(key, 29 | 42 | 54 | 56 | 58 | 97 | 100 | 125 | 126);
                    if !is_modifier && self.repeat_rate > 0 && !self.input.command {
                        let delay_ms = self.repeat_delay.max(50) as u64;
                        self.held_key = Some((key, Instant::now() + Duration::from_millis(delay_ms)));
                    } else {
                        self.held_key = None;
                    }
                }
            }
            Event::DataDeviceOffer { offer } => {
                self.conn.objects.register_server(offer, ObjectKind::DataOffer);
                self.offer_mimes.insert(offer, Vec::new());
                self.pending_offers.push(offer);
                // Reap any orphaned unclaimed offers if a compositor spams unattached offers.
                while self.pending_offers.len() > 8 {
                    let orphan = self.pending_offers.remove(0);
                    if Some(orphan) != self.selection_offer && Some(orphan) != self.dnd_offer {
                        self.destroy_offer(orphan);
                    }
                }
            }
            Event::DataOfferMime { offer, mime } => {
                self.offer_mimes.entry(offer).or_default().push(mime);
            }
            Event::DataDeviceSelection { offer } => {
                if let Some(old) = self.selection_offer.take() {
                    if old != offer && Some(old) != self.dnd_offer {
                        self.destroy_offer(old);
                    }
                }
                self.pending_offers.retain(|&o| o != offer);
                self.selection_offer = (offer != 0).then_some(offer);
            }
            Event::DataDeviceEnter { serial, offer } => {
                if let Some(old) = self.dnd_offer.take() {
                    if old != offer && Some(old) != self.selection_offer {
                        self.destroy_offer(old);
                    }
                }
                self.pending_offers.retain(|&o| o != offer);
                self.dnd_offer = (offer != 0).then_some(offer);
                if offer != 0 {
                    let has_uri = self.offer_mimes.get(&offer).is_some_and(|m| m.iter().any(|x| x == "text/uri-list"));
                    self.conn.queue(wl::req_data_offer_accept(offer, serial, has_uri.then_some("text/uri-list")));
                    if has_uri && self.ddm_ver >= 3 {
                        self.conn.queue(wl::req_data_offer_set_actions(offer, wl::WL_DND_ACTION_COPY, wl::WL_DND_ACTION_COPY));
                    }
                }
            }
            Event::DataDeviceLeave => {
                if let Some(old) = self.dnd_offer.take() {
                    if Some(old) != self.selection_offer {
                        self.destroy_offer(old);
                    }
                }
            }
            Event::DataDeviceDrop => {
                if let Some(offer) = self.dnd_offer.take() {
                    if let Some(text) = self.read_offer(offer, "text/uri-list") {
                        self.input.dropped.extend(wl::parse_uri_list(&text));
                        self.dirty = true;
                    }
                    if self.ddm_ver >= 3 {
                        self.conn.queue(wl::req_data_offer_finish(offer));
                    }
                    if Some(offer) != self.selection_offer {
                        self.destroy_offer(offer);
                    }
                }
            }
            Event::DataSourceSend { fd, .. } => {
                let bytes = self.clipboard_text.as_deref().unwrap_or("").as_bytes().to_vec();
                // Write asynchronously on a helper thread so a stalled peer never freezes the UI loop.
                let spawned = std::thread::Builder::new().name("wl-clip-send".into()).spawn(move || {
                    let mut off = 0;
                    while off < bytes.len() {
                        let n = unsafe { write(fd, bytes[off..].as_ptr() as *const c_void, bytes.len() - off) };
                        if n < 0 {
                            if last_errno() == EINTR {
                                continue;
                            }
                            break;
                        }
                        if n == 0 {
                            break;
                        }
                        off += n as usize;
                    }
                    unsafe { close(fd) };
                });
                if spawned.is_err() {
                    unsafe { close(fd) };
                }
            }
            Event::DataSourceCancelled { source } => {
                if self.clipboard_source == Some(source) {
                    self.clipboard_source = None;
                }
                self.conn.queue(wl::req_data_source_destroy(source));
            }
            _ => {}
        }
    }

    /// Translate one evdev key press (or client-side key repeat) into `Input`. Returns `false` if
    /// the key was consumed by a window-level action (e.g. F11 fullscreen) and must not repeat.
    fn dispatch_key(&mut self, key: u32, is_repeat: bool) -> bool {
        if let Some(xkb) = &self.xkb {
            let (sym, text) = xkb.translate(key, self.input.command);
            if sym == 0xffc8 || key == 87 {
                if !is_repeat {
                    self.toggle_fullscreen();
                }
                return false;
            }
            match wl::keysym_to_key(sym).or_else(|| wl::evdev_to_key(key)) {
                Some(k) => self.input.keys.push(k),
                None if self.input.command => {
                    let map_sym = |s: u32| match s {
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
                    // Fall back to XKB group-0 Latin keysym and then physical evdev key for
                    // non-Latin keyboard layouts when Ctrl is held.
                    let c = map_sym(sym)
                        .or_else(|| xkb.group0_sym(key).and_then(map_sym))
                        .or_else(|| wl::evdev_to_ascii(key, false).map(|ch| ch.to_ascii_lowercase()));
                    if let Some(c) = c {
                        if c == 'v' && !self.input.shift {
                            self.input.paste = Some(self.paste_clipboard());
                        }
                        self.input.shortcuts.push((c, self.input.shift));
                    }
                }
                None => {
                    if !text.is_empty() && text.chars().all(|c| c >= ' ' && c != '\u{7f}') {
                        self.input.text.push_str(&text);
                    }
                }
            }
        } else {
            if key == 87 {
                if !is_repeat {
                    self.toggle_fullscreen();
                }
                return false;
            }
            match wl::evdev_to_key(key) {
                Some(k) => self.input.keys.push(k),
                None => {
                    if let Some(c) = wl::evdev_to_ascii(key, self.input.shift) {
                        if self.input.command {
                            let lc = c.to_ascii_lowercase();
                            if lc == 'v' && !self.input.shift {
                                self.input.paste = Some(self.paste_clipboard());
                            }
                            self.input.shortcuts.push((lc, self.input.shift));
                        } else {
                            self.input.text.push(c);
                        }
                    }
                }
            }
        }
        self.dirty = true;
        true
    }

    fn atspi_window(&self) -> crate::atspi_linux::Window<'_> {
        crate::atspi_linux::Window {
            nodes: &self.state.a11y_tree,
            focus: self.state.focus,
            title: &self.title,
            origin: (0, 0),
            scale: self.scale_f32(),
            size: (self.logical_size.0 as f32, self.logical_size.1 as f32),
        }
    }

    fn atspi_pump(&mut self) {
        if let Some(rx) = self.atspi_rx.as_ref() {
            match rx.try_recv() {
                Ok(bus) => {
                    self.atspi = Some(bus);
                    self.atspi_rx = None;
                    self.dirty = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.atspi_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let Some(mut bus) = self.atspi.take() else { return };
        if let Some(acts) = bus.pump(&self.atspi_window()) {
            if !acts.is_empty() {
                self.state.a11y_actions.extend(acts);
                self.dirty = true;
            }
            self.atspi = Some(bus);
        }
    }

    fn atspi_after_frame(&mut self) {
        let Some(mut bus) = self.atspi.take() else { return };
        if bus.after_frame(&self.atspi_window()) {
            self.atspi = Some(bus);
        }
    }

    fn run_requests(&mut self) {
        if let Some(rx) = self.dialog_rx.as_ref() {
            match rx.try_recv() {
                Ok(res) => {
                    self.dialog_rx = None;
                    if let Some(path) = res.path.filter(|s| !s.is_empty()) {
                        self.input.dropped.push(if res.is_save { format!("save:{path}") } else { path });
                    } else {
                        self.input.dialog_cancelled = true;
                    }
                    self.dirty = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.dialog_rx = None;
                    self.input.dialog_cancelled = true;
                    self.dirty = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
            }
        }
        if let Some(req) = drain_requests().into_iter().next() {
            self.dialog_rx = Some(spawn_dialog(req, std::sync::Arc::clone(&self.wake)));
        }
    }

    fn paint(&mut self) -> bool {
        if !self.configured {
            return false;
        }
        let use_fractional = self.fractional_scale_120.is_some_and(|s| s >= 60) && self.viewport_id.is_some();
        let (px_w, px_h, scale_f) = if use_fractional {
            let s120 = self.fractional_scale_120.unwrap() as f64;
            let pw = ((self.logical_size.0 as f64 * s120) / 120.0).round().max(1.0) as usize;
            let ph = ((self.logical_size.1 as f64 * s120) / 120.0).round().max(1.0) as usize;
            (pw, ph, (s120 / 120.0) as f32)
        } else {
            let s = self.scale.max(1);
            (self.logical_size.0.saturating_mul(s as usize), self.logical_size.1.saturating_mul(s as usize), s as f32)
        };
        if px_w == 0 || px_h == 0 {
            return false;
        }
        let need_pool = self.pool.as_ref().is_none_or(|p| p.px_w != px_w || p.px_h != px_h);
        if need_pool {
            let reused = self.pool.as_mut().is_some_and(|p| p.reconfigure(&mut self.conn, px_w, px_h));
            if !reused {
                if let Some(old) = self.pool.take() {
                    if old.busy[0] || old.busy[1] {
                        self.retired_pools.push(old);
                    } else {
                        old.destroy(&mut self.conn);
                    }
                }
                self.pool = ShmPool::create(&mut self.conn, self.shm_id, px_w, px_h);
            }
        }
        let Some(slot) = self.pool.as_ref().and_then(|p| (0..2).find(|&i| !p.busy[i])) else {
            return false;
        };

        self.flush_pending_axis();
        let dark = self.app.appearance().unwrap_or(self.settings.dark);
        self.canvas.resize(px_w, px_h, scale_f);
        self.input.time = self.started.elapsed().as_secs_f64();
        self.input.preedit = self.ime_preedit.clone();
        let theme = Theme::for_frame_with(dark, self.settings.high_contrast);
        self.state.high_contrast = self.settings.high_contrast;
        self.state.reduced_motion = self.settings.reduced_motion;
        self.state.needs_csd_controls = !self.server_decorated && !self.fullscreen;
        self.state.fullscreen = self.fullscreen;
        self.state.titlebar = None;
        self.state.modal_active = false;
        self.state.cursor = None;
        self.state.animating = false;
        self.state.next_wake = None;
        self.state.focus_rect = None;
        self.state.focus_is_text = false;
        self.state.focus_at_frame_start = Some(self.state.focus);
        self.state.popup_alive = false;
        self.state.window_action = None;
        self.state.a11y_skip = self.atspi.is_none();
        self.text.next_frame();
        let input = std::mem::take(&mut self.input);
        let began = Instant::now();
        {
            let mut ui = Ui { canvas: &mut self.canvas, text: &mut self.text, input: &input, theme: &theme, state: &mut self.state, blocked: None };
            ui.blocked = ui.state.popup.as_ref().map(|_| crate::canvas::Rect::new(-1e6, -1e6, 2e6, 2e6));
            self.app.frame(&mut ui);
            ui.finish();
        }
        self.state.frame_ms = began.elapsed().as_secs_f32() * 1000.0;
        self.input = Input { mouse: input.mouse, down: input.down, command: input.command, shift: input.shift, option: input.option, ..Default::default() };

        if let Some(action) = self.state.window_action.take() {
            match action {
                WindowAction::Close => {
                    if self.app.should_close() {
                        self.user_closed = true;
                        self.quit = true;
                    }
                }
                WindowAction::Minimize => {
                    self.conn.queue(wl::req_xdg_toplevel_set_minimized(self.xdg_toplevel_id));
                }
                WindowAction::ToggleMaximize => {
                    if self.maximized {
                        self.conn.queue(wl::req_xdg_toplevel_unset_maximized(self.xdg_toplevel_id));
                    } else {
                        self.conn.queue(wl::req_xdg_toplevel_set_maximized(self.xdg_toplevel_id));
                    }
                }
            }
        }

        // Sync Wayland `zwp_text_input_v3` enabled state and caret rectangle for IME candidate popups.
        if let Some(ti) = self.text_input_id {
            let want_ime = self.text_input_entered && self.state.focus_is_text && self.state.focus_rect.is_some();
            let rect_i = self.state.focus_rect.map(|fr| {
                (
                    fr.x.round().max(0.0) as i32,
                    fr.y.round().max(0.0) as i32,
                    fr.w.round().max(1.0) as i32,
                    fr.h.round().max(1.0) as i32,
                )
            });
            let mut commit_ti = false;
            if want_ime && !self.text_input_enabled {
                self.conn.queue(wl::req_text_input_enable(ti));
                self.text_input_enabled = true;
                commit_ti = true;
            } else if !want_ime && self.text_input_enabled {
                self.conn.queue(wl::req_text_input_disable(ti));
                self.text_input_enabled = false;
                self.last_cursor_rect = None;
                commit_ti = true;
            }
            if want_ime && rect_i != self.last_cursor_rect {
                if let Some((rx, ry, rw, rh)) = rect_i {
                    self.conn.queue(wl::req_text_input_set_cursor_rectangle(ti, rx, ry, rw, rh));
                    self.last_cursor_rect = rect_i;
                    commit_ti = true;
                }
            }
            if commit_ti {
                self.conn.queue(wl::req_text_input_commit(ti));
            }
        }

        if let Some(s) = self.state.clipboard_out.take() {
            self.copy_clipboard(s);
        }
        let title = self.app.title();
        if title != self.title {
            self.conn.queue(wl::req_xdg_toplevel_set_title(self.xdg_toplevel_id, &title));
            self.title = title;
        }
        let (mx, my) = self.input.mouse;
        let edges = if !self.input.down { self.resize_edges(mx, my) } else { 0 };
        let shape = if edges != 0 {
            wl::resize_edge_cursor_shape(edges)
        } else {
            wl::cursor_shape(self.state.cursor.unwrap_or(Cursor::Arrow))
        };
        self.set_cursor_shape(shape);

        let buf_id = {
            let pool = self.pool.as_mut().unwrap();
            let dst = pool.slot_mut(slot);
            let n = dst.len().min(self.canvas.px.len());
            dst[..n].copy_from_slice(&self.canvas.px[..n]);
            pool.busy[slot] = true;
            pool.buffers[slot]
        };
        if let Some(serial) = self.pending_configure_serial.take() {
            self.conn.queue(wl::req_xdg_surface_ack_configure(self.xdg_surface_id, serial));
            self.conn.queue(wl::req_xdg_surface_set_window_geometry(self.xdg_surface_id, 0, 0, self.logical_size.0 as i32, self.logical_size.1 as i32));
        }
        if use_fractional {
            if self.compositor_ver >= 3 {
                self.conn.queue(wl::req_surface_set_buffer_scale(self.surface_id, 1));
            }
            if let Some(vp) = self.viewport_id {
                self.conn.queue(wl::req_viewport_set_destination(vp, self.logical_size.0 as i32, self.logical_size.1 as i32));
            }
        } else if self.compositor_ver >= 3 {
            self.conn.queue(wl::req_surface_set_buffer_scale(self.surface_id, self.scale.max(1)));
        }
        self.conn.queue(wl::req_surface_attach(self.surface_id, buf_id, 0, 0));
        if self.compositor_ver >= 4 {
            self.conn.queue(wl::req_surface_damage_buffer(self.surface_id, 0, 0, px_w as i32, px_h as i32));
        } else {
            self.conn.queue(wl::req_surface_damage(self.surface_id, 0, 0, self.logical_size.0 as i32, self.logical_size.1 as i32));
        }
        let now = Instant::now();
        self.dirty = self.state.animating || self.app.busy() || crate::probing();
        self.next_wake_at = self.state.next_wake.map(|secs| now + Duration::from_secs_f64(secs.clamp(0.01, 10.0)));
        self.size_changed = false;
        // Recover if a compositor (e.g. tiling WM workspace switch or initial map on Hyprland/Sway/Mutter)
        // never delivered an older `wl_surface.frame` callback, otherwise animations stay stuck on the 50 ms fallback.
        if self.frame_cb.is_some() && self.last_frame.elapsed() >= Duration::from_millis(250) {
            self.frame_cb = None;
        }
        if self.dirty && self.frame_cb.is_none() {
            let cb = self.conn.objects.alloc(ObjectKind::FrameCallback);
            self.conn.queue(wl::req_surface_frame(self.surface_id, cb));
            self.frame_cb = Some(cb);
        }
        self.conn.queue(wl::req_surface_commit(self.surface_id));
        self.conn.flush();
        self.last_frame = now;
        crate::drawn_frame();
        if crate::shown_frame() {
            self.user_closed = true;
            self.quit = true;
        }
        self.atspi_after_frame();
        true
    }
}

/// Try to open and run a native Wayland window. Returns `Err(app)` untouched if Wayland is
/// unavailable, lacks required protocols, or fails before mapping the window so `linux::run`
/// can fall back cleanly to X11/XWayland.
pub fn try_run(app: Box<dyn App>, title: &str, width: f64, height: f64) -> Result<(), Box<dyn App>> {
    if wl::force_x11_from_env(
        std::env::var("MODELDIVE_X11").ok().as_deref(),
        std::env::var("MODELDIVE_BACKEND").ok().as_deref(),
        std::env::var("WINIT_UNIX_BACKEND").ok().as_deref(),
    ) {
        return Err(app);
    }
    let wl_disp = std::env::var("WAYLAND_DISPLAY").ok();
    let runtime = std::env::var("XDG_RUNTIME_DIR").ok();
    let Some(sock_path) = wl::socket_path(wl_disp.as_deref(), runtime.as_deref()) else {
        return Err(app);
    };
    let Some(mut conn) = WlConn::connect(&sock_path) else {
        log_display_error("Wayland connect failed", &format!("could not connect to {}; trying X11 fallback", sock_path.display()));
        return Err(app);
    };

    // Registry discovery roundtrip.
    let reg_id = conn.objects.alloc(ObjectKind::Registry);
    let sync_id = conn.objects.alloc(ObjectKind::SyncCallback);
    conn.queue(wl::req_display_get_registry(reg_id));
    conn.queue(wl::req_display_sync(sync_id));
    if !conn.flush() {
        let err = drain_pending_display_error(&mut conn).unwrap_or_else(|| "socket write failed during registry handshake".into());
        log_display_error("Wayland startup failed", &format!("{err}; trying X11 fallback"));
        return Err(app);
    }
    let mut globals = Globals::default();
    let mut synced = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while !synced && Instant::now() < deadline {
        if !conn.read_available() {
            let err = drain_pending_display_error(&mut conn).unwrap_or_else(|| "compositor closed socket during registry handshake".into());
            log_display_error("Wayland startup failed", &format!("{err}; trying X11 fallback"));
            return Err(app);
        }
        loop {
            match conn.next_event() {
                Ok(Some(Event::RegistryGlobal { name, interface, version })) => match interface.as_str() {
                    "wl_compositor" => globals.compositor = Some((name, version)),
                    "wl_shm" => globals.shm = Some((name, version)),
                    "xdg_wm_base" => globals.xdg_wm_base = Some((name, version)),
                    "wl_seat" if globals.seat.is_none() => globals.seat = Some((name, version)),
                    "wl_data_device_manager" => globals.data_device_manager = Some((name, version)),
                    "zxdg_decoration_manager_v1" => globals.decoration_manager = Some((name, version)),
                    "wp_cursor_shape_manager_v1" => globals.cursor_shape_manager = Some((name, version)),
                    "wp_fractional_scale_manager_v1" => globals.fractional_scale_manager = Some((name, version)),
                    "wp_viewporter" => globals.viewporter = Some((name, version)),
                    "zwp_text_input_manager_v3" => globals.text_input_manager = Some((name, version)),
                    "wl_output" => globals.outputs.push((name, version)),
                    _ => {}
                },
                Ok(Some(Event::SyncDone { id, .. })) if id == sync_id => {
                    // Wait for `DisplayDeleteId` before recycling `sync_id`.
                    synced = true;
                }
                Ok(Some(Event::DisplayDeleteId { id })) => conn.objects.delete(id),
                Ok(Some(Event::DisplayError { object, code, message })) => {
                    log_display_error("Wayland handshake error", &format!("object={object} code={code}: {message}; trying X11 fallback"));
                    return Err(app);
                }
                Err(e) => {
                    log_display_error("Wayland wire decode error", &format!("{e}; trying X11 fallback"));
                    return Err(app);
                }
                Ok(Some(_)) => {}
                Ok(None) => break,
            }
        }
        if !synced {
            let rem = deadline.saturating_duration_since(Instant::now()).as_millis().max(1) as c_int;
            conn.wait_readable(rem);
        }
    }

    let (Some((comp_name, comp_ver)), Some((shm_name, shm_ver)), Some((wm_name, wm_ver))) = (globals.compositor, globals.shm, globals.xdg_wm_base) else {
        log_display_error("Wayland missing globals", "compositor did not advertise wl_compositor/wl_shm/xdg_wm_base; trying X11 fallback");
        return Err(app);
    };

    // Bind required and optional globals.
    let comp_ver = comp_ver.min(6);
    let comp_id = conn.objects.alloc(ObjectKind::Compositor);
    conn.queue(wl::req_registry_bind(reg_id, comp_name, "wl_compositor", comp_ver, comp_id));

    let shm_id = conn.objects.alloc(ObjectKind::Shm);
    conn.queue(wl::req_registry_bind(reg_id, shm_name, "wl_shm", shm_ver.min(1), shm_id));

    let xdg_wm_base_id = conn.objects.alloc(ObjectKind::XdgWmBase);
    conn.queue(wl::req_registry_bind(reg_id, wm_name, "xdg_wm_base", wm_ver.min(2), xdg_wm_base_id));

    let mut output_globals = HashMap::new();
    for (out_name, out_ver) in globals.outputs {
        let oid = conn.objects.alloc(ObjectKind::Output);
        conn.queue(wl::req_registry_bind(reg_id, out_name, "wl_output", out_ver.min(2), oid));
        output_globals.insert(out_name, oid);
    }

    let seat_id = globals.seat.map(|(n, v)| {
        let id = conn.objects.alloc(ObjectKind::Seat);
        conn.queue(wl::req_registry_bind(reg_id, n, "wl_seat", v.min(5), id));
        id
    });

    let (data_device_manager_id, ddm_ver) = match globals.data_device_manager {
        Some((n, v)) => {
            let ver = v.min(3);
            let id = conn.objects.alloc(ObjectKind::DataDeviceManager);
            conn.queue(wl::req_registry_bind(reg_id, n, "wl_data_device_manager", ver, id));
            (Some(id), ver)
        }
        None => (None, 0),
    };
    let data_device_id = match (data_device_manager_id, seat_id) {
        (Some(mgr), Some(seat)) => {
            let id = conn.objects.alloc(ObjectKind::DataDevice);
            conn.queue(wl::req_data_device_manager_get(mgr, id, seat));
            Some(id)
        }
        _ => None,
    };

    // Create surface + xdg_surface + xdg_toplevel.
    let surface_id = conn.objects.alloc(ObjectKind::Surface);
    conn.queue(wl::req_compositor_create_surface(comp_id, surface_id));
    let xdg_surface_id = conn.objects.alloc(ObjectKind::XdgSurface);
    conn.queue(wl::req_xdg_wm_base_get_xdg_surface(xdg_wm_base_id, xdg_surface_id, surface_id));
    let xdg_toplevel_id = conn.objects.alloc(ObjectKind::XdgToplevel);
    conn.queue(wl::req_xdg_surface_get_toplevel(xdg_surface_id, xdg_toplevel_id));
    conn.queue(wl::req_xdg_toplevel_set_title(xdg_toplevel_id, title));
    conn.queue(wl::req_xdg_toplevel_set_app_id(xdg_toplevel_id, "ModelDive"));
    conn.queue(wl::req_xdg_toplevel_set_min_size(xdg_toplevel_id, 680, 500));

    let decoration_id = if let Some((n, v)) = globals.decoration_manager {
        let mgr = conn.objects.alloc(ObjectKind::DecorationManager);
        let dec = conn.objects.alloc(ObjectKind::ToplevelDecoration);
        conn.queue(wl::req_registry_bind(reg_id, n, "zxdg_decoration_manager_v1", v.min(1), mgr));
        conn.queue(wl::req_decoration_get(mgr, dec, xdg_toplevel_id));
        conn.queue(wl::req_decoration_set_mode(dec, wl::ZXDG_TOPLEVEL_DECORATION_MODE_SERVER_SIDE));
        Some(dec)
    } else {
        None
    };

    let cursor_shape_manager_id = globals.cursor_shape_manager.map(|(n, v)| {
        let mgr = conn.objects.alloc(ObjectKind::CursorShapeManager);
        conn.queue(wl::req_registry_bind(reg_id, n, "wp_cursor_shape_manager_v1", v.min(1), mgr));
        mgr
    });

    // Optional crisp fractional scaling (`wp_fractional_scale_manager_v1` + `wp_viewporter`).
    let (fractional_scale_id, viewport_id) = match (globals.fractional_scale_manager, globals.viewporter) {
        (Some((fn_, fv)), Some((vn, vv))) => {
            let fm = conn.objects.alloc(ObjectKind::FractionalScaleManager);
            let fs = conn.objects.alloc(ObjectKind::FractionalScale);
            conn.queue(wl::req_registry_bind(reg_id, fn_, "wp_fractional_scale_manager_v1", fv.min(1), fm));
            conn.queue(wl::req_fractional_scale_get(fm, fs, surface_id));

            let vm = conn.objects.alloc(ObjectKind::Viewporter);
            let vp = conn.objects.alloc(ObjectKind::Viewport);
            conn.queue(wl::req_registry_bind(reg_id, vn, "wp_viewporter", vv.min(1), vm));
            conn.queue(wl::req_viewporter_get_viewport(vm, vp, surface_id));
            (Some(fs), Some(vp))
        }
        _ => (None, None),
    };

    // Optional native Wayland IME (`zwp_text_input_manager_v3`).
    let text_input_id = match (globals.text_input_manager, seat_id) {
        (Some((n, v)), Some(seat)) => {
            let mgr = conn.objects.alloc(ObjectKind::TextInputManager);
            let ti = conn.objects.alloc(ObjectKind::TextInput);
            conn.queue(wl::req_registry_bind(reg_id, n, "zwp_text_input_manager_v3", v.min(1), mgr));
            conn.queue(wl::req_text_input_manager_get(mgr, ti, seat));
            Some(ti)
        }
        _ => None,
    };

    // Initial empty commit triggers the compositor's initial xdg_surface.configure.
    conn.queue(wl::req_surface_commit(surface_id));
    conn.flush();

    // Avoid SIGPIPE killing the process if a clipboard peer closes its pipe early.
    unsafe { signal(SIGPIPE, SIG_IGN) };

    let wake = WakePipe::new();
    let (settings, settings_rx) = start_settings_monitor(std::sync::Arc::clone(&wake));
    let init_logical = ((width as usize).max(1), (height as usize).max(1));
    let mut state = WaylandApp {
        conn,
        app,
        canvas: Canvas::new(1, 1, 1.0),
        text: Text::new(),
        state: UiState::default(),
        input: Input::default(),
        registry_id: reg_id,
        compositor_id: comp_id,
        compositor_ver: comp_ver,
        shm_id,
        surface_id,
        xdg_wm_base_id,
        xdg_surface_id,
        xdg_toplevel_id,
        decoration_id,
        seat_id,
        pointer_id: None,
        keyboard_id: None,
        data_device_manager_id,
        ddm_ver,
        data_device_id,
        cursor_shape_device_id: None,
        shm_cursor: None,
        fractional_scale_id,
        viewport_id,
        text_input_id,
        text_input_entered: false,
        text_input_enabled: false,
        ti_pending_preedit: None,
        ti_pending_commit: None,
        ime_preedit: None,
        last_cursor_rect: None,
        output_globals,
        logical_size: init_logical,
        windowed_size: init_logical,
        pending_size: None,
        pending_states: None,
        pending_configure_serial: None,
        configured: false,
        server_decorated: false,
        maximized: false,
        fullscreen: false,
        resizing: false,
        size_changed: false,
        scale: 1,
        preferred_scale: None,
        fractional_scale_120: None,
        output_scales: HashMap::new(),
        surface_outputs: Vec::new(),
        pool: None,
        retired_pools: Vec::new(),
        frame_cb: None,
        xkb_lib: load_xkb(),
        xkb: None,
        repeat_rate: 25,
        repeat_delay: 400,
        held_key: None,
        last_input_serial: 0,
        pointer_enter_serial: 0,
        pointer_inside: false,
        pending_axis: (0.0, 0.0),
        pending_axis_precise: false,
        last_click: None,
        cursor_shape: None,
        offer_mimes: HashMap::new(),
        pending_offers: Vec::new(),
        selection_offer: None,
        dnd_offer: None,
        clipboard_source: None,
        clipboard_text: None,
        started: Instant::now(),
        last_frame: Instant::now() - Duration::from_secs(1),
        next_wake_at: None,
        settings,
        settings_rx: Some(settings_rx),
        dialog_rx: None,
        wake,
        title: title.to_string(),
        dirty: true,
        quit: false,
        user_closed: false,
        last_error: None,
        atspi: None,
        atspi_rx: Some(crate::atspi_linux::start()),
    };

    while !state.quit {
        state.wake.drain();
        let read_ok = state.conn.read_available();
        loop {
            match state.conn.next_event() {
                Ok(Some(ev)) => state.handle_event(ev),
                Ok(None) => break,
                Err(e) => {
                    log_display_error("Wayland wire decode error", e);
                    state.last_error = Some(e.to_string());
                    state.quit = true;
                    break;
                }
            }
        }
        if !read_ok {
            if state.last_error.is_none() {
                state.last_error = Some("compositor closed the Wayland socket".into());
            }
            break;
        }
        // Attach wp_cursor_shape_device_v1 once wl_pointer has been created from seat caps.
        if state.cursor_shape_device_id.is_none() {
            if let (Some(mgr), Some(ptr)) = (cursor_shape_manager_id, state.pointer_id) {
                let dev = state.conn.objects.alloc(ObjectKind::CursorShapeDevice);
                state.conn.queue(wl::req_cursor_shape_get_pointer(mgr, dev, ptr));
                state.cursor_shape_device_id = Some(dev);
            }
        }
        if state.quit {
            break;
        }
        // Client-side keyboard auto-repeat driven by `wl_keyboard.repeat_info`.
        if let Some((key, next_at)) = state.held_key {
            let now = Instant::now();
            if now >= next_at {
                if state.repeat_rate > 0 && state.dispatch_key(key, true) {
                    let step_ms = (1000 / state.repeat_rate.max(1)).max(10) as u64;
                    state.held_key = Some((key, now + Duration::from_millis(step_ms)));
                } else {
                    state.held_key = None;
                }
            }
        }
        state.atspi_pump();
        state.run_requests();
        // Drain asynchronous Portal Settings updates (dark mode, high contrast, reduced motion).
        if let Some(rx) = state.settings_rx.as_ref() {
            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(s) => {
                        if s != state.settings {
                            state.settings = s;
                            state.dirty = true;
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
                state.settings_rx = None;
            }
        }
        let now = Instant::now();
        if state.next_wake_at.is_some_and(|at| now >= at) {
            state.dirty = true;
            state.next_wake_at = None;
        }

        // Frame pacing driven natively by `wl_surface.frame` (no artificial 60 Hz cap on
        // 120/144/240 Hz monitors), with a 50 ms fallback if a frame callback is delayed.
        let want_draw = state.configured && (state.dirty || state.size_changed || state.app.busy() || crate::probing());
        let mut timeout: Option<Duration> = None;
        if want_draw {
            let frame_ready = state.frame_cb.is_none()
                || state.size_changed
                || state.resizing
                || state.last_frame.elapsed() >= Duration::from_millis(50);
            if frame_ready {
                let painted = state.paint();
                if !painted {
                    // Both SHM slots are still held by the compositor: wake quickly once a release arrives.
                    timeout = Some(Duration::from_millis(16));
                } else if state.dirty || state.app.busy() {
                    // Compositor will wake us immediately via `wl_surface.frame`; 50 ms safety cap.
                    timeout = Some(Duration::from_millis(50));
                }
            } else {
                let rem = Duration::from_millis(50).saturating_sub(state.last_frame.elapsed()).max(Duration::from_millis(1));
                timeout = Some(rem);
            }
        }
        if let Some(at) = state.next_wake_at {
            let d = at.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
            timeout = Some(timeout.map_or(d, |t| t.min(d)));
        }
        if let Some((_, next_at)) = state.held_key {
            let d = next_at.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
            timeout = Some(timeout.map_or(d, |t| t.min(d)));
        }
        if state.atspi_rx.is_some() {
            let d = Duration::from_millis(250);
            timeout = Some(timeout.map_or(d, |t| t.min(d)));
        }

        if !state.conn.flush() {
            if let Some(err) = drain_pending_display_error(&mut state.conn) {
                log_display_error("Wayland protocol error", &err);
                state.last_error = Some(err);
            } else if state.last_error.is_none() {
                let err = format!("socket write failed (errno {})", last_errno());
                log_display_error("Wayland send error", &err);
                state.last_error = Some(err);
            }
            break;
        }
        if state.quit {
            break;
        }
        let wl_events = POLLIN | if state.conn.out_queue.is_empty() { 0 } else { POLLOUT };
        let mut pfds = [
            PollFd { fd: state.conn.fd, events: wl_events, revents: 0 },
            PollFd { fd: -1, events: POLLIN, revents: 0 },
            PollFd { fd: state.wake.read_fd(), events: POLLIN, revents: 0 },
        ];
        if let Some(bus) = &state.atspi {
            pfds[1] = PollFd { fd: bus.fd(), events: POLLIN | if bus.wants_write() { POLLOUT } else { 0 }, revents: 0 };
        }
        let poll_ms: c_int = match timeout {
            Some(d) => d.as_millis().clamp(1, 60_000) as c_int,
            None => -1,
        };
        unsafe { poll(pfds.as_mut_ptr(), 3, poll_ms) };
    }

    if let Some(cur) = state.shm_cursor.take() {
        cur.destroy(&mut state.conn);
    }
    if let Some(ti) = state.text_input_id.take() {
        state.conn.queue(wl::req_text_input_destroy(ti));
    }
    if let Some(fs) = state.fractional_scale_id.take() {
        state.conn.queue(wl::req_fractional_scale_destroy(fs));
    }
    if let Some(vp) = state.viewport_id.take() {
        state.conn.queue(wl::req_viewport_destroy(vp));
    }
    for pool in state.retired_pools.drain(..) {
        pool.destroy(&mut state.conn);
    }
    if let Some(pool) = state.pool.take() {
        pool.destroy(&mut state.conn);
    }
    if let Some(dec) = state.decoration_id.take() {
        state.conn.queue(wl::req_decoration_destroy(dec));
    }
    state.conn.queue(wl::req_xdg_toplevel_destroy(state.xdg_toplevel_id));
    state.conn.queue(wl::req_xdg_surface_destroy(state.xdg_surface_id));
    state.conn.queue(wl::req_surface_destroy(state.surface_id));
    state.conn.flush();
    // If Wayland died before the compositor ever configured/mapped our window, hand the app back
    // to `linux::run` so it seamlessly retries X11/XWayland instead of silently exiting 0.
    if !state.configured && !state.user_closed {
        let why = state.last_error.as_deref().unwrap_or("connection ended before initial configure");
        log_display_error("Wayland window did not open", &format!("{why}; trying X11 fallback"));
        return Err(state.app);
    }
    Ok(())
}
