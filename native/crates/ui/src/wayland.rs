//! Wayland wire protocol: marshalling, framing, object dispatch, socket resolution, evdev key
//! translation and URI-list decoding — pure Rust, zero external crates, unit-tested on every OS.
//!
//! The Linux socket/shm/XKB transport lives in `wayland_linux.rs`, following the same split as
//! `dbus.rs` + `atspi.rs` + `atspi_linux.rs`.
//!
//! Wire format (Wayland protocol specification §Wire Format):
//! - Native-endian 32-bit words.
//! - 8-byte header: `object_id: u32`, `((size_bytes as u32) << 16) | (opcode as u32)`.
//! - `size_bytes` is a multiple of 4 and at least 8.
//! - Strings: `u32` byte length including trailing NUL (`0` = null), bytes, NUL, 4-byte zero pad.
//! - Arrays: `u32` byte length, bytes, 4-byte zero pad.
//! - Fixed-point (`wl_fixed_t`): signed 24.8 fixed-point `i32` (`raw as f32 / 256.0`).
//! - File descriptors (`fd`): zero bytes in the message payload; carried out-of-band in
//!   `SCM_RIGHTS` ancillary data in argument order.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

use crate::ui::{Cursor, Key};

// ---------------------------------------------------------------------------------------------
// Well-known IDs, opcodes and constants (from wayland.xml, xdg-shell.xml,
// xdg-decoration-unstable-v1.xml and cursor-shape-v1.xml)

pub const WL_DISPLAY_ID: u32 = 1;

// wl_display requests / events
pub const WL_DISPLAY_SYNC: u16 = 0;
pub const WL_DISPLAY_GET_REGISTRY: u16 = 1;
pub const WL_DISPLAY_EV_ERROR: u16 = 0;
pub const WL_DISPLAY_EV_DELETE_ID: u16 = 1;

// wl_registry requests / events
pub const WL_REGISTRY_BIND: u16 = 0;
pub const WL_REGISTRY_EV_GLOBAL: u16 = 0;
pub const WL_REGISTRY_EV_GLOBAL_REMOVE: u16 = 1;

// wl_callback events
pub const WL_CALLBACK_EV_DONE: u16 = 0;

// wl_compositor requests
pub const WL_COMPOSITOR_CREATE_SURFACE: u16 = 0;

// wl_shm requests / events / formats
pub const WL_SHM_CREATE_POOL: u16 = 0;
pub const WL_SHM_EV_FORMAT: u16 = 0;
pub const WL_SHM_FORMAT_ARGB8888: u32 = 0;
pub const WL_SHM_FORMAT_XRGB8888: u32 = 1;

// wl_shm_pool requests
pub const WL_SHM_POOL_CREATE_BUFFER: u16 = 0;
pub const WL_SHM_POOL_DESTROY: u16 = 1;
pub const WL_SHM_POOL_RESIZE: u16 = 2;

// wl_buffer requests / events
pub const WL_BUFFER_DESTROY: u16 = 0;
pub const WL_BUFFER_EV_RELEASE: u16 = 0;

// wl_surface requests / events
pub const WL_SURFACE_DESTROY: u16 = 0;
pub const WL_SURFACE_ATTACH: u16 = 1;
pub const WL_SURFACE_DAMAGE: u16 = 2;
pub const WL_SURFACE_FRAME: u16 = 3;
pub const WL_SURFACE_COMMIT: u16 = 6;
pub const WL_SURFACE_SET_BUFFER_SCALE: u16 = 8;
pub const WL_SURFACE_DAMAGE_BUFFER: u16 = 9;
pub const WL_SURFACE_EV_ENTER: u16 = 0;
pub const WL_SURFACE_EV_LEAVE: u16 = 1;
pub const WL_SURFACE_EV_PREFERRED_BUFFER_SCALE: u16 = 2;

// wl_output events
pub const WL_OUTPUT_EV_SCALE: u16 = 3;

// wl_seat requests / events / capability bits
pub const WL_SEAT_GET_POINTER: u16 = 0;
pub const WL_SEAT_GET_KEYBOARD: u16 = 1;
pub const WL_SEAT_EV_CAPABILITIES: u16 = 0;
pub const WL_SEAT_CAP_POINTER: u32 = 1;
pub const WL_SEAT_CAP_KEYBOARD: u32 = 2;

// wl_pointer requests / events / evdev buttons
pub const WL_POINTER_SET_CURSOR: u16 = 0;
pub const WL_POINTER_RELEASE: u16 = 1;
pub const WL_POINTER_EV_ENTER: u16 = 0;
pub const WL_POINTER_EV_LEAVE: u16 = 1;
pub const WL_POINTER_EV_MOTION: u16 = 2;
pub const WL_POINTER_EV_BUTTON: u16 = 3;
pub const WL_POINTER_EV_AXIS: u16 = 4;
pub const WL_POINTER_EV_FRAME: u16 = 5;
pub const WL_POINTER_EV_AXIS_SOURCE: u16 = 6;
pub const WL_POINTER_AXIS_SOURCE_WHEEL: u32 = 0;
pub const WL_POINTER_AXIS_SOURCE_FINGER: u32 = 1;
pub const WL_POINTER_AXIS_SOURCE_CONTINUOUS: u32 = 2;
pub const BTN_LEFT: u32 = 0x110;
pub const BTN_RIGHT: u32 = 0x111;
pub const BTN_MIDDLE: u32 = 0x112;
pub const WL_POINTER_AXIS_VERTICAL: u32 = 0;
pub const WL_POINTER_AXIS_HORIZONTAL: u32 = 1;

// wl_keyboard requests / events
pub const WL_KEYBOARD_RELEASE: u16 = 0;
pub const WL_KEYBOARD_EV_KEYMAP: u16 = 0;
pub const WL_KEYBOARD_EV_ENTER: u16 = 1;
pub const WL_KEYBOARD_EV_LEAVE: u16 = 2;
pub const WL_KEYBOARD_EV_KEY: u16 = 3;
pub const WL_KEYBOARD_EV_MODIFIERS: u16 = 4;
pub const WL_KEYBOARD_EV_REPEAT_INFO: u16 = 5;
pub const WL_KEYBOARD_KEYMAP_XKB_V1: u32 = 1;

// wl_data_device_manager / wl_data_device / wl_data_offer / wl_data_source
pub const WL_DATA_DEVICE_MANAGER_CREATE_DATA_SOURCE: u16 = 0;
pub const WL_DATA_DEVICE_MANAGER_GET_DATA_DEVICE: u16 = 1;
pub const WL_DATA_DEVICE_SET_SELECTION: u16 = 1;
pub const WL_DATA_DEVICE_EV_DATA_OFFER: u16 = 0;
pub const WL_DATA_DEVICE_EV_ENTER: u16 = 1;
pub const WL_DATA_DEVICE_EV_LEAVE: u16 = 2;
pub const WL_DATA_DEVICE_EV_MOTION: u16 = 3;
pub const WL_DATA_DEVICE_EV_DROP: u16 = 4;
pub const WL_DATA_DEVICE_EV_SELECTION: u16 = 5;
pub const WL_DATA_OFFER_ACCEPT: u16 = 0;
pub const WL_DATA_OFFER_RECEIVE: u16 = 1;
pub const WL_DATA_OFFER_DESTROY: u16 = 2;
pub const WL_DATA_OFFER_FINISH: u16 = 3;
pub const WL_DATA_OFFER_SET_ACTIONS: u16 = 4;
pub const WL_DATA_OFFER_EV_OFFER: u16 = 0;
pub const WL_DATA_SOURCE_OFFER: u16 = 0;
pub const WL_DATA_SOURCE_DESTROY: u16 = 1;
pub const WL_DATA_SOURCE_EV_SEND: u16 = 1;
pub const WL_DATA_SOURCE_EV_CANCELLED: u16 = 2;
pub const WL_DND_ACTION_COPY: u32 = 1;

// xdg_wm_base / xdg_surface / xdg_toplevel
pub const XDG_WM_BASE_DESTROY: u16 = 0;
pub const XDG_WM_BASE_GET_XDG_SURFACE: u16 = 2;
pub const XDG_WM_BASE_PONG: u16 = 3;
pub const XDG_WM_BASE_EV_PING: u16 = 0;

pub const XDG_SURFACE_DESTROY: u16 = 0;
pub const XDG_SURFACE_GET_TOPLEVEL: u16 = 1;
pub const XDG_SURFACE_SET_WINDOW_GEOMETRY: u16 = 3;
pub const XDG_SURFACE_ACK_CONFIGURE: u16 = 4;
pub const XDG_SURFACE_EV_CONFIGURE: u16 = 0;

pub const XDG_TOPLEVEL_DESTROY: u16 = 0;
pub const XDG_TOPLEVEL_SET_TITLE: u16 = 2;
pub const XDG_TOPLEVEL_SET_APP_ID: u16 = 3;
pub const XDG_TOPLEVEL_SHOW_WINDOW_MENU: u16 = 4;
pub const XDG_TOPLEVEL_MOVE: u16 = 5;
pub const XDG_TOPLEVEL_RESIZE: u16 = 6;
pub const XDG_TOPLEVEL_SET_MIN_SIZE: u16 = 8;
pub const XDG_TOPLEVEL_SET_MAXIMIZED: u16 = 9;
pub const XDG_TOPLEVEL_UNSET_MAXIMIZED: u16 = 10;
pub const XDG_TOPLEVEL_SET_FULLSCREEN: u16 = 11;
pub const XDG_TOPLEVEL_UNSET_FULLSCREEN: u16 = 12;
pub const XDG_TOPLEVEL_SET_MINIMIZED: u16 = 13;
pub const XDG_TOPLEVEL_EV_CONFIGURE: u16 = 0;
pub const XDG_TOPLEVEL_EV_CLOSE: u16 = 1;

pub const XDG_TOPLEVEL_STATE_MAXIMIZED: u32 = 1;
pub const XDG_TOPLEVEL_STATE_FULLSCREEN: u32 = 2;
pub const XDG_TOPLEVEL_STATE_RESIZING: u32 = 3;

pub const XDG_TOPLEVEL_RESIZE_EDGE_TOP: u32 = 1;
pub const XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM: u32 = 2;
pub const XDG_TOPLEVEL_RESIZE_EDGE_LEFT: u32 = 4;
pub const XDG_TOPLEVEL_RESIZE_EDGE_RIGHT: u32 = 8;

// zxdg_decoration_manager_v1 / zxdg_toplevel_decoration_v1
pub const ZXDG_DECORATION_MANAGER_GET_TOPLEVEL_DECORATION: u16 = 1;
pub const ZXDG_TOPLEVEL_DECORATION_DESTROY: u16 = 0;
pub const ZXDG_TOPLEVEL_DECORATION_SET_MODE: u16 = 1;
pub const ZXDG_TOPLEVEL_DECORATION_EV_CONFIGURE: u16 = 0;
pub const ZXDG_TOPLEVEL_DECORATION_MODE_CLIENT_SIDE: u32 = 1;
pub const ZXDG_TOPLEVEL_DECORATION_MODE_SERVER_SIDE: u32 = 2;

// wp_cursor_shape_manager_v1 / wp_cursor_shape_device_v1
pub const WP_CURSOR_SHAPE_MANAGER_GET_POINTER: u16 = 1;
pub const WP_CURSOR_SHAPE_DEVICE_SET_SHAPE: u16 = 1;
pub const WP_CURSOR_SHAPE_DEFAULT: u32 = 1;
pub const WP_CURSOR_SHAPE_POINTER: u32 = 9;
pub const WP_CURSOR_SHAPE_TEXT: u32 = 10;
pub const WP_CURSOR_SHAPE_GRAB: u32 = 14;
pub const WP_CURSOR_SHAPE_EW_RESIZE: u32 = 24;
pub const WP_CURSOR_SHAPE_NS_RESIZE: u32 = 25;
pub const WP_CURSOR_SHAPE_NESW_RESIZE: u32 = 26;
pub const WP_CURSOR_SHAPE_NWSE_RESIZE: u32 = 27;

// wp_fractional_scale_manager_v1 / wp_fractional_scale_v1
pub const WP_FRACTIONAL_SCALE_MANAGER_DESTROY: u16 = 0;
pub const WP_FRACTIONAL_SCALE_MANAGER_GET_FRACTIONAL_SCALE: u16 = 1;
pub const WP_FRACTIONAL_SCALE_DESTROY: u16 = 0;
pub const WP_FRACTIONAL_SCALE_EV_PREFERRED_SCALE: u16 = 0;

// wp_viewporter / wp_viewport
pub const WP_VIEWPORTER_DESTROY: u16 = 0;
pub const WP_VIEWPORTER_GET_VIEWPORT: u16 = 1;
pub const WP_VIEWPORT_DESTROY: u16 = 0;
pub const WP_VIEWPORT_SET_DESTINATION: u16 = 2;

// zwp_text_input_manager_v3 / zwp_text_input_v3
pub const ZWP_TEXT_INPUT_MANAGER_DESTROY: u16 = 0;
pub const ZWP_TEXT_INPUT_MANAGER_GET_TEXT_INPUT: u16 = 1;
pub const ZWP_TEXT_INPUT_DESTROY: u16 = 0;
pub const ZWP_TEXT_INPUT_ENABLE: u16 = 1;
pub const ZWP_TEXT_INPUT_DISABLE: u16 = 2;
pub const ZWP_TEXT_INPUT_SET_CURSOR_RECTANGLE: u16 = 6;
pub const ZWP_TEXT_INPUT_COMMIT: u16 = 7;
pub const ZWP_TEXT_INPUT_EV_ENTER: u16 = 0;
pub const ZWP_TEXT_INPUT_EV_LEAVE: u16 = 1;
pub const ZWP_TEXT_INPUT_EV_PREEDIT_STRING: u16 = 2;
pub const ZWP_TEXT_INPUT_EV_COMMIT_STRING: u16 = 3;
pub const ZWP_TEXT_INPUT_EV_DELETE_SURROUNDING_TEXT: u16 = 4;
pub const ZWP_TEXT_INPUT_EV_DONE: u16 = 5;

/// Map our toolkit's cursor enum to `wp_cursor_shape_device_v1::shape`.
pub fn cursor_shape(c: Cursor) -> u32 {
    match c {
        Cursor::Arrow => WP_CURSOR_SHAPE_DEFAULT,
        Cursor::Hand => WP_CURSOR_SHAPE_POINTER,
        Cursor::Text => WP_CURSOR_SHAPE_TEXT,
        Cursor::ResizeH => WP_CURSOR_SHAPE_EW_RESIZE,
        Cursor::Grab => WP_CURSOR_SHAPE_GRAB,
    }
}

/// Map an `xdg_toplevel::resize_edge` bitmask to its `wp_cursor_shape_device_v1::shape`.
pub fn resize_edge_cursor_shape(edge: u32) -> u32 {
    match edge {
        e if e == XDG_TOPLEVEL_RESIZE_EDGE_TOP | XDG_TOPLEVEL_RESIZE_EDGE_LEFT
            || e == XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM | XDG_TOPLEVEL_RESIZE_EDGE_RIGHT =>
        {
            WP_CURSOR_SHAPE_NWSE_RESIZE
        }
        e if e == XDG_TOPLEVEL_RESIZE_EDGE_TOP | XDG_TOPLEVEL_RESIZE_EDGE_RIGHT
            || e == XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM | XDG_TOPLEVEL_RESIZE_EDGE_LEFT =>
        {
            WP_CURSOR_SHAPE_NESW_RESIZE
        }
        XDG_TOPLEVEL_RESIZE_EDGE_TOP | XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM => WP_CURSOR_SHAPE_NS_RESIZE,
        XDG_TOPLEVEL_RESIZE_EDGE_LEFT | XDG_TOPLEVEL_RESIZE_EDGE_RIGHT => WP_CURSOR_SHAPE_EW_RESIZE,
        _ => WP_CURSOR_SHAPE_DEFAULT,
    }
}

// ---------------------------------------------------------------------------------------------
// Wire message encoder and decoder

/// An encoded Wayland wire message (bytes + any out-of-band fds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireMsg {
    pub bytes: Vec<u8>,
    pub fds: Vec<i32>,
}

/// Builder for one Wayland request message.
pub struct Encoder {
    object: u32,
    opcode: u16,
    body: Vec<u8>,
    fds: Vec<i32>,
}

impl Encoder {
    pub fn new(object: u32, opcode: u16) -> Self {
        Self { object, opcode, body: Vec::with_capacity(32), fds: Vec::new() }
    }

    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.body.extend_from_slice(&v.to_ne_bytes());
        self
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.body.extend_from_slice(&v.to_ne_bytes());
        self
    }

    pub fn fixed(&mut self, v: f32) -> &mut Self {
        self.i32((v * 256.0).round() as i32)
    }

    /// Encode a Wayland string (`None` = null string of length 0; `Some(s)` = len+1, bytes, NUL,
    /// zero-padded to a 4-byte boundary).
    pub fn string(&mut self, s: Option<&str>) -> &mut Self {
        match s {
            None => self.u32(0),
            Some(s) => {
                let len = s.len() + 1;
                self.u32(len as u32);
                self.body.extend_from_slice(s.as_bytes());
                self.body.push(0);
                while !self.body.len().is_multiple_of(4) {
                    self.body.push(0);
                }
                self
            }
        }
    }

    pub fn array(&mut self, data: &[u8]) -> &mut Self {
        self.u32(data.len() as u32);
        self.body.extend_from_slice(data);
        while !self.body.len().is_multiple_of(4) {
            self.body.push(0);
        }
        self
    }

    pub fn fd(&mut self, fd: i32) -> &mut Self {
        self.fds.push(fd);
        self
    }

    pub fn finish(self) -> WireMsg {
        let total = 8 + self.body.len();
        debug_assert!(total <= u16::MAX as usize && total.is_multiple_of(4));
        let mut bytes = Vec::with_capacity(total);
        bytes.extend_from_slice(&self.object.to_ne_bytes());
        let word1 = ((total as u32) << 16) | (self.opcode as u32);
        bytes.extend_from_slice(&word1.to_ne_bytes());
        bytes.extend_from_slice(&self.body);
        WireMsg { bytes, fds: self.fds }
    }
}

/// A framed raw message parsed from the receive byte buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMessage {
    pub object: u32,
    pub opcode: u16,
    pub payload: Vec<u8>,
}

/// Check the length of the next Wayland message in `buf`:
/// - `Ok(None)` when fewer than 8 bytes or an incomplete payload are buffered;
/// - `Ok(Some(len))` when a complete message of `len` bytes is ready;
/// - `Err(msg)` when the header carries an invalid length (< 8 or not a multiple of 4).
pub fn frame_len(buf: &[u8]) -> Result<Option<usize>, &'static str> {
    if buf.len() < 8 {
        return Ok(None);
    }
    let word1 = u32::from_ne_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let size = (word1 >> 16) as usize;
    if size < 8 || !size.is_multiple_of(4) {
        return Err("invalid Wayland message size");
    }
    if buf.len() < size {
        return Ok(None);
    }
    Ok(Some(size))
}

/// Pop one complete message from `buf` if available.
pub fn pop_message(buf: &mut Vec<u8>) -> Result<Option<RawMessage>, &'static str> {
    let Some(size) = frame_len(buf)? else { return Ok(None) };
    let object = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let word1 = u32::from_ne_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let opcode = (word1 & 0xFFFF) as u16;
    let payload = buf[8..size].to_vec();
    buf.drain(..size);
    Ok(Some(RawMessage { object, opcode, payload }))
}

/// Cursor over a message's payload bytes and associated out-of-band fd queue.
pub struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    fds: &'a mut VecDeque<i32>,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8], fds: &'a mut VecDeque<i32>) -> Self {
        Self { data, pos: 0, fds }
    }

    pub fn u32(&mut self) -> Option<u32> {
        let slice = self.data.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    pub fn i32(&mut self) -> Option<i32> {
        self.u32().map(|v| v as i32)
    }

    pub fn fixed(&mut self) -> Option<f32> {
        self.i32().map(|v| v as f32 / 256.0)
    }

    pub fn string(&mut self) -> Option<String> {
        self.opt_string().map(|o| o.unwrap_or_default())
    }

    pub fn opt_string(&mut self) -> Option<Option<String>> {
        let len = self.u32()? as usize;
        if len == 0 {
            return Some(None);
        }
        let padded = (len + 3) & !3;
        let bytes = self.data.get(self.pos..self.pos + padded)?;
        self.pos += padded;
        // Strip the protocol's trailing NUL byte when present.
        let s = &bytes[..len];
        let trimmed = s.strip_suffix(&[0]).unwrap_or(s);
        Some(Some(String::from_utf8_lossy(trimmed).into_owned()))
    }

    pub fn array(&mut self) -> Option<Vec<u8>> {
        let len = self.u32()? as usize;
        let padded = (len + 3) & !3;
        let bytes = self.data.get(self.pos..self.pos + padded)?;
        self.pos += padded;
        Some(bytes[..len].to_vec())
    }

    pub fn fd(&mut self) -> Option<i32> {
        self.fds.pop_front()
    }
}

// ---------------------------------------------------------------------------------------------
// Request builders

pub fn req_display_sync(callback_id: u32) -> WireMsg {
    let mut e = Encoder::new(WL_DISPLAY_ID, WL_DISPLAY_SYNC);
    e.u32(callback_id);
    e.finish()
}

pub fn req_display_get_registry(registry_id: u32) -> WireMsg {
    let mut e = Encoder::new(WL_DISPLAY_ID, WL_DISPLAY_GET_REGISTRY);
    e.u32(registry_id);
    e.finish()
}

pub fn req_registry_bind(registry_id: u32, name: u32, interface: &str, version: u32, new_id: u32) -> WireMsg {
    let mut e = Encoder::new(registry_id, WL_REGISTRY_BIND);
    e.u32(name).string(Some(interface)).u32(version).u32(new_id);
    e.finish()
}

pub fn req_compositor_create_surface(compositor_id: u32, surface_id: u32) -> WireMsg {
    let mut e = Encoder::new(compositor_id, WL_COMPOSITOR_CREATE_SURFACE);
    e.u32(surface_id);
    e.finish()
}

pub fn req_shm_create_pool(shm_id: u32, pool_id: u32, fd: i32, size: i32) -> WireMsg {
    let mut e = Encoder::new(shm_id, WL_SHM_CREATE_POOL);
    e.u32(pool_id).fd(fd).i32(size);
    e.finish()
}

pub fn req_shm_pool_create_buffer(pool_id: u32, buffer_id: u32, offset: i32, width: i32, height: i32, stride: i32, format: u32) -> WireMsg {
    let mut e = Encoder::new(pool_id, WL_SHM_POOL_CREATE_BUFFER);
    e.u32(buffer_id).i32(offset).i32(width).i32(height).i32(stride).u32(format);
    e.finish()
}

pub fn req_shm_pool_destroy(pool_id: u32) -> WireMsg {
    Encoder::new(pool_id, WL_SHM_POOL_DESTROY).finish()
}

pub fn req_buffer_destroy(buffer_id: u32) -> WireMsg {
    Encoder::new(buffer_id, WL_BUFFER_DESTROY).finish()
}

pub fn req_surface_attach(surface_id: u32, buffer_id: u32, x: i32, y: i32) -> WireMsg {
    let mut e = Encoder::new(surface_id, WL_SURFACE_ATTACH);
    e.u32(buffer_id).i32(x).i32(y);
    e.finish()
}

pub fn req_surface_damage_buffer(surface_id: u32, x: i32, y: i32, w: i32, h: i32) -> WireMsg {
    let mut e = Encoder::new(surface_id, WL_SURFACE_DAMAGE_BUFFER);
    e.i32(x).i32(y).i32(w).i32(h);
    e.finish()
}

pub fn req_surface_damage(surface_id: u32, x: i32, y: i32, w: i32, h: i32) -> WireMsg {
    let mut e = Encoder::new(surface_id, WL_SURFACE_DAMAGE);
    e.i32(x).i32(y).i32(w).i32(h);
    e.finish()
}

pub fn req_surface_frame(surface_id: u32, callback_id: u32) -> WireMsg {
    let mut e = Encoder::new(surface_id, WL_SURFACE_FRAME);
    e.u32(callback_id);
    e.finish()
}

pub fn req_surface_set_buffer_scale(surface_id: u32, scale: i32) -> WireMsg {
    let mut e = Encoder::new(surface_id, WL_SURFACE_SET_BUFFER_SCALE);
    e.i32(scale);
    e.finish()
}

pub fn req_surface_commit(surface_id: u32) -> WireMsg {
    Encoder::new(surface_id, WL_SURFACE_COMMIT).finish()
}

pub fn req_surface_destroy(surface_id: u32) -> WireMsg {
    Encoder::new(surface_id, WL_SURFACE_DESTROY).finish()
}

pub fn req_xdg_wm_base_get_xdg_surface(wm_base_id: u32, xdg_surface_id: u32, surface_id: u32) -> WireMsg {
    let mut e = Encoder::new(wm_base_id, XDG_WM_BASE_GET_XDG_SURFACE);
    e.u32(xdg_surface_id).u32(surface_id);
    e.finish()
}

pub fn req_xdg_wm_base_pong(wm_base_id: u32, serial: u32) -> WireMsg {
    let mut e = Encoder::new(wm_base_id, XDG_WM_BASE_PONG);
    e.u32(serial);
    e.finish()
}

pub fn req_xdg_surface_get_toplevel(xdg_surface_id: u32, toplevel_id: u32) -> WireMsg {
    let mut e = Encoder::new(xdg_surface_id, XDG_SURFACE_GET_TOPLEVEL);
    e.u32(toplevel_id);
    e.finish()
}

pub fn req_xdg_surface_set_window_geometry(xdg_surface_id: u32, x: i32, y: i32, w: i32, h: i32) -> WireMsg {
    let mut e = Encoder::new(xdg_surface_id, XDG_SURFACE_SET_WINDOW_GEOMETRY);
    e.i32(x).i32(y).i32(w).i32(h);
    e.finish()
}

pub fn req_xdg_surface_ack_configure(xdg_surface_id: u32, serial: u32) -> WireMsg {
    let mut e = Encoder::new(xdg_surface_id, XDG_SURFACE_ACK_CONFIGURE);
    e.u32(serial);
    e.finish()
}

pub fn req_xdg_toplevel_set_title(toplevel_id: u32, title: &str) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_TITLE);
    e.string(Some(title));
    e.finish()
}

pub fn req_xdg_toplevel_set_app_id(toplevel_id: u32, app_id: &str) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_APP_ID);
    e.string(Some(app_id));
    e.finish()
}

pub fn req_xdg_toplevel_set_min_size(toplevel_id: u32, w: i32, h: i32) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_MIN_SIZE);
    e.i32(w).i32(h);
    e.finish()
}

pub fn req_xdg_toplevel_show_window_menu(toplevel_id: u32, seat_id: u32, serial: u32, x: i32, y: i32) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_SHOW_WINDOW_MENU);
    e.u32(seat_id).u32(serial).i32(x).i32(y);
    e.finish()
}

pub fn req_xdg_toplevel_move(toplevel_id: u32, seat_id: u32, serial: u32) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_MOVE);
    e.u32(seat_id).u32(serial);
    e.finish()
}

pub fn req_xdg_toplevel_resize(toplevel_id: u32, seat_id: u32, serial: u32, edges: u32) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_RESIZE);
    e.u32(seat_id).u32(serial).u32(edges);
    e.finish()
}

pub fn req_xdg_toplevel_set_maximized(toplevel_id: u32) -> WireMsg {
    Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_MAXIMIZED).finish()
}

pub fn req_xdg_toplevel_unset_maximized(toplevel_id: u32) -> WireMsg {
    Encoder::new(toplevel_id, XDG_TOPLEVEL_UNSET_MAXIMIZED).finish()
}

pub fn req_xdg_toplevel_set_fullscreen(toplevel_id: u32, output_id: u32) -> WireMsg {
    let mut e = Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_FULLSCREEN);
    e.u32(output_id);
    e.finish()
}

pub fn req_xdg_toplevel_unset_fullscreen(toplevel_id: u32) -> WireMsg {
    Encoder::new(toplevel_id, XDG_TOPLEVEL_UNSET_FULLSCREEN).finish()
}

pub fn req_xdg_toplevel_set_minimized(toplevel_id: u32) -> WireMsg {
    Encoder::new(toplevel_id, XDG_TOPLEVEL_SET_MINIMIZED).finish()
}

pub fn req_xdg_toplevel_destroy(toplevel_id: u32) -> WireMsg {
    Encoder::new(toplevel_id, XDG_TOPLEVEL_DESTROY).finish()
}

pub fn req_xdg_surface_destroy(xdg_surface_id: u32) -> WireMsg {
    Encoder::new(xdg_surface_id, XDG_SURFACE_DESTROY).finish()
}

pub fn req_seat_get_pointer(seat_id: u32, pointer_id: u32) -> WireMsg {
    let mut e = Encoder::new(seat_id, WL_SEAT_GET_POINTER);
    e.u32(pointer_id);
    e.finish()
}

pub fn req_seat_get_keyboard(seat_id: u32, keyboard_id: u32) -> WireMsg {
    let mut e = Encoder::new(seat_id, WL_SEAT_GET_KEYBOARD);
    e.u32(keyboard_id);
    e.finish()
}

pub fn req_decoration_get(manager_id: u32, decoration_id: u32, toplevel_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, ZXDG_DECORATION_MANAGER_GET_TOPLEVEL_DECORATION);
    e.u32(decoration_id).u32(toplevel_id);
    e.finish()
}

pub fn req_decoration_set_mode(decoration_id: u32, mode: u32) -> WireMsg {
    let mut e = Encoder::new(decoration_id, ZXDG_TOPLEVEL_DECORATION_SET_MODE);
    e.u32(mode);
    e.finish()
}

pub fn req_decoration_destroy(decoration_id: u32) -> WireMsg {
    Encoder::new(decoration_id, ZXDG_TOPLEVEL_DECORATION_DESTROY).finish()
}

pub fn req_cursor_shape_get_pointer(manager_id: u32, device_id: u32, pointer_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, WP_CURSOR_SHAPE_MANAGER_GET_POINTER);
    e.u32(device_id).u32(pointer_id);
    e.finish()
}

pub fn req_cursor_shape_set(device_id: u32, serial: u32, shape: u32) -> WireMsg {
    let mut e = Encoder::new(device_id, WP_CURSOR_SHAPE_DEVICE_SET_SHAPE);
    e.u32(serial).u32(shape);
    e.finish()
}

pub fn req_data_device_manager_get(manager_id: u32, device_id: u32, seat_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, WL_DATA_DEVICE_MANAGER_GET_DATA_DEVICE);
    e.u32(device_id).u32(seat_id);
    e.finish()
}

pub fn req_data_device_manager_create_source(manager_id: u32, source_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, WL_DATA_DEVICE_MANAGER_CREATE_DATA_SOURCE);
    e.u32(source_id);
    e.finish()
}

pub fn req_data_source_offer(source_id: u32, mime: &str) -> WireMsg {
    let mut e = Encoder::new(source_id, WL_DATA_SOURCE_OFFER);
    e.string(Some(mime));
    e.finish()
}

pub fn req_data_source_destroy(source_id: u32) -> WireMsg {
    Encoder::new(source_id, WL_DATA_SOURCE_DESTROY).finish()
}

pub fn req_data_device_set_selection(device_id: u32, source_id: u32, serial: u32) -> WireMsg {
    let mut e = Encoder::new(device_id, WL_DATA_DEVICE_SET_SELECTION);
    e.u32(source_id).u32(serial);
    e.finish()
}

pub fn req_data_offer_accept(offer_id: u32, serial: u32, mime: Option<&str>) -> WireMsg {
    let mut e = Encoder::new(offer_id, WL_DATA_OFFER_ACCEPT);
    e.u32(serial).string(mime);
    e.finish()
}

pub fn req_data_offer_receive(offer_id: u32, mime: &str, fd: i32) -> WireMsg {
    let mut e = Encoder::new(offer_id, WL_DATA_OFFER_RECEIVE);
    e.string(Some(mime)).fd(fd);
    e.finish()
}

pub fn req_data_offer_finish(offer_id: u32) -> WireMsg {
    Encoder::new(offer_id, WL_DATA_OFFER_FINISH).finish()
}

pub fn req_data_offer_set_actions(offer_id: u32, actions: u32, preferred: u32) -> WireMsg {
    let mut e = Encoder::new(offer_id, WL_DATA_OFFER_SET_ACTIONS);
    e.u32(actions).u32(preferred);
    e.finish()
}

pub fn req_data_offer_destroy(offer_id: u32) -> WireMsg {
    Encoder::new(offer_id, WL_DATA_OFFER_DESTROY).finish()
}

pub fn req_pointer_set_cursor(pointer_id: u32, serial: u32, surface_id: u32, hotspot_x: i32, hotspot_y: i32) -> WireMsg {
    let mut e = Encoder::new(pointer_id, WL_POINTER_SET_CURSOR);
    e.u32(serial).u32(surface_id).i32(hotspot_x).i32(hotspot_y);
    e.finish()
}

pub fn req_fractional_scale_get(manager_id: u32, scale_id: u32, surface_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, WP_FRACTIONAL_SCALE_MANAGER_GET_FRACTIONAL_SCALE);
    e.u32(scale_id).u32(surface_id);
    e.finish()
}

pub fn req_fractional_scale_destroy(scale_id: u32) -> WireMsg {
    Encoder::new(scale_id, WP_FRACTIONAL_SCALE_DESTROY).finish()
}

pub fn req_viewporter_get_viewport(viewporter_id: u32, viewport_id: u32, surface_id: u32) -> WireMsg {
    let mut e = Encoder::new(viewporter_id, WP_VIEWPORTER_GET_VIEWPORT);
    e.u32(viewport_id).u32(surface_id);
    e.finish()
}

pub fn req_viewport_set_destination(viewport_id: u32, width: i32, height: i32) -> WireMsg {
    let mut e = Encoder::new(viewport_id, WP_VIEWPORT_SET_DESTINATION);
    e.i32(width).i32(height);
    e.finish()
}

pub fn req_viewport_destroy(viewport_id: u32) -> WireMsg {
    Encoder::new(viewport_id, WP_VIEWPORT_DESTROY).finish()
}

pub fn req_text_input_manager_get(manager_id: u32, text_input_id: u32, seat_id: u32) -> WireMsg {
    let mut e = Encoder::new(manager_id, ZWP_TEXT_INPUT_MANAGER_GET_TEXT_INPUT);
    e.u32(text_input_id).u32(seat_id);
    e.finish()
}

pub fn req_text_input_destroy(text_input_id: u32) -> WireMsg {
    Encoder::new(text_input_id, ZWP_TEXT_INPUT_DESTROY).finish()
}

pub fn req_text_input_enable(text_input_id: u32) -> WireMsg {
    Encoder::new(text_input_id, ZWP_TEXT_INPUT_ENABLE).finish()
}

pub fn req_text_input_disable(text_input_id: u32) -> WireMsg {
    Encoder::new(text_input_id, ZWP_TEXT_INPUT_DISABLE).finish()
}

pub fn req_text_input_set_cursor_rectangle(text_input_id: u32, x: i32, y: i32, width: i32, height: i32) -> WireMsg {
    let mut e = Encoder::new(text_input_id, ZWP_TEXT_INPUT_SET_CURSOR_RECTANGLE);
    e.i32(x).i32(y).i32(width).i32(height);
    e.finish()
}

pub fn req_text_input_commit(text_input_id: u32) -> WireMsg {
    Encoder::new(text_input_id, ZWP_TEXT_INPUT_COMMIT).finish()
}

// ---------------------------------------------------------------------------------------------
// Object table and decoded events

/// Which interface a client-allocated or server-allocated Wayland object ID belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectKind {
    Display,
    Registry,
    SyncCallback,
    FrameCallback,
    Compositor,
    Shm,
    ShmPool,
    Buffer,
    Surface,
    Output,
    Seat,
    Pointer,
    Keyboard,
    XdgWmBase,
    XdgSurface,
    XdgToplevel,
    DataDeviceManager,
    DataDevice,
    DataOffer,
    DataSource,
    DecorationManager,
    ToplevelDecoration,
    CursorShapeManager,
    CursorShapeDevice,
    FractionalScaleManager,
    FractionalScale,
    Viewporter,
    Viewport,
    TextInputManager,
    TextInput,
}

/// Allocates client object IDs (`2..`) and remembers every live object's interface kind.
#[derive(Debug)]
pub struct ObjectTable {
    next_id: u32,
    recycled: Vec<u32>,
    objects: HashMap<u32, ObjectKind>,
}

impl Default for ObjectTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectTable {
    pub fn new() -> Self {
        let mut objects = HashMap::new();
        objects.insert(WL_DISPLAY_ID, ObjectKind::Display);
        Self { next_id: 2, recycled: Vec::new(), objects }
    }

    pub fn alloc(&mut self, kind: ObjectKind) -> u32 {
        let id = loop {
            match self.recycled.pop() {
                Some(cand) if !self.objects.contains_key(&cand) && (2..0xFF00_0000).contains(&cand) => break cand,
                Some(_) => continue,
                None => {
                    let mut cand = self.next_id;
                    while self.objects.contains_key(&cand) {
                        cand = cand.wrapping_add(1).max(2);
                    }
                    self.next_id = cand.wrapping_add(1);
                    break cand;
                }
            }
        };
        debug_assert!(!self.objects.contains_key(&id), "Wayland object ID collision for {id}");
        self.objects.insert(id, kind);
        id
    }

    pub fn register_server(&mut self, id: u32, kind: ObjectKind) {
        self.objects.insert(id, kind);
    }

    pub fn kind(&self, id: u32) -> Option<ObjectKind> {
        self.objects.get(&id).copied()
    }

    pub fn delete(&mut self, id: u32) {
        if self.objects.remove(&id).is_some() && (2..0xFF00_0000).contains(&id) {
            self.recycled.push(id);
        }
    }

    /// Remove a server-allocated object ID (`>= 0xFF00_0000`, e.g. `wl_data_offer`) without
    /// adding it to the client ID recycle pool.
    pub fn remove_server(&mut self, id: u32) {
        if id >= 0xFF00_0000 {
            self.objects.remove(&id);
        }
    }
}

/// A typed Wayland event decoded from a `RawMessage` + fd queue.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    DisplayError { object: u32, code: u32, message: String },
    DisplayDeleteId { id: u32 },
    RegistryGlobal { name: u32, interface: String, version: u32 },
    RegistryGlobalRemove { name: u32 },
    SyncDone { id: u32, data: u32 },
    FrameDone { id: u32, time: u32 },
    ShmFormat { format: u32 },
    BufferRelease { id: u32 },
    SurfaceEnter { output: u32 },
    SurfaceLeave { output: u32 },
    SurfacePreferredScale { scale: i32 },
    OutputScale { output: u32, scale: i32 },
    SeatCapabilities { caps: u32 },
    PointerEnter { serial: u32, surface: u32, x: f32, y: f32 },
    PointerLeave { serial: u32, surface: u32 },
    PointerMotion { time: u32, x: f32, y: f32 },
    PointerButton { serial: u32, time: u32, button: u32, pressed: bool },
    PointerAxis { time: u32, horizontal: bool, value: f32 },
    PointerAxisSource { source: u32 },
    PointerFrame,
    KeyboardKeymap { format: u32, fd: i32, size: u32 },
    KeyboardEnter { serial: u32, surface: u32 },
    KeyboardLeave { serial: u32, surface: u32 },
    KeyboardKey { serial: u32, time: u32, key: u32, pressed: bool },
    KeyboardModifiers { serial: u32, depressed: u32, latched: u32, locked: u32, group: u32 },
    KeyboardRepeatInfo { rate: i32, delay: i32 },
    XdgWmBasePing { serial: u32 },
    XdgSurfaceConfigure { serial: u32 },
    XdgToplevelConfigure { width: i32, height: i32, maximized: bool, fullscreen: bool, resizing: bool },
    XdgToplevelClose,
    ToplevelDecorationConfigure { mode: u32 },
    DataDeviceOffer { offer: u32 },
    DataDeviceEnter { serial: u32, offer: u32 },
    DataDeviceLeave,
    DataDeviceDrop,
    DataDeviceSelection { offer: u32 },
    DataOfferMime { offer: u32, mime: String },
    DataSourceSend { source: u32, mime: String, fd: i32 },
    DataSourceCancelled { source: u32 },
    PreferredFractionalScale { scale_120: u32 },
    TextInputEnter { surface: u32 },
    TextInputLeave { surface: u32 },
    TextInputPreedit { text: Option<String>, cursor_begin: i32, cursor_end: i32 },
    TextInputCommit { text: Option<String> },
    TextInputDeleteSurrounding { before: u32, after: u32 },
    TextInputDone { serial: u32 },
    Ignored,
}

/// Decode one `RawMessage` using `objects` to resolve its interface and `fds` for `fd` args.
pub fn decode_event(msg: &RawMessage, objects: &ObjectTable, fds: &mut VecDeque<i32>) -> Option<Event> {
    let kind = objects.kind(msg.object)?;
    let mut d = Decoder::new(&msg.payload, fds);
    Some(match (kind, msg.opcode) {
        (ObjectKind::Display, WL_DISPLAY_EV_ERROR) => Event::DisplayError { object: d.u32()?, code: d.u32()?, message: d.string()? },
        (ObjectKind::Display, WL_DISPLAY_EV_DELETE_ID) => Event::DisplayDeleteId { id: d.u32()? },
        (ObjectKind::Registry, WL_REGISTRY_EV_GLOBAL) => Event::RegistryGlobal { name: d.u32()?, interface: d.string()?, version: d.u32()? },
        (ObjectKind::Registry, WL_REGISTRY_EV_GLOBAL_REMOVE) => Event::RegistryGlobalRemove { name: d.u32()? },
        (ObjectKind::SyncCallback, WL_CALLBACK_EV_DONE) => Event::SyncDone { id: msg.object, data: d.u32()? },
        (ObjectKind::FrameCallback, WL_CALLBACK_EV_DONE) => Event::FrameDone { id: msg.object, time: d.u32()? },
        (ObjectKind::Shm, WL_SHM_EV_FORMAT) => Event::ShmFormat { format: d.u32()? },
        (ObjectKind::Buffer, WL_BUFFER_EV_RELEASE) => Event::BufferRelease { id: msg.object },
        (ObjectKind::Surface, WL_SURFACE_EV_ENTER) => Event::SurfaceEnter { output: d.u32()? },
        (ObjectKind::Surface, WL_SURFACE_EV_LEAVE) => Event::SurfaceLeave { output: d.u32()? },
        (ObjectKind::Surface, WL_SURFACE_EV_PREFERRED_BUFFER_SCALE) => Event::SurfacePreferredScale { scale: d.i32()? },
        (ObjectKind::Output, WL_OUTPUT_EV_SCALE) => Event::OutputScale { output: msg.object, scale: d.i32()? },
        (ObjectKind::Seat, WL_SEAT_EV_CAPABILITIES) => Event::SeatCapabilities { caps: d.u32()? },
        (ObjectKind::Pointer, WL_POINTER_EV_ENTER) => Event::PointerEnter { serial: d.u32()?, surface: d.u32()?, x: d.fixed()?, y: d.fixed()? },
        (ObjectKind::Pointer, WL_POINTER_EV_LEAVE) => Event::PointerLeave { serial: d.u32()?, surface: d.u32()? },
        (ObjectKind::Pointer, WL_POINTER_EV_MOTION) => Event::PointerMotion { time: d.u32()?, x: d.fixed()?, y: d.fixed()? },
        (ObjectKind::Pointer, WL_POINTER_EV_BUTTON) => Event::PointerButton { serial: d.u32()?, time: d.u32()?, button: d.u32()?, pressed: d.u32()? == 1 },
        (ObjectKind::Pointer, WL_POINTER_EV_AXIS) => Event::PointerAxis { time: d.u32()?, horizontal: d.u32()? == WL_POINTER_AXIS_HORIZONTAL, value: d.fixed()? },
        (ObjectKind::Pointer, WL_POINTER_EV_AXIS_SOURCE) => Event::PointerAxisSource { source: d.u32()? },
        (ObjectKind::Pointer, WL_POINTER_EV_FRAME) => Event::PointerFrame,
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_KEYMAP) => Event::KeyboardKeymap { format: d.u32()?, fd: d.fd()?, size: d.u32()? },
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_ENTER) => Event::KeyboardEnter { serial: d.u32()?, surface: d.u32()? },
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_LEAVE) => Event::KeyboardLeave { serial: d.u32()?, surface: d.u32()? },
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_KEY) => Event::KeyboardKey { serial: d.u32()?, time: d.u32()?, key: d.u32()?, pressed: d.u32()? == 1 },
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_MODIFIERS) => Event::KeyboardModifiers { serial: d.u32()?, depressed: d.u32()?, latched: d.u32()?, locked: d.u32()?, group: d.u32()? },
        (ObjectKind::Keyboard, WL_KEYBOARD_EV_REPEAT_INFO) => Event::KeyboardRepeatInfo { rate: d.i32()?, delay: d.i32()? },
        (ObjectKind::XdgWmBase, XDG_WM_BASE_EV_PING) => Event::XdgWmBasePing { serial: d.u32()? },
        (ObjectKind::XdgSurface, XDG_SURFACE_EV_CONFIGURE) => Event::XdgSurfaceConfigure { serial: d.u32()? },
        (ObjectKind::XdgToplevel, XDG_TOPLEVEL_EV_CONFIGURE) => {
            let width = d.i32()?;
            let height = d.i32()?;
            let states = d.array().unwrap_or_default();
            let (mut maximized, mut fullscreen, mut resizing) = (false, false, false);
            for chunk in states.chunks_exact(4) {
                match u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) {
                    XDG_TOPLEVEL_STATE_MAXIMIZED => maximized = true,
                    XDG_TOPLEVEL_STATE_FULLSCREEN => fullscreen = true,
                    XDG_TOPLEVEL_STATE_RESIZING => resizing = true,
                    _ => {}
                }
            }
            Event::XdgToplevelConfigure { width, height, maximized, fullscreen, resizing }
        }
        (ObjectKind::XdgToplevel, XDG_TOPLEVEL_EV_CLOSE) => Event::XdgToplevelClose,
        (ObjectKind::ToplevelDecoration, ZXDG_TOPLEVEL_DECORATION_EV_CONFIGURE) => Event::ToplevelDecorationConfigure { mode: d.u32()? },
        (ObjectKind::DataDevice, WL_DATA_DEVICE_EV_DATA_OFFER) => Event::DataDeviceOffer { offer: d.u32()? },
        (ObjectKind::DataDevice, WL_DATA_DEVICE_EV_ENTER) => {
            let serial = d.u32()?;
            let _surface = d.u32()?;
            let _x = d.fixed()?;
            let _y = d.fixed()?;
            let offer = d.u32()?;
            Event::DataDeviceEnter { serial, offer }
        }
        (ObjectKind::DataDevice, WL_DATA_DEVICE_EV_LEAVE) => Event::DataDeviceLeave,
        (ObjectKind::DataDevice, WL_DATA_DEVICE_EV_DROP) => Event::DataDeviceDrop,
        (ObjectKind::DataDevice, WL_DATA_DEVICE_EV_SELECTION) => Event::DataDeviceSelection { offer: d.u32()? },
        (ObjectKind::DataOffer, WL_DATA_OFFER_EV_OFFER) => Event::DataOfferMime { offer: msg.object, mime: d.string()? },
        (ObjectKind::DataSource, WL_DATA_SOURCE_EV_SEND) => Event::DataSourceSend { source: msg.object, mime: d.string()?, fd: d.fd()? },
        (ObjectKind::DataSource, WL_DATA_SOURCE_EV_CANCELLED) => Event::DataSourceCancelled { source: msg.object },
        (ObjectKind::FractionalScale, WP_FRACTIONAL_SCALE_EV_PREFERRED_SCALE) => Event::PreferredFractionalScale { scale_120: d.u32()? },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_ENTER) => Event::TextInputEnter { surface: d.u32()? },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_LEAVE) => Event::TextInputLeave { surface: d.u32()? },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_PREEDIT_STRING) => Event::TextInputPreedit {
            text: d.opt_string()?,
            cursor_begin: d.i32()?,
            cursor_end: d.i32()?,
        },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_COMMIT_STRING) => Event::TextInputCommit { text: d.opt_string()? },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_DELETE_SURROUNDING_TEXT) => Event::TextInputDeleteSurrounding {
            before: d.u32()?,
            after: d.u32()?,
        },
        (ObjectKind::TextInput, ZWP_TEXT_INPUT_EV_DONE) => Event::TextInputDone { serial: d.u32()? },
        _ => Event::Ignored,
    })
}

// ---------------------------------------------------------------------------------------------
// Socket path, URI lists and Linux evdev key helpers

/// Whether environment variables request forcing the X11/XWayland backend instead of native Wayland.
/// Honours `MODELDIVE_X11=1`, `MODELDIVE_BACKEND=x11`, and `WINIT_UNIX_BACKEND=x11`.
pub fn force_x11_from_env(modeldive_x11: Option<&str>, modeldive_backend: Option<&str>, winit_backend: Option<&str>) -> bool {
    if matches!(modeldive_x11.map(str::trim), Some("1" | "true" | "TRUE" | "yes" | "YES")) {
        return true;
    }
    if modeldive_backend.is_some_and(|v| v.trim().eq_ignore_ascii_case("x11")) {
        return true;
    }
    if winit_backend.is_some_and(|v| v.trim().eq_ignore_ascii_case("x11")) {
        return true;
    }
    false
}

/// Resolve the Wayland Unix socket path per libwayland's rules:
/// - If `WAYLAND_DISPLAY` is an absolute path, use it as-is.
/// - Otherwise join `XDG_RUNTIME_DIR` with `WAYLAND_DISPLAY` (or `"wayland-0"` when empty).
pub fn socket_path(wayland_display: Option<&str>, xdg_runtime_dir: Option<&str>) -> Option<PathBuf> {
    let display = wayland_display.filter(|s| !s.is_empty())?;
    let p = PathBuf::from(display);
    if p.is_absolute() {
        return Some(p);
    }
    let dir = xdg_runtime_dir.filter(|s| !s.is_empty())?;
    Some(PathBuf::from(dir).join(display))
}

/// Decode a `text/uri-list` payload (shared by XDND and Wayland drag-and-drop).
pub fn parse_uri_list(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("file://") {
            let path = match rest.find('/') {
                Some(i) => &rest[i..],
                None => rest,
            };
            out.push(percent_decode(path));
        } else if line.starts_with('/') {
            out.push(line.to_string());
        }
    }
    out
}

pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Map a Linux evdev keycode (`linux/input-event-codes.h`, as sent in `wl_keyboard.key`) to our
/// toolkit's special navigation/editing `Key`.
pub fn evdev_to_key(code: u32) -> Option<Key> {
    Some(match code {
        1 => Key::Escape,
        14 => Key::Backspace,
        15 => Key::Tab,
        28 | 96 => Key::Enter, // KEY_ENTER | KEY_KPENTER
        102 => Key::Home,
        103 => Key::Up,
        104 => Key::PageUp,
        105 => Key::Left,
        106 => Key::Right,
        107 => Key::End,
        108 => Key::Down,
        109 => Key::PageDown,
        111 => Key::Delete,
        _ => return None,
    })
}

/// Map an XKB keysym to our toolkit's `Key` (used when `libxkbcommon.so.0` is loaded).
pub fn keysym_to_key(sym: u32) -> Option<Key> {
    Some(match sym {
        0xff08 => Key::Backspace,
        0xff09 | 0xfe20 => Key::Tab, // Tab | ISO_Left_Tab
        0xff0d | 0xff8d => Key::Enter,
        0xff1b => Key::Escape,
        0xff50 | 0xff95 => Key::Home,
        0xff51 | 0xff96 => Key::Left,
        0xff52 | 0xff97 => Key::Up,
        0xff53 | 0xff98 => Key::Right,
        0xff54 | 0xff99 => Key::Down,
        0xff55 | 0xff9a => Key::PageUp,
        0xff56 | 0xff9b => Key::PageDown,
        0xff57 | 0xff9c => Key::End,
        0xffff | 0xff9f => Key::Delete,
        _ => return None,
    })
}

/// Pure-Rust US-layout ASCII fallback for Linux evdev keycodes when `libxkbcommon.so.0` is not
/// installed on the machine.
pub fn evdev_to_ascii(code: u32, shift: bool) -> Option<char> {
    let pair: (char, char) = match code {
        2 => ('1', '!'),
        3 => ('2', '@'),
        4 => ('3', '#'),
        5 => ('4', '$'),
        6 => ('5', '%'),
        7 => ('6', '^'),
        8 => ('7', '&'),
        9 => ('8', '*'),
        10 => ('9', '('),
        11 => ('0', ')'),
        12 => ('-', '_'),
        13 => ('=', '+'),
        16 => ('q', 'Q'),
        17 => ('w', 'W'),
        18 => ('e', 'E'),
        19 => ('r', 'R'),
        20 => ('t', 'T'),
        21 => ('y', 'Y'),
        22 => ('u', 'U'),
        23 => ('i', 'I'),
        24 => ('o', 'O'),
        25 => ('p', 'P'),
        26 => ('[', '{'),
        27 => (']', '}'),
        30 => ('a', 'A'),
        31 => ('s', 'S'),
        32 => ('d', 'D'),
        33 => ('f', 'F'),
        34 => ('g', 'G'),
        35 => ('h', 'H'),
        36 => ('j', 'J'),
        37 => ('k', 'K'),
        38 => ('l', 'L'),
        39 => (';', ':'),
        40 => ('\'', '"'),
        41 => ('`', '~'),
        43 => ('\\', '|'),
        44 => ('z', 'Z'),
        45 => ('x', 'X'),
        46 => ('c', 'C'),
        47 => ('v', 'V'),
        48 => ('b', 'B'),
        49 => ('n', 'N'),
        50 => ('m', 'M'),
        51 => (',', '<'),
        52 => ('.', '>'),
        53 => ('/', '?'),
        57 => (' ', ' '),
        _ => return None,
    };
    Some(if shift { pair.1 } else { pair.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_header_and_string_padding_match_spec() {
        // wl_registry.bind(name=7, interface="wl_shm", version=1, new_id=3)
        // Payload: u32(7) + u32(7) + "wl_shm\0\0" (8 bytes) + u32(1) + u32(3) = 24 bytes (+ 8 header = 32).
        let msg = req_registry_bind(2, 7, "wl_shm", 1, 3);
        assert_eq!(msg.bytes.len(), 32);
        assert!(msg.fds.is_empty());
        let mut buf = msg.bytes.clone();
        let raw = pop_message(&mut buf).unwrap().unwrap();
        assert!(buf.is_empty());
        assert_eq!(raw.object, 2);
        assert_eq!(raw.opcode, WL_REGISTRY_BIND);
        let mut fds = VecDeque::new();
        let mut d = Decoder::new(&raw.payload, &mut fds);
        assert_eq!(d.u32(), Some(7));
        assert_eq!(d.string().as_deref(), Some("wl_shm"));
        assert_eq!(d.u32(), Some(1));
        assert_eq!(d.u32(), Some(3));
    }

    #[test]
    fn null_string_and_fd_passing_round_trip() {
        let m = req_shm_create_pool(4, 10, 42, 4096);
        assert_eq!(m.bytes.len(), 16); // header (8) + pool_id (4) + size (4); fd is out-of-band.
        assert_eq!(m.fds, vec![42]);
        let m2 = req_data_offer_accept(9, 123, None);
        let mut buf = m2.bytes.clone();
        let raw = pop_message(&mut buf).unwrap().unwrap();
        let mut fds = VecDeque::new();
        let mut d = Decoder::new(&raw.payload, &mut fds);
        assert_eq!(d.u32(), Some(123));
        assert_eq!(d.string().as_deref(), Some(""));
    }

    #[test]
    fn decoder_rejects_malformed_and_handles_partial_frames() {
        let mut short = vec![1, 0, 0, 0];
        assert_eq!(pop_message(&mut short), Ok(None));
        // Size < 8 (4 bytes) -> error.
        let mut bad = Vec::new();
        bad.extend_from_slice(&1u32.to_ne_bytes());
        bad.extend_from_slice(&(4u32 << 16).to_ne_bytes());
        assert!(pop_message(&mut bad).is_err());
        // Non-multiple of 4 (10 bytes) -> error.
        let mut unaligned = Vec::new();
        unaligned.extend_from_slice(&1u32.to_ne_bytes());
        unaligned.extend_from_slice(&(10u32 << 16).to_ne_bytes());
        assert!(pop_message(&mut unaligned).is_err());
    }

    #[test]
    fn full_event_dispatch_covers_registry_xdg_pointer_keyboard_and_shm() {
        let mut objs = ObjectTable::new();
        let reg = objs.alloc(ObjectKind::Registry);
        let wm = objs.alloc(ObjectKind::XdgWmBase);
        let xsurf = objs.alloc(ObjectKind::XdgSurface);
        let top = objs.alloc(ObjectKind::XdgToplevel);
        let surf = objs.alloc(ObjectKind::Surface);
        let ptr = objs.alloc(ObjectKind::Pointer);
        let kbd = objs.alloc(ObjectKind::Keyboard);
        let buf_id = objs.alloc(ObjectKind::Buffer);
        let cb = objs.alloc(ObjectKind::FrameCallback);

        // Stream several server events back-to-back in one buffer.
        let mut stream = Vec::new();
        let mut e = Encoder::new(reg, WL_REGISTRY_EV_GLOBAL);
        e.u32(1).string(Some("wl_compositor")).u32(6);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(wm, XDG_WM_BASE_EV_PING);
        e.u32(99);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(top, XDG_TOPLEVEL_EV_CONFIGURE);
        e.i32(1280).i32(800).array(&[]);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(xsurf, XDG_SURFACE_EV_CONFIGURE);
        e.u32(101);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(surf, WL_SURFACE_EV_PREFERRED_BUFFER_SCALE);
        e.i32(2);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(ptr, WL_POINTER_EV_MOTION);
        e.u32(500).fixed(123.5).fixed(456.25);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(ptr, WL_POINTER_EV_BUTTON);
        e.u32(10).u32(501).u32(BTN_LEFT).u32(1);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(kbd, WL_KEYBOARD_EV_KEYMAP);
        e.u32(WL_KEYBOARD_KEYMAP_XKB_V1).u32(8192);
        stream.extend_from_slice(&e.finish().bytes);

        let mut e = Encoder::new(kbd, WL_KEYBOARD_EV_KEY);
        e.u32(11).u32(502).u32(28).u32(1);
        stream.extend_from_slice(&e.finish().bytes);

        stream.extend_from_slice(&Encoder::new(buf_id, WL_BUFFER_EV_RELEASE).finish().bytes);

        let mut e = Encoder::new(cb, WL_CALLBACK_EV_DONE);
        e.u32(777);
        stream.extend_from_slice(&e.finish().bytes);

        let mut fds = VecDeque::from([17]);
        let mut decoded = Vec::new();
        while let Some(raw) = pop_message(&mut stream).unwrap() {
            decoded.push(decode_event(&raw, &objs, &mut fds).unwrap());
        }
        assert!(stream.is_empty());
        assert!(fds.is_empty());
        assert_eq!(decoded.len(), 11);
        assert_eq!(decoded[0], Event::RegistryGlobal { name: 1, interface: "wl_compositor".into(), version: 6 });
        assert_eq!(decoded[1], Event::XdgWmBasePing { serial: 99 });
        assert_eq!(decoded[2], Event::XdgToplevelConfigure { width: 1280, height: 800, maximized: false, fullscreen: false, resizing: false });
        assert_eq!(decoded[3], Event::XdgSurfaceConfigure { serial: 101 });
        assert_eq!(decoded[4], Event::SurfacePreferredScale { scale: 2 });
        assert_eq!(decoded[5], Event::PointerMotion { time: 500, x: 123.5, y: 456.25 });
        assert_eq!(decoded[6], Event::PointerButton { serial: 10, time: 501, button: BTN_LEFT, pressed: true });
        assert_eq!(decoded[7], Event::KeyboardKeymap { format: WL_KEYBOARD_KEYMAP_XKB_V1, fd: 17, size: 8192 });
        assert_eq!(decoded[8], Event::KeyboardKey { serial: 11, time: 502, key: 28, pressed: true });
        assert_eq!(decoded[9], Event::BufferRelease { id: buf_id });
        assert_eq!(decoded[10], Event::FrameDone { id: cb, time: 777 });
    }

    #[test]
    fn object_ids_recycle_after_delete() {
        let mut objs = ObjectTable::new();
        let a = objs.alloc(ObjectKind::FrameCallback);
        let b = objs.alloc(ObjectKind::Buffer);
        objs.delete(a);
        // Double-delete must not push `a` onto the free list a second time.
        objs.delete(a);
        assert_eq!(objs.kind(a), None);
        assert_eq!(objs.alloc(ObjectKind::FrameCallback), a);
        assert_ne!(objs.alloc(ObjectKind::FrameCallback), a);
        assert_ne!(objs.alloc(ObjectKind::Buffer), b);
        // Server-allocated IDs (>= 0xFF00_0000) are removed without entering client recycle pool.
        let srv = 0xFF00_0001;
        objs.register_server(srv, ObjectKind::DataOffer);
        assert_eq!(objs.kind(srv), Some(ObjectKind::DataOffer));
        objs.remove_server(srv);
        assert_eq!(objs.kind(srv), None);
        assert!(objs.alloc(ObjectKind::Buffer) < 0xFF00_0000);
    }

    #[test]
    fn cosmic_startup_sequence_never_duplicates_object_ids() {
        // Replays the exact startup sequence from the COSMIC Wayland report:
        // 1. wl_display.get_registry -> 2
        // 2. wl_display.sync -> 3
        // 3. server sends wl_callback.done(3) (must NOT recycle 3 yet)
        // 4. server sends wl_display.delete_id(3) (now 3 may be reused ONCE)
        // 5. bind wl_compositor -> 3, bind wl_shm -> 4, bind xdg_wm_base -> 5
        let mut objs = ObjectTable::new();
        let reg = objs.alloc(ObjectKind::Registry);
        let sync = objs.alloc(ObjectKind::SyncCallback);
        assert_eq!((reg, sync), (2, 3));
        // Before delete_id arrives, sync ID 3 is still live.
        assert_eq!(objs.kind(sync), Some(ObjectKind::SyncCallback));
        // Server sends delete_id(3) (even if mistakenly delivered twice, 3 may only be recycled once).
        objs.delete(sync);
        objs.delete(sync);
        let comp = objs.alloc(ObjectKind::Compositor);
        let shm = objs.alloc(ObjectKind::Shm);
        let wm = objs.alloc(ObjectKind::XdgWmBase);
        assert_eq!((comp, shm, wm), (3, 4, 5));
        assert_ne!(comp, shm);
        assert_ne!(shm, wm);
        assert_ne!(comp, wm);
    }

    #[test]
    fn x11_backend_env_overrides_work() {
        assert!(force_x11_from_env(Some("1"), None, None));
        assert!(force_x11_from_env(None, Some("x11"), None));
        assert!(force_x11_from_env(None, Some("X11"), None));
        assert!(force_x11_from_env(None, None, Some("x11")));
        assert!(force_x11_from_env(None, None, Some("X11")));
        assert!(!force_x11_from_env(None, None, None));
        assert!(!force_x11_from_env(Some("0"), Some("wayland"), Some("wayland")));
    }

    #[test]
    fn socket_path_and_uri_list_and_keys_work() {
        assert_eq!(socket_path(Some("wayland-0"), Some("/run/user/1000")), Some(PathBuf::from("/run/user/1000").join("wayland-0")));
        #[cfg(unix)]
        assert_eq!(socket_path(Some("/tmp/custom-wl"), None), Some(PathBuf::from("/tmp/custom-wl")));
        assert_eq!(socket_path(None, Some("/run/user/1000")), None);
        assert_eq!(parse_uri_list("# comment\r\nfile:///home/me/my%20model.gguf\r\n/tmp/a.csv\r\n"), vec!["/home/me/my model.gguf", "/tmp/a.csv"]);
        assert_eq!(evdev_to_key(28), Some(Key::Enter));
        assert_eq!(evdev_to_key(14), Some(Key::Backspace));
        assert_eq!(evdev_to_ascii(30, false), Some('a'));
        assert_eq!(evdev_to_ascii(30, true), Some('A'));
        assert_eq!(cursor_shape(Cursor::Hand), WP_CURSOR_SHAPE_POINTER);
        assert_eq!(resize_edge_cursor_shape(XDG_TOPLEVEL_RESIZE_EDGE_TOP | XDG_TOPLEVEL_RESIZE_EDGE_LEFT), WP_CURSOR_SHAPE_NWSE_RESIZE);
        assert_eq!(resize_edge_cursor_shape(XDG_TOPLEVEL_RESIZE_EDGE_RIGHT), WP_CURSOR_SHAPE_EW_RESIZE);
    }

    #[test]
    fn toplevel_states_decoration_and_window_controls_round_trip() {
        let mut objs = ObjectTable::new();
        let top = objs.alloc(ObjectKind::XdgToplevel);
        let dec = objs.alloc(ObjectKind::ToplevelDecoration);
        let mut states = Vec::new();
        states.extend_from_slice(&XDG_TOPLEVEL_STATE_MAXIMIZED.to_ne_bytes());
        states.extend_from_slice(&XDG_TOPLEVEL_STATE_FULLSCREEN.to_ne_bytes());
        states.extend_from_slice(&XDG_TOPLEVEL_STATE_RESIZING.to_ne_bytes());
        let mut stream = Vec::new();
        let mut e = Encoder::new(top, XDG_TOPLEVEL_EV_CONFIGURE);
        e.i32(1920).i32(1080).array(&states);
        stream.extend_from_slice(&e.finish().bytes);
        let mut e = Encoder::new(dec, ZXDG_TOPLEVEL_DECORATION_EV_CONFIGURE);
        e.u32(ZXDG_TOPLEVEL_DECORATION_MODE_CLIENT_SIDE);
        stream.extend_from_slice(&e.finish().bytes);
        let mut fds = VecDeque::new();
        let ev1 = decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds).unwrap();
        let ev2 = decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds).unwrap();
        assert_eq!(ev1, Event::XdgToplevelConfigure { width: 1920, height: 1080, maximized: true, fullscreen: true, resizing: true });
        assert_eq!(ev2, Event::ToplevelDecorationConfigure { mode: ZXDG_TOPLEVEL_DECORATION_MODE_CLIENT_SIDE });

        // Verify move/resize/fullscreen request framing sizes.
        assert_eq!(req_xdg_toplevel_move(top, 5, 99).bytes.len(), 16);
        assert_eq!(req_xdg_toplevel_resize(top, 5, 99, XDG_TOPLEVEL_RESIZE_EDGE_BOTTOM | XDG_TOPLEVEL_RESIZE_EDGE_RIGHT).bytes.len(), 20);
        assert_eq!(req_xdg_toplevel_show_window_menu(top, 5, 99, 100, 20).bytes.len(), 24);
        assert_eq!(req_xdg_toplevel_set_maximized(top).bytes.len(), 8);
        assert_eq!(req_xdg_toplevel_unset_maximized(top).bytes.len(), 8);
        assert_eq!(req_xdg_toplevel_set_fullscreen(top, 0).bytes.len(), 12);
        assert_eq!(req_xdg_toplevel_unset_fullscreen(top).bytes.len(), 8);
    }

    #[test]
    fn fractional_scale_viewporter_and_text_input_v3_round_trip() {
        let mut objs = ObjectTable::new();
        let fs = objs.alloc(ObjectKind::FractionalScale);
        let vp = objs.alloc(ObjectKind::Viewport);
        let ti = objs.alloc(ObjectKind::TextInput);
        let ptr = objs.alloc(ObjectKind::Pointer);
        assert_eq!(req_viewport_set_destination(vp, 1280, 720).bytes.len(), 16);
        assert_eq!(req_pointer_set_cursor(ptr, 7, 10, 2, 2).bytes.len(), 24);
        assert_eq!(req_text_input_set_cursor_rectangle(ti, 10, 20, 2, 18).bytes.len(), 24);
        assert_eq!(req_text_input_commit(ti).bytes.len(), 8);

        let mut stream = Vec::new();
        let mut e = Encoder::new(fs, WP_FRACTIONAL_SCALE_EV_PREFERRED_SCALE);
        e.u32(180); // 1.5x
        stream.extend_from_slice(&e.finish().bytes);
        let mut e = Encoder::new(ti, ZWP_TEXT_INPUT_EV_PREEDIT_STRING);
        e.string(Some("にほん")).i32(0).i32(9);
        stream.extend_from_slice(&e.finish().bytes);
        let mut e = Encoder::new(ti, ZWP_TEXT_INPUT_EV_COMMIT_STRING);
        e.string(Some("日本"));
        stream.extend_from_slice(&e.finish().bytes);
        let mut e = Encoder::new(ti, ZWP_TEXT_INPUT_EV_DONE);
        e.u32(42);
        stream.extend_from_slice(&e.finish().bytes);

        let mut fds = VecDeque::new();
        assert_eq!(
            decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds),
            Some(Event::PreferredFractionalScale { scale_120: 180 })
        );
        assert_eq!(
            decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds),
            Some(Event::TextInputPreedit { text: Some("にほん".into()), cursor_begin: 0, cursor_end: 9 })
        );
        assert_eq!(
            decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds),
            Some(Event::TextInputCommit { text: Some("日本".into()) })
        );
        assert_eq!(
            decode_event(&pop_message(&mut stream).unwrap().unwrap(), &objs, &mut fds),
            Some(Event::TextInputDone { serial: 42 })
        );
    }
}
