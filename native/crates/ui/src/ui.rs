//! Immediate-mode widgets: each frame the app describes what is on screen, and the widgets report
//! clicks, edits and drags as they are drawn. State that must last (focus, scroll offsets, text
//! being edited) lives in `UiState`, keyed by a widget id.

use std::collections::HashMap;

use crate::a11y::{Action, Node, Role};
use crate::canvas::{Canvas, Color, Rect};
use crate::text::{Font, Text};

// ---------------------------------------------------------------------------------------------
// Theme

/// What a transient notice says: neutral information, a finished action, a caution, a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NoticeKind {
    Info,
    Success,
    Warning,
    #[default]
    Error,
}

impl NoticeKind {
    pub const ALL: [NoticeKind; 4] = [NoticeKind::Info, NoticeKind::Success, NoticeKind::Warning, NoticeKind::Error];
}

#[derive(Debug, Clone)]
pub struct Theme {
    pub dark: bool,
    pub high_contrast: bool,
    pub page: Color,
    pub surface: Color,
    pub ink: Color,
    pub ink2: Color,
    pub muted: Color,
    pub grid: Color,
    pub axis: Color,
    pub border: Color,
    pub wash: Color,
    pub series: Color,
    pub series_strong: Color,
    pub track: Color,
    pub good: Color,
    pub warning: Color,
    pub critical: Color,
    /// Categorical colours for several series, in a fixed order.
    pub palette: [Color; 8],
    /// The sidebar and status bar, a step off the page.
    pub chrome: Color,
    /// A recessed well (3-D views, empty heat cells).
    pub inset: Color,
    /// Text and marks drawn on a filled accent or status colour.
    pub on_accent: Color,
    /// The highlight behind selected things.
    pub selection: Color,
    /// The two ends of the diverging ramp (negative, positive).
    pub diverge: [Color; 2],
    pub radius: f32,
    pub size: f32,
}

impl Theme {
    pub fn light() -> Theme {
        Theme {
            dark: false,
            high_contrast: false,
            page: Color::hex(0xf6f7f9),
            surface: Color::hex(0xffffff),
            ink: Color::hex(0x11141b),
            ink2: Color::hex(0x424a59),
            muted: Color::hex(0x5a6375),
            grid: Color::hex(0xe4e7ee),
            axis: Color::hex(0xc4cad6),
            border: Color::rgba(17, 20, 27, 0.045),
            wash: Color::rgba(17, 20, 27, 0.055),
            series: Color::hex(0x2563eb),
            series_strong: Color::hex(0x1d4ed8),
            track: Color::hex(0xdbe8fe),
            good: Color::hex(0x159960),
            warning: Color::hex(0xd48a1a),
            critical: Color::hex(0xd1434b),
            palette: [
                Color::hex(0x2563eb),
                Color::hex(0xc96a2b),
                Color::hex(0x168f7a),
                Color::hex(0xb84a8c),
                Color::hex(0x6e56cf),
                Color::hex(0x768524),
                Color::hex(0xd1434b),
                Color::hex(0x5c677a),
            ],
            chrome: Color::hex(0xefeff3),
            inset: Color::hex(0xe9ecf2),
            on_accent: Color::hex(0xffffff),
            selection: Color::rgba(37, 99, 235, 0.16),
            diverge: [Color::hex(0x2563eb), Color::hex(0xc95a2b)],
            radius: 10.0,
            size: 13.0,
        }
    }

    pub fn dark() -> Theme {
        Theme {
            dark: true,
            high_contrast: false,
            page: Color::hex(0x0b0d12),
            surface: Color::hex(0x151922),
            ink: Color::hex(0xf2f4f8),
            ink2: Color::hex(0xb4bdce),
            muted: Color::hex(0x8a95aa),
            grid: Color::hex(0x232936),
            axis: Color::hex(0x323a4c),
            border: Color::rgba(255, 255, 255, 0.035),
            wash: Color::rgba(255, 255, 255, 0.065),
            series: Color::hex(0x4e8eff),
            series_strong: Color::hex(0x7cb0ff),
            track: Color::hex(0x142b52),
            good: Color::hex(0x34c78a),
            warning: Color::hex(0xe5a93b),
            critical: Color::hex(0xe55d67),
            palette: [
                Color::hex(0x4e8eff),
                Color::hex(0xe08a4b),
                Color::hex(0x2db59b),
                Color::hex(0xc968a4),
                Color::hex(0x8e78ec),
                Color::hex(0x9db04a),
                Color::hex(0xe55d67),
                Color::hex(0x8694a8),
            ],
            chrome: Color::hex(0x0f1218),
            inset: Color::hex(0x1c212e),
            on_accent: Color::hex(0xffffff),
            selection: Color::rgba(78, 142, 255, 0.24),
            diverge: [Color::hex(0x4e8eff), Color::hex(0xe07a4b)],
            radius: 10.0,
            size: 13.0,
        }
    }

    /// High-contrast theme (OS "Increase Contrast" / High Contrast mode): stronger borders,
    /// backgrounds and ≥ 7:1 text contrast on both light and dark surfaces.
    pub fn high_contrast(dark: bool) -> Theme {
        if dark {
            Theme {
                dark: true,
                high_contrast: true,
                page: Color::hex(0x000000),
                surface: Color::hex(0x0d0d0d),
                ink: Color::hex(0xffffff),
                ink2: Color::hex(0xe8e8e4),
                muted: Color::hex(0xc8c8c0),
                grid: Color::hex(0x4a4a46),
                axis: Color::hex(0x8a8a82),
                border: Color::rgba(255, 255, 255, 0.65),
                wash: Color::rgba(255, 255, 255, 0.14),
                series: Color::hex(0x52a6ff),
                series_strong: Color::hex(0xa6d4ff),
                track: Color::hex(0x134a8a),
                good: Color::hex(0x45e045),
                warning: Color::hex(0xffcc33),
                critical: Color::hex(0xff6b6b),
                palette: [
                    Color::hex(0x63b3ff),
                    Color::hex(0xffa64d),
                    Color::hex(0x4ce0c5),
                    Color::hex(0xff7ec7),
                    Color::hex(0xb39bff),
                    Color::hex(0xc7dc4b),
                    Color::hex(0xff6b6b),
                    Color::hex(0xb8c4d4),
                ],
                chrome: Color::hex(0x050505),
                inset: Color::hex(0x101010),
                on_accent: Color::hex(0x000000),
                selection: Color::rgba(99, 179, 255, 0.40),
                diverge: [Color::hex(0x63b3ff), Color::hex(0xff965a)],
                radius: 8.0,
                size: 13.0,
            }
        } else {
            Theme {
                dark: false,
                high_contrast: true,
                page: Color::hex(0xffffff),
                surface: Color::hex(0xffffff),
                ink: Color::hex(0x000000),
                ink2: Color::hex(0x1f1f1d),
                muted: Color::hex(0x3b3b37),
                grid: Color::hex(0x8c8c84),
                axis: Color::hex(0x4f4f4a),
                border: Color::rgba(0, 0, 0, 0.60),
                wash: Color::rgba(0, 0, 0, 0.10),
                series: Color::hex(0x004ec2),
                series_strong: Color::hex(0x00378a),
                track: Color::hex(0xb5d6ff),
                good: Color::hex(0x006600),
                warning: Color::hex(0x8a5300),
                critical: Color::hex(0xa80000),
                palette: [
                    Color::hex(0x004ec2),
                    Color::hex(0x8f3f00),
                    Color::hex(0x006655),
                    Color::hex(0x941664),
                    Color::hex(0x4e2ea6),
                    Color::hex(0x4a5700),
                    Color::hex(0xa80000),
                    Color::hex(0x333c47),
                ],
                chrome: Color::hex(0xf5f5f2),
                inset: Color::hex(0xf0f0ec),
                on_accent: Color::hex(0xffffff),
                selection: Color::rgba(0, 78, 194, 0.25),
                diverge: [Color::hex(0x0044a8), Color::hex(0x9c3300)],
                radius: 8.0,
                size: 13.0,
            }
        }
    }

    /// A sequential colour for t in 0..1 (light to strong, one hue).
    pub fn sequential(&self, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        let lo = if self.dark { Color::hex(0x101820) } else { Color::hex(0xf2f6fb) };
        let mid = self.series;
        let hi = if self.dark { Color::hex(0xcfe3fa) } else { Color::hex(0x0b3a75) };
        if t < 0.6 {
            lo.mix(mid, t / 0.6)
        } else {
            mid.mix(hi, (t - 0.6) / 0.4)
        }
    }

    /// A diverging colour for t in -1..1 (blue, neutral grey, orange).
    pub fn diverging(&self, t: f32) -> Color {
        let t = t.clamp(-1.0, 1.0);
        let mid = if self.dark { Color::hex(0x2a2a28) } else { Color::hex(0xeeeeea) };
        if t < 0.0 {
            mid.mix(self.diverge[0], -t)
        } else {
            mid.mix(self.diverge[1], t)
        }
    }

    /// The theme for a frame about to be drawn on this thread (also sets the stage palette).
    pub fn for_frame(dark: bool) -> Theme {
        Self::for_frame_with(dark, false)
    }

    /// The theme for a frame with explicit high-contrast accessibility flag.
    pub fn for_frame_with(dark: bool, high_contrast: bool) -> Theme {
        crate::scene::set_dark(dark);
        if high_contrast {
            Theme::high_contrast(dark)
        } else if dark {
            Theme::dark()
        } else {
            Theme::light()
        }
    }

    /// The keyboard focus ring: a strong blue that stands off both pages (≥ 3:1 on page and
    /// surface in each theme, WCAG 2.2 focus appearance).
    pub fn focus_ring(&self) -> Color {
        if self.high_contrast {
            if self.dark { Color::hex(0xffd500) } else { Color::hex(0x00378a) }
        } else if self.dark {
            Color::hex(0x7ab8ff)
        } else {
            Color::hex(0x0b57d0)
        }
    }

    /// The fill and text colour of a transient notice (toast) of this kind. Text on fill is
    /// ≥ 4.5:1 in both themes (checked in tests/theme_contrast.rs).
    pub fn notice(&self, kind: NoticeKind) -> (Color, Color) {
        let white = Color::hex(0xffffff);
        match (kind, self.dark) {
            (NoticeKind::Info, false) => (Color::hex(0x3a3a38), white),
            (NoticeKind::Info, true) => (Color::hex(0x3d3d3a), white),
            (NoticeKind::Success, false) => (Color::hex(0x0a6e0a), white),
            (NoticeKind::Success, true) => (Color::hex(0x1d6b1d), white),
            (NoticeKind::Warning, _) => (Color::hex(0xfab219), Color::hex(0x0b0b0b)),
            (NoticeKind::Error, false) => (Color::hex(0xb3261e), white),
            (NoticeKind::Error, true) => (Color::hex(0xb83a3a), white),
        }
    }

    /// Every solid colour this theme defines (tokens, palettes, stage colours), for the audit.
    pub fn colours(&self) -> Vec<Color> {
        let mut v = vec![self.page, self.surface, self.ink, self.ink2, self.muted, self.grid, self.axis, self.series, self.series_strong, self.track, self.good, self.warning, self.critical, self.chrome, self.inset, self.on_accent, self.diverge[0], self.diverge[1]];
        v.extend(self.palette);
        v.extend(crate::scene::palette(self.dark));
        v
    }
}

// ---------------------------------------------------------------------------------------------
// Input

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    Tab,
    Escape,
    PageUp,
    PageDown,
}

#[derive(Debug, Clone, Default)]
pub struct Input {
    pub mouse: (f32, f32),
    pub down: bool,
    pub pressed: bool,
    pub released: bool,
    pub double: bool,
    pub right: bool,
    pub scroll: (f32, f32),
    /// True when `scroll` comes from a pixel-precise device (trackpad); false for discrete mouse wheel ticks.
    pub scroll_precise: bool,
    pub text: String,
    /// Active IME preedit / marked composition text (drawn underlined at the caret before commit).
    pub preedit: Option<String>,
    pub keys: Vec<Key>,
    /// Command/Ctrl shortcut characters `(ascii_lowercase, shift)` captured at key-down time,
    /// kept separate from `text` so releasing Command/Ctrl within the same frame never leaks a
    /// shortcut letter as typed text.
    pub shortcuts: Vec<(char, bool)>,
    pub command: bool,
    pub shift: bool,
    pub option: bool,
    /// Text the app asks to put on the clipboard; and what was pasted.
    pub paste: Option<String>,
    pub dropped: Vec<String>,
    /// True for one frame when the user cancelled an open/save file dialog.
    pub dialog_cancelled: bool,
    pub time: f64,
    /// Pinch on a trackpad since the last frame (+0.1 = 10% bigger).
    pub zoom: f32,
    /// When the last mouse press happened, in `surface::uptime` seconds (0 = unknown), so a view
    /// can time press → frame on screen.
    pub event_time: f64,
}

impl Input {
    pub fn key(&self, k: Key) -> bool {
        self.keys.contains(&k)
    }
    pub fn command_key(&self, c: char) -> bool {
        self.shortcuts.iter().any(|&(ch, _)| ch.eq_ignore_ascii_case(&c))
            || (self.command && self.text.chars().any(|t| t.eq_ignore_ascii_case(&c)))
    }
    pub fn command_shift_key(&self, c: char) -> bool {
        self.shortcuts.iter().any(|&(ch, sh)| ch.eq_ignore_ascii_case(&c) && sh)
            || (self.command && self.shift && self.text.chars().any(|t| t.eq_ignore_ascii_case(&c)))
    }
    pub fn command_exact_key(&self, c: char, shift: bool) -> bool {
        self.shortcuts.iter().any(|&(ch, sh)| ch.eq_ignore_ascii_case(&c) && sh == shift)
            || (self.command && self.shift == shift && self.text.chars().any(|t| t.eq_ignore_ascii_case(&c)))
    }
}

// ---------------------------------------------------------------------------------------------
// State that lasts between frames

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cursor {
    Arrow,
    Hand,
    Text,
    ResizeH,
    Grab,
}

/// Window-level action requested by client-side titlebar controls (e.g. Wayland CSD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowAction {
    Close,
    Minimize,
    ToggleMaximize,
}

/// Draws the icon that suits a card's title; false when there is none.
pub type PanelIcon = fn(&mut Ui, &str, Rect) -> bool;

#[derive(Default)]
pub struct UiState {
    /// Icons beside the titles of `Ui::panel`.
    pub panel_icon: Option<PanelIcon>,
    pub active: Option<u64>,
    pub focus: Option<u64>,
    /// Focus recorded before the frame started (`Some(prev)`), so programmatic focus assigned
    /// mid-frame (e.g. clicking a button that opens & focuses a text field) is not immediately
    /// blurred by that same click.
    pub focus_at_frame_start: Option<Option<u64>>,
    /// True when the currently focused widget is a text-input widget (gates Wayland IME).
    pub focus_is_text: bool,
    /// Text-entry widgets drawn this frame (they keep focus on their own clicks and select all
    /// when Tab lands on them).
    pub fields: Vec<u64>,
    /// Every keyboard Tab stop drawn this frame, in drawing order (buttons, check boxes, sliders,
    /// drop-downs, tab rows, lists, text fields).
    pub focusables: Vec<u64>,
    /// Focus came from the keyboard (Tab, or a screen reader): draw the focus ring. A mouse press
    /// clears it (as CSS :focus-visible).
    pub focus_visible: bool,
    /// The view took Tab for itself this frame (`Ui::claim_tab`): no focus move.
    pub tab_claimed: bool,
    /// The accessibility tree being built this frame.
    pub a11y: Vec<Node>,
    /// The last finished frame's tree, for the platform's screen-reader bridge.
    pub a11y_tree: Vec<Node>,
    /// Requests from the screen reader, applied by the widgets on the next frame.
    pub a11y_actions: Vec<(u64, Action)>,
    /// Value updates sent by assistive tech (e.g. Windows UIA `IValueProvider::SetValue`).
    pub a11y_set_values: Vec<(u64, String)>,
    /// When true (live desktop frame with no assistive client attached), skip building `Node`
    /// strings and chart/table summaries while keeping keyboard focus & actions fully active.
    pub a11y_skip: bool,
    /// OS High-Contrast accessibility preference.
    pub high_contrast: bool,
    /// OS Reduced-Motion accessibility preference (disables hover/pill/orbit/spinner motion).
    pub reduced_motion: bool,
    /// True on Wayland compositors without server-side decorations (e.g. GNOME Mutter), signalling
    /// that the app shell should draw client-side window controls (Close/Min/Max).
    pub needs_csd_controls: bool,
    /// Window action requested by the app shell during this frame (e.g. Wayland CSD buttons).
    pub window_action: Option<WindowAction>,
    /// Set for one frame after keyboard/a11y focus changes so `Ui::scroll` brings the focused widget into view.
    pub focus_just_moved: bool,
    /// Preserved horizontal visual coordinate `x` during consecutive Up/Down arrows in `text_area`.
    pub caret_goal_x: HashMap<u64, f32>,
    /// Active scrollbar thumb drag `(scroll_wid, grab_offset_px)`.
    pub scroll_drag: Option<(u64, f32)>,
    /// Bounding rect of the currently focused widget (for IME candidate placement even when `a11y_skip` is true).
    pub focus_rect: Option<Rect>,
    /// The last label drawn: names an unlabelled control after it (sliders, drop-downs, tab
    /// rows) for the screen reader, as a visual reader pairs them.
    pub a11y_context: String,
    /// Ids handed out this frame to widgets without one (`Ui::auto_id`).
    pub auto_ids: HashMap<u64, u32>,
    pub scroll: HashMap<u64, (f32, f32)>,
    /// Target scroll offsets for smooth discrete-wheel easing.
    pub scroll_target: HashMap<u64, (f32, f32)>,
    /// Last scroll offset committed by `Ui::scroll`, used to detect programmatic `state.scroll` edits.
    pub scroll_committed: HashMap<u64, (f32, f32)>,
    /// Nesting depth of active `Ui::scroll` closures during the current frame.
    pub scroll_depth: u32,
    /// Scrollable child regions recorded inside an enclosing `Ui::scroll` this frame.
    pub scroll_children: Vec<Rect>,
    /// Scrollable child regions from the previous frame, consulted for zero-lag pre-apply.
    pub prev_scroll_children: Vec<Rect>,
    /// Optional bright cutout hole in a blocking spotlight tour (widgets inside stay interactive).
    pub spotlight_hole: Option<Rect>,
    /// Bounding rect of a floating spotlight coachmark card so it always wins hits over `spotlight_hole`.
    pub spotlight_card: Option<Rect>,
    /// Per-widget inner scroll offset for text fields (x) and text areas (y).
    pub text_scroll: HashMap<u64, (f32, f32)>,
    /// True once a scroll region consumed this frame's wheel delta (prevents nested bleed).
    pub scroll_consumed: bool,
    /// Sparse per-widget hover easing factors in `0.0..=1.0` (removed once settled at 0).
    pub hover_anim: HashMap<u64, f32>,
    /// Timestamp (`Input::time`) of the previous finished frame, for frame-rate-independent easing.
    pub last_time: f64,
    pub caret: HashMap<u64, usize>,
    /// The other end of a text field's selection (the caret is one end).
    pub anchor: HashMap<u64, usize>,
    pub drag_start: (f32, f32),
    pub tooltip: Option<(String, (f32, f32))>,
    /// The element the tooltip describes; the tooltip is placed so it does not cover it.
    pub tooltip_avoid: Option<Rect>,
    /// Where tooltips must stay (a view's stage); the whole window when unset. Cleared each frame.
    pub tooltip_bounds: Option<Rect>,
    pub cursor: Option<Cursor>,
    /// Set by anything still moving (an animation, a running job): draw another frame soon.
    pub animating: bool,
    /// Optional delayed wakeup in seconds from now (e.g. caret blink, toast timeout) so idle
    /// frames pause the display link instead of spinning at 60–120 FPS.
    pub next_wake: Option<f64>,
    pub clipboard_out: Option<String>,
    pub floats: HashMap<u64, f32>,
    /// How long the previous frame took to draw, in milliseconds.
    pub frame_ms: f32,
    /// Mirror the layout for right-to-left languages.
    pub rtl: bool,
    /// True while the native OS window is in full-screen mode (e.g. macOS traffic lights hidden).
    pub fullscreen: bool,
    /// Custom titlebar `(bounds, excluded interactive rects)` registered by the app each frame,
    /// so macOS handles window dragging (including snap-to-Fill/Tile) and double-click Fill/Zoom.
    pub titlebar: Option<(Rect, Vec<Rect>)>,
    /// An open drop-down list, drawn above everything at the end of the frame.
    pub popup: Option<Popup>,
    /// Set during a frame when the dropdown owning `popup` was drawn (dismisses orphaned popups).
    pub popup_alive: bool,
    /// A choice made in a drop-down: (widget id, option).
    pub picked: Option<(u64, usize)>,
    /// Per-widget undo/redo stacks for text fields and text areas.
    pub edit_history: HashMap<u64, EditHistory>,
    /// Active double-click word drag `(wid, word_start, word_end)` so micro-jitter on mouse-up
    /// preserves the word selection and dragging extends by whole words.
    pub word_drag: Option<(u64, usize, usize)>,
    /// True while a modal overlay or dropdown popup is blocking underlying UI (suppresses
    /// client-side titlebar drag/fill on Wayland CSD).
    pub modal_active: bool,
    /// Last canvas pixel dimensions, used to dismiss detached popups on window resize.
    pub last_canvas_size: (usize, usize),
}

#[derive(Debug, Clone, Default)]
pub struct EditHistory {
    pub undo: Vec<(String, usize)>,
    pub redo: Vec<(String, usize)>,
    pub last_time: f64,
    /// 0 = other/boundary, 1 = contiguous typing insert, 2 = contiguous delete.
    pub last_kind: u8,
}

#[derive(Debug, Clone, Default)]
pub struct Popup {
    pub wid: u64,
    pub rect: Rect,
    pub options: Vec<String>,
    pub chosen: usize,
    /// Opened by this frame's click (which must not also close it).
    pub fresh: bool,
    /// How far the list is scrolled (it scrolls when it is taller than the room it has).
    pub offset: f32,
}

pub fn id(s: &str) -> u64 {
    // FNV-1a.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub fn id2(s: &str, n: usize) -> u64 {
    id(s) ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

// ---------------------------------------------------------------------------------------------
// The frame

/// How [`Ui::code_area`] shows a program.
pub struct Code<'a> {
    /// A line in pieces, each with its colour; together they are the line.
    pub colours: &'a dyn Fn(&str) -> Vec<(Color, String)>,
    /// Lines (from 1) to mark: the one with the error, the one that runs now.
    pub marks: Vec<(usize, Color)>,
}

pub struct Ui<'a> {
    pub canvas: &'a mut Canvas,
    pub text: &'a mut Text,
    pub input: &'a Input,
    pub theme: &'a Theme,
    pub state: &'a mut UiState,
    /// Is the pointer over an overlay (menu, popup) drawn this frame? Widgets underneath ignore it.
    pub blocked: Option<Rect>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    Normal,
    Primary,
    Ghost,
    Link,
}

impl<'a> Ui<'a> {
    /// Elapsed seconds since the previous frame, clamped for stable easing; 0.0 on the first
    /// frame or in deterministic offscreen tests where `input.time` does not advance.
    pub fn dt(&self) -> f32 {
        let last = self.state.last_time;
        if last <= 0.0 || self.input.time <= last {
            0.0
        } else {
            (self.input.time - last).clamp(1.0 / 240.0, 0.05) as f32
        }
    }

    /// Smoothly ease a widget's hover state in `0.0..=1.0`. Sparse: entries are removed once
    /// unhovered and settled, keeping idle CPU at 0%. Snaps immediately when `dt == 0.0` or
    /// `reduced_motion` is enabled.
    pub fn animate_hover(&mut self, wid: u64, hovered: bool) -> f32 {
        let target = if hovered { 1.0 } else { 0.0 };
        let dt = self.dt();
        if dt == 0.0 || self.state.reduced_motion {
            if hovered {
                if self.state.hover_anim.len() > 256 && !self.state.hover_anim.contains_key(&wid) {
                    self.state.hover_anim.clear();
                }
                self.state.hover_anim.insert(wid, 1.0);
            } else {
                self.state.hover_anim.remove(&wid);
            }
            return target;
        }
        let cur = self.state.hover_anim.get(&wid).copied().unwrap_or(0.0);
        if !hovered && cur == 0.0 {
            return 0.0;
        }
        if hovered && (1.0 - cur) <= 0.02 {
            self.state.hover_anim.insert(wid, 1.0);
            return 1.0;
        }
        let alpha = 1.0 - (-18.0 * dt).exp();
        let next = cur + (target - cur) * alpha;
        if !hovered && next <= 0.02 {
            self.state.hover_anim.remove(&wid);
            return 0.0;
        }
        if hovered && next >= 0.98 {
            if self.state.hover_anim.len() > 256 && !self.state.hover_anim.contains_key(&wid) {
                self.state.hover_anim.clear();
            }
            self.state.hover_anim.insert(wid, 1.0);
            return 1.0;
        }
        if self.state.hover_anim.len() > 256 && !self.state.hover_anim.contains_key(&wid) {
            self.state.hover_anim.clear();
        }
        self.state.hover_anim.insert(wid, next);
        self.state.animating = true;
        next
    }

    /// Request one frame after at most `secs` seconds without keeping the 60–120 Hz display link awake.
    pub fn wake_in(&mut self, secs: f64) {
        if secs.is_finite() && secs > 0.0 {
            self.state.next_wake = Some(match self.state.next_wake {
                Some(prev) => prev.min(secs),
                None => secs,
            });
        }
    }

    pub fn hover(&self, r: Rect) -> bool {
        let (x, y) = self.input.mouse;
        if let Some(b) = self.blocked {
            if b.contains(x, y) {
                let in_hole = self.state.spotlight_hole.is_some_and(|h| h.contains(x, y))
                    && !self.state.spotlight_card.is_some_and(|c| c.contains(x, y));
                if !in_hole {
                    return false;
                }
            }
        }
        r.contains(x, y) && self.canvas.clip_rect().contains(x, y)
    }

    pub fn clicked(&self, r: Rect) -> bool {
        self.input.pressed && self.hover(r)
    }

    /// Register the custom top bar as a native window titlebar drag/double-click zone, excluding
    /// interactive controls inside it (`exclude`).
    pub fn set_titlebar(&mut self, bounds: Rect, exclude: &[Rect]) {
        self.state.titlebar = Some((bounds, exclude.to_vec()));
    }

    /// Exclude an interactive overlay (such as a modal dialog card that reaches near the top of
    /// a compact window) from the native titlebar drag zone.
    pub fn exclude_from_titlebar(&mut self, rect: Rect) {
        if let Some((_, exclude)) = &mut self.state.titlebar {
            exclude.push(rect);
        }
    }

    // ---- keyboard focus and accessibility ---------------------------------------------------

    /// An id for a widget the app gives none (buttons, check boxes, tab rows): its kind and label
    /// plus how many such were drawn before it this frame, so it is stable while the screen is.
    pub fn auto_id(&mut self, kind: &str, label: &str) -> u64 {
        let base = id(kind) ^ id(label).rotate_left(17);
        let n = self.state.auto_ids.entry(base).or_insert(0);
        let k = *n;
        *n += 1;
        base ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// True when `r` sits underneath a modal overlay or open popup blocking interaction.
    fn is_blocked(&self, r: Rect) -> bool {
        let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
        if !self.blocked.is_some_and(|b| b.contains(cx, cy)) {
            return false;
        }
        let (mx, my) = self.input.mouse;
        let in_hole = self.state.spotlight_hole.is_some_and(|h| h.contains(cx, cy))
            && !self.state.spotlight_card.is_some_and(|c| c.contains(mx, my) || c.contains(cx, cy));
        !in_hole
    }

    fn take_set_value(&mut self, wid: u64) -> Option<String> {
        let idx = self.state.a11y_set_values.iter().position(|(w, _)| *w == wid)?;
        Some(self.state.a11y_set_values.remove(idx).1)
    }

    /// Make `wid` a Tab stop at `r`; returns whether it has keyboard focus. Draws the focus ring
    /// when focus came from the keyboard. A press outside a non-text widget takes focus away.
    /// Widgets occluded by `self.blocked` (modal focus trap) are skipped from focus order.
    pub fn focus_stop(&mut self, wid: u64, r: Rect, text: bool) -> bool {
        if self.is_blocked(r) {
            return false;
        }
        self.state.focusables.push(wid);
        if text {
            self.state.fields.push(wid);
        }
        if self.take_action(wid, Action::Focus) {
            self.state.focus = Some(wid);
            self.state.focus_visible = true;
            self.state.focus_just_moved = true;
        }
        let mut focused = self.state.focus == Some(wid);
        let kept_from_prev_frame = self.state.focus_at_frame_start.is_none_or(|prev| prev == Some(wid));
        if focused && !text && self.input.pressed && !self.hover(r) && kept_from_prev_frame {
            self.state.focus = None;
            focused = false;
        }
        if focused && !text && self.state.focus_visible {
            self.focus_ring(r);
        }
        if focused {
            self.state.focus_rect = Some(r);
            if text {
                self.state.focus_is_text = true;
            }
        }
        focused
    }

    /// The keyboard focus ring around `r` (also for app-drawn controls).
    pub fn focus_ring(&mut self, r: Rect) {
        let c = self.theme.focus_ring();
        self.canvas.stroke_round_rect(Rect::new(r.x - 3.0, r.y - 3.0, r.w + 6.0, r.h + 6.0), 8.0, 2.0, c);
    }

    /// Space or Enter on the focused widget (no Command), or a screen-reader press on it.
    pub fn activated(&mut self, wid: u64, focused: bool) -> bool {
        if self.blocked.is_some_and(|b| b.w >= 1e5 && b.h >= 1e5) {
            return false;
        }
        let key = focused && !self.input.command && (self.input.key(Key::Enter) || self.input.text == " ");
        self.take_action(wid, Action::Press) || key
    }

    fn activated_in(&mut self, wid: u64, r: Rect, focused: bool) -> bool {
        if self.is_blocked(r) {
            return false;
        }
        let key = focused && !self.input.command && (self.input.key(Key::Enter) || self.input.text == " ");
        self.take_action(wid, Action::Press) || key
    }

    /// Take a screen-reader request for `wid` queued since the last frame.
    pub fn take_action(&mut self, wid: u64, a: Action) -> bool {
        match self.state.a11y_actions.iter().position(|&(w, x)| w == wid && x == a) {
            Some(i) => {
                self.state.a11y_actions.remove(i);
                true
            }
            None => false,
        }
    }

    /// Add a node to this frame's accessibility tree (widgets do this; apps may for their own
    /// controls). Its place is cut to what is in sight. Nodes occluded by an active modal or
    /// popup are skipped so assistive tech stays trapped inside the active overlay.
    pub fn a11y_node(&mut self, mut n: Node) {
        if self.state.a11y_skip || self.is_blocked(n.rect) {
            return;
        }
        let clip = self.canvas.clip_rect();
        if n.rect.right() <= clip.x || n.rect.x >= clip.right() {
            return;
        }
        let cut = n.rect.intersect(&clip);
        if cut.w > 0.0 && cut.h > 0.0 {
            n.rect = cut;
        } else {
            n.hidden = true;
        }
        n.focused = n.focused || self.state.focus == Some(n.id);
        self.state.a11y.push(n);
    }

    fn note_label(&mut self, s: &str) {
        if self.state.a11y_skip {
            return;
        }
        let s = s.trim();
        if !s.is_empty() && s.chars().count() <= 60 {
            self.state.a11y_context.clear();
            self.state.a11y_context.push_str(s.trim_end_matches(':'));
        }
    }

    /// The label for a control the app drew without one: the last label drawn before it.
    fn context_label(&mut self) -> String {
        if self.state.a11y_skip {
            return String::new();
        }
        std::mem::take(&mut self.state.a11y_context)
    }

    /// For a control the app draws itself: a Tab stop, a node with this role and label, and
    /// whether Space / Enter / a screen-reader press activated it this frame (clicks are the
    /// app's own). `selected` marks a chosen item.
    pub fn a11y_control(&mut self, role: Role, r: Rect, label: &str, selected: bool) -> bool {
        let wid = self.auto_id("control", label);
        let focused = role.focusable() && self.focus_stop(wid, r, false);
        if !self.state.a11y_skip && !self.is_blocked(r) {
            let mut n = Node::new(wid, role, label, r);
            n.selected = selected;
            self.a11y_node(n);
        }
        self.activated_in(wid, r, focused)
    }

    /// An item of a list the app draws itself (parent: the list's node id): pressable by the
    /// screen reader, reached from the keyboard through the list.
    pub fn a11y_item(&mut self, list: u64, r: Rect, label: &str, selected: bool) -> bool {
        if self.is_blocked(r) {
            return false;
        }
        if self.state.a11y_skip && self.state.a11y_actions.is_empty() {
            return false;
        }
        let wid = self.auto_id("item", label) ^ list;
        if !self.state.a11y_skip {
            let mut n = Node::new(wid, Role::ListItem, label, r);
            n.parent = Some(list);
            n.selected = selected;
            self.a11y_node(n);
        }
        self.take_action(wid, Action::Press)
    }

    /// The view handles Tab itself this frame (e.g. to step through its own items).
    pub fn claim_tab(&mut self) {
        self.state.tab_claimed = true;
    }

    pub fn set_cursor(&mut self, c: Cursor) {
        self.state.cursor = Some(c);
    }

    /// Show `s` as this frame's tooltip, placed beside the pointer without covering `avoid` (the
    /// thing it describes) and inside the view's bounds. Every tooltip goes through here.
    pub fn tip(&mut self, s: impl Into<String>, avoid: Rect) {
        let (mx, my) = self.input.mouse;
        if self.blocked.is_some_and(|b| b.contains(mx, my)) {
            return;
        }
        self.state.tooltip = Some((s.into(), (mx, my)));
        self.state.tooltip_avoid = Some(avoid);
    }

    /// `tip` for something small under the pointer (a point, a cell drawn elsewhere).
    pub fn tip_here(&mut self, s: impl Into<String>) {
        let (x, y) = self.input.mouse;
        self.tip(s, Rect::new(x - 8.0, y - 8.0, 16.0, 16.0));
    }

    pub fn tooltip(&mut self, r: Rect, s: impl Into<String>) {
        if self.hover(r) {
            self.state.tooltip = Some((s.into(), self.input.mouse));
            self.state.tooltip_avoid = Some(r);
        }
    }

    // ---- text ---------------------------------------------------------------------------

    /// Text at the leading edge (left, or right in a right-to-left language).
    pub fn label(&mut self, r: Rect, s: &str, size: f32, font: Font, color: Color) {
        self.note_label(s);
        let s = self.based(s);
        self.text.draw_in(self.canvas, &s, r, size, font, color, if self.state.rtl { 1.0 } else { 0.0 });
    }

    /// Text at the trailing edge.
    pub fn label_right(&mut self, r: Rect, s: &str, size: f32, font: Font, color: Color) {
        let s = self.based(s);
        self.text.draw_in(self.canvas, &s, r, size, font, color, if self.state.rtl { 0.0 } else { 1.0 });
    }

    /// Split off the leading `w` of a rectangle: (lead, rest). Mirrors in right-to-left layouts.
    pub fn lead(&self, r: Rect, w: f32) -> (Rect, Rect) {
        if self.state.rtl {
            r.take_right(w)
        } else {
            r.take_left(w)
        }
    }

    /// Split off the trailing `w`: (trail, rest).
    pub fn trail(&self, r: Rect, w: f32) -> (Rect, Rect) {
        if self.state.rtl {
            r.take_left(w)
        } else {
            r.take_right(w)
        }
    }

    /// A rectangle `w` wide placed `dx` from the leading edge of `r`.
    pub fn at(&self, r: Rect, dx: f32, w: f32, y: f32, h: f32) -> Rect {
        if self.state.rtl {
            Rect::new(r.right() - dx - w, y, w, h)
        } else {
            Rect::new(r.x + dx, y, w, h)
        }
    }

    pub fn label_center(&mut self, r: Rect, s: &str, size: f32, font: Font, color: Color) {
        let s = self.based(s);
        self.text.draw_in(self.canvas, &s, r, size, font, color, 0.5);
    }
    /// In a right-to-left language, text that has right-to-left letters is read from the
    /// right even when it starts with a number, a symbol or a Latin name. A mark at the start
    /// says so; plain Latin text (paths, model names) is left alone.
    fn based<'s>(&self, s: &'s str) -> std::borrow::Cow<'s, str> {
        let right_to_left = |c: char| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF);
        if self.state.rtl {
            crate::audit::said(s);
        }
        if self.state.rtl && !s.starts_with('\u{200F}') && s.chars().any(right_to_left) {
            std::borrow::Cow::Owned(format!("\u{200F}{s}"))
        } else {
            std::borrow::Cow::Borrowed(s)
        }
    }

    pub fn text_width(&mut self, s: &str, size: f32, font: Font) -> f32 {
        self.text.width(s, size, font, self.canvas.scale)
    }

    /// Wrapped paragraph from the top of `r`; returns the height used.
    pub fn paragraph(&mut self, r: Rect, s: &str, size: f32, font: Font, color: Color) -> f32 {
        let lines = self.text.wrap_shared(s, r.w, size, font, self.canvas.scale);
        let lh = size * 1.5;
        for (i, l) in lines.iter().enumerate() {
            let y = r.y + i as f32 * lh;
            if y > self.canvas.clip_rect().bottom() {
                break;
            }
            let l = &self.based(l);
            let x = if self.state.rtl { r.right() - self.text.width(l, size, font, self.canvas.scale) } else { r.x };
            self.text.draw(self.canvas, l, x, y + size * 1.1, size, font, color);
        }
        lines.len() as f32 * lh
    }

    pub fn paragraph_height(&mut self, w: f32, s: &str, size: f32, font: Font) -> f32 {
        self.text.wrap_shared(s, w, size, font, self.canvas.scale).len() as f32 * size * 1.5
    }

    // ---- surfaces -----------------------------------------------------------------------

    pub fn card(&mut self, r: Rect) {
        let t = self.theme;
        self.canvas.fill_round_rect(r, t.radius, t.surface);
        if t.high_contrast {
            self.canvas.stroke_round_rect(r, t.radius, 1.0, t.border);
        }
    }

    /// A quiet surface section with a title row; returns the area inside.
    pub fn panel(&mut self, r: Rect, title: &str) -> Rect {
        let t = self.theme;
        self.canvas.fill_round_rect(r, t.radius, t.surface);
        if t.high_contrast {
            self.canvas.stroke_round_rect(r, t.radius, 1.0, t.border);
        }
        let (head, body) = r.take_top(36.0);
        let mut lead = 14.0;
        if let Some(icon) = self.state.panel_icon {
            // Only where the whole title still fits beside it.
            if !title.is_empty() && self.text_width(title, 13.5, Font::Bold) + 30.0 <= head.w - 28.0 {
                let b = self.at(head, 12.0, 22.0, head.y + 8.0, 22.0);
                if icon(self, title, b) {
                    lead = 42.0;
                }
            }
        }
        let line = self.at(head, lead, (head.w - lead - 14.0).max(0.0), head.y + 2.0, head.h - 2.0);
        self.label(line, title, 13.5, Font::Bold, t.ink);
        body.pad(14.0, 2.0, 14.0, 12.0)
    }

    pub fn divider_h(&mut self, x0: f32, x1: f32, y: f32) {
        let c = self.theme.border.with_alpha(0.55);
        self.canvas.fill_rect(Rect::new(x0, y, x1 - x0, 1.0), c);
    }

    // ---- buttons ------------------------------------------------------------------------

    pub fn button(&mut self, r: Rect, s: &str, kind: ButtonKind) -> bool {
        self.button_enabled(r, s, kind, true)
    }

    pub fn button_enabled(&mut self, r: Rect, s: &str, kind: ButtonKind, enabled: bool) -> bool {
        crate::audit::record("button", s);
        let wid = self.auto_id("button", s);
        let focused = enabled && self.focus_stop(wid, r, false);
        if !self.state.a11y_skip && !self.is_blocked(r) {
            let mut node = Node::new(wid, Role::Button, s, r);
            node.enabled = enabled;
            self.a11y_node(node);
        }
        let t = self.theme.clone();
        let hover = enabled && self.hover(r);
        let ht = self.animate_hover(wid, hover);
        let pressed = hover && self.input.down;
        let (bg, fg, border) = match kind {
            ButtonKind::Primary => {
                let base = if t.high_contrast && t.dark {
                    t.series
                } else if t.dark {
                    Color::hex(0x3574e8)
                } else {
                    t.series
                };
                let hover_tint = if t.high_contrast && t.dark { Color::WHITE } else { Color::WHITE };
                (if ht > 0.0 { base.mix(hover_tint, 0.1 * ht) } else { base }, t.on_accent, None)
            }
            ButtonKind::Normal => (
                if ht > 0.0 { t.inset.mix(t.ink, 0.08 * ht) } else { t.inset },
                t.ink,
                if t.high_contrast { Some(t.border) } else { None },
            ),
            ButtonKind::Ghost if s.is_empty() => (if ht > 0.0 { t.wash.with_alpha(ht) } else { Color::TRANSPARENT }, t.ink, None),
            ButtonKind::Ghost => (if ht > 0.0 { t.wash.with_alpha(ht) } else { Color::TRANSPARENT }, t.ink2.mix(t.ink, ht), None),
            ButtonKind::Link => (Color::TRANSPARENT, t.series_strong, None),
        };
        let bg = if pressed && bg.a > 0.0 { bg.mix(t.ink, 0.08) } else { bg };
        let alpha = if enabled { 1.0 } else { 0.5 };
        if kind != ButtonKind::Link {
            if bg.a > 0.0 {
                self.canvas.fill_round_rect(r, 6.0, bg.with_alpha(alpha));
            }
            if let Some(b) = border {
                self.canvas.stroke_round_rect(r, 6.0, 1.0, b);
            }
        }
        let font = if kind == ButtonKind::Primary { Font::Medium } else { Font::Regular };
        if kind == ButtonKind::Link {
            self.text.draw_in(self.canvas, s, r, 13.0, font, fg.with_alpha(alpha), 0.0);
            if ht > 0.0 {
                let w = self.text_width(s, 13.0, font).min(r.w);
                self.canvas.fill_rect(Rect::new(r.x, r.y + r.h / 2.0 + 7.0, w, 1.0), fg.with_alpha(ht));
            }
        } else {
            // A longer word than the button was made for (another language) is drawn a little
            // smaller and closer to the edges before any of it is cut.
            let natural = self.text_width(s, 13.0, font);
            let (pad, size) = if natural <= r.w - 16.0 { (8.0, 13.0) } else { (4.0, (13.0 * (r.w - 8.5) / natural).clamp(9.5, 13.0)) };
            if size < 13.0 && self.text_width(s, size, font) > r.w - 8.0 {
                crate::audit::cut(s);
            }
            self.text.draw_in(self.canvas, s, r.pad(pad, 0.0, pad, 0.0), size, font, fg.with_alpha(alpha), 0.5);
        }
        if hover {
            self.set_cursor(Cursor::Hand);
        }
        enabled && (self.clicked(r) || self.activated_in(wid, r, focused))
    }

    /// Natural width of a button with this label (sized for both Regular and Primary/Medium weight).
    pub fn button_width(&mut self, s: &str) -> f32 {
        self.text_width(s, 13.0, Font::Medium) + 26.0
    }

    /// A button showing the chosen option that opens a list of all of them; returns a new choice.
    pub fn dropdown(&mut self, wid: u64, r: Rect, options: &[String], chosen: usize) -> Option<usize> {
        let open_now = self.state.popup.as_ref().is_some_and(|p| p.wid == wid);
        if open_now {
            self.state.popup_alive = true;
        }
        let focused = self.focus_stop(wid, r, false);
        // Keys on the closed, focused drop-down: Up/Down step the choice; Space/Enter open it.
        let mut keyed = None;
        if focused && !open_now && !options.is_empty() {
            let n = options.len();
            if self.input.key(Key::Down) && chosen + 1 < n {
                keyed = Some(chosen + 1);
            } else if self.input.key(Key::Up) && chosen > 0 {
                keyed = Some(chosen - 1);
            }
        }
        let display = keyed.unwrap_or(chosen);
        crate::audit::record("dropdown", options.get(display).map(String::as_str).unwrap_or(""));
        let ctx = self.context_label();
        if !self.state.a11y_skip && !self.is_blocked(r) {
            let mut node = Node::new(wid, Role::PopUpButton, &ctx, r);
            node.value = options.get(display).cloned();
            self.a11y_node(node);
        }
        let press = !open_now && keyed.is_none() && self.activated_in(wid, r, focused);
        let t = self.theme.clone();
        let open = open_now;
        let hover = self.hover(r);
        self.canvas.fill_round_rect(r, 6.0, if hover || open { t.inset.mix(t.ink, 0.06) } else { t.inset });
        if open {
            self.canvas.stroke_round_rect(r, 6.0, 1.5, t.series);
        } else if t.high_contrast {
            self.canvas.stroke_round_rect(r, 6.0, 1.0, t.border);
        }
        let label = options.get(display).cloned().unwrap_or_default();
        let shown = self.based(&label).into_owned();
        let text_r = if self.state.rtl { r.pad(24.0, 0.0, 10.0, 0.0) } else { r.pad(10.0, 0.0, 24.0, 0.0) };
        let align = if self.state.rtl { 1.0 } else { 0.0 };
        self.text.draw_in(self.canvas, &shown, text_r, 13.0, Font::Regular, t.ink, align);
        // A small chevron on the trailing edge.
        let cx = if self.state.rtl { r.x + 13.0 } else { r.right() - 13.0 };
        let cy = r.y + r.h / 2.0;
        self.canvas.line(cx - 4.0, cy - 2.0, cx, cy + 2.0, 1.5, t.ink2);
        self.canvas.line(cx, cy + 2.0, cx + 4.0, cy - 2.0, 1.5, t.ink2);
        if hover {
            self.set_cursor(Cursor::Hand);
        }
        if self.clicked(r) || press {
            if open {
                self.state.popup = None;
            } else if !options.is_empty() {
                let (cw, ch) = self.canvas.size();
                let mut h = (options.len() as f32 * 28.0 + 8.0).min((ch * 0.7).max(64.0));
                let w = r.w.max(options.iter().map(|o| self.text_width(o, 13.0, Font::Regular) + 40.0).fold(0.0, f32::max)).min((cw - 16.0).max(120.0)).min(480.0);
                let pref_x = if self.state.rtl { r.right() - w } else { r.x };
                let x = pref_x.min((cw - w - 8.0).max(8.0)).max(8.0);
                let below = ch - r.bottom() - 12.0;
                let above = r.y - 12.0;
                let y = if below >= h || below >= above {
                    h = h.min(below.max(36.0));
                    (r.bottom() + 4.0).min((ch - h - 8.0).max(8.0))
                } else {
                    h = h.min(above.max(36.0));
                    (r.y - 4.0 - h).max(8.0)
                };
                // Open with the chosen option in view.
                let offset = (display as f32 * 28.0 + 14.0 - h / 2.0).clamp(0.0, (options.len() as f32 * 28.0 + 8.0 - h).max(0.0));
                self.state.popup = Some(Popup { wid, rect: Rect::new(x, y, w, h), options: options.to_vec(), chosen: display, fresh: true, offset });
                self.state.popup_alive = true;
                self.state.animating = true;
            }
        }
        if keyed.is_some() {
            return keyed;
        }
        match self.state.picked {
            Some((w, i)) if w == wid => {
                self.state.picked = None;
                (i != chosen).then_some(i)
            }
            _ => None,
        }
    }

    /// A row of options of which one is chosen; returns the new choice if clicked. In a
    /// right-to-left interface the first option sits on the right.
    pub fn segmented(&mut self, r: Rect, options: &[&str], chosen: usize) -> Option<usize> {
        if crate::audit::on() {
            crate::audit::record("tabs", &options.join(" | "));
        } else {
            crate::audit::record("tabs", "");
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, o) in options.iter().enumerate() {
            if i > 0 {
                h ^= b'|' as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            for b in o.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        let base = id("tabs") ^ h.rotate_left(17);
        let seen = self.state.auto_ids.entry(base).or_insert(0);
        let seq = *seen;
        *seen += 1;
        let wid = base ^ (seq as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let focused = self.focus_stop(wid, r, false);
        let ctx = self.context_label();
        if !self.state.a11y_skip && !self.is_blocked(r) {
            let mut node = Node::new(wid, Role::TabGroup, &ctx, r);
            node.value = options.get(chosen).map(|s| s.to_string());
            self.a11y_node(node);
        }
        let n = options.len();
        // Left/Right (in reading order) on the focused row choose the neighbour; Home/End the ends.
        let mut keyed = None;
        if focused && n > 0 {
            let (fwd, back) = if self.state.rtl { (Key::Left, Key::Right) } else { (Key::Right, Key::Left) };
            if self.input.key(fwd) && chosen + 1 < n {
                keyed = Some(chosen + 1);
            } else if self.input.key(back) && chosen > 0 {
                keyed = Some(chosen - 1);
            } else if self.input.key(Key::Home) && chosen != 0 {
                keyed = Some(0);
            } else if self.input.key(Key::End) && chosen + 1 != n {
                keyed = Some(n - 1);
            }
        }
        let t = self.theme.clone();
        self.canvas.fill_round_rect(r, 7.0, t.wash);
        let widths: Vec<f32> = options.iter().map(|o| self.text_width(o, 12.5, Font::Medium) + 22.0).collect();
        let total: f32 = widths.iter().sum();
        let stretch = (r.w - 4.0) / total.max(1.0);
        let mut cells: Vec<Rect> = Vec::with_capacity(n);
        let mut x = r.x + 2.0;
        for &raw_w in &widths {
            let w = raw_w * stretch;
            let cx = if self.state.rtl { r.right() - (x - r.x) - w } else { x };
            cells.push(Rect::new(cx, r.y + 2.0, w, r.h - 4.0));
            x += w;
        }
        for (i, &cell) in cells.iter().enumerate() {
            if i != chosen && self.hover(cell) {
                self.canvas.fill_round_rect(cell, 5.0, t.wash);
            }
        }
        if let Some(&target) = cells.get(chosen) {
            let kx = wid ^ 0x5E61_0001;
            let kw = wid ^ 0x5E61_0002;
            let krw = wid ^ 0x5E61_0003;
            let target_rx = target.x - r.x;
            let target_w = target.w;
            let dt = self.dt();
            let resized = self.state.floats.get(&krw).is_none_or(|&prev_rw| (prev_rw - r.w).abs() > 0.5);
            self.state.floats.insert(krw, r.w);
            let (cur_rx, cur_w) = if dt == 0.0 || resized || self.state.reduced_motion {
                (target_rx, target_w)
            } else {
                let prev_rx = self.state.floats.get(&kx).copied().unwrap_or(target_rx);
                let prev_w = self.state.floats.get(&kw).copied().unwrap_or(target_w);
                let alpha = 1.0 - (-22.0 * dt).exp();
                let raw_rx = prev_rx + (target_rx - prev_rx) * alpha;
                let raw_w = prev_w + (target_w - prev_w) * alpha;
                let next_rx = if (target_rx - raw_rx).abs() < 0.25 { target_rx } else { raw_rx };
                let next_w = if (target_w - raw_w).abs() < 0.25 { target_w } else { raw_w };
                if (target_rx - next_rx).abs() >= 0.25 || (target_w - next_w).abs() >= 0.25 {
                    self.state.animating = true;
                }
                (next_rx, next_w)
            };
            self.state.floats.insert(kx, cur_rx);
            self.state.floats.insert(kw, cur_w);
            let pill = Rect::new(r.x + cur_rx, r.y + 2.0, cur_w, r.h - 4.0);
            self.canvas.fill_round_rect(pill, 5.0, t.inset);
            if t.high_contrast {
                self.canvas.stroke_round_rect(pill, 5.0, 1.0, t.border);
            }
        }
        let mut out = None;
        let blocked = self.is_blocked(r);
        for (i, (o, &cell)) in options.iter().zip(&cells).enumerate() {
            let color = if i == chosen { t.ink } else { t.ink2 };
            self.text.draw_in(self.canvas, o, cell, 12.5, Font::Medium, color, 0.5);
            let tab = wid ^ (i as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407);
            if !self.state.a11y_skip && !blocked {
                let mut tn = Node::new(tab, Role::Tab, o, cell);
                tn.parent = Some(wid);
                tn.selected = i == chosen;
                self.a11y_node(tn);
            }
            if (self.clicked(cell) || (!blocked && self.take_action(tab, Action::Press))) && i != chosen {
                out = Some(i);
            }
            if self.hover(cell) {
                self.set_cursor(Cursor::Hand);
            }
        }
        out.or(keyed)
    }

    pub fn checkbox(&mut self, r: Rect, s: &str, on: &mut bool) -> bool {
        crate::audit::record("checkbox", s);
        let wid = self.auto_id("checkbox", s);
        let focused = self.focus_stop(wid, r, false);
        let toggled = self.clicked(r) || self.activated_in(wid, r, focused);
        if toggled {
            *on = !*on;
        }
        if !self.state.a11y_skip && !self.is_blocked(r) {
            let mut node = Node::new(wid, Role::CheckBox, s, r);
            node.value = Some(if *on { "1" } else { "0" }.into());
            self.a11y_node(node);
        }
        let t = self.theme.clone();
        let b = Rect::new(if self.state.rtl { r.right() - 16.0 } else { r.x }, r.y + (r.h - 16.0) / 2.0, 16.0, 16.0);
        if *on {
            let fill = if t.high_contrast && t.dark { t.series } else { t.series_strong };
            self.canvas.fill_round_rect(b, 4.0, fill);
            self.canvas.line(b.x + 4.0, b.y + 8.5, b.x + 7.0, b.y + 11.5, 1.8, t.on_accent);
            self.canvas.line(b.x + 7.0, b.y + 11.5, b.x + 12.0, b.y + 5.0, 1.8, t.on_accent);
        } else {
            self.canvas.fill_round_rect(b, 4.0, t.surface);
            self.canvas.stroke_round_rect(b, 4.0, 1.0, t.axis);
        }
        if !s.is_empty() {
            self.label(Rect::new(if self.state.rtl { r.x } else { r.x + 24.0 }, r.y, r.w - 24.0, r.h), s, 13.0, Font::Regular, t.ink);
            // Its own caption, not one for the next control.
            self.state.a11y_context.clear();
        }
        if self.hover(r) {
            self.set_cursor(Cursor::Hand);
        }
        toggled
    }

    // ---- sliders ------------------------------------------------------------------------

    /// A horizontal slider; returns true while the value changes.
    pub fn slider(&mut self, wid: u64, r: Rect, value: &mut f32, lo: f32, hi: f32) -> bool {
        self.slider_dir(wid, r, value, lo, hi, false)
    }

    /// A slider that runs from the reading direction's start: right to left in a right-to-left
    /// interface.
    pub fn slider_mirrored(&mut self, wid: u64, r: Rect, value: &mut f32, lo: f32, hi: f32) -> bool {
        let rtl = self.state.rtl;
        self.slider_dir(wid, r, value, lo, hi, rtl)
    }

    fn slider_dir(&mut self, wid: u64, r: Rect, value: &mut f32, lo: f32, hi: f32, rtl: bool) -> bool {
        crate::audit::record("slider", &format!("{lo}..{hi}"));
        let blocked = self.is_blocked(r);
        let focused = self.focus_stop(wid, r, false);
        let ctx = self.context_label();
        let span = hi - lo;
        let hover = self.hover(r);
        if hover && self.input.pressed {
            self.state.active = Some(wid);
        }
        let mut changed = false;
        if self.state.active == Some(wid) {
            if blocked {
                self.state.active = None;
            } else {
                if (self.input.down || self.input.pressed) && r.w > 0.0 && span.is_finite() && span.abs() > 1e-12 {
                    let nk = if rtl { (r.right() - self.input.mouse.0) / r.w } else { (self.input.mouse.0 - r.x) / r.w }.clamp(0.0, 1.0);
                    let nv = lo + span * nk;
                    if nv != *value {
                        *value = nv;
                        changed = true;
                    }
                }
                if !self.input.down {
                    self.state.active = None;
                }
            }
        }
        // Keys: arrows step 1/20 of the range (Shift: 1/100), Page Up/Down 1/5, Home/End the ends.
        if focused || (!blocked && self.state.a11y_actions.iter().any(|&(w, _)| w == wid)) {
            let step = span / if self.input.shift { 100.0 } else { 20.0 };
            let (more, less) = if rtl { (Key::Left, Key::Right) } else { (Key::Right, Key::Left) };
            let mut v = *value;
            if focused {
                for k in &self.input.keys {
                    match *k {
                        Key::Up => v += step,
                        Key::Down => v -= step,
                        Key::PageUp => v += span / 5.0,
                        Key::PageDown => v -= span / 5.0,
                        Key::Home => v = lo,
                        Key::End => v = hi,
                        k if k == more => v += step,
                        k if k == less => v -= step,
                        _ => {}
                    }
                }
            }
            if !blocked && self.take_action(wid, Action::Increment) {
                v += span / 20.0;
            }
            if !blocked && self.take_action(wid, Action::Decrement) {
                v -= span / 20.0;
            }
            let (min_v, max_v) = if lo.is_finite() && hi.is_finite() { (lo.min(hi), lo.max(hi)) } else { (0.0, 1.0) };
            let v = if v.is_finite() { v.clamp(min_v, max_v) } else { min_v };
            if v != *value {
                *value = v;
                changed = true;
            }
        }
        if !self.state.a11y_skip && !blocked {
            let mut node = Node::new(wid, Role::Slider, &ctx, r);
            node.value = Some(format!("{}", (*value * 1000.0).round() / 1000.0));
            node.range = Some((lo, hi));
            self.a11y_node(node);
        }
        let t = self.theme.clone();
        let track = Rect::new(r.x, r.y + r.h / 2.0 - 2.0, r.w, 4.0);
        let k = if span.is_finite() && span.abs() > 1e-12 && value.is_finite() {
            ((*value - lo) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.canvas.fill_round_rect(track, 2.0, t.grid);
        let fill = if rtl { Rect::new(track.right() - track.w * k, track.y, track.w * k, 4.0) } else { Rect::new(track.x, track.y, track.w * k, 4.0) };
        self.canvas.fill_round_rect(fill, 2.0, t.series);
        let knob = (if rtl { r.right() - r.w * k } else { r.x + r.w * k }, r.y + r.h / 2.0);
        self.canvas.fill_circle(knob.0, knob.1, 7.0, t.surface);
        self.canvas.stroke_circle(knob.0, knob.1, 7.0, 1.0, if hover { t.series } else { t.axis });
        if hover {
            self.set_cursor(Cursor::Hand);
        }
        changed
    }

    fn apply_undo_redo(&mut self, wid: u64, value: &mut String, caret: &mut usize, anchor: &mut Option<usize>) -> bool {
        let do_undo = self.input.command_exact_key('z', false);
        let do_redo = self.input.command_exact_key('z', true) || (!cfg!(target_os = "macos") && self.input.command_exact_key('y', false));
        if do_undo {
            if let Some(hist) = self.state.edit_history.get_mut(&wid) {
                hist.last_kind = 0;
                if let Some((prev, prev_caret)) = hist.undo.pop() {
                    hist.redo.push((value.clone(), *caret));
                    if hist.redo.len() > 64 {
                        hist.redo.remove(0);
                    }
                    *value = prev;
                    *caret = prev_caret.min(value.chars().count());
                    *anchor = None;
                }
            }
            return true;
        }
        if do_redo {
            if let Some(hist) = self.state.edit_history.get_mut(&wid) {
                hist.last_kind = 0;
                if let Some((next, next_caret)) = hist.redo.pop() {
                    hist.undo.push((value.clone(), *caret));
                    if hist.undo.len() > 64 {
                        hist.undo.remove(0);
                    }
                    *value = next;
                    *caret = next_caret.min(value.chars().count());
                    *anchor = None;
                }
            }
            return true;
        }
        false
    }

    fn undo_kind(&self) -> u8 {
        if self.input.paste.is_some() || !self.input.shortcuts.is_empty() || self.input.command {
            return 0;
        }
        if self.input.keys.is_empty() && !self.input.text.is_empty() {
            if self.input.text.chars().any(|c| c.is_whitespace()) {
                return 0;
            }
            return 1;
        }
        if self.input.text.is_empty()
            && !self.input.keys.is_empty()
            && self.input.keys.iter().all(|k| matches!(k, Key::Backspace | Key::Delete))
        {
            return 2;
        }
        0
    }

    fn record_undo(&mut self, wid: u64, before: String, before_caret: usize, kind: u8) {
        let now = self.input.time;
        let hist = self.state.edit_history.entry(wid).or_default();
        let coalesce = kind != 0
            && hist.last_kind == kind
            && !hist.undo.is_empty()
            && now >= hist.last_time
            && (now - hist.last_time) < 0.75;
        if !coalesce {
            hist.undo.push((before, before_caret));
            if hist.undo.len() > 64 {
                hist.undo.remove(0);
            }
        }
        hist.last_time = now;
        hist.last_kind = kind;
        hist.redo.clear();
    }

    // ---- text fields --------------------------------------------------------------------

    /// A one-line text field. Returns true when Enter is pressed.
    pub fn text_field(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
        crate::audit::record("text field", placeholder);
        use crate::textedit;
        let blocked = self.is_blocked(r);
        self.focus_stop(wid, r, true);
        let t = self.theme.clone();
        let focused = !blocked && self.state.focus == Some(wid);
        let hover = self.hover(r);
        if hover {
            self.set_cursor(Cursor::Text);
        }
        let inner = r.pad(10.0, 0.0, 10.0, 0.0);
        let (size, scale) = (13.0, self.canvas.scale);
        let mut sx = self.state.text_scroll.get(&wid).copied().unwrap_or((0.0, 0.0)).0;
        // Where each caret position is drawn: from the glyphs of the string as it is drawn.
        let place = |ui: &mut Ui, value: &str, scroll_x: f32| -> (String, Vec<f32>, f32) {
            let shown = ui.based(value).into_owned();
            let skip = shown.chars().count() - value.chars().count();
            let w = ui.text.width(&shown, size, Font::Regular, scale);
            let origin = if ui.state.rtl {
                if w <= inner.w { inner.right() - w } else { inner.x - scroll_x }
            } else {
                inner.x - scroll_x
            };
            let base = textedit::base_rtl(value, ui.state.rtl);
            let xs = textedit::caret_xs(ui.text, &shown, size, Font::Regular, scale, base);
            (shown, xs[skip.min(xs.len())..].iter().map(|x| x + origin).collect(), w)
        };
        let kept_from_prev_frame = self.state.focus_at_frame_start.is_none_or(|prev| prev == Some(wid));
        if self.input.pressed {
            if hover {
                let (_, xs, _) = place(self, value, sx);
                let at = textedit::index_at(&xs, self.input.mouse.0);
                self.state.focus = Some(wid);
                if self.input.double {
                    let (a, b) = textedit::word_bounds(value, at);
                    self.state.anchor.insert(wid, a);
                    self.state.caret.insert(wid, b);
                    self.state.word_drag = Some((wid, a, b));
                } else {
                    self.state.caret.insert(wid, at);
                    self.state.anchor.insert(wid, at);
                    self.state.word_drag = None;
                }
                self.state.active = Some(wid);
            } else if focused && kept_from_prev_frame {
                self.state.focus = None;
            }
        } else if self.state.active == Some(wid) {
            if blocked {
                self.state.active = None;
                if self.state.word_drag.is_some_and(|(w, _, _)| w == wid) {
                    self.state.word_drag = None;
                }
            } else if self.input.down {
                // Dragging selects (extending by whole words after a double-click).
                let (_, xs, _) = place(self, value, sx);
                let at = textedit::index_at(&xs, self.input.mouse.0);
                if let Some((w, a, b)) = self.state.word_drag {
                    if w == wid {
                        let (wa, wb) = textedit::word_bounds(value, at);
                        if at < a {
                            self.state.anchor.insert(wid, b);
                            self.state.caret.insert(wid, wa);
                        } else {
                            self.state.anchor.insert(wid, a);
                            self.state.caret.insert(wid, wb);
                        }
                    }
                } else {
                    self.state.caret.insert(wid, at);
                }
            } else {
                self.state.active = None;
                if self.state.word_drag.is_some_and(|(w, _, _)| w == wid) {
                    self.state.word_drag = None;
                }
            }
        }
        let mut submitted = false;
        if !blocked {
            if let Some(new_val) = self.take_set_value(wid) {
                if new_val != *value {
                    let before = value.clone();
                    let before_caret = self.state.caret.get(&wid).copied().unwrap_or(0);
                    *value = new_val;
                    self.record_undo(wid, before, before_caret, 0);
                }
                let n = value.chars().count();
                self.state.caret.insert(wid, n);
                self.state.anchor.remove(&wid);
            }
        }
        if !blocked && self.state.focus == Some(wid) {
            let has_edit_input = !self.input.text.is_empty()
                || !self.input.keys.is_empty()
                || !self.input.shortcuts.is_empty()
                || self.input.paste.is_some();
            if has_edit_input {
                let char_len = value.chars().count();
                let mut caret = self.state.caret.get(&wid).copied().unwrap_or(usize::MAX).min(char_len);
                let mut anchor = self.state.anchor.get(&wid).copied().map(|a| a.min(char_len));
                if !self.apply_undo_redo(wid, value, &mut caret, &mut anchor) {
                    let before = value.clone();
                    let before_caret = caret;
                    let kind = self.undo_kind();
                    let rtl = textedit::base_rtl(value, self.state.rtl);
                    let visual_xs = if !value.is_empty()
                        && !self.input.command
                        && !self.input.option
                        && self.input.keys.iter().any(|k| matches!(k, Key::Left | Key::Right))
                    {
                        let shown = self.based(value).into_owned();
                        let skip = shown.chars().count() - char_len;
                        let xs = textedit::caret_xs(self.text, &shown, size, Font::Regular, scale, rtl);
                        Some(xs[skip.min(xs.len())..].to_vec())
                    } else {
                        None
                    };
                    let (sent, copy) = textedit::edit_with_visual(
                        value,
                        &mut caret,
                        &mut anchor,
                        self.input,
                        false,
                        true,
                        rtl,
                        true,
                        visual_xs.as_deref(),
                    );
                    submitted = sent;
                    if *value != before {
                        self.record_undo(wid, before, before_caret, kind);
                    }
                    if copy.is_some() {
                        self.state.clipboard_out = copy;
                    }
                }
                self.state.caret.insert(wid, caret);
                match anchor {
                    Some(a) => self.state.anchor.insert(wid, a),
                    None => self.state.anchor.remove(&wid),
                };
            }
        }
        let focused = !blocked && self.state.focus == Some(wid);
        let char_len = value.chars().count();
        let caret_clamped = self.state.caret.get(&wid).copied().unwrap_or(0).min(char_len);
        let anchor_clamped = self.state.anchor.get(&wid).copied().map(|a| a.min(char_len));
        if !self.state.a11y_skip {
            let mut node = Node::new(wid, Role::TextField, placeholder, r);
            node.value = Some(value.clone());
            node.caret = Some(caret_clamped);
            node.selection = textedit::selection(caret_clamped, anchor_clamped);
            self.a11y_node(node);
        }
        self.canvas.fill_round_rect(r, 6.0, t.inset);
        if focused {
            self.canvas.stroke_round_rect(r, 6.0, 1.5, t.series);
        } else if t.high_contrast {
            self.canvas.stroke_round_rect(r, 6.0, 1.0, t.border);
        }
        // Compose IME preedit visually at the caret without mutating `value` until commit.
        let preedit = if focused {
            self.input.preedit.as_deref().filter(|p| !p.is_empty())
        } else {
            None
        };
        let (display_val, pre_range): (std::borrow::Cow<'_, str>, Option<(usize, usize)>) = if let Some(pre) = preedit {
            let byte_at = value.char_indices().nth(caret_clamped).map_or(value.len(), |(b, _)| b);
            let mut s = String::with_capacity(value.len() + pre.len());
            s.push_str(&value[..byte_at]);
            s.push_str(pre);
            s.push_str(&value[byte_at..]);
            let pre_chars = pre.chars().count();
            (std::borrow::Cow::Owned(s), Some((caret_clamped, caret_clamped + pre_chars)))
        } else {
            (std::borrow::Cow::Borrowed(value.as_str()), None)
        };
        let draw_caret = pre_range.map_or(caret_clamped, |(_, pe)| pe);
        let (shown, xs, total_w) = if display_val.is_empty() {
            (String::new(), vec![if self.state.rtl { inner.right() - 1.5 } else { inner.x }], 0.0)
        } else if focused {
            place(self, &display_val, sx)
        } else {
            (String::new(), Vec::new(), 0.0)
        };
        let mut caret_screen_x = if self.state.rtl { inner.right() - 1.5 } else { inner.x };
        if focused {
            let c_idx = draw_caret.min(xs.len().saturating_sub(1));
            let cx = xs.get(c_idx).copied().unwrap_or(inner.x);
            let max_sx = (total_w - inner.w + 4.0).max(0.0);
            let prev_sx = sx;
            let used_prev_sx = if self.state.rtl && total_w <= inner.w { 0.0 } else { prev_sx };
            if total_w <= inner.w {
                sx = 0.0;
            } else {
                if cx > inner.right() - 4.0 {
                    sx += cx - (inner.right() - 4.0);
                } else if cx < inner.x + 2.0 {
                    sx -= (inner.x + 2.0) - cx;
                }
                sx = sx.clamp(0.0, max_sx);
            }
            self.state.text_scroll.insert(wid, (sx, 0.0));
            caret_screen_x = (cx - (sx - used_prev_sx)).clamp(inner.x, (inner.right() - 1.5).max(inner.x));
            self.state.focus_rect = Some(Rect::new(caret_screen_x, r.y + 4.0, 2.0, (r.h - 8.0).max(12.0)));
            self.state.focus_is_text = true;
        } else {
            sx = 0.0;
            self.state.text_scroll.remove(&wid);
        }
        let draw_x = if self.state.rtl {
            if total_w <= inner.w { inner.right() - total_w } else { inner.x - sx }
        } else {
            inner.x - sx
        };
        self.canvas.push_clip(inner);
        if focused && !value.is_empty() && pre_range.is_none() {
            if let Some((a, b)) = textedit::selection(caret_clamped, anchor_clamped) {
                let skip = shown.chars().count() - char_len;
                let byte = |i: usize| shown.char_indices().nth(i + skip).map_or(shown.len(), |(k, _)| k);
                let pieces = self.text.span(&shown, byte(a)..byte(b), size, Font::Regular, scale).unwrap_or_default();
                for (x0, x1) in pieces {
                    self.canvas.fill_round_rect(Rect::new(draw_x + x0, r.y + 6.0, x1 - x0, r.h - 12.0), 3.0, t.series.with_alpha(0.25));
                }
            }
        }
        if display_val.is_empty() {
            self.label(inner, placeholder, size, Font::Regular, t.muted);
        } else if focused {
            let baseline = inner.y + inner.h / 2.0 + size * 0.36;
            self.text.draw(self.canvas, &shown, draw_x, baseline, size, Font::Regular, t.ink);
            if let Some((ps, pe)) = pre_range {
                let skip = shown.chars().count() - display_val.chars().count();
                let byte = |i: usize| shown.char_indices().nth(i + skip).map_or(shown.len(), |(k, _)| k);
                let pieces = self.text.span(&shown, byte(ps)..byte(pe), size, Font::Regular, scale).unwrap_or_default();
                for (x0, x1) in pieces {
                    self.canvas.fill_rect(Rect::new(draw_x + x0, baseline + 2.0, (x1 - x0).max(2.0), 1.5), t.series);
                }
            }
        } else if (value.starts_with('/') || value.starts_with('~') || value.get(1..3) == Some(":\\")) && self.text_width(value, size, Font::Regular) > inner.w {
            // A long path is known by its end: keep the file's name, cut the front.
            let tail = self.path_tail(value, inner.w, size);
            self.label(inner, &tail, size, Font::Regular, t.ink);
            if hover {
                self.tooltip(r, value.clone());
            }
        } else {
            self.label(inner, value, size, Font::Regular, t.ink);
        }
        if focused && blink(self.input.time) {
            self.canvas.fill_rect(Rect::new(caret_screen_x, r.y + 7.0, 1.5, r.h - 14.0), t.series);
        }
        self.canvas.pop_clip();
        if focused {
            self.wake_in(next_blink_delay(self.input.time));
        }
        submitted
    }
    /// The end of a path that fits in `w`, after an ellipsis; whole folder names where possible.
    fn path_tail(&mut self, path: &str, w: f32, size: f32) -> String {
        let cuts: Vec<usize> = path.char_indices().filter(|(i, c)| *i > 0 && (*c == '/' || *c == '\\')).map(|(i, _)| i).collect();
        for i in cuts {
            let s = format!("…{}", &path[i..]);
            if self.text_width(&s, size, Font::Regular) <= w {
                return s;
            }
        }
        // Even the last name is too long: drop letters from its front.
        let mut from = path.rfind(['/', '\\']).map_or(0, |i| i + 1);
        while let Some(c) = path[from..].chars().next() {
            let s = format!("…{}", &path[from..]);
            if self.text_width(&s, size, Font::Regular) <= w {
                return s;
            }
            from += c.len_utf8();
        }
        String::new()
    }

    /// A one-line field whose text shows as dots (passwords, API keys). Returns true on Enter.
    pub fn secret_field(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
        crate::audit::record("secret field", placeholder);
        use crate::textedit;
        let blocked = self.is_blocked(r);
        self.focus_stop(wid, r, true);
        let t = self.theme.clone();
        let focused = !blocked && self.state.focus == Some(wid);
        self.canvas.fill_round_rect(r, 6.0, t.inset);
        if focused {
            self.canvas.stroke_round_rect(r, 6.0, 1.5, t.series);
        } else if t.high_contrast {
            self.canvas.stroke_round_rect(r, 6.0, 1.0, t.border);
        }
        let hover = self.hover(r);
        if hover {
            self.set_cursor(Cursor::Text);
        }
        let inner = r.pad(10.0, 0.0, 10.0, 0.0);
        let (size, scale) = (13.0, self.canvas.scale);
        let dot_w = self.text.width("•", size, Font::Regular, scale).max(4.0);
        let mut sx = self.state.text_scroll.get(&wid).copied().unwrap_or((0.0, 0.0)).0;
        let idx_at = |mx: f32, n: usize, scroll_x: f32| -> usize {
            (((mx - (inner.x - scroll_x)) / dot_w).round().max(0.0) as usize).min(n)
        };
        let kept_from_prev_frame = self.state.focus_at_frame_start.is_none_or(|prev| prev == Some(wid));
        if self.input.pressed {
            if hover {
                let n = value.chars().count();
                let at = idx_at(self.input.mouse.0, n, sx);
                self.state.focus = Some(wid);
                if self.input.double {
                    self.state.anchor.insert(wid, 0);
                    self.state.caret.insert(wid, n);
                    self.state.active = None;
                } else {
                    self.state.caret.insert(wid, at);
                    self.state.anchor.insert(wid, at);
                    self.state.active = Some(wid);
                }
            } else if focused && kept_from_prev_frame {
                self.state.focus = None;
            }
        } else if self.state.active == Some(wid) {
            if blocked || !self.input.down {
                self.state.active = None;
            } else {
                let n = value.chars().count();
                self.state.caret.insert(wid, idx_at(self.input.mouse.0, n, sx));
            }
        }
        if !blocked {
            if let Some(new_val) = self.take_set_value(wid) {
                *value = new_val;
                let n = value.chars().count();
                self.state.caret.insert(wid, n);
                self.state.anchor.remove(&wid);
            }
        }
        let mut submitted = false;
        if !blocked && self.state.focus == Some(wid) {
            let has_edit_input = !self.input.text.is_empty()
                || !self.input.keys.is_empty()
                || !self.input.shortcuts.is_empty()
                || self.input.paste.is_some();
            if has_edit_input {
                let n = value.chars().count();
                let mut caret = self.state.caret.get(&wid).copied().unwrap_or(usize::MAX).min(n);
                let mut anchor = self.state.anchor.get(&wid).copied().map(|a| a.min(n));
                let (sent, _) = textedit::edit_mode(value, &mut caret, &mut anchor, self.input, false, true, false, false);
                submitted = sent;
                self.state.caret.insert(wid, caret);
                match anchor {
                    Some(a) => self.state.anchor.insert(wid, a),
                    None => self.state.anchor.remove(&wid),
                };
            }
            self.wake_in(next_blink_delay(self.input.time));
            self.state.focus_is_text = true;
        }
        let focused = !blocked && self.state.focus == Some(wid);
        let n = value.chars().count();
        let caret = self.state.caret.get(&wid).copied().unwrap_or(0).min(n);
        let anchor = self.state.anchor.get(&wid).copied().map(|a| a.min(n));
        if !self.state.a11y_skip {
            // The value is never exposed (only that something is typed).
            let mut node = Node::new(wid, Role::SecureTextField, placeholder, r);
            node.value = Some("•".repeat(n.min(64)));
            node.caret = Some(caret);
            node.selection = textedit::selection(caret, anchor);
            self.a11y_node(node);
        }
        let total_w = n as f32 * dot_w;
        if focused {
            let cx = inner.x - sx + caret as f32 * dot_w;
            let max_sx = (total_w - inner.w + 4.0).max(0.0);
            if total_w <= inner.w {
                sx = 0.0;
            } else {
                if cx > inner.right() - 4.0 {
                    sx += cx - (inner.right() - 4.0);
                } else if cx < inner.x + 2.0 {
                    sx -= (inner.x + 2.0) - cx;
                }
                sx = sx.clamp(0.0, max_sx);
            }
            self.state.text_scroll.insert(wid, (sx, 0.0));
        } else {
            sx = 0.0;
            self.state.text_scroll.remove(&wid);
        }
        self.canvas.push_clip(inner);
        if focused && n > 0 {
            if let Some((a, b)) = textedit::selection(caret, anchor) {
                let x0 = inner.x - sx + a as f32 * dot_w;
                let x1 = inner.x - sx + b as f32 * dot_w;
                self.canvas.fill_round_rect(Rect::new(x0, r.y + 6.0, (x1 - x0).max(0.0), r.h - 12.0), 3.0, t.series.with_alpha(0.25));
            }
        }
        if value.is_empty() {
            self.label(inner, placeholder, size, Font::Regular, t.muted);
        } else {
            let dots: String = "•".repeat(n.min(512));
            let baseline = inner.y + inner.h / 2.0 + size * 0.36;
            self.text.draw(self.canvas, &dots, inner.x - sx, baseline, size, Font::Regular, t.ink);
        }
        if focused && blink(self.input.time) {
            let x = (inner.x - sx + caret as f32 * dot_w).clamp(inner.x, (inner.right() - 1.5).max(inner.x));
            self.canvas.fill_rect(Rect::new(x, r.y + 7.0, 1.5, r.h - 14.0), t.series);
        }
        self.canvas.pop_clip();
        submitted
    }

    /// A multi-line text editor: Enter inserts a new line; Command-Enter returns true.
    pub fn text_area(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
        self.text_area_inner(wid, r, value, placeholder, false, None)
    }

    /// An editor for program text: line numbers, coloured words, marked lines, Enter keeps the
    /// indentation (and goes one step in after a colon), Tab writes four spaces. Code reads from
    /// the left in every language. Command-Enter returns true.
    pub fn code_area(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str, code: &Code) -> bool {
        let rtl = std::mem::replace(&mut self.state.rtl, false);
        let sent = self.text_area_inner(wid, r, value, placeholder, false, Some(code));
        self.state.rtl = rtl;
        sent
    }

    /// A multi-line chat composer: Enter returns true (sends); Shift-Enter inserts a new line.
    pub fn chat_input(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
        self.text_area_inner(wid, r, value, placeholder, true, None)
    }

    fn text_area_inner(&mut self, wid: u64, r: Rect, value: &mut String, placeholder: &str, enter_submits: bool, code: Option<&Code>) -> bool {
        crate::audit::record("text area", placeholder);
        use crate::textedit;
        let blocked = self.is_blocked(r);
        self.focus_stop(wid, r, true);
        let t = self.theme.clone();
        let focused = !blocked && self.state.focus == Some(wid);
        let hover = self.hover(r);
        if hover {
            self.set_cursor(Cursor::Text);
        }
        let font = if code.is_some() { Font::Mono } else { Font::Regular };
        let inner = r.pad(if code.is_some() { 46.0 } else { 10.0 }, 8.0, 10.0, 8.0);
        let (size, lh, scale) = (13.0f32, 19.5f32, self.canvas.scale);
        let mut sy = self.state.text_scroll.get(&wid).copied().unwrap_or((0.0, 0.0)).1;
        // Map each wrapped visual line to its exact contiguous character range `(start, end)` in `value`,
        // using the cached `wrap_preserving_shared` so idle frames never re-wrap paragraphs.
        let layout_lines = |ui: &mut Ui, val: &str| -> Vec<(String, usize, usize)> {
            let mut out = Vec::new();
            let mut base = 0usize;
            for para in val.split('\n') {
                let pc_len = para.chars().count();
                if para.is_empty() {
                    out.push((String::new(), base, base));
                } else {
                    let wrapped = ui.text.wrap_preserving_shared(para, inner.w, size, font, scale);
                    let mut pos = 0usize;
                    for wline in wrapped.iter() {
                        let lc_len = wline.chars().count();
                        let start = base + pos;
                        let end = base + (pos + lc_len).min(pc_len);
                        pos = (pos + lc_len).min(pc_len);
                        out.push((wline.clone(), start, end));
                    }
                }
                base += pc_len + 1;
            }
            if out.is_empty() {
                out.push((String::new(), 0, 0));
            }
            out
        };
        let click_index = |ui: &mut Ui, lines: &[(String, usize, usize)], scroll_y: f32, mx: f32, my: f32| -> usize {
            let li = (((my - inner.y + scroll_y) / lh).floor().max(0.0) as usize).min(lines.len().saturating_sub(1));
            let (line, start, end) = &lines[li];
            if line.is_empty() {
                return *start;
            }
            let shown = ui.based(line).into_owned();
            let skip = shown.chars().count() - line.chars().count();
            let w = ui.text.width(&shown, size, font, scale);
            let origin = if ui.state.rtl { inner.right() - w } else { inner.x };
            let xs = textedit::caret_xs(ui.text, &shown, size, font, scale, textedit::base_rtl(line, ui.state.rtl));
            let local_xs: Vec<f32> = xs[skip.min(xs.len())..].iter().map(|x| x + origin).collect();
            let col = textedit::index_at(&local_xs, mx);
            (*start + col).min(*end)
        };
        if hover && self.input.scroll.1 != 0.0 && !self.state.scroll_consumed {
            let lines_now = layout_lines(self, value);
            let total_h = lines_now.len() as f32 * lh;
            if total_h > inner.h {
                sy = (sy - self.input.scroll.1).clamp(0.0, (total_h - inner.h).max(0.0));
                self.state.scroll_consumed = true;
            }
        }
        let kept_from_prev_frame = self.state.focus_at_frame_start.is_none_or(|prev| prev == Some(wid));
        if self.input.pressed {
            if hover {
                let lines_now = layout_lines(self, value);
                let at = click_index(self, &lines_now, sy, self.input.mouse.0, self.input.mouse.1);
                self.state.focus = Some(wid);
                self.state.caret_goal_x.remove(&wid);
                if self.input.double {
                    let (a, b) = textedit::word_bounds(value, at);
                    self.state.anchor.insert(wid, a);
                    self.state.caret.insert(wid, b);
                    self.state.word_drag = Some((wid, a, b));
                } else {
                    self.state.caret.insert(wid, at);
                    self.state.anchor.insert(wid, at);
                    self.state.word_drag = None;
                }
                self.state.active = Some(wid);
            } else if focused && kept_from_prev_frame {
                self.state.focus = None;
            }
        } else if self.state.active == Some(wid) {
            if blocked {
                self.state.active = None;
                if self.state.word_drag.is_some_and(|(w, _, _)| w == wid) {
                    self.state.word_drag = None;
                }
            } else if self.input.down {
                let lines_now = layout_lines(self, value);
                let at = click_index(self, &lines_now, sy, self.input.mouse.0, self.input.mouse.1);
                if let Some((w, a, b)) = self.state.word_drag {
                    if w == wid {
                        let (wa, wb) = textedit::word_bounds(value, at);
                        if at < a {
                            self.state.anchor.insert(wid, b);
                            self.state.caret.insert(wid, wa);
                        } else {
                            self.state.anchor.insert(wid, a);
                            self.state.caret.insert(wid, wb);
                        }
                    }
                } else {
                    self.state.caret.insert(wid, at);
                }
            } else {
                self.state.active = None;
                if self.state.word_drag.is_some_and(|(w, _, _)| w == wid) {
                    self.state.word_drag = None;
                }
            }
        }
        // Tab writes spaces in code (Shift-Tab still leaves the field).
        if code.is_some() && focused && self.input.key(Key::Tab) && !self.input.shift && !self.input.command && !self.input.option {
            self.state.tab_claimed = true;
        }
        let mut submitted = false;
        let mut edited = false;
        if !blocked {
            if let Some(new_val) = self.take_set_value(wid) {
                if new_val != *value {
                    let before = value.clone();
                    let before_caret = self.state.caret.get(&wid).copied().unwrap_or(0);
                    *value = new_val;
                    self.record_undo(wid, before, before_caret, 0);
                    edited = true;
                }
                let n = value.chars().count();
                self.state.caret.insert(wid, n);
                self.state.anchor.remove(&wid);
                self.state.caret_goal_x.remove(&wid);
            }
        }
        if !blocked && self.state.focus == Some(wid) {
            let has_edit_input = !self.input.text.is_empty()
                || !self.input.keys.is_empty()
                || !self.input.shortcuts.is_empty()
                || self.input.paste.is_some();
            if has_edit_input {
                let char_len = value.chars().count();
                let mut caret = self.state.caret.get(&wid).copied().unwrap_or(char_len).min(char_len);
                let prev_caret = caret;
                let mut anchor = self.state.anchor.get(&wid).copied().map(|a| a.min(char_len));
                let before = value.clone();
                if self.apply_undo_redo(wid, value, &mut caret, &mut anchor) {
                    edited = *value != before || caret != prev_caret;
                    self.state.caret_goal_x.remove(&wid);
                } else {
                    // Visual-line Up/Down preserves horizontal pixel `x` across wrapped lines.
                    let has_visual_ud = !self.input.command && self.input.keys.iter().any(|k| matches!(k, Key::Up | Key::Down));
                    let has_non_ud = !self.input.text.is_empty()
                        || self.input.paste.is_some()
                        || !self.input.shortcuts.is_empty()
                        || self.input.keys.iter().any(|k| !matches!(k, Key::Up | Key::Down));
                    if has_visual_ud {
                        let cur_lines = layout_lines(self, value);
                        let base_rtl = textedit::base_rtl(value, self.state.rtl);
                        let mut goal_x = self.state.caret_goal_x.get(&wid).copied();
                        for k in &self.input.keys {
                            if matches!(k, Key::Up | Key::Down) {
                                if self.input.shift {
                                    anchor.get_or_insert(caret);
                                } else {
                                    anchor = None;
                                }
                                let (nc, nx) = textedit::move_visual_line_x(
                                    self.text,
                                    &cur_lines,
                                    caret,
                                    goal_x,
                                    *k == Key::Up,
                                    size,
                                    font,
                                    scale,
                                    base_rtl,
                                );
                                caret = nc;
                                goal_x = Some(nx);
                            }
                        }
                        if let Some(gx) = goal_x {
                            self.state.caret_goal_x.insert(wid, gx);
                        }
                    }
                    if has_non_ud {
                        self.state.caret_goal_x.remove(&wid);
                        let kind = self.undo_kind();
                        let rtl = textedit::base_rtl(value, self.state.rtl);
                        let (sent, copy) = if has_visual_ud {
                            let mut filtered = self.input.clone();
                            filtered.keys.retain(|k| !matches!(k, Key::Up | Key::Down));
                            textedit::edit_mode(value, &mut caret, &mut anchor, &filtered, true, enter_submits, rtl, true)
                        } else {
                            textedit::edit_mode(value, &mut caret, &mut anchor, self.input, true, enter_submits, rtl, true)
                        };
                        submitted = sent;
                        if code.is_some() && !self.input.command && self.input.paste.is_none() {
                            textedit::code_keys(self.input, &before, prev_caret, value, &mut caret, &mut anchor);
                        }
                        if *value != before {
                            self.record_undo(wid, before.clone(), prev_caret, kind);
                        }
                        if copy.is_some() {
                            self.state.clipboard_out = copy;
                        }
                    }
                    edited = *value != before || caret != prev_caret;
                }
                self.state.caret.insert(wid, caret);
                match anchor {
                    Some(a) => self.state.anchor.insert(wid, a),
                    None => self.state.anchor.remove(&wid),
                };
            }
            self.wake_in(next_blink_delay(self.input.time));
            self.state.focus_is_text = true;
        }
        let focused = !blocked && self.state.focus == Some(wid);
        let char_len = value.chars().count();
        let caret = self.state.caret.get(&wid).copied().unwrap_or(char_len).min(char_len);
        let anchor_clamped = self.state.anchor.get(&wid).copied().map(|a| a.min(char_len));
        if !self.state.a11y_skip {
            let mut node = Node::new(wid, Role::TextArea, placeholder, r);
            node.value = Some(value.clone());
            node.caret = Some(caret);
            node.selection = textedit::selection(caret, anchor_clamped);
            self.a11y_node(node);
        }
        self.canvas.fill_round_rect(r, 6.0, t.inset);
        if focused {
            self.canvas.stroke_round_rect(r, 6.0, 1.5, t.series);
        } else if t.high_contrast {
            self.canvas.stroke_round_rect(r, 6.0, 1.0, t.border);
        }
        // Compose IME preedit visually at caret without mutating `value`.
        let preedit = if focused {
            self.input.preedit.as_deref().filter(|p| !p.is_empty())
        } else {
            None
        };
        let (display_val, pre_range): (std::borrow::Cow<'_, str>, Option<(usize, usize)>) = if let Some(pre) = preedit {
            let byte_at = value.char_indices().nth(caret).map_or(value.len(), |(b, _)| b);
            let mut s = String::with_capacity(value.len() + pre.len());
            s.push_str(&value[..byte_at]);
            s.push_str(pre);
            s.push_str(&value[byte_at..]);
            let pre_chars = pre.chars().count();
            (std::borrow::Cow::Owned(s), Some((caret, caret + pre_chars)))
        } else {
            (std::borrow::Cow::Borrowed(value.as_str()), None)
        };
        let draw_caret = pre_range.map_or(caret, |(_, pe)| pe);
        let lines = layout_lines(self, &display_val);
        let total_h = lines.len() as f32 * lh;
        if self.state.scroll_depth > 0 && total_h > inner.h {
            let vis = r.intersect(&self.canvas.clip_rect());
            if vis.w > 0.0 && vis.h > 0.0 {
                self.state.scroll_children.push(vis);
            }
        }
        let max_sy = (total_h - inner.h).max(0.0);
        let caret_line = textedit::visual_line_of(&lines, draw_caret);
        if focused && (edited || pre_range.is_some()) {
            let cy = caret_line as f32 * lh;
            if cy + lh > sy + inner.h {
                sy = (cy + lh - inner.h).max(0.0);
            } else if cy < sy {
                sy = cy;
            }
        }
        sy = sy.clamp(0.0, max_sy);
        self.state.text_scroll.insert(wid, (0.0, sy));
        if let Some(code) = code {
            self.canvas.push_clip(Rect::new(r.x, inner.y, r.w, inner.h));
            let mut n = 0;
            for (li, (_, start, _)) in lines.iter().enumerate() {
                let y = inner.y + li as f32 * lh - sy;
                // A wrapped line has one number.
                if li > 0 && lines[li - 1].2 == *start {
                    continue;
                }
                n += 1;
                if y + lh < inner.y || y > inner.bottom() {
                    continue;
                }
                let mark = code.marks.iter().find(|m| m.0 == n);
                if let Some((_, c)) = mark {
                    self.canvas.fill_rect(Rect::new(r.x + 2.0, y, r.w - 4.0, lh), c.with_alpha(0.16));
                    self.canvas.fill_rect(Rect::new(r.x + 2.0, y, 3.0, lh), *c);
                }
                self.label_right(Rect::new(r.x + 4.0, y, 32.0, lh), &n.to_string(), 11.0, Font::Mono, mark.map_or(t.muted, |m| m.1));
            }
            self.canvas.pop_clip();
        }
        self.canvas.push_clip(inner);
        if focused && !value.is_empty() && pre_range.is_none() {
            if let Some((a, b)) = textedit::selection(caret, anchor_clamped) {
                for (li, (line, start, end)) in lines.iter().enumerate() {
                    let y = inner.y + li as f32 * lh - sy;
                    if y + lh < inner.y || y > inner.bottom() {
                        continue;
                    }
                    let (s0, s1) = (a.max(*start), b.min(*end));
                    if s0 < s1 {
                        let shown = self.based(line).into_owned();
                        let skip = shown.chars().count() - line.chars().count();
                        let byte = |i: usize| shown.char_indices().nth(i + skip).map_or(shown.len(), |(k, _)| k);
                        let w = self.text.width(&shown, size, font, scale);
                        let x = if self.state.rtl { inner.right() - w } else { inner.x };
                        for (x0, x1) in self.text.span(&shown, byte(s0 - *start)..byte(s1 - *start), size, font, scale).unwrap_or_default() {
                            self.canvas.fill_round_rect(Rect::new(x + x0, y + 1.0, x1 - x0, 18.0), 3.0, t.series.with_alpha(0.25));
                        }
                    } else if a < b && a <= *start && b > *end && line.is_empty() {
                        let x = if self.state.rtl { inner.right() - 4.0 } else { inner.x };
                        self.canvas.fill_round_rect(Rect::new(x, y + 1.0, 4.0, 18.0), 2.0, t.series.with_alpha(0.25));
                    }
                }
            }
        }
        if display_val.is_empty() {
            self.paragraph(inner, placeholder, size, font, t.muted);
        } else {
            for (li, (line, start, end)) in lines.iter().enumerate() {
                let y = inner.y + li as f32 * lh - sy;
                if y + lh < inner.y || y > inner.bottom() {
                    continue;
                }
                if !line.is_empty() {
                    let shown = self.based(line).into_owned();
                    let w = self.text.width(&shown, size, font, scale);
                    let x = if self.state.rtl { inner.right() - w } else { inner.x };
                    let baseline = y + size * 1.1;
                    match code {
                        // Letters that join or run from the right are drawn in one piece.
                        Some(code) if shown.is_ascii() => {
                            let mut x = x;
                            // A wrapped line takes its colours from the whole line it is part of.
                            let first = (0..=li).rev().find(|&i| i == 0 || lines[i - 1].2 != lines[i].1).unwrap_or(li);
                            let last = (li..lines.len()).find(|&i| lines.get(i + 1).is_none_or(|n| n.1 != lines[i].2)).unwrap_or(li);
                            let whole: String = lines[first..=last].iter().map(|l| l.0.as_str()).collect();
                            let from = *start - lines[first].1;
                            let to = from + shown.chars().count();
                            let mut at = 0;
                            for (c, piece) in (code.colours)(&whole) {
                                let part: String = piece.chars().enumerate().filter(|(i, _)| (from..to).contains(&(at + i))).map(|x| x.1).collect();
                                at += piece.chars().count();
                                if part.is_empty() {
                                    continue;
                                }
                                self.text.draw(self.canvas, &part, x, baseline, size, font, c);
                                x += self.text.width(&part, size, font, scale);
                            }
                        }
                        _ => {
                            self.text.draw(self.canvas, &shown, x, baseline, size, font, t.ink);
                        }
                    }
                    if let Some((ps, pe)) = pre_range {
                        let (s0, s1) = (ps.max(*start), pe.min(*end));
                        if s0 < s1 {
                            let skip = shown.chars().count() - line.chars().count();
                            let byte = |i: usize| shown.char_indices().nth(i + skip).map_or(shown.len(), |(k, _)| k);
                            for (x0, x1) in self.text.span(&shown, byte(s0 - *start)..byte(s1 - *start), size, font, scale).unwrap_or_default() {
                                self.canvas.fill_rect(Rect::new(x + x0, baseline + 2.0, (x1 - x0).max(2.0), 1.5), t.series);
                            }
                        }
                    }
                }
            }
        }
        if focused {
            let (line, start, _) = &lines[caret_line];
            let col = draw_caret.saturating_sub(*start).min(line.chars().count());
            let shown = self.based(line).into_owned();
            let skip = shown.chars().count() - line.chars().count();
            let w = self.text.width(&shown, size, font, scale);
            let origin = if self.state.rtl { inner.right() - w } else { inner.x };
            let xs = textedit::caret_xs(self.text, &shown, size, font, scale, textedit::base_rtl(line, self.state.rtl));
            let x = (origin + xs.get(col + skip).copied().unwrap_or(0.0)).clamp(inner.x, (inner.right() - 1.5).max(inner.x));
            let y = inner.y + caret_line as f32 * lh - sy;
            self.state.focus_rect = Some(Rect::new(x, y, 2.0, lh));
            if blink(self.input.time) {
                self.canvas.fill_rect(Rect::new(x, y + 2.0, 1.5, 16.0), t.series);
            }
        }
        self.canvas.pop_clip();
        if total_h > inner.h && inner.h > 8.0 {
            let max_b = (inner.h - 4.0).max(4.0);
            let bar_h = (inner.h * inner.h / total_h).clamp(16.0f32.min(max_b), max_b);
            let by = inner.y + (inner.h - bar_h) * (sy / max_sy.max(1.0));
            let bx = if self.state.rtl { r.x + 2.0 } else { r.right() - 5.0 };
            self.canvas.fill_round_rect(Rect::new(bx, by, 3.0, bar_h), 1.5, t.ink.with_alpha(if hover { 0.25 } else { 0.12 }));
        }
        submitted
    }

    // ---- scrolling ----------------------------------------------------------------------

    /// A vertically scrolling area. `content` draws at the scrolled offset and returns its height.
    pub fn scroll<F: FnOnce(&mut Ui, Rect) -> f32>(&mut self, wid: u64, r: Rect, content: F) {
        let (sx, mut sy) = self.state.scroll.get(&wid).copied().unwrap_or((0.0, 0.0));
        let want_bottom = sy >= f32::MAX / 8.0;
        let height_key = wid ^ 0xABCD;
        let last_height = self.state.floats.get(&height_key).copied().unwrap_or(0.0);
        if want_bottom {
            sy = (last_height - r.h).max(0.0);
        }
        // Detect external/programmatic writes to `state.scroll` so stale discrete inertia stays in sync.
        let programmatic = match self.state.scroll_committed.get(&wid).copied() {
            Some((_, cy)) => (sy - cy).abs() > 1e-4,
            None => true,
        };
        let mut ty = if want_bottom || programmatic {
            sy
        } else {
            self.state.scroll_target.get(&wid).copied().map_or(sy, |(_, y)| y)
        };
        let orig_sy = sy;
        let orig_ty = ty;

        let dt = self.dt();
        let (_, dy) = self.input.scroll;
        let has_wheel = dy != 0.0;
        let blocked = self.is_blocked(r);
        let hovered = self.hover(r);
        let vis_r = r.intersect(&self.canvas.clip_rect());
        let (mx, my) = self.input.mouse;
        let blocked_by_child = self
            .state
            .prev_scroll_children
            .iter()
            .any(|c| c.contains(mx, my) && (c.w < vis_r.w - 0.5 || c.h < vis_r.h - 0.5));
        let ease_axis = |cur: f32, target: f32, alpha: f32| -> f32 {
            let next = cur + (target - cur) * alpha;
            if (target - next).abs() < 0.25 { target } else { next }
        };

        let mut pre_applied = false;
        let mut wheel_used = false;
        let mut bar_dragging = false;
        let last_max_sy = (last_height - r.h).max(0.0);
        let reduced = self.state.reduced_motion;
        if !want_bottom && last_height > r.h && r.h > 8.0 {
            let max_b = (r.h - 4.0).max(4.0);
            let bar_h = (r.h * r.h / last_height).clamp(16.0f32.min(max_b), max_b);
            let bar_y = r.y + (r.h - bar_h) * (sy / last_max_sy.max(1.0));
            let track = Rect::new(if self.state.rtl { r.x } else { r.right() - 10.0 }, r.y, 10.0, r.h);
            if self.input.pressed && self.hover(track) {
                let grab = if my >= bar_y && my <= bar_y + bar_h { my - bar_y } else { bar_h * 0.5 };
                self.state.scroll_drag = Some((wid, grab));
            }
            if let Some((dw, grab)) = self.state.scroll_drag {
                if dw == wid {
                    if blocked || !self.input.down {
                        self.state.scroll_drag = None;
                    } else {
                        let travel = (r.h - bar_h).max(1.0);
                        let frac = ((my - grab - r.y) / travel).clamp(0.0, 1.0);
                        sy = frac * last_max_sy;
                        ty = sy;
                        bar_dragging = true;
                        self.state.cursor = Some(Cursor::Hand);
                    }
                }
            }
        }
        if !want_bottom && !bar_dragging && last_height > r.h {
            if hovered && !self.state.scroll_consumed && has_wheel && !blocked_by_child {
                pre_applied = true;
                wheel_used = true;
                if self.input.scroll_precise || dt == 0.0 || reduced {
                    sy = (sy - dy).clamp(0.0, last_max_sy);
                    ty = sy;
                } else {
                    ty = (ty - dy).clamp(0.0, last_max_sy);
                }
            }
            if dt == 0.0 || reduced {
                sy = ty.clamp(0.0, last_max_sy);
                ty = sy;
            } else if !self.input.scroll_precise || !wheel_used {
                let alpha = 1.0 - (-20.0 * dt).exp();
                sy = ease_axis(sy, ty, alpha);
            }
        }

        let sy_drawn = sy;
        let focusables_before = self.state.focusables.len();
        let fields_before = self.state.fields.len();
        self.state.scroll_depth += 1;
        self.canvas.push_clip(r);
        let h = content(self, Rect::new(r.x, r.y - sy_drawn, r.w, r.h));
        self.canvas.pop_clip();
        self.state.scroll_depth = self.state.scroll_depth.saturating_sub(1);

        if self.state.scroll_depth > 0 && h > r.h && vis_r.w > 0.0 && vis_r.h > 0.0 {
            self.state.scroll_children.push(vis_r);
        }

        let max_sy = (h - r.h).max(0.0);
        let child_consumed = self.state.scroll_consumed;
        if pre_applied {
            if child_consumed {
                // A child scrollable region took this wheel event; roll back our speculative pre-apply.
                sy = orig_sy;
                ty = orig_ty;
                if dt == 0.0 || reduced {
                    sy = ty;
                } else {
                    let alpha = 1.0 - (-20.0 * dt).exp();
                    sy = ease_axis(sy, ty, alpha);
                }
            } else if h > r.h {
                self.state.scroll_consumed = true;
            }
        } else if !want_bottom && !bar_dragging && hovered && !child_consumed && has_wheel && h > r.h {
            // First frame (`last_height == 0.0`) or `blocked_by_child` fallback where no child consumed it.
            self.state.scroll_consumed = true;
            if self.input.scroll_precise || dt == 0.0 || reduced {
                sy = (sy - dy).clamp(0.0, max_sy);
                ty = sy;
            } else {
                ty = (ty - dy).clamp(0.0, max_sy);
                let alpha = 1.0 - (-20.0 * dt).exp();
                sy = ease_axis(sy, ty, alpha);
            }
        }

        // Keyboard PageUp/PageDown and scroll-focused-widget-into-view.
        let focused_in_scroll = self.state.focus.is_some_and(|f| self.state.focusables[focusables_before..].contains(&f));
        let text_focused_in_scroll = self.state.focus.is_some_and(|f| self.state.fields[fields_before..].contains(&f));
        if h > r.h && self.state.focus_just_moved && focused_in_scroll {
            if let Some(fr) = self.state.focus_rect {
                let pad = 4.0f32.min(r.h * 0.1);
                if fr.bottom() > r.bottom() - pad {
                    sy = (sy_drawn + fr.bottom() - (r.bottom() - pad)).clamp(0.0, max_sy);
                    ty = sy;
                } else if fr.y < r.y + pad {
                    sy = (sy_drawn - ((r.y + pad) - fr.y)).clamp(0.0, max_sy);
                    ty = sy;
                }
            }
        }
        let kb_scroll_target = (focused_in_scroll && !text_focused_in_scroll)
            || (hovered && !blocked_by_child && self.state.focus.is_none());
        if !want_bottom && !bar_dragging && h > r.h && self.state.popup.is_none() && !blocked && kb_scroll_target {
            let page = (r.h - 24.0).max(r.h * 0.5);
            if self.input.key(Key::PageDown) {
                ty = (ty + page).clamp(0.0, max_sy);
                if dt == 0.0 || reduced {
                    sy = ty;
                }
            } else if self.input.key(Key::PageUp) {
                ty = (ty - page).clamp(0.0, max_sy);
                if dt == 0.0 || reduced {
                    sy = ty;
                }
            }
        }

        self.state.floats.insert(height_key, h);
        if want_bottom {
            sy = max_sy;
            ty = max_sy;
        } else {
            sy = sy.clamp(0.0, max_sy);
            ty = ty.clamp(0.0, max_sy);
        }

        let drawn_mismatch = (sy - sy_drawn).abs() > 1e-4 || (want_bottom && (h - last_height).abs() > 1e-4);
        let settling = dt > 0.0 && !reduced && (ty - sy).abs() >= 0.25;
        if drawn_mismatch || settling {
            self.state.animating = true;
        }
        self.state.scroll.insert(wid, (sx, sy));
        self.state.scroll_target.insert(wid, (sx, ty));
        self.state.scroll_committed.insert(wid, (sx, sy));
        if h > r.h && r.h > 8.0 {
            let t = self.theme.clone();
            let max_b = (r.h - 4.0).max(4.0);
            let bar_h = (r.h * r.h / h).clamp(16.0f32.min(max_b), max_b);
            let y = r.y + (r.h - bar_h) * (sy / max_sy.max(1.0));
            let bx = if self.state.rtl { r.x + 1.5 } else { r.right() - 6.5 };
            let track = Rect::new(if self.state.rtl { r.x } else { r.right() - 10.0 }, r.y, 10.0, r.h);
            let over_track = self.hover(track);
            if over_track {
                self.state.cursor = Some(Cursor::Hand);
            }
            let alpha = if bar_dragging { 0.45 } else if over_track { 0.35 } else if hovered { 0.25 } else { 0.12 };
            let bar = Rect::new(bx, y + 2.0, 5.0, (bar_h - 4.0).max(4.0));
            self.canvas.fill_round_rect(bar, 3.0, t.ink.with_alpha(alpha));
        }
    }

    pub fn scroll_to_top(&mut self, wid: u64) {
        self.state.scroll.insert(wid, (0.0, 0.0));
        self.state.scroll_target.insert(wid, (0.0, 0.0));
    }

    pub fn scroll_to_bottom(&mut self, wid: u64) {
        self.state.scroll.insert(wid, (0.0, f32::MAX / 4.0));
        self.state.scroll_target.insert(wid, (0.0, f32::MAX / 4.0));
    }

    // ---- small things -------------------------------------------------------------------

    pub fn progress(&mut self, r: Rect, k: f32) {
        let t = self.theme.clone();
        self.canvas.fill_round_rect(r, 4.0, t.grid);
        self.canvas.fill_round_rect(Rect::new(r.x, r.y, r.w * k.clamp(0.0, 1.0), r.h), 4.0, t.series);
    }

    /// A spinning arc, for work in progress.
    pub fn spinner(&mut self, x: f32, y: f32, radius: f32) {
        let t = self.theme.clone();
        let phase = if self.state.reduced_motion { 0.0 } else { (self.input.time * 4.0) as f32 };
        for i in 0..8 {
            let a = phase + i as f32 * std::f32::consts::TAU / 8.0;
            let alpha = (i as f32 + 1.0) / 8.0;
            self.canvas.fill_circle(x + a.cos() * radius, y + a.sin() * radius, radius * 0.22, t.series.with_alpha(alpha));
        }
        if !self.state.reduced_motion {
            self.state.animating = true;
        }
    }

    pub fn badge(&mut self, x: f32, y: f32, s: &str, color: Color) -> f32 {
        let w = self.text_width(s, 11.5, Font::Medium) + 14.0;
        let r = Rect::new(x, y, w, 20.0);
        self.canvas.fill_round_rect(r, 5.0, color.with_alpha(0.14));
        self.text.draw_in(self.canvas, s, r, 11.5, Font::Medium, color, 0.5);
        w
    }

    /// The tooltip, drawn last over everything.
    pub fn finish(&mut self) {
        // Drop any unconsumed dropdown choice from a previous frame whose widget unmounted.
        self.state.picked = None;
        // Close any open drop-down popup if the window resized since last frame or its owner unmounted.
        let cur_size = (self.canvas.w, self.canvas.h);
        let resized = self.state.last_canvas_size != (0, 0) && self.state.last_canvas_size != cur_size;
        let orphaned = self.state.popup.as_ref().is_some_and(|p| !p.fresh) && !std::mem::take(&mut self.state.popup_alive);
        if resized || orphaned {
            self.state.popup = None;
        }
        self.state.popup_alive = false;
        self.state.last_canvas_size = cur_size;
        if !self.input.down {
            self.state.scroll_drag = None;
        }
        // Keyboard navigation: Tab / Shift-Tab moves focus to the next / previous control drawn
        // this frame (wrapping). When the previously focused widget unmounted, fall back to the
        // first (or last for Shift-Tab) stop rather than stranding keyboard focus.
        let fields = std::mem::take(&mut self.state.fields);
        let stops = std::mem::take(&mut self.state.focusables);
        self.state.auto_ids.clear();
        self.state.focus_just_moved = false;
        let tab = self.input.key(Key::Tab) && !self.input.command && !self.input.option;
        if tab && !std::mem::take(&mut self.state.tab_claimed) && self.state.popup.is_none() && !stops.is_empty() {
            let back = self.input.shift;
            let n = stops.len();
            let fallback = if back { stops[n - 1] } else { stops[0] };
            let to = match self.state.focus {
                None => Some(fallback),
                Some(f) => match stops.iter().position(|&w| w == f) {
                    Some(i) if n > 1 => Some(stops[if back { (i + n - 1) % n } else { (i + 1) % n }]),
                    Some(_) => None,
                    None => Some(fallback),
                },
            };
            if let Some(to) = to {
                self.state.focus = Some(to);
                self.state.focus_visible = true;
                self.state.focus_just_moved = true;
                if fields.contains(&to) {
                    self.state.caret.insert(to, usize::MAX);
                    self.state.anchor.insert(to, 0);
                }
                self.state.animating = true;
            }
        }
        self.state.tab_claimed = false;
        self.state.scroll_consumed = false;
        self.state.scroll_depth = 0;
        self.state.prev_scroll_children.clear();
        std::mem::swap(&mut self.state.prev_scroll_children, &mut self.state.scroll_children);
        if self.input.pressed {
            self.state.focus_visible = false;
        }
        if self.input.key(Key::Escape) && self.state.popup.is_none() && self.state.focus.is_some_and(|f| !fields.contains(&f)) {
            self.state.focus = None;
        }
        self.state.focus_is_text = self.state.focus.is_some_and(|f| fields.contains(&f));
        // Keys in an open drop-down list: Up/Down move the mark (scrolling into view), Enter/Space choose, Escape closes.
        if let Some(p) = self.state.popup.as_mut() {
            let n = p.options.len();
            if n > 0 {
                let mut moved = false;
                if self.input.key(Key::Down) {
                    p.chosen = if p.chosen >= n { 0 } else { (p.chosen + 1).min(n - 1) };
                    moved = true;
                }
                if self.input.key(Key::Up) {
                    p.chosen = if p.chosen >= n { n - 1 } else { p.chosen.saturating_sub(1) };
                    moved = true;
                }
                if moved {
                    let row_top = p.chosen as f32 * 28.0;
                    let row_bot = row_top + 28.0;
                    let view_h = (p.rect.h - 8.0).max(28.0);
                    if row_bot > p.offset + view_h {
                        p.offset = (row_bot - view_h).max(0.0);
                    } else if row_top < p.offset {
                        p.offset = row_top;
                    }
                }
                if !p.fresh && p.chosen < n && (self.input.key(Key::Enter) || self.input.text == " ") {
                    self.state.picked = Some((p.wid, p.chosen));
                    self.state.popup = None;
                    self.state.focus_visible = true;
                    self.state.animating = true;
                }
            }
        }
        if let Some(p) = self.state.popup.clone() {
            let prev_blocked = self.blocked.take();
            let t = self.theme.clone();
            let r = p.rect;
            let rtl = self.state.rtl;
            let menu = p.wid ^ 0x005E_ED0F_1157;
            if !self.state.a11y_skip {
                let mut mn = Node::new(menu, Role::Menu, "", r);
                mn.parent = Some(p.wid);
                self.a11y_node(mn);
            }
            let mut chosen_by_reader = false;
            self.canvas.fill_round_rect(Rect::new(r.x, r.y + 3.0, r.w, r.h), 8.0, Color::rgba(0, 0, 0, 0.18));
            self.canvas.fill_round_rect(r, 8.0, t.surface);
            self.canvas.stroke_round_rect(r, 8.0, 1.0, t.border);
            let (mx, my) = self.input.mouse;
            // A list taller than its box scrolls with the wheel.
            let content = p.options.len() as f32 * 28.0 + 8.0;
            let mut offset = p.offset;
            if content > r.h && r.contains(mx, my) && self.input.scroll.1 != 0.0 {
                offset = (offset - self.input.scroll.1).clamp(0.0, content - r.h);
                if let Some(open) = self.state.popup.as_mut() {
                    open.offset = offset;
                }
            }
            self.canvas.push_clip(r);
            for (i, o) in p.options.iter().enumerate() {
                let row = Rect::new(r.x, r.y + 4.0 + i as f32 * 28.0 - offset, r.w, 28.0);
                if row.bottom() < r.y || row.y > r.bottom() {
                    continue;
                }
                let pill = row.pad(4.0, 1.0, 4.0, 1.0);
                let over = pill.contains(mx, my) && r.contains(mx, my);
                if over {
                    self.canvas.fill_round_rect(pill, 5.0, t.series.with_alpha(0.16));
                    self.state.cursor = Some(Cursor::Hand);
                } else if i == p.chosen {
                    self.canvas.fill_round_rect(pill, 5.0, t.wash);
                }
                if i == p.chosen {
                    let cx = if rtl { pill.right() - 21.0 } else { pill.x + 8.0 };
                    self.canvas.line(cx, row.y + 14.0, cx + 3.0, row.y + 17.0, 1.6, t.series);
                    self.canvas.line(cx + 3.0, row.y + 17.0, cx + 9.0, row.y + 10.0, 1.6, t.series);
                }
                let shown = self.based(o).into_owned();
                let item_r = if rtl { pill.pad(8.0, 0.0, 24.0, 0.0) } else { pill.pad(24.0, 0.0, 8.0, 0.0) };
                self.text.draw_in(self.canvas, &shown, item_r, 13.0, Font::Regular, t.ink, if rtl { 1.0 } else { 0.0 });
                let item = menu ^ (i as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407);
                if !self.state.a11y_skip {
                    let mut it = Node::new(item, Role::ListItem, o, pill);
                    it.parent = Some(menu);
                    it.selected = i == p.chosen;
                    self.a11y_node(it);
                }
                if !p.fresh && over && self.input.pressed {
                    self.state.picked = Some((p.wid, i));
                } else if self.take_action(item, Action::Press) {
                    self.state.picked = Some((p.wid, i));
                    chosen_by_reader = true;
                }
            }
            if content > r.h {
                let bar = r.h * r.h / content;
                let y = r.y + (r.h - bar) * offset / (content - r.h);
                let bx = if rtl { r.x + 2.5 } else { r.right() - 6.5 };
                self.canvas.fill_round_rect(Rect::new(bx, y + 2.0, 4.0, (bar - 4.0).max(4.0)), 3.0, t.ink2.with_alpha(0.35));
            }
            self.canvas.pop_clip();
            self.blocked = prev_blocked;
            if p.fresh {
                // The click that opened the menu is not a click outside it.
                if let Some(open) = self.state.popup.as_mut() {
                    open.fresh = false;
                }
            } else if self.state.picked.is_some()
                || self.input.key(Key::Escape)
                || chosen_by_reader
                || (self.input.pressed && !r.contains(mx, my))
            {
                self.state.popup = None;
                self.state.animating = true;
            }
        }
        self.state.modal_active |= self.blocked.is_some() || self.state.popup.is_some();
        self.state.focus_at_frame_start = Some(self.state.focus);
        // The finished accessibility tree, with focus as it stands after this frame's keys.
        let mut tree = std::mem::take(&mut self.state.a11y);
        for n in &mut tree {
            n.focused = self.state.focus == Some(n.id);
        }
        self.state.a11y_tree = tree;
        self.state.a11y_actions.clear();
        self.state.a11y_set_values.clear();
        self.state.a11y_context.clear();
        let (bounds, avoid) = (self.state.tooltip_bounds.take(), self.state.tooltip_avoid.take());
        if let Some((s, (mx, my))) = self.state.tooltip.take() {
            let t = self.theme.clone();
            let lines = self.text.wrap_shared(&s, 360.0, 12.0, Font::Regular, self.canvas.scale);
            let w = lines.iter().map(|l| self.text.width(l, 12.0, Font::Regular, self.canvas.scale)).fold(0.0, f32::max) + 20.0;
            let h = lines.len() as f32 * 17.0 + 12.0;
            let (cw, ch) = self.canvas.size();
            let area = bounds.unwrap_or(Rect::new(0.0, 0.0, cw, ch));
            let avoid = avoid.filter(|a| a.contains(mx, my));
            let r = place_tip((mx, my), (w, h), avoid, area, self.state.rtl);
            let bg = if t.dark { Color::hex(0x2a2a28) } else { Color::hex(0x1f1f1d) };
            self.canvas.fill_round_rect(Rect::new(r.x, r.y + 2.0, r.w, r.h), 6.0, Color::rgba(0, 0, 0, 0.16));
            self.canvas.fill_round_rect(r, 6.0, bg);
            if t.dark {
                self.canvas.stroke_round_rect(r, 6.0, 1.0, t.border);
            }
            for (i, l) in lines.iter().enumerate() {
                let shown = self.based(l).into_owned();
                let x = if self.state.rtl {
                    r.right() - 10.0 - self.text.width(&shown, 12.0, Font::Regular, self.canvas.scale)
                } else {
                    r.x + 10.0
                };
                self.text.draw(self.canvas, &shown, x, r.y + 6.0 + i as f32 * 17.0 + 12.5, 12.0, Font::Regular, Color::hex(0xf4f4f0));
            }
        }
        self.state.last_time = self.input.time;
    }
}

/// Where a `w`×`h` tooltip goes for a pointer at `m`: beside the pointer on the reading side,
/// flipped near the edges, never over `avoid` (the element it describes, when it is small enough
/// to step around; otherwise only clear of the pointer), and inside `area`.
pub fn place_tip((mx, my): (f32, f32), (w, h): (f32, f32), avoid: Option<Rect>, area: Rect, rtl: bool) -> Rect {
    let pad = 4.0;
    let clamp = |r: Rect| {
        let x = r.x.min(area.right() - r.w - pad).max(area.x + pad);
        let y = r.y.min(area.bottom() - r.h - pad).max(area.y + pad);
        Rect::new(x, y, r.w, r.h)
    };
    let hits = |r: &Rect, o: &Rect| r.x < o.right() && o.x < r.right() && r.y < o.bottom() && o.y < r.bottom();
    let fits = |r: &Rect| r.x >= area.x + pad - 0.5 && r.y >= area.y + pad - 0.5 && r.right() <= area.right() - pad + 0.5 && r.bottom() <= area.bottom() - pad + 0.5;
    // The pointer itself (its arrow) is always kept clear.
    let cursor = Rect::new(mx - 6.0, my - 6.0, 22.0, 26.0);
    let (after, before) = (mx + 14.0, mx - 14.0 - w);
    let (first, second) = if rtl { (before, after) } else { (after, before) };
    let mut tries = vec![Rect::new(first, my + 20.0, w, h), Rect::new(second, my + 20.0, w, h), Rect::new(first, my - h - 8.0, w, h), Rect::new(second, my - h - 8.0, w, h)];
    if let Some(a) = avoid {
        // Around the element: below, above, then the trailing and leading sides.
        let (side_a, side_b) = if rtl { (a.x - w - 8.0, a.right() + 8.0) } else { (a.right() + 8.0, a.x - w - 8.0) };
        let near_x = if rtl { mx - w + 14.0 } else { mx - 14.0 };
        let near_y = my - h / 2.0;
        let around = [Rect::new(near_x, a.bottom() + 6.0, w, h), Rect::new(near_x, a.y - h - 6.0, w, h), Rect::new(side_a, near_y, w, h), Rect::new(side_b, near_y, w, h)];
        let clear = |r: &Rect| !hits(r, &a) && !hits(r, &cursor);
        if let Some(r) = tries.iter().chain(around.iter()).find(|r| fits(r) && clear(r)) {
            return *r;
        }
        // Slide each candidate inside the area and take the first that still clears the element.
        if let Some(r) = around.iter().chain(tries.iter()).map(|r| clamp(*r)).find(|r| clear(r)) {
            return r;
        }
    }
    tries.retain(|r| fits(r));
    tries.first().copied().map(clamp).unwrap_or_else(|| {
        let r = clamp(Rect::new(first, my + 20.0, w, h));
        if hits(&r, &cursor) { clamp(Rect::new(r.x, my - h - 8.0, w, h)) } else { r }
    })
}

fn blink(time: f64) -> bool {
    (time * 1.6).rem_euclid(1.0) < 0.6
}

fn next_blink_delay(time: f64) -> f64 {
    let phase = (time * 1.6).rem_euclid(1.0);
    let to_edge = if phase < 0.6 { 0.6 - phase } else { 1.0 - phase };
    (to_edge / 1.6 + 0.005).clamp(0.02, 0.5)
}

#[cfg(test)]
mod tip_tests {
    use super::*;

    #[test]
    fn tab_moves_focus_between_text_fields() {
        let (mut canvas, mut text, mut state) = (Canvas::new(400, 200, 1.0), Text::new(), UiState::default());
        let theme = Theme::for_frame(false);
        let (mut a, mut b, mut c) = (String::from("one"), String::from("two"), String::new());
        let mut frame = |state: &mut UiState, input: &Input| {
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input, theme: &theme, state, blocked: None };
            ui.text_field(1, Rect::new(10.0, 10.0, 100.0, 24.0), &mut a, "a");
            ui.text_field(2, Rect::new(10.0, 50.0, 100.0, 24.0), &mut b, "b");
            ui.text_field(3, Rect::new(10.0, 90.0, 100.0, 24.0), &mut c, "c");
            ui.finish();
        };
        state.focus = Some(1);
        let tab = Input { keys: vec![Key::Tab], ..Input::default() };
        frame(&mut state, &tab);
        assert_eq!(state.focus, Some(2));
        let back = Input { keys: vec![Key::Tab], shift: true, ..Input::default() };
        frame(&mut state, &back);
        frame(&mut state, &back);
        assert_eq!(state.focus, Some(3), "Shift-Tab wraps from the first field to the last");
        frame(&mut state, &Input::default());
        assert!(state.fields.is_empty());
    }

    #[test]
    fn tooltip_steps_around_the_element_and_stays_inside() {
        let area = Rect::new(0.0, 0.0, 800.0, 600.0);
        // A tall lane near the right edge: the tip must not cover it and must stay in the area.
        let lane = Rect::new(700.0, 50.0, 60.0, 500.0);
        for rtl in [false, true] {
            let r = place_tip((730.0, 300.0), (200.0, 80.0), Some(lane), area, rtl);
            let hits = r.x < lane.right() && lane.x < r.right() && r.y < lane.bottom() && lane.y < r.bottom();
            assert!(!hits, "{r:?} covers the lane (rtl {rtl})");
            assert!(r.x >= 0.0 && r.right() <= 800.0 && r.y >= 0.0 && r.bottom() <= 600.0, "{r:?} leaves the area");
        }
        // Near the bottom-right corner with no element: flips up and to the left.
        let r = place_tip((790.0, 590.0), (150.0, 40.0), None, area, false);
        assert!(r.right() <= 790.0 && r.bottom() <= 590.0, "{r:?}");
        // Right-to-left prefers the leading (left) side.
        let r = place_tip((400.0, 100.0), (150.0, 40.0), None, area, true);
        assert!(r.right() <= 400.0, "{r:?}");
    }

    #[test]
    fn modal_focus_trap_skips_blocked_widgets() {
        let (mut canvas, mut text, mut state) = (Canvas::new(400, 300, 1.0), Text::new(), UiState::default());
        let theme = Theme::for_frame(false);
        let mut bg_clicked = false;
        let mut modal_clicked = false;
        let tab = Input { keys: vec![Key::Tab], ..Input::default() };
        {
            let mut ui = Ui {
                canvas: &mut canvas,
                text: &mut text,
                input: &tab,
                theme: &theme,
                state: &mut state,
                blocked: Some(Rect::new(-1e6, -1e6, 2e6, 2e6)),
            };
            if ui.button(Rect::new(10.0, 10.0, 80.0, 28.0), "Background", ButtonKind::Normal) {
                bg_clicked = true;
            }
            ui.blocked = None;
            if ui.button(Rect::new(100.0, 100.0, 80.0, 28.0), "Modal OK", ButtonKind::Primary) {
                modal_clicked = true;
            }
            ui.finish();
        }
        assert!(!bg_clicked && !modal_clicked);
        let modal_id = state.a11y_tree.iter().find(|n| n.label == "Modal OK").map(|n| n.id);
        assert!(modal_id.is_some());
        assert_eq!(state.focus, modal_id, "Tab must trap focus inside unblocked modal controls");
    }

    #[test]
    fn scroll_moves_focused_widget_into_view_and_supports_pagedown() {
        let (mut canvas, mut text, mut state) = (Canvas::new(300, 200, 1.0), Text::new(), UiState::default());
        let theme = Theme::for_frame(false);
        let view = Rect::new(0.0, 0.0, 300.0, 100.0);
        let mut draw = |state: &mut UiState, input: &Input| {
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input, theme: &theme, state, blocked: None };
            ui.scroll(500, view, |ui, area| {
                ui.button(Rect::new(area.x + 8.0, area.y + 8.0, 120.0, 28.0), "Top", ButtonKind::Normal);
                ui.button(Rect::new(area.x + 8.0, area.y + 240.0, 120.0, 28.0), "Bottom", ButtonKind::Normal);
                320.0
            });
            ui.finish();
        };
        // Initial frame to discover auto widget IDs.
        draw(&mut state, &Input::default());
        let top_id = state.a11y_tree.iter().find(|n| n.label == "Top").unwrap().id;
        let bot_id = state.a11y_tree.iter().find(|n| n.label == "Bottom").unwrap().id;
        // Frame 1: focus Top, press Tab -> moves focus to Bottom at y=240.
        state.focus = Some(top_id);
        draw(&mut state, &Input { keys: vec![Key::Tab], ..Input::default() });
        assert_eq!(state.focus, Some(bot_id));
        // Frame 2: scroll detects focus_just_moved and scrolls Bottom into view.
        draw(&mut state, &Input::default());
        let (_, sy) = state.scroll.get(&500).copied().unwrap_or((0.0, 0.0));
        assert!(sy >= 160.0, "expected scroll to reveal focused widget at y=240..268, got sy={sy}");
        // PageUp scrolls back up when focused widget is non-text.
        draw(&mut state, &Input { keys: vec![Key::PageUp], ..Input::default() });
        let (_, sy2) = state.scroll.get(&500).copied().unwrap_or((0.0, 0.0));
        assert!(sy2 < sy, "PageUp should scroll up: before={sy}, after={sy2}");
    }

    #[test]
    fn a_long_path_shows_its_end() {
        let draw = |value: &str| {
            let (mut canvas, mut text, mut state) = (Canvas::new(300, 60, 1.0), Text::new(), UiState::default());
            let (theme, inp) = (Theme::for_frame(false), Input::default());
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &inp, theme: &theme, state: &mut state, blocked: None };
            ui.text_field(5, Rect::new(10.0, 10.0, 200.0, 28.0), &mut value.to_string(), "");
            ui.finish();
            canvas.px.clone()
        };
        let long = "/Users/somebody/a folder with a long name/another folder/model.gguf";
        assert!(draw(long) == draw("…/another folder/model.gguf") || draw(long) == draw("…/model.gguf"));
        assert!(draw(long) != draw(&long[..40]));
    }

    #[test]
    fn text_field_coalesces_typing_undo_and_handles_a11y_set_value() {
        let (mut canvas, mut text, mut state) = (Canvas::new(400, 200, 1.0), Text::new(), UiState::default());
        let theme = Theme::for_frame(false);
        let mut val = String::new();
        state.focus = Some(77);
        for (i, ch) in ["a", "b", "c"].into_iter().enumerate() {
            let inp = Input { text: ch.into(), time: 1.0 + i as f64 * 0.1, ..Input::default() };
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &inp, theme: &theme, state: &mut state, blocked: None };
            ui.text_field(77, Rect::new(10.0, 10.0, 200.0, 28.0), &mut val, "p");
            ui.finish();
        }
        assert_eq!(val, "abc");
        // Single Cmd+Z should undo the entire coalesced burst ("abc" -> "").
        let undo = Input { command: true, shortcuts: vec![('z', false)], time: 1.5, ..Input::default() };
        {
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &undo, theme: &theme, state: &mut state, blocked: None };
            ui.text_field(77, Rect::new(10.0, 10.0, 200.0, 28.0), &mut val, "p");
            ui.finish();
        }
        assert_eq!(val, "", "rapid contiguous typing should coalesce into a single undo step");
        // Assistive-tech SetValue updates the field and clears the pending queue.
        state.a11y_set_values.push((77, "from-uia".into()));
        {
            let inp = Input::default();
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &inp, theme: &theme, state: &mut state, blocked: None };
            ui.text_field(77, Rect::new(10.0, 10.0, 200.0, 28.0), &mut val, "p");
            ui.finish();
        }
        assert_eq!(val, "from-uia");
        assert!(state.a11y_set_values.is_empty());
    }
}
