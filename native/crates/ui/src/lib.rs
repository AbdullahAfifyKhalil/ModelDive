//! ModelDive's own user-interface toolkit.
//!
//! - `canvas`: pixels and anti-aliased shapes
//! - `text`: shaped text from the operating system's text engine, drawn as masks
//! - `ui`: theme, input and immediate-mode widgets
//! - `charts`: line, bar, histogram, heatmap, scatter and 3D views
//! - `mac`, `win`, `linux`: the window on macOS, Windows and Linux (Wayland with X11 fallback)
//! - `wayland`: Wayland binary wire protocol, framing, object dispatch and input helpers
//! - `shape`: right-to-left order and Arabic/Persian/Urdu letter forms for engines that draw glyph by glyph
//! - `png`: snapshots and icons

pub mod a11y;
pub mod atspi;
pub mod dbus;
pub mod uia;
pub mod wayland;
pub mod audio;
pub mod audit;
pub mod canvas;
pub mod cputime;
pub mod keychain;
pub mod motion;
pub mod scene;
pub mod sys;
pub mod vector;
pub mod charts;
#[cfg(target_os = "macos")]
pub mod mac;
#[cfg(target_os = "windows")]
pub mod win;
#[cfg(target_os = "windows")]
mod uia_win;
#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
mod wayland_linux;
#[cfg(target_os = "linux")]
mod atspi_linux;
pub mod png;
pub mod shape;
pub mod text;
pub mod textedit;
#[cfg(target_os = "windows")]
mod text_win;
#[cfg(target_os = "linux")]
mod text_linux;
pub mod ui;

pub use canvas::{Canvas, Color, Rect};

/// GPU content composited straight into the window (macOS: a `CAMetalLayer` under the canvas).
/// Elsewhere there is none yet and views read their GPU frames back into the canvas.
pub mod surface {
    #[cfg(target_os = "macos")]
    pub use crate::mac::surface::{capturing, layer, uptime};

    #[cfg(not(target_os = "macos"))]
    pub fn layer(_r: crate::Rect, _px: (usize, usize)) -> Option<*mut std::ffi::c_void> {
        None
    }
    #[cfg(not(target_os = "macos"))]
    pub fn capturing() {}
    /// Seconds on a monotonic clock (the event clock on macOS).
    #[cfg(not(target_os = "macos"))]
    pub fn uptime() -> f64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
    }
}
pub use text::{Font, Text};
pub use ui::{id, id2, ButtonKind, Code, Cursor, Input, Key, NoticeKind, Theme, Ui, UiState, WindowAction};

/// Wake the main UI run loop from any background thread (WebXR headset, MCP, HTTP API)
/// so queued catalog calls and live XR frames run immediately even when the desktop window is idle.
pub fn wake() {
    #[cfg(target_os = "macos")]
    mac::wake();
    #[cfg(target_os = "windows")]
    win::wake();
    #[cfg(target_os = "linux")]
    linux::wake();
}

/// An application drawn by the toolkit.
pub trait App {
    /// Describe one frame.
    fn frame(&mut self, ui: &mut Ui);
    fn title(&self) -> String;
    /// True while background work runs, so frames keep coming to show its progress.
    fn busy(&self) -> bool {
        false
    }
    /// Force light (false) or dark (true); None follows the system.
    fn appearance(&self) -> Option<bool> {
        None
    }
    /// Called when the user clicks the window close button (or presses Cmd-W / Alt-F4).
    /// Return `false` to cancel closing (e.g. to prompt about unsaved work).
    fn should_close(&mut self) -> bool {
        true
    }
    /// The application icon as PNG bytes, shown in the Dock, the taskbar or the title bar.
    fn icon(&self) -> Option<Vec<u8>> {
        None
    }

    /// The icon as premultiplied BGRA pixels, for the platforms that take pixels rather than a
    /// file (Windows and X11). Decoded from `icon`.
    fn icon_pixels(&self) -> Option<(usize, usize, Vec<u32>)> {
        png::decode(&self.icon()?)
    }
}

static PROCESS_START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static SHOWN_FRAMES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DRAWN_FRAMES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The platform calls this for every frame it draws (on screen or not), for the probe's report.
pub fn drawn_frame() {
    DRAWN_FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
static FIRST_FRAME_MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

/// Note when the process started (call first thing in `main`), for the startup probe.
pub fn mark_process_start() {
    PROCESS_START.get_or_init(std::time::Instant::now);
    // A probe whose window never reaches the screen (a locked or headless session: AppKit does
    // not draw occluded windows) still ends: after MODELDIVE_STARTUP_PROBE_TIMEOUT seconds
    // (default 30) it reports how far it got and exits with status 2.
    if probing() {
        let secs = std::env::var("MODELDIVE_STARTUP_PROBE_TIMEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(30u64);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            let rss = sys::memory_in_use().map(|b| b as f64 / 1048576.0).unwrap_or(0.0);
            eprintln!("{{\"error\":\"no frame reached the screen in {secs} s\",\"frames\":{},\"drawn\":{},\"rss_mb\":{rss:.1},\"cpu_s\":{:.3}}}", SHOWN_FRAMES.load(std::sync::atomic::Ordering::Relaxed), DRAWN_FRAMES.load(std::sync::atomic::Ordering::Relaxed), sys::cpu_seconds());
            std::process::exit(2);
        });
    }
}

fn probe_target() -> Option<usize> {
    static TARGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *TARGET.get_or_init(|| {
        std::env::var("MODELDIVE_STARTUP_PROBE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
}

/// True while a startup probe is running (the platform keeps drawing until it ends).
pub fn probing() -> bool {
    probe_target().is_some()
}

/// The platform calls this after each frame that reached the screen. With
/// `MODELDIVE_STARTUP_PROBE=N` it prints one JSON line to stderr after the Nth shown frame (time
/// from `mark_process_start` to the first and the Nth frame, resident memory, CPU seconds) and
/// returns true: the platform then quits the app. Used to time real-window startup and to check
/// that a packaged app launches and exits cleanly.
pub fn shown_frame() -> bool {
    let n = SHOWN_FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let ms = PROCESS_START.get().map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
    FIRST_FRAME_MS.get_or_init(|| ms);
    let Some(want) = probe_target() else { return false };
    if n < want {
        return false;
    }
    let rss = sys::memory_in_use().map(|b| b as f64 / 1048576.0).unwrap_or(0.0);
    eprintln!("{{\"first_frame_ms\":{:.1},\"frames\":{n},\"last_frame_ms\":{ms:.1},\"rss_mb\":{rss:.1},\"cpu_s\":{:.3}}}", FIRST_FRAME_MS.get().copied().unwrap_or(ms), sys::cpu_seconds());
    true
}

/// Open the app's window and run until it is closed.
pub fn run(app: Box<dyn App>, title: &str, width: f64, height: f64) {
    #[cfg(target_os = "macos")]
    mac::run(app, title, width, height);
    #[cfg(target_os = "windows")]
    win::run(app, title, width, height);
    #[cfg(target_os = "linux")]
    linux::run(app, title, width, height);
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (app, title, width, height);
        eprintln!("The ModelDive window is not available on this platform; the command-line tools work everywhere.");
    }
}

/// Ask the platform for a file (or folder) to open; it arrives in `Input::dropped`.
pub fn request_open(folders: bool) {
    #[cfg(target_os = "macos")]
    mac::request_open(folders);
    #[cfg(target_os = "windows")]
    win::request_open(folders);
    #[cfg(target_os = "linux")]
    linux::request_open(folders);
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    let _ = folders;
}

/// Ask the platform for a folder only; it arrives in `Input::dropped`.
pub fn request_open_dir() {
    #[cfg(target_os = "macos")]
    mac::request_open_dir();
    #[cfg(target_os = "windows")]
    win::request_open_dir();
    #[cfg(target_os = "linux")]
    linux::request_open_dir();
}

pub fn request_save(name: &str) {
    #[cfg(target_os = "macos")]
    mac::request_save(name);
    #[cfg(target_os = "windows")]
    win::request_save(name);
    #[cfg(target_os = "linux")]
    linux::request_save(name);
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    let _ = name;
}

/// Draw frames off screen, feeding each input in turn, and return the last frame's pixels.
/// Used for snapshots and for testing screens without a window.
pub fn render_offscreen(app: &mut dyn App, w: f32, h: f32, scale: f32, dark: bool, inputs: &[Input]) -> Canvas {
    render_offscreen_timed(app, w, h, scale, dark, inputs).0
}

/// What one frame cost: wall-clock and this thread's CPU time, in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameCost {
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

/// As `render_offscreen`, also returning each frame's cost (one text cache across the frames).
pub fn render_offscreen_timed(app: &mut dyn App, w: f32, h: f32, scale: f32, dark: bool, inputs: &[Input]) -> (Canvas, Vec<FrameCost>) {
    let mut state = UiState::default();
    render_offscreen_with(app, w, h, scale, dark, inputs, &mut state)
}

/// As `render_offscreen_timed`, with the caller's `UiState` kept across calls (focus, the
/// accessibility tree in `state.a11y_tree`): for keyboard and screen-reader tests.
pub fn render_offscreen_with(app: &mut dyn App, w: f32, h: f32, scale: f32, dark: bool, inputs: &[Input], state: &mut UiState) -> (Canvas, Vec<FrameCost>) {
    let mut costs = Vec::with_capacity(inputs.len().max(1));
    let mut canvas = Canvas::new((w * scale) as usize, (h * scale) as usize, scale);
    let mut text = Text::new();
    let dark = app.appearance().unwrap_or(dark);
    let theme = Theme::for_frame_with(dark, state.high_contrast);
    let default = [Input::default()];
    let inputs = if inputs.is_empty() { &default[..] } else { inputs };
    for input in inputs {
        state.cursor = None;
        state.animating = false;
        state.next_wake = None;
        state.focus_rect = None;
        state.focus_is_text = false;
        state.focus_at_frame_start = Some(state.focus);
        state.popup_alive = false;
        state.window_action = None;
        state.modal_active = false;
        state.titlebar = None;
        text.next_frame();
        canvas.next_frame();
        let began = std::time::Instant::now();
        let cpu0 = cputime::thread_cpu_ms();
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, input, theme: &theme, state: &mut *state, blocked: None };
        ui.blocked = ui.state.popup.as_ref().map(|_| Rect::new(-1e6, -1e6, 2e6, 2e6));
        app.frame(&mut ui);
        ui.finish();
        state.frame_ms = began.elapsed().as_secs_f32() * 1000.0;
        let cpu = match (cpu0, cputime::thread_cpu_ms()) {
            (Some(a), Some(b)) => b - a,
            _ => f64::NAN,
        };
        costs.push(FrameCost { wall_ms: began.elapsed().as_secs_f64() * 1000.0, cpu_ms: cpu });
    }
    (canvas, costs)
}
