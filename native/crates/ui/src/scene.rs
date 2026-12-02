//! The colours of the "stage" scenes (Live, the tutorials, the media views, the glossary
//! pictures). Those scenes were drawn with one night palette of fixed hex values; every one of
//! them now goes through `hex`, which maps the palette's names to the current theme's own
//! values (a light stage is designed separately, not inverted). The theme of the frame being
//! drawn is set by the renderer (`Theme::for_frame`), per thread, before the app draws.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::canvas::Color;

thread_local! {
    static DARK: Cell<bool> = const { Cell::new(true) };
}

/// The theme of the last frame drawn on any thread (what the user is seeing).
static SHOWN: AtomicBool = AtomicBool::new(false);

/// Set the theme of the frame about to be drawn on this thread.
pub fn set_dark(dark: bool) {
    DARK.with(|d| d.set(dark));
    SHOWN.store(dark, Ordering::Relaxed);
}

/// Was the last frame drawn dark (the effective theme, after "System" is resolved)?
pub fn shown_dark() -> bool {
    SHOWN.load(Ordering::Relaxed)
}

/// Is the frame being drawn on this thread dark?
pub fn dark() -> bool {
    DARK.with(|d| d.get())
}

/// The night palette's names (the values the scenes were written with).
pub const BG: u32 = 0x07080b;
pub const PANEL: u32 = 0x0d0f13;
pub const INK: u32 = 0xe9e7e0;
pub const MUTED: u32 = 0x7b7a74;
pub const ORANGE: u32 = 0xf08a4b;
pub const TEAL: u32 = 0x2fd0b0;
pub const BLUE: u32 = 0x5aa0ff;
pub const PINK: u32 = 0xe0558a;
pub const GOLD: u32 = 0xf2d14b;
pub const PURPLE: u32 = 0xa98bff;
pub const VIOLET: u32 = 0x9b7cf0;
pub const VIOLET2: u32 = 0x9b7bff;

/// The light stage: a warm paper page, white panels, near-black ink, and accents darkened
/// until they hold at least 3:1 against the panel (4.5:1 for the ones used as text).
const LIGHT: &[(u32, u32)] = &[
    (BG, 0xf2f1ec),
    (PANEL, 0xfbfbf9),
    (INK, 0x17181b),
    (MUTED, 0x5f5e58),
    (ORANGE, 0xb8501a),
    (TEAL, 0x0b7c68),
    (BLUE, 0x2160c4),
    (PINK, 0xb92d64),
    (GOLD, 0x8a6400),
    (PURPLE, 0x6a46cf),
    (VIOLET, 0x6a46cf),
    (VIOLET2, 0x6a46cf),
    // Image wells (spectrograms, token strips) and their padding.
    (0x0d0f16, 0xf4f3ef),
    (0x0a0c12, 0xf4f3ef),
    (0x101010, 0xf4f3ef),
    (0x1a1d27, 0xe2e1db),
    // The extra class hues on graph views.
    (0x8bd15a, 0x3f7f17),
    (0xd9a066, 0x8f5a1f),
    (0x6ad0e8, 0x16758d),
    (0xc8c8c8, 0x66655f),
    // Operator families on the network map.
    (0xc9a46b, 0x87662a),
    (0x6f7480, 0x5a5f69),
];

/// Every colour a stage scene may use, for the current theme.
pub fn hex(v: u32) -> Color {
    let v = v & 0xffffff;
    if dark() {
        // The night stage keeps its colours, with muted text lifted to 4.5:1 on the panels.
        if v == MUTED {
            return Color::hex(0x85847d);
        }
    } else {
        if let Some(&(_, l)) = LIGHT.iter().find(|(d, _)| *d == v) {
            return Color::hex(l);
        }
    }
    Color::hex(v)
}

/// A faint overlay that lifts something off the stage: white on the night stage, ink on the
/// light one (a little stronger, as dark on light reads weaker than light on dark).
pub fn glow(a: f32) -> Color {
    if dark() {
        Color::rgba(255, 255, 255, a)
    } else {
        Color::rgba(23, 24, 27, (a * 1.3).min(1.0))
    }
}

/// Every value `hex` can return in a theme (for the theme audit).
pub fn palette(dark: bool) -> Vec<Color> {
    LIGHT.iter().map(|&(d, l)| Color::hex(if dark { if d == MUTED { 0x85847d } else { d } } else { l })).collect()
}
