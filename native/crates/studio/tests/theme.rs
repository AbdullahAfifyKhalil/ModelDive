//! Guard: the whole app supports light and dark.
//!
//! (Token contrast, WCAG AA, is checked in crates/ui/tests/theme_contrast.rs.)
//! - Every view, drawn off screen in both themes, is painted from that theme's colours: each
//!   colour covering a sizeable part of the window is one of the theme's tokens (or a token
//!   washed over another), and none of the other theme's backgrounds shows through.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use modeldive_ui::{scene, Color, Theme};

fn hex(c: Color) -> String {
    format!("#{:02x}{:02x}{:02x}", (c.r * 255.0).round() as u8, (c.g * 255.0).round() as u8, (c.b * 255.0).round() as u8)
}

fn unpack(p: u32) -> Option<Color> {
    let a = (p >> 24) as f32 / 255.0;
    if a < 0.99 {
        return None;
    }
    Some(Color { r: ((p >> 16) & 255) as f32 / 255.0, g: ((p >> 8) & 255) as f32 / 255.0, b: (p & 255) as f32 / 255.0, a: 1.0 })
}

fn dist(a: Color, b: Color) -> f32 {
    (a.r - b.r).abs().max((a.g - b.g).abs()).max((a.b - b.b).abs())
}

/// Is `c` a theme colour, or a theme colour washed (up to 35%) over another?
fn in_theme(c: Color, set: &[Color]) -> bool {
    for &a in set {
        if dist(c, a) < 0.03 {
            return true;
        }
        for &b in set {
            for k in 1..=7 {
                if dist(c, a.mix(b, k as f32 * 0.05)) < 0.02 {
                    return true;
                }
            }
        }
    }
    false
}

#[test]
fn every_view_in_both_themes() {
    let dir = std::env::temp_dir().join(format!("modeldive-theme-guard-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    std::env::set_var("MODELDIVE_TUTORIAL_SKETCH", "1");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = modeldive_studio::Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1280.0, 800.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(st.has_model(), "tiny model did not open");
    let mut bad = Vec::new();
    let names = st.view_names();
    for dark in [false, true] {
        st.force_theme(Some(dark));
        let t = if dark { Theme::dark() } else { Theme::light() };
        let other = if dark { Theme::light() } else { Theme::dark() };
        let mut set = t.colours();
        set.push(Color::WHITE);
        set.push(Color::BLACK);
        // The other theme's grounds, which must never show (unless this theme shares them).
        let foreign: Vec<Color> = [other.page, other.surface, other.chrome, scene::palette(!dark)[0], scene::palette(!dark)[1]].into_iter().filter(|&f| !set.iter().any(|&s| dist(s, f) < 0.03)).collect();
        for n in &names {
            st.select(n);
            let c = modeldive_ui::render_offscreen(&mut st, 1280.0, 800.0, 1.0, dark, &[]);
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for &p in &c.px {
                *counts.entry(p).or_default() += 1;
            }
            let total = c.px.len();
            for (&p, &k) in &counts {
                let Some(col) = unpack(p) else { continue };
                let share = k as f32 / total as f32;
                if share > 0.02 && !in_theme(col, &set) {
                    bad.push(format!("{} {n}: {} covers {:.0}% and is not a theme colour", if dark { "dark" } else { "light" }, hex(col), share * 100.0));
                }
                if share > 0.01 && foreign.iter().any(|&f| dist(col, f) < 0.01) {
                    bad.push(format!("{} {n}: the other theme's background {} covers {:.0}%", if dark { "dark" } else { "light" }, hex(col), share * 100.0));
                }
            }
        }
    }
    st.force_theme(None);
    assert!(bad.is_empty(), "views off their theme:\n{}", bad.join("\n"));
    eprintln!("{} views checked in light and dark", names.len());
}
