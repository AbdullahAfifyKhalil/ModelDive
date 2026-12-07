//! Guard: every theme token used for text meets WCAG AA (4.5:1) on every background token it is
//! drawn on; graphic tokens (accents, data colours, stage accents) hold 3:1.

use modeldive_ui::{scene, Color, Theme};

fn lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn luminance(c: Color) -> f32 {
    0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b)
}

fn contrast(a: Color, b: Color) -> f32 {
    let (x, y) = (luminance(a), luminance(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

fn hex(c: Color) -> String {
    format!("#{:02x}{:02x}{:02x}", (c.r * 255.0).round() as u8, (c.g * 255.0).round() as u8, (c.b * 255.0).round() as u8)
}

#[test]
fn tokens_meet_wcag_aa() {
    let mut bad = Vec::new();
    for t in [Theme::light(), Theme::dark()] {
        let name = if t.dark { "dark" } else { "light" };
        let grounds = [("page", t.page), ("surface", t.surface), ("chrome", t.chrome), ("inset", t.inset)];
        for (g, bg) in grounds {
            for (k, fg, min) in [("ink", t.ink, 4.5), ("ink2", t.ink2, 4.5), ("muted", t.muted, 4.5), ("series_strong", t.series_strong, 4.5), ("critical", t.critical, 3.0), ("good", t.good, 3.0), ("series", t.series, 3.0)] {
                let r = contrast(fg, bg);
                if r < min {
                    bad.push(format!("{name}: {k} {} on {g} {}: {r:.2} < {min}", hex(fg), hex(bg)));
                }
            }
            // The keyboard focus ring (WCAG 2.2 focus appearance: 3:1 against what is around it).
            let r = contrast(t.focus_ring(), bg);
            if r < 3.0 {
                bad.push(format!("{name}: focus ring {} on {g}: {r:.2} < 3", hex(t.focus_ring())));
            }
            for (i, &p) in t.palette.iter().enumerate() {
                let r = contrast(p, bg);
                if r < 3.0 {
                    bad.push(format!("{name}: palette[{i}] {} on {g}: {r:.2} < 3", hex(p)));
                }
            }
        }
        // Text on filled accents.
        for (k, fill) in [("series", t.series), ("critical", t.critical)] {
            let r = contrast(t.on_accent, fill);
            if r < 3.0 {
                bad.push(format!("{name}: on_accent on {k}: {r:.2} < 3"));
            }
        }
        // Notices (toasts): 13 px text on the kind's fill, AA for normal text.
        for k in modeldive_ui::NoticeKind::ALL {
            let (fill, ink) = t.notice(k);
            let r = contrast(ink, fill);
            if r < 4.5 {
                bad.push(format!("{name}: notice {k:?} text {} on {}: {r:.2} < 4.5", hex(ink), hex(fill)));
            }
        }
        // The stage scenes (Live, tutorials, media views).
        scene::set_dark(t.dark);
        for (g, bg) in [("stage", scene::hex(scene::BG)), ("panel", scene::hex(scene::PANEL))] {
            for (k, v, min) in [("ink", scene::INK, 4.5), ("muted", scene::MUTED, 4.5), ("orange", scene::ORANGE, 3.0), ("teal", scene::TEAL, 3.0), ("blue", scene::BLUE, 3.0), ("pink", scene::PINK, 3.0), ("gold", scene::GOLD, 3.0), ("purple", scene::PURPLE, 3.0)] {
                let r = contrast(scene::hex(v), bg);
                if r < min {
                    bad.push(format!("{name}: stage {k} {} on {g} {}: {r:.2} < {min}", hex(scene::hex(v)), hex(bg)));
                }
            }
        }
    }
    assert!(bad.is_empty(), "contrast below WCAG AA:\n{}", bad.join("\n"));
}

#[test]
fn high_contrast_tokens_meet_wcag_aaa() {
    let mut bad = Vec::new();
    for t in [Theme::high_contrast(false), Theme::high_contrast(true)] {
        let name = if t.dark { "hc-dark" } else { "hc-light" };
        let grounds = [("page", t.page), ("surface", t.surface), ("chrome", t.chrome), ("inset", t.inset)];
        for (g, bg) in grounds {
            for (k, fg, min) in [("ink", t.ink, 7.0), ("ink2", t.ink2, 7.0), ("muted", t.muted, 4.5), ("series_strong", t.series_strong, 4.5), ("series", t.series, 4.5)] {
                let r = contrast(fg, bg);
                if r < min {
                    bad.push(format!("{name}: {k} {} on {g} {}: {r:.2} < {min}", hex(fg), hex(bg)));
                }
            }
            let r = contrast(t.focus_ring(), bg);
            if r < 4.5 {
                bad.push(format!("{name}: focus ring {} on {g}: {r:.2} < 4.5", hex(t.focus_ring())));
            }
        }
    }
    assert!(bad.is_empty(), "high-contrast theme below threshold:\n{}", bad.join("\n"));
}

