//! Readable labels for walk-inside scenes (style "world"): every labelled part gets a
//! viewer-facing chip with a backing plate and outline (both themes), sized by distance with a
//! minimum on-screen size, placed without overlaps (greedy by priority, alternative spots joined
//! by a leader line), and shown progressively by distance:
//! - tier 0 — kinds `sign` / `label` (room and region names): always;
//! - tier 1 — kind `section` (a part of a room: a matrix, a wing): within 6 m;
//! - tier 2 — every other labelled part (items and values): within 1.6 m.
//!
//! When at most 80 labelled parts are visible (a focused / isolated part) all of them show.
//!
//! Text goes through `Ui::label`, which shapes Arabic and lays out right-to-left.

use std::sync::atomic::{AtomicBool, Ordering};

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use crate::xr::scene::Scene;

/// Label mode for every desktop 3-D scene (the "Labels" control, key L, scene op `labels`):
/// 0 = all (default), 1 = only the hovered part and the selected / pinned / focused ones, 2 = off.
/// The one app-wide value lives in `xr::labels` (saved in the settings folder and served to the
/// headset pages as `state.labels`), so desktop and headset follow the same setting.
/// The room legend beside "You are here" (separately toggleable).
static LEGEND: AtomicBool = AtomicBool::new(true);
/// Set when the user changed the legend, until the Stage writes it to settings.
pub static CHANGED: AtomicBool = AtomicBool::new(false);
/// The first stage drawn loads the saved legend setting.
pub static LOADED: AtomicBool = AtomicBool::new(false);

pub use crate::xr::labels::{MODES, TITLES as MODE_LABELS};

pub fn mode() -> u8 {
    crate::xr::labels::mode().min(2) as u8
}
pub fn set_mode(m: u8) {
    crate::xr::labels::set(MODES[(m as usize).min(2)]);
}
pub fn parse_mode(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "all" | "on" => Some(0),
        "hover" | "hover_selection" | "selection" | "hover-only" => Some(1),
        "off" | "none" => Some(2),
        _ => None,
    }
}
pub fn legend() -> bool {
    LEGEND.load(Ordering::Relaxed)
}
pub fn set_legend(on: bool) {
    LEGEND.store(on, Ordering::Relaxed);
    CHANGED.store(true, Ordering::Relaxed);
}
/// Load the saved legend setting (no change mark).
pub fn load(legend_on: bool) {
    LEGEND.store(legend_on, Ordering::Relaxed);
}

/// Does a labelled part show its label in mode `m`? `hovered`: under the pointer; `kept`:
/// selected, pinned or focused.
pub fn shows(m: u8, hovered: bool, kept: bool) -> bool {
    match m {
        0 => true,
        1 => hovered || kept,
        _ => false,
    }
}

/// Tier of a node kind (0 = most important).
pub fn tier(kind: &str) -> u8 {
    match kind {
        "sign" | "label" => 0,
        "section" | "portal" => 1,
        _ => 2,
    }
}

/// Distance (view depth, metres) beyond which a tier's labels are hidden.
pub fn reach(t: u8) -> f32 {
    [f32::INFINITY, 6.0, 1.6][t.min(2) as usize]
}

/// On-screen font size for a tier at depth `z`: grows as you approach, never below the minimum.
pub fn font_size(t: u8, z: f32) -> f32 {
    let (min, max, k) = [(12.5, 22.0, 9.0), (11.0, 17.0, 4.0), (10.0, 14.0, 1.4)][t.min(2) as usize];
    (k / z.max(0.05) * 4.0).clamp(min, max)
}

/// Place chips without overlap. `items`: (anchor x, y, width, height, priority — lower first).
/// Returns per item the chosen rect and whether it moved off its anchor (needs a leader line).
pub fn place(items: &[(f32, f32, f32, f32, f32)], bounds: Rect, avoid: &[Rect]) -> Vec<Option<(Rect, bool)>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|a, b| items[*a].4.total_cmp(&items[*b].4));
    let mut taken: Vec<Rect> = avoid.to_vec();
    let mut out = vec![None; items.len()];
    let hit = |a: &Rect, b: &Rect| a.x < b.right() + 2.0 && b.x < a.right() + 2.0 && a.y < b.bottom() + 2.0 && b.y < a.bottom() + 2.0;
    for i in order {
        let (x, y, w, h, _) = items[i];
        let spots = [(0.0, -h - 6.0), (8.0, -h / 2.0), (-w - 8.0, -h / 2.0), (0.0, 8.0), (0.0, -2.0 * h - 18.0), (w * 0.6 + 10.0, -h - 26.0), (-w * 1.6 - 10.0, -h - 26.0)];
        for (k, (dx, dy)) in spots.iter().enumerate() {
            let cx = if k == 0 || (3..=4).contains(&k) { x - w / 2.0 + dx } else { x + dx };
            let r = Rect::new(cx, y + dy, w, h);
            if r.x < bounds.x || r.y < bounds.y || r.right() > bounds.right() || r.bottom() > bounds.bottom() {
                continue;
            }
            if taken.iter().any(|t| hit(t, &r)) {
                continue;
            }
            taken.push(r);
            out[i] = Some((r, k >= 4));
            break;
        }
    }
    out
}

/// Draw the label layer of a world scene. `at` projects a world point to (screen x, y, depth).
pub fn draw(ui: &mut Ui, r: Rect, avoid: &[Rect], sc: &Scene, pos: &[[f32; 3]], visible: &dyn Fn(usize) -> bool, at: &dyn Fn([f32; 3]) -> Option<(f32, f32, f32)>, hover: Option<&str>, kept: &dyn Fn(&str) -> bool) {
    let th = ui.theme;
    let m = mode();
    if m == 2 {
        return;
    }
    let mut cand: Vec<(usize, f32, f32, f32, u8, f32)> = Vec::new();
    // A focused / isolated part has few labelled parts left: show them all, whatever the distance.
    let few = sc.nodes.iter().enumerate().filter(|(i, n)| !n.label.is_empty() && visible(*i)).take(81).count() <= 80;
    for (i, n) in sc.nodes.iter().enumerate() {
        if n.label.is_empty() || !visible(i) {
            continue;
        }
        let hov = hover == Some(n.id.as_str());
        if !shows(m, hov, kept(&n.id)) {
            continue;
        }
        let t = tier(n.kind);
        // On the way through a model a name stands on top of its part and leaves the part to be seen.
        let up = if sc.family == "way" { n.box_size.map_or(n.size, |h| h[1]) + 0.03 } else { 0.0 };
        let Some((x, y, z)) = at([pos[i][0], pos[i][1] + up, pos[i][2]]) else { continue };
        // The doors behind the answer are named when somebody comes near.
        if sc.family == "way" && !hov && t > 0 && z > if n.kind == "portal" { 3.2 } else { 8.0 } {
            continue;
        }
        if (m == 0 && !few && z > reach(t)) || !r.contains(x, y) {
            continue;
        }
        cand.push((i, x, y, z, t, font_size(t, z)));
    }
    // Bounded work per frame: the nearest 160 by tier.
    cand.sort_by(|a, b| (a.4, a.3).partial_cmp(&(b.4, b.3)).unwrap_or(std::cmp::Ordering::Equal));
    cand.truncate(160);
    let mut items = Vec::with_capacity(cand.len());
    let text = |i: usize| -> String {
        let n = &sc.nodes[i];
        if m == 1 && hover == Some(n.id.as_str()) {
            let v = n.info.lines().next().unwrap_or("").trim();
            if !v.is_empty() && v != n.label {
                return format!("{} · {}", n.label, super::f3d::short(v, 90));
            }
        }
        n.label.clone()
    };
    for &(i, x, y, z, t, fs) in &cand {
        let w = ui.text_width(&text(i), fs, if t == 0 { Font::Bold } else { Font::Medium }) + 18.0;
        items.push((x, y, w, fs + 8.0, t as f32 * 100.0 + z));
    }
    let spots = if sc.style == "table" {
        // Blocks on top of each other: every name beside its own block, on the side seen first, and
        // none on top of another. A block in front never covers a name that way.
        let mut taken: Vec<Rect> = Vec::new();
        items
            .iter()
            .enumerate()
            .map(|(k, &(x, y, w, h, _))| {
                let (n, p) = (&sc.nodes[cand[k].0], pos[cand[k].0]);
                let half = n.box_size.unwrap_or([n.size; 3]);
                let edge = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
                    .iter()
                    .filter_map(|(a, c)| at([p[0] + a * half[0], p[1], p[2] + c * half[2]]))
                    .fold((x, y), |e, q| if q.0 < e.0 { (q.0, q.1) } else { e });
                let b = Rect::new((edge.0 - w - 8.0).max(r.x + 4.0), edge.1 - h / 2.0, w, h);
                let free = taken.iter().chain(avoid).all(|o| b.x >= o.right() || o.x >= b.right() || b.y >= o.bottom() || o.y >= b.bottom());
                free.then(|| taken.push(b)).map(|()| (b, false))
            })
            .collect()
    } else {
        place(&items, r.inset(4.0), avoid)
    };
    for (k, s) in spots.iter().enumerate() {
        let Some((b, moved)) = s else { continue };
        let (i, x, y, _, t, fs) = cand[k];
        if *moved {
            ui.canvas.line(x, y, b.x + b.w / 2.0, b.bottom(), 1.0, th.ink2.with_alpha(0.7));
        }
        let plate = if t == 0 { th.surface } else { th.surface.with_alpha(0.93) };
        ui.canvas.fill_round_rect(*b, 5.0, plate);
        ui.canvas.stroke_round_rect(*b, 5.0, if t == 0 { 1.5 } else { 1.0 }, if t == 0 { th.ink2 } else { th.border });
        ui.label(b.pad(6.0, 0.0, 6.0, 0.0), &text(i), fs, if t == 0 { Font::Bold } else { Font::Medium }, if t == 2 { th.ink2 } else { th.ink });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chips_never_overlap() {
        let items: Vec<_> = (0..40).map(|k| (100.0 + (k % 5) as f32 * 3.0, 100.0 + (k / 5) as f32 * 2.0, 60.0, 18.0, k as f32)).collect();
        let out = place(&items, Rect::new(0.0, 0.0, 800.0, 600.0), &[Rect::new(0.0, 0.0, 50.0, 50.0)]);
        let rs: Vec<Rect> = out.iter().flatten().map(|(r, _)| *r).collect();
        assert!(rs.len() >= 5);
        for (a, ra) in rs.iter().enumerate() {
            for rb in &rs[a + 1..] {
                assert!(!(ra.x < rb.right() && rb.x < ra.right() && ra.y < rb.bottom() && rb.y < ra.bottom()));
            }
        }
    }

    #[test]
    fn label_modes() {
        assert!(shows(0, false, false));
        assert!(!shows(1, false, false) && shows(1, true, false) && shows(1, false, true));
        assert!(!shows(2, true, true));
        assert_eq!(parse_mode("hover"), Some(1));
        assert_eq!(parse_mode("Off"), Some(2));
        assert_eq!(parse_mode("x"), None);
        assert_eq!(MODES.len(), MODE_LABELS.len());
    }

    #[test]
    fn far_labels_keep_a_minimum_size_and_tiers_fade_by_distance() {
        assert!(font_size(0, 1000.0) >= 12.5);
        assert!(font_size(2, 0.1) <= 14.0);
        assert!(reach(2) < reach(1) && reach(1) < reach(0));
    }
}
