//! Getting to a specific part of a stage's scene and focusing on it (shared by every room that
//! turns `Nav::enabled` on): a search bar over every part's label / id / info with fly-to; focus
//! (isolate the part and everything under it, fly to fit it, show its details beside it) with
//! levels from the id hierarchy (`room:block:matrix:cell`, segments split by `:`) — step in,
//! step out, breadcrumbs, return to where you were; a pin board comparing several parts; saved
//! viewpoints; double-click to focus, Esc to step out; on-screen control hints.
//! Typed ops (`scene` action): `find`, `focus`, `step_in`, `step_out`, `back`, `pin`, `view_save`,
//! `view_go`.

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Key, Ui};

use super::f3d::Stage;
use crate::lang::{tr, trf};
use crate::xr::scene::Scene;

#[derive(Default)]
pub struct Nav {
    pub enabled: bool,
    pub query: String,
    last_query: String,
    /// Search results: (id, label).
    pub hits: Vec<(String, String)>,
    /// The focused part (None = the whole world).
    pub focus: Option<String>,
    /// Where the eye was before each focus, to return to.
    back: Vec<[f32; 3]>,
    pub views: Vec<(String, [f32; 3])>,
    pub board: Vec<String>,
    /// Focus dims the rest of the world (still visible, for context) instead of hiding it.
    pub dim_rest: bool,
}

/// Parent id: drop the last `:` segment.
pub fn parent(id: &str) -> Option<&str> {
    id.rfind(':').map(|i| &id[..i]).filter(|p| !p.is_empty())
}

/// Is `id` the part `of` or below it?
pub fn under(id: &str, of: &str) -> bool {
    id == of || (id.len() > of.len() && id.starts_with(of) && matches!(id.as_bytes()[of.len()], b':' | b'.'))
}

/// Level name by id depth (model → room → block → matrix / neuron → cell / weight).
pub fn level(id: &str) -> String {
    match id.matches(':').count() {
        0 => tr("Room"),
        1 => tr("Block or section"),
        2 => tr("Matrix or part"),
        _ => tr("Cell or weight"),
    }
}

/// Parts matching a query (label, id or info, case-insensitive), labelled ones first.
pub fn find(sc: &Scene, q: &str, max: usize) -> Vec<(String, String)> {
    let q = q.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    let mut v: Vec<(u8, String, String)> = sc
        .nodes
        .iter()
        .filter(|n| n.label.to_lowercase().contains(&q) || n.id.to_lowercase() == q || n.id.to_lowercase().starts_with(&(q.clone() + ":")) || n.info.to_lowercase().contains(&q))
        .map(|n| (u8::from(n.label.is_empty()) + 2 * u8::from(!n.label.to_lowercase().contains(&q)), n.id.clone(), if n.label.is_empty() { super::f3d::short(&n.info, 60) } else { n.label.clone() }))
        .collect();
    v.sort_by_key(|a| a.0);
    v.into_iter().take(max).map(|x| (x.1, x.2)).collect()
}

impl Stage {
    /// A stage with find / focus / pin board on.
    pub fn with_nav() -> Stage {
        let mut s = Stage::default();
        s.nav.enabled = true;
        s
    }

    fn ids_under(&self, of: &str) -> Vec<String> {
        self.s3.scene.as_ref().map(|s| s.nodes.iter().filter(|n| under(&n.id, of)).map(|n| n.id.clone()).collect()).unwrap_or_default()
    }

    /// Focus a part: isolate it and what is under it (its siblings too for a leaf), fly to fit.
    pub fn focus(&mut self, part: &str) -> Result<String, String> {
        self.focus_with(part, false)
    }

    /// Focus; `animate` flies the camera there (pointer use), otherwise it jumps (typed ops).
    pub fn focus_with(&mut self, part: &str, animate: bool) -> Result<String, String> {
        let sc = self.s3.scene.clone().ok_or("no scene yet")?;
        let n = sc.nodes.iter().find(|n| n.id == part).ok_or_else(|| format!("no part {part}"))?.clone();
        let mut ids = self.ids_under(part);
        if ids.len() <= 1 {
            if let Some(p) = parent(part) {
                ids = self.ids_under(p);
            }
        }
        let pts: Vec<[f32; 3]> = sc.nodes.iter().filter(|x| ids.contains(&x.id)).map(|x| x.p).collect();
        let (lo, hi) = pts.iter().fold(([f32::MAX; 3], [f32::MIN; 3]), |(a, b), p| ([0, 1, 2].map(|k| a[k].min(p[k])), [0, 1, 2].map(|k| b[k].max(p[k]))));
        let c = [0, 1, 2].map(|k| (lo[k] + hi[k]) / 2.0);
        let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0.05f32, f32::max);
        if self.nav.focus.is_none() {
            self.nav.back.push(self.s3.eye_now());
        }
        let mut a = Json::object();
        a.insert("ids", Json::Array(ids.iter().map(|i| Json::from(i.clone())).collect()));
        let _ = self.s3.op("show_all", &Json::object());
        if self.nav.dim_rest {
            // Selecting the focused group dims everything else instead of hiding it.
            let _ = self.s3.op("select", &a);
        } else {
            let _ = self.s3.op("isolate", &a);
            let mut s = Json::object();
            s.insert("id", part);
            let _ = self.s3.op("select", &s);
        }
        let from = self.s3.eye_now();
        let mut w = Json::object();
        w.insert("id", part);
        let _ = self.s3.op("walk", &w);
        let to = [c[0], c[1] + ext * 0.9 + 0.1, c[2] + ext * 1.3 + 0.15];
        let mut l = Json::object();
        l.insert("look_pitch", -0.55);
        l.insert("ids", Json::Array(Vec::new()));
        let _ = self.s3.op("walk", &l);
        if animate {
            self.fly(from, to, 0.7, false);
        } else {
            let mut j = Json::object();
            j.insert("x", to[0] as f64);
            j.insert("y", to[1] as f64);
            j.insert("z", to[2] as f64);
            j.insert("ids", Json::Array(Vec::new()));
            let _ = self.s3.op("walk", &j);
        }
        self.nav.focus = Some(part.to_string());
        Ok(format!("focused {} ({} parts){}", part, ids.len(), if n.label.is_empty() { String::new() } else { format!(": {}", n.label) }))
    }

    pub fn step_in(&mut self) -> Result<String, String> {
        let sc = self.s3.scene.clone().ok_or("no scene yet")?;
        let cur = self.nav.focus.clone().unwrap_or_default();
        let depth = if cur.is_empty() { 0 } else { cur.matches(':').count() + 1 };
        // The first part one level down (prefer labelled ones).
        let child = sc.nodes.iter().filter(|n| (cur.is_empty() || under(&n.id, &cur)) && n.id != cur && n.id.matches(':').count() == depth).min_by_key(|n| n.label.is_empty()).map(|n| n.id.clone());
        match child {
            Some(c) => self.focus(&c),
            None => Err("nothing further in".into()),
        }
    }

    pub fn step_out(&mut self) -> Result<String, String> {
        match self.nav.focus.clone().as_deref().and_then(parent).map(String::from) {
            Some(p) if self.s3.scene.as_ref().is_some_and(|s| s.nodes.iter().any(|n| n.id == p)) => self.focus(&p),
            _ => self.go_back(),
        }
    }

    /// Return to where you were before focusing.
    pub fn go_back(&mut self) -> Result<String, String> {
        let _ = self.s3.op("show_all", &Json::object());
        if self.nav.dim_rest && self.nav.focus.is_some() {
            // Dim-rest focus was a selection: drop it so the world is undimmed again.
            let mut none = Json::object();
            none.insert("ids", Json::Array(Vec::new()));
            let _ = self.s3.op("select", &none);
        }
        self.nav.focus = None;
        if let Some(to) = self.nav.back.pop() {
            let mut j = Json::object();
            j.insert("x", to[0] as f64);
            j.insert("y", to[1] as f64);
            j.insert("z", to[2] as f64);
            j.insert("ids", Json::Array(Vec::new()));
            let _ = self.s3.op("walk", &j);
        }
        self.nav.back.clear();
        Ok("back".into())
    }

    /// Navigation ops; None when `op` is not one of them.
    pub fn nav_op(&mut self, op: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let r = match op {
            "find" => {
                let sc = self.s3.scene.clone()?;
                self.nav.query = s("query");
                self.nav.hits = find(&sc, &self.nav.query, 12);
                self.nav.last_query = self.nav.query.clone();
                match self.nav.hits.first().cloned() {
                    Some((id, _)) if args.get("fly").and_then(Json::as_bool) != Some(false) => {
                        let n = self.nav.hits.len();
                        self.nav.hits.clear();
                        self.focus(&id).map(|f| format!("{n} matches; {f}"))
                    }
                    Some(_) => Ok(format!("{} matches", self.nav.hits.len())),
                    None => Err(format!("nothing matches {:?}", self.nav.query)),
                }
            }
            "focus" => self.focus(&s("id")),
            "focus_mode" => {
                self.nav.dim_rest = s("mode") == "dim";
                let r = Ok(if self.nav.dim_rest { "focus dims the rest".to_string() } else { "focus isolates".to_string() });
                if let Some(f) = self.nav.focus.clone() {
                    let _ = self.focus(&f);
                }
                r
            }
            "step_in" => self.step_in(),
            "step_out" => self.step_out(),
            "back" => self.go_back(),
            "pin" => {
                let id = if s("id").is_empty() { self.nav.focus.clone().unwrap_or_default() } else { s("id") };
                if id.is_empty() {
                    return None;
                }
                if let Some(p) = self.nav.board.iter().position(|x| *x == id) {
                    self.nav.board.remove(p);
                } else {
                    self.nav.board.push(id.clone());
                }
                Ok(format!("{} on the pin board", self.nav.board.len()))
            }
            "view_save" => {
                let name = if s("name").is_empty() { format!("{}", self.nav.views.len() + 1) } else { s("name") };
                self.nav.views.retain(|v| v.0 != name);
                self.nav.views.push((name.clone(), self.s3.eye_now()));
                Ok(format!("saved viewpoint {name}"))
            }
            "view_go" => {
                let name = s("name");
                let to = self.nav.views.iter().find(|v| v.0 == name).map(|v| v.1).ok_or_else(|| format!("no viewpoint {name}"));
                to.map(|to| {
                    let from = self.s3.eye_now();
                    self.fly(from, to, 0.6, false);
                    format!("at viewpoint {name}")
                })
            }
            _ => return None,
        };
        Some(match r {
            Ok(s) | Err(s) => s,
        })
    }

    fn layout(&self, r: Rect) -> (Rect, Rect, Rect, Rect) {
        let left = if self.s3.has_selection() { r.x + 300.0 } else { r.x + 8.0 };
        let right = (r.right() - 186.0).max(left + 200.0);
        let avail = (right - left).max(160.0);
        let sw = 280.0f32.min(r.w * 0.4).min(avail);
        let sx = (r.x + (r.w - sw) / 2.0).clamp(left, (right - sw).max(left));
        let search = Rect::new(sx, r.y + 8.0, sw, 26.0);
        let cw = 520.0f32.min(r.w * 0.7).min(avail);
        let cx = (r.x + (r.w - cw) / 2.0).clamp(left, (right - cw).max(left));
        let crumbs = Rect::new(cx, r.y + 38.0, cw, 22.0);
        let board = Rect::new(r.x + 8.0, r.y + 230.0, 250.0f32.min(r.w * 0.35), 0.0);
        let hints = Rect::new(r.x + 8.0, r.bottom() - 60.0, r.w - 16.0, 18.0);
        (search, crumbs, board, hints)
    }

    /// Screen areas the controls take (the pointer does not steer the camera there).
    pub fn draw_controls_rects(&self, r: Rect) -> Vec<Rect> {
        if !self.nav.enabled {
            return Vec::new();
        }
        let (search, crumbs, board, hints) = self.layout(r);
        let mut v = vec![search, crumbs, hints, Rect::new(search.x, search.bottom(), search.w, 22.0 * self.nav.hits.len().min(8) as f32)];
        if !self.nav.board.is_empty() {
            v.push(Rect::new(board.x, board.y, board.w, 24.0 + 34.0 * self.nav.board.len() as f32));
        }
        v
    }

    /// Before the scene draws: double-click focuses, Esc steps out.
    pub fn nav_input(&mut self, ui: &Ui) {
        self.s3.double_focus = self.nav.enabled;
        if !self.nav.enabled {
            return;
        }
        if ui.input.double {
            if let Some(h) = self.s3.hovered().map(String::from) {
                let _ = self.focus_with(&h, true);
            }
        }
        if self.nav.focus.is_some() && ui.input.keys.contains(&Key::Escape) {
            let _ = self.step_out();
        }
    }

    /// The search bar with results, breadcrumbs, the pin board and control hints.
    pub fn draw_controls(&mut self, ui: &mut Ui, r: Rect) {
        if !self.nav.enabled {
            return;
        }
        let Some(sc) = self.s3.scene.clone() else { return };
        let t = ui.theme;
        let (search, crumbs, board, hints) = self.layout(r);
        crate::components::act::text_field(ui, "scene", id("stage-find"), search, &mut self.nav.query, &tr("Find a part: layer, neuron, token, tensor, room…"));
        if self.nav.query != self.nav.last_query {
            self.nav.last_query = self.nav.query.clone();
            self.nav.hits = find(&sc, &self.nav.query, 8);
        }
        let mut pick = None;
        for (k, (hid, label)) in self.nav.hits.iter().take(8).enumerate() {
            let b = Rect::new(search.x, search.bottom() + k as f32 * 22.0, search.w, 22.0);
            ui.canvas.fill_rect(b, if ui.hover(b) { t.series.with_alpha(0.25) } else { t.surface.with_alpha(0.96) });
            ui.label(b.pad(8.0, 0.0, 8.0, 0.0), &super::f3d::short(label, 44), 11.5, Font::Medium, t.ink);
            if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, label, false) {
                pick = Some(hid.clone());
            }
        }
        if let Some(h) = pick {
            self.nav.hits.clear();
            self.nav.last_query = self.nav.query.clone();
            let _ = self.focus_with(&h, true);
        }
        // Breadcrumbs: World › room › block › part, each clickable; "Back" returns.
        if let Some(f) = self.nav.focus.clone() {
            ui.canvas.fill_round_rect(crumbs, 5.0, t.surface.with_alpha(0.94));
            ui.canvas.stroke_round_rect(crumbs, 5.0, 1.0, t.border);
            let mut chain = vec![f.clone()];
            let mut cur = f.as_str();
            while let Some(p) = parent(cur) {
                chain.push(p.to_string());
                cur = p;
            }
            chain.reverse();
            let mut x = crumbs.x + 8.0;
            let world = tr("World");
            let bw = ui.text_width(&world, 11.0, Font::Medium) + 8.0;
            let wb = Rect::new(x, crumbs.y, bw, crumbs.h);
            ui.label(wb, &world, 11.0, Font::Medium, t.series);
            if ui.clicked(wb) {
                let _ = self.go_back();
            }
            x += bw;
            let mut go = None;
            for c in &chain {
                let name = sc.nodes.iter().find(|n| n.id == *c).map(|n| if n.label.is_empty() { c.rsplit(':').next().unwrap_or(c).to_string() } else { super::f3d::short(&n.label, 22) }).unwrap_or_else(|| c.rsplit(':').next().unwrap_or(c).to_string());
                let text = format!("› {name}");
                let w = ui.text_width(&text, 11.0, Font::Medium) + 8.0;
                if x + w > crumbs.right() - 90.0 {
                    break;
                }
                let b = Rect::new(x, crumbs.y, w, crumbs.h);
                ui.label(b, &text, 11.0, Font::Medium, if *c == f { t.ink } else { t.series });
                if ui.clicked(b) && *c != f {
                    go = Some(c.clone());
                }
                x += w;
            }
            if let Some(c) = go {
                let _ = self.focus(&c);
            }
            // Isolate ↔ dim the rest.
            let label = if self.nav.dim_rest { tr("Dim rest") } else { tr("Isolate") };
            let w = ui.text_width(&label, 11.0, Font::Medium) + 16.0;
            let b = Rect::new(crumbs.right() - w - 4.0, crumbs.y + 2.0, w, crumbs.h - 4.0);
            ui.canvas.fill_round_rect(b, 4.0, if ui.hover(b) { t.series.with_alpha(0.25) } else { t.wash });
            ui.label(b.pad(8.0, 0.0, 8.0, 0.0), &label, 11.0, Font::Medium, t.ink);
            if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &label, false) {
                self.nav.dim_rest = !self.nav.dim_rest;
                let _ = self.focus(&f);
            }
        }
        // Pin board: each pinned part's label and details, to compare side by side.
        if !self.nav.board.is_empty() {
            let h = 24.0 + 34.0 * self.nav.board.len() as f32;
            let b = Rect::new(board.x, board.y, board.w, h);
            ui.canvas.fill_round_rect(b, 6.0, t.surface.with_alpha(0.95));
            ui.canvas.stroke_round_rect(b, 6.0, 1.0, t.border);
            ui.label(Rect::new(b.x + 8.0, b.y + 4.0, b.w - 16.0, 16.0), &tr("Pin board"), 11.5, Font::Bold, t.ink);
            let mut go = None;
            for (k, pid) in self.nav.board.iter().enumerate() {
                let n = sc.nodes.iter().find(|n| n.id == *pid);
                let y = b.y + 22.0 + k as f32 * 34.0;
                let row = Rect::new(b.x + 8.0, y, b.w - 16.0, 32.0);
                ui.label(Rect::new(row.x, y, row.w, 15.0), &super::f3d::short(n.map_or(pid.as_str(), |n| if n.label.is_empty() { &n.id } else { &n.label }), 36), 11.0, Font::Medium, t.ink);
                ui.label(Rect::new(row.x, y + 15.0, row.w, 14.0), &super::f3d::short(n.map_or("", |n| n.info.as_str()), 46), 10.0, Font::Mono, t.ink2);
                if ui.clicked(row) {
                    go = Some(pid.clone());
                }
            }
            if let Some(g) = go {
                let _ = self.focus(&g);
            }
        }
        let hint = match &self.nav.focus {
            Some(f) => trf("{} · double-click a part to focus · Esc steps out · P pins · drag to orbit · scroll to zoom", &[&level(f)]),
            None => tr("Drag to look · W A S D / arrows walk · scroll moves · double-click a part to focus · find any part above"),
        };
        let hw = (ui.text_width(&hint, 10.5, Font::Medium) + 20.0).min(hints.w);
        let rtl = ui.state.rtl || crate::lang::rtl();
        let hb = Rect::new(if rtl { hints.right() - hw } else { hints.x }, hints.y, hw, hints.h);
        ui.canvas.fill_round_rect(hb, 4.0, t.surface.with_alpha(0.85));
        ui.label(hb.pad(8.0, 0.0, 8.0, 0.0), &hint, 10.5, Font::Medium, t.ink2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xr::scene::Node;

    #[test]
    fn hierarchy_by_id_segments() {
        assert_eq!(parent("W:L3:up:c1.2"), Some("W:L3:up"));
        assert_eq!(parent("W"), None);
        assert!(under("W:L3:up:c1.2", "W:L3"));
        assert!(!under("W:L30", "W:L3"));
    }

    #[test]
    fn find_ranks_labels_first() {
        let sc = Scene { nodes: vec![Node::sphere("a", "x", [0.0; 3], 0.1, [0; 3]).info("mentions up_proj"), Node::sphere("b", "x", [0.0; 3], 0.1, [0; 3]).label("up_proj 1536×8960")], ..Default::default() };
        let h = find(&sc, "UP_PROJ", 5);
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].0, "b");
    }
}
