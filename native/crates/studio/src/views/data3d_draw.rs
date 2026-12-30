//! Datasets 3-D, the stage: a point cloud of up to a few hundred thousand rows drawn straight
//! into a pixel buffer — each point a small shaded sphere sprite (lit from the upper left, with
//! depth fog toward the ground colour), back to front by depth buckets, over a floor grid and
//! axes; edges for graph datasets. Orbit (drag to turn, scroll to zoom, ⌥-drag to pan) or walk
//! inside (arrows / WASD to move, Q/E down/up, drag to look). Lasso (⇧-drag or the lasso tool)
//! selects; a click opens a row. Level of detail: while the camera moves, clouds above
//! `LOD_MOVING` points draw an even subsample with slightly larger sprites; still, all of them.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Key, Ui};

/// Points drawn per frame while the camera moves.
pub const LOD_MOVING: usize = 60_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: [f32; 3],
    /// Walking inside the cloud: `eye` moves, the view turns around it.
    pub walk: bool,
    pub eye: [f32; 3],
    pub auto: bool,
    /// Point size multiplier.
    pub size: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Camera { yaw: 0.7, pitch: 0.32, dist: 2.6, target: [0.0; 3], walk: false, eye: [0.0, 0.0, 2.6], auto: true, size: 1.0 }
    }
}

impl Camera {
    fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        // Forward points from the eye into the scene.
        let fwd = [-sy * cp, -sp, -cy * cp];
        let eye = if self.walk { self.eye } else { [self.target[0] - fwd[0] * self.dist, self.target[1] - fwd[1] * self.dist, self.target[2] - fwd[2] * self.dist] };
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        (eye, right, up, fwd)
    }
    /// Enter or leave walk mode keeping the same view.
    pub fn set_walk(&mut self, on: bool) {
        if on == self.walk {
            return;
        }
        let (eye, _, _, fwd) = self.basis();
        if on {
            self.eye = eye;
        } else {
            self.target = [eye[0] + fwd[0] * self.dist, eye[1] + fwd[1] * self.dist, eye[2] + fwd[2] * self.dist];
        }
        self.walk = on;
    }
    /// Look at a point from close by.
    pub fn fly_to(&mut self, p: [f32; 3]) {
        self.target = p;
        self.dist = self.dist.min(1.2);
        if self.walk {
            let (_, _, _, fwd) = self.basis();
            self.eye = [p[0] - fwd[0] * 0.4, p[1] - fwd[1] * 0.4, p[2] - fwd[2] * 0.4];
        }
        self.auto = false;
    }
    pub fn to_json(&self) -> modeldive_core::Json {
        modeldive_core::obj! { "yaw" => self.yaw as f64, "pitch" => self.pitch as f64, "distance" => self.dist as f64, "target" => modeldive_core::Json::Array(self.target.iter().map(|v| modeldive_core::Json::from(*v as f64)).collect()), "walk" => self.walk, "turning" => self.auto, "point_size" => self.size as f64 }
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// A shaded sphere sprite of one radius: (dx, dy, coverage, shade) per pixel, shade 0..1.
struct Sprite {
    px: Vec<(i16, i16, u8, u8)>,
}

fn sprite(r: f32) -> Sprite {
    let mut px = Vec::new();
    let e = r.ceil() as i32 + 1;
    for y in -e..=e {
        for x in -e..=e {
            let (fx, fy) = (x as f32 + 0.5 - 0.5, y as f32 + 0.5 - 0.5);
            let d = (fx * fx + fy * fy).sqrt();
            let cov = (r + 0.5 - d).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            // Lambert light from the upper left, a soft highlight, darker rim.
            let (nx, ny) = (fx / r.max(0.5), fy / r.max(0.5));
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let l = (-0.45 * nx - 0.55 * ny + 0.7 * nz).max(0.0);
            let spec = l.powi(12) * 0.35;
            let shade = (0.55 + 0.45 * l + spec).min(1.3) / 1.3;
            px.push((x as i16, y as i16, (cov * 255.0) as u8, (shade * 255.0) as u8));
        }
    }
    Sprite { px }
}

/// What the stage keeps between frames.
#[derive(Default)]
pub struct Stage {
    key: Option<(u64, [u32; 12])>,
    pixels: Vec<u32>,
    box_px: (usize, usize, usize, usize),
    /// Screen position of every point drawn last time (NaN when not drawn).
    pub screen: Vec<(f32, f32)>,
    sprites: Vec<Sprite>,
    sprite_scale: f32,
    pub lasso: Vec<(f32, f32)>,
    dragging: bool,
    press_at: (f32, f32),
    /// The turned view, kept while the page is shown flat.
    turned: Option<Camera>,
    /// Frames drawn in full and with LOD, and the points in the last frame (for the bench).
    pub drawn: usize,
    pub lod: bool,
    pub frame_ms: f32,
    /// The Metal sprite renderer (None inside = not available; the CPU sprites run).
    gpu: Option<Option<super::data3d_gpu::Gpu>>,
    inst: Vec<super::data3d_gpu::Inst>,
    gpu_px: Vec<u32>,
    /// Whether the last frame's points were drawn by the GPU.
    pub on_gpu: bool,
}

pub struct Hit {
    pub hovered: Option<usize>,
    pub clicked: Option<usize>,
    /// Rows inside a finished lasso.
    pub lassoed: Option<Vec<usize>>,
}

/// Point state for drawing: 0 hidden, 1 shown, 2 selected (ringed), 3 dimmed.
pub const HIDDEN: u8 = 0;
pub const SHOWN: u8 = 1;
pub const PICKED: u8 = 2;
pub const DIM: u8 = 3;

#[allow(clippy::too_many_arguments)]
pub fn draw(ui: &mut Ui, wid: u64, r: Rect, cam: &mut Camera, st: &mut Stage, version: u64, pos: &[[f32; 3]], colors: &[Color], state: &[u8], edges: &[(u32, u32)], lasso_tool: bool, focus: Option<usize>) -> Hit {
    let t = ui.theme.clone();
    crate::dims::note_stage();
    // Flat: the same cloud seen straight on; the turned view comes back with 3-D.
    let flat = crate::dims::flat();
    if flat {
        if st.turned.is_none() {
            st.turned = Some(*cam);
        }
        if cam.walk {
            cam.set_walk(false);
        }
        (cam.yaw, cam.pitch, cam.auto) = (0.0, 0.0, false);
    } else if let Some(c) = st.turned.take() {
        *cam = c;
    }
    let before = *cam;
    let mut hit = Hit { hovered: None, clicked: None, lassoed: None };
    let lasso_on = lasso_tool || ui.input.shift;
    // Input.
    if ui.hover(r) {
        if ui.input.pressed {
            ui.state.active = Some(wid);
            st.press_at = ui.input.mouse;
            st.dragging = false;
            cam.auto = false;
            if lasso_on {
                st.lasso.clear();
                st.lasso.push(ui.input.mouse);
            }
        }
        let s = ui.input.scroll.1;
        if s != 0.0 {
            if cam.walk {
                let (_, _, _, f) = cam.basis();
                let k = -s * 0.004;
                for c in 0..3 {
                    cam.eye[c] += f[c] * k;
                }
            } else {
                cam.dist = (cam.dist * (1.0 - s * 0.004)).clamp(0.15, 20.0);
            }
            cam.auto = false;
        }
        ui.set_cursor(if lasso_on { Cursor::Hand } else { Cursor::Grab });
    }
    if ui.state.active == Some(wid) {
        let (mx, my) = ui.input.mouse;
        if (mx - st.press_at.0).abs() + (my - st.press_at.1).abs() > 4.0 {
            st.dragging = true;
        }
        if ui.input.down {
            if !st.lasso.is_empty() {
                if st.lasso.last().is_none_or(|p| (p.0 - mx).abs() + (p.1 - my).abs() > 2.0) {
                    st.lasso.push((mx, my));
                }
            } else {
                let (dx, dy) = (mx - ui.state.drag_start.0, my - ui.state.drag_start.1);
                if (ui.input.option || flat) && !cam.walk {
                    let (_, right, up, _) = cam.basis();
                    let k = cam.dist / r.h.max(1.0) * 1.2;
                    for c in 0..3 {
                        cam.target[c] += (-right[c] * dx + up[c] * dy) * k;
                    }
                } else {
                    let sign = if cam.walk { -1.0 } else { 1.0 };
                    cam.yaw += dx * 0.008 * sign;
                    cam.pitch = (cam.pitch + dy * 0.008 * sign).clamp(-1.45, 1.45);
                }
            }
        } else {
            ui.state.active = None;
            if st.lasso.len() > 2 {
                let poly = std::mem::take(&mut st.lasso);
                hit.lassoed = Some(st.screen.iter().enumerate().filter(|(i, p)| !p.0.is_nan() && state.get(*i).copied().unwrap_or(1) != HIDDEN && inside(&poly, p.0, p.1)).map(|(i, _)| i).collect());
            } else if !st.dragging {
                hit.clicked = nearest(st, ui.input.mouse, state);
            }
            st.lasso.clear();
        }
    }
    ui.state.drag_start = ui.input.mouse;
    // Walking: keys move the eye.
    if cam.walk && ui.state.focus.is_none() && !ui.input.command {
        let (_, right, _, fwd) = cam.basis();
        let step = 0.03;
        let mut mv = [0f32; 3];
        let mut add = |v: [f32; 3], k: f32| {
            for c in 0..3 {
                mv[c] += v[c] * k;
            }
        };
        for k in &ui.input.keys {
            match k {
                Key::Up => add(fwd, step),
                Key::Down => add(fwd, -step),
                Key::Left => add(right, -step),
                Key::Right => add(right, step),
                _ => {}
            }
        }
        for ch in ui.input.text.chars() {
            match ch.to_ascii_lowercase() {
                'w' => add(fwd, step),
                's' => add(fwd, -step),
                'a' => add(right, -step),
                'd' => add(right, step),
                'q' => add([0.0, 1.0, 0.0], -step),
                'e' => add([0.0, 1.0, 0.0], step),
                _ => {}
            }
        }
        for c in 0..3 {
            cam.eye[c] += mv[c];
        }
    }
    if cam.auto {
        cam.yaw += 0.0035;
        ui.state.animating = true;
    }
    let moving = cam.auto || ui.state.active == Some(wid) && st.dragging && st.lasso.is_empty() || *cam != before;
    let n = pos.len();
    if st.gpu.is_none() {
        st.gpu = Some(super::data3d_gpu::Gpu::new());
    }
    // The GPU draws every point every frame; the CPU path thins the cloud while moving.
    let lod = moving && n > LOD_MOVING && !matches!(st.gpu, Some(Some(_)));
    let key = (version, [r.x.to_bits(), r.y.to_bits(), r.w.to_bits(), r.h.to_bits(), ui.canvas.scale.to_bits(), t.dark as u32, n as u32, cam.yaw.to_bits(), cam.pitch.to_bits(), cam.dist.to_bits() ^ cam.target[0].to_bits() ^ cam.eye[2].to_bits(), cam.target[1].to_bits() ^ cam.target[2].to_bits() ^ cam.eye[0].to_bits() ^ cam.eye[1].to_bits() ^ cam.size.to_bits(), focus.map_or(u32::MAX, |f| f as u32)]);
    let t0 = std::time::Instant::now();
    if st.key == Some(key) && !st.pixels.is_empty() && ui.canvas.paste(st.box_px, &st.pixels) {
        // Unchanged: last frame's pixels.
    } else {
        st.key = Some(key);
        st.lod = lod;
        render(ui, r, cam, st, pos, colors, state, edges, lod, focus);
    }
    st.frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
    // Lasso outline.
    if st.lasso.len() > 1 {
        let mut pts = st.lasso.clone();
        pts.push(st.lasso[0]);
        ui.canvas.polyline(&pts, 1.5, t.selection.with_alpha(0.95));
    }
    // Hover.
    if ui.hover(r) && (ui.state.active != Some(wid) || !st.dragging) && st.lasso.is_empty() {
        if let Some(i) = nearest(st, ui.input.mouse, state) {
            let (x, y) = st.screen[i];
            ui.canvas.stroke_circle(x, y, 7.0, 1.5, t.ink);
            hit.hovered = Some(i);
        }
    }
    if let Some(f) = focus {
        if let Some(&(x, y)) = st.screen.get(f) {
            if !x.is_nan() {
                ui.canvas.stroke_circle(x, y, 9.0, 2.0, t.critical);
                ui.canvas.stroke_circle(x, y, 12.0, 1.0, t.critical.with_alpha(0.5));
            }
        }
    }
    // Corner legend: mode and counts.
    let mode = if cam.walk { crate::lang::tr("Arrows or WASD to walk, Q and E for down and up, drag to look") } else { crate::lang::tr("Drag to turn, scroll to zoom, ⌥ drag to move, ⇧ drag to draw around points") };
    ui.label(Rect::new(r.x + 12.0, r.bottom() - 24.0, r.w - 24.0, 16.0), &mode, 11.0, Font::Regular, t.muted);
    hit
}

fn nearest(st: &Stage, (mx, my): (f32, f32), state: &[u8]) -> Option<usize> {
    let mut best = None;
    let mut bd = 64.0f32;
    for (i, &(x, y)) in st.screen.iter().enumerate() {
        if x.is_nan() || state.get(i).copied().unwrap_or(1) == HIDDEN {
            continue;
        }
        let d = (x - mx) * (x - mx) + (y - my) * (y - my);
        if d < bd {
            bd = d;
            best = Some(i);
        }
    }
    best
}

/// Point in polygon (even–odd).
pub fn inside(poly: &[(f32, f32)], x: f32, y: f32) -> bool {
    let mut c = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi {
            c = !c;
        }
        j = i;
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn render(ui: &mut Ui, r: Rect, cam: &Camera, st: &mut Stage, pos: &[[f32; 3]], colors: &[Color], state: &[u8], edges: &[(u32, u32)], lod: bool, focus: Option<usize>) {
    let t = ui.theme.clone();
    let s = ui.canvas.scale;
    // Ground: the inset colour with a soft vignette toward the page.
    ui.canvas.fill_round_rect(r, t.radius, t.inset);
    let (eye, right, up, fwd) = cam.basis();
    let f = r.h.min(r.w) * 1.15;
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let near = 0.05f32;
    let project = |p: [f32; 3]| -> Option<(f32, f32, f32)> {
        let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
        let z = d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2];
        if z < near {
            return None;
        }
        let x = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
        let y = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
        Some((cx + f * x / z, cy - f * y / z, z))
    };
    ui.canvas.push_clip(r);
    // Floor grid at y = -1.2 and the three axes through the centre.
    let gy = -1.2f32;
    for k in -6..=6 {
        let v = k as f32 * 0.3;
        for (a, b) in [([v, gy, -1.8], [v, gy, 1.8]), ([-1.8, gy, v], [1.8, gy, v])] {
            if let (Some(p), Some(q)) = (project(a), project(b)) {
                let fade = if k == 0 { 0.55 } else { 0.28 };
                ui.canvas.line(p.0, p.1, q.0, q.1, 1.0, t.grid.with_alpha(fade));
            }
        }
    }
    for (axis, name, c) in [([1.0, 0.0, 0.0], "1", t.palette[0]), ([0.0, 1.0, 0.0], "2", t.palette[1]), ([0.0, 0.0, 1.0], "3", t.palette[2])] {
        if let (Some(p), Some(q)) = (project([0.0; 3]), project(axis)) {
            ui.canvas.line(p.0, p.1, q.0, q.1, 1.2, c.with_alpha(0.7));
            ui.label(Rect::new(q.0 + 3.0, q.1 - 8.0, 20.0, 16.0), name, 10.5, Font::Regular, t.muted);
        }
    }
    // Edges (graph datasets), faint, behind the points.
    let edge_cap = if lod { 8_000 } else { 40_000 };
    let estride = edges.len().div_ceil(edge_cap).max(1);
    for &(a, b) in edges.iter().step_by(estride) {
        let (a, b) = (a as usize, b as usize);
        if state.get(a).copied() == Some(HIDDEN) || state.get(b).copied() == Some(HIDDEN) {
            continue;
        }
        if let (Some(p), Some(q)) = (pos.get(a).and_then(|p| project(*p)), pos.get(b).and_then(|p| project(*p))) {
            let c = colors.get(a).copied().unwrap_or(t.series).mix(t.inset, 0.45);
            ui.canvas.line(p.0, p.1, q.0, q.1, 0.8, c.with_alpha(0.35));
        }
    }
    ui.canvas.pop_clip();
    let Some((bx, mut px)) = ui.canvas.copy(r) else {
        st.pixels.clear();
        return;
    };
    let (x0, y0, x1, y1) = bx;
    let bw = x1 - x0;
    let bh = y1 - y0;
    // Sprites for this scale.
    if st.sprites.is_empty() || st.sprite_scale != s {
        st.sprites = (0..24).map(|k| sprite(0.6 + k as f32 * 0.35)).collect();
        st.sprite_scale = s;
    }
    let n = pos.len();
    let stride = if lod { n.div_ceil(LOD_MOVING).max(1) } else { 1 };
    let base = (if n > 50_000 { 1.4 } else if n > 10_000 { 2.0 } else if n > 2_000 { 2.8 } else { 3.8 }) * cam.size * if stride > 1 { 1.25 } else { 1.0 };
    st.screen.clear();
    st.screen.resize(n, (f32::NAN, f32::NAN));
    // Project and bucket by depth.
    const BUCKETS: usize = 256;
    // Projection on every core (1M points: a few ms instead of tens).
    let threads = modeldive_analysis::linalg::threads().clamp(1, 16);
    let per = n.div_ceil(threads).max(4096);
    let parts: Vec<Vec<(u32, f32, f32, f32)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n).step_by(per.max(1)).map(|a| {
            let b = (a + per).min(n);
            let project = &project;
            sc.spawn(move || {
                let mut out = Vec::with_capacity((b - a) / stride + 1);
                for i in (a..b).filter(|i| stride == 1 || hash(*i).is_multiple_of(stride as u32) || Some(*i) == focus || state.get(*i).copied() == Some(PICKED)) {
                    if state.get(i).copied().unwrap_or(SHOWN) == HIDDEN {
                        continue;
                    }
                    if let Some((x, y, z)) = project(pos[i]) {
                        if x < r.x - 10.0 || x > r.right() + 10.0 || y < r.y - 10.0 || y > r.bottom() + 10.0 {
                            continue;
                        }
                        out.push((i as u32, x, y, z));
                    }
                }
                out
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    let items: Vec<(u32, f32, f32, f32)> = parts.concat();
    let (mut zlo, mut zhi) = (f32::INFINITY, 0f32);
    for &(i, x, y, z) in &items {
        st.screen[i as usize] = (x, y);
        zlo = zlo.min(z);
        zhi = zhi.max(z);
    }
    let span = (zhi - zlo).max(1e-6);
    let mut counts = vec![0usize; BUCKETS + 1];
    let bucket = |z: f32| (((zhi - z) / span) * (BUCKETS - 1) as f32) as usize;
    for it in &items {
        counts[bucket(it.3) + 1] += 1;
    }
    for b in 1..=BUCKETS {
        counts[b] += counts[b - 1];
    }
    let mut order = vec![0u32; items.len()];
    {
        let mut at = counts.clone();
        for (k, it) in items.iter().enumerate() {
            let b = bucket(it.3);
            order[at[b]] = k as u32;
            at[b] += 1;
        }
    }
    let bg = t.inset;
    let ring = t.ink;
    st.on_gpu = false;
    if let Some(Some(gpu)) = st.gpu.as_mut() {
        st.inst.clear();
        st.inst.resize(order.len(), Default::default());
        let per = order.len().div_ceil(threads).max(4096);
        std::thread::scope(|sc| {
            for (chunk, ord) in st.inst.chunks_mut(per).zip(order.chunks(per)) {
                let (items, t) = (&items, &t);
                sc.spawn(move || {
                    for (slot, &k) in chunk.iter_mut().zip(ord) {
                        let (i, x, y, z) = items[k as usize];
                        let i = i as usize;
                        let stt = state.get(i).copied().unwrap_or(SHOWN);
                        let persp = (cam.dist.max(0.5) / z).clamp(0.25, 4.0);
                        let rad = (base * persp.sqrt() * s).clamp(0.6, 0.6 + 23.0 * 0.35);
                        let depth = ((z - zlo) / span).clamp(0.0, 1.0);
                        let mut c = colors.get(i).copied().unwrap_or(t.series);
                        let mut alpha = 0.95 - depth * 0.35;
                        if stt == DIM {
                            c = c.mix(bg, 0.75);
                            alpha *= 0.45;
                        }
                        c = c.mix(bg, depth * 0.35);
                        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                        let color = q(c.r) | q(c.g) << 8 | q(c.b) << 16 | q(alpha) << 24;
                        *slot = super::data3d_gpu::Inst { x: x * s - x0 as f32, y: y * s - y0 as f32, r: rad, color, ring: if stt == PICKED { rad + 1.5 * s } else { 0.0 }, _pad: 0.0 };
                    }
                });
            }
        });
        if gpu.render(bw, bh, &st.inst, [ring.r, ring.g, ring.b, 0.8], &mut st.gpu_px) {
            let per = px.len().div_ceil(threads).max(1 << 16);
            std::thread::scope(|sc| {
                for (dst, src) in px.chunks_mut(per).zip(st.gpu_px.chunks(per)) {
                    sc.spawn(move || {
                        for (d, &g) in dst.iter_mut().zip(src) {
                            if g != 0 {
                                *d = over(*d, g);
                            }
                        }
                    });
                }
            });
            st.on_gpu = true;
        } else {
            st.gpu = Some(None);
        }
    }
    for &k in order.iter().filter(|_| !st.on_gpu) {
        let (i, x, y, z) = items[k as usize];
        let i = i as usize;
        let stt = state.get(i).copied().unwrap_or(SHOWN);
        // Size by perspective (nearer is bigger), fog toward the ground with depth.
        let persp = (cam.dist.max(0.5) / z).clamp(0.25, 4.0);
        let rad = (base * persp.sqrt() * s).clamp(0.6, 0.6 + 23.0 * 0.35);
        let spr = &st.sprites[(((rad - 0.6) / 0.35).round() as usize).min(23)];
        let depth = ((z - zlo) / span).clamp(0.0, 1.0);
        let mut c = colors.get(i).copied().unwrap_or(t.series);
        let mut alpha = 0.95 - depth * 0.35;
        if stt == DIM {
            c = c.mix(bg, 0.75);
            alpha *= 0.45;
        }
        c = c.mix(bg, depth * 0.35);
        let (sx, sy) = ((x * s) as i32 - x0 as i32, (y * s) as i32 - y0 as i32);
        let (cr, cg, cb) = (c.r * 255.0, c.g * 255.0, c.b * 255.0);
        for &(dx, dy, cov, sh) in &spr.px {
            let (xx, yy) = (sx + dx as i32, sy + dy as i32);
            if xx < 0 || yy < 0 || xx >= bw as i32 || yy >= bh as i32 {
                continue;
            }
            let a = cov as f32 / 255.0 * alpha;
            let shade = sh as f32 / 255.0 * 1.3;
            let q = |v: f32| ((v * shade).min(255.0) * a) as u32;
            let src = ((a * 255.0) as u32) << 24 | q(cr) << 16 | q(cg) << 8 | q(cb);
            let d = &mut px[yy as usize * bw + xx as usize];
            *d = over(*d, src);
        }
        if stt == PICKED {
            // A thin ring round selected points.
            let rr = rad + 1.5 * s;
            let steps = (rr * 6.0) as i32 + 8;
            for k in 0..steps {
                let a = k as f32 / steps as f32 * std::f32::consts::TAU;
                let (xx, yy) = (sx + (a.cos() * rr) as i32, sy + (a.sin() * rr) as i32);
                if xx >= 0 && yy >= 0 && (xx as usize) < bw && (yy as usize) < bh {
                    let d = &mut px[yy as usize * bw + xx as usize];
                    *d = over(*d, pack(ring, 0.8));
                }
            }
        }
    }
    st.drawn = items.len();
    ui.canvas.paste(bx, &px);
    st.box_px = bx;
    st.pixels = px;
}

fn hash(i: usize) -> u32 {
    let mut x = i as u32 ^ 0x9E37_79B9;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

fn pack(c: Color, a: f32) -> u32 {
    let a = (c.a * a).clamp(0.0, 1.0);
    let q = |v: f32| (v * a * 255.0 + 0.5) as u32;
    ((a * 255.0 + 0.5) as u32) << 24 | q(c.r) << 16 | q(c.g) << 8 | q(c.b)
}

#[inline]
fn over(d: u32, src: u32) -> u32 {
    let inv = 255 - (src >> 24);
    let mul = |v: u32| {
        let t = v * inv + 0x0080_0080;
        ((t + ((t >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF
    };
    (mul(d & 0x00FF_00FF) | (mul((d >> 8) & 0x00FF_00FF) << 8)).wrapping_add(src)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lasso_polygon_and_camera() {
        let sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        assert!(inside(&sq, 5.0, 5.0));
        assert!(!inside(&sq, 15.0, 5.0));
        let mut c = Camera::default();
        let (e0, _, _, f0) = c.basis();
        c.set_walk(true);
        let (e1, _, _, f1) = c.basis();
        assert_eq!(e0, e1);
        assert_eq!(f0, f1);
        c.set_walk(false);
        assert!((c.target[0]).abs() < 1e-4 && (c.target[2]).abs() < 1e-4);
        assert_eq!(over(0xFF00_0000, 0xFFFF_FFFF), 0xFFFF_FFFF);
    }
}
