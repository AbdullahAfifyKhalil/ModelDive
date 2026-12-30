//! The desktop 3-D scene of Live: the same real-data scene the headset draws
//! (`xr::families`, every layer, head, neuron field, residual stream, attention ribbons, logit
//! lens, KV), drawn on the desktop with shaded spheres and boxes, ribbons, glow and depth fog in
//! the app's theme. Orbit or walk inside (first person), click to inspect, rule-based
//! multi-select, isolate / hide / pin / colour-by, grab with spring physics, undo/redo, morphing
//! between re-runs, and interventions (ablate, steer, patch) sent back to Live as requests.
//!
//! Rendering: Metal on macOS (`live_scene3d_gpu.rs`, composited straight into the window
//! through `modeldive_ui::surface` when there is one), else the CPU canvas (painter's order).
//! Round three adds the dense fields drawn only on the GPU (`Dense`: every MLP neuron of every
//! layer, residual channels, KV cache structures; instanced with distance level of detail), a
//! token timeline scrubber on the shared clock, other loaded models beside this one (Live adds
//! their towers from `sessions`), and real-window measures (presented frame rate, press → frame
//! on screen). See ARCHITECTURE "Desktop 3-D".

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use super::live_scene3d_gpu::{pack_rgba, GDyn, GInst, GPt, GSeg, PtParams, SceneGpu, Uniforms, ATLAS_W, F_DIM, F_HIDDEN, F_HOVER, F_PIN, F_SEL};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Node, Scene};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Cursor, Font, Key, Ui};

/// Where frames are drawn. `Metal` (macOS, `live_scene3d_gpu.rs`) is used when the device and
/// shaders come up; `Cpu` is the fallback (and `MODELDIVE_SCENE_CPU=1`). `Gl` is the designed,
/// not written, path for Linux (OpenGL 3.3 / Vulkan) and Windows (Direct3D 11): see ARCHITECTURE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backend {
    Cpu,
    Metal,
    /// Designed stub: OpenGL 3.3 core / Vulkan (Linux), Direct3D 11 (Windows), same buffers
    /// (`GInst`/`GDyn`/`GSeg`/`Uniforms`) and the same five passes, shaders ported to GLSL/HLSL.
    Gl,
}

impl Backend {
    pub fn available(self) -> bool {
        match self {
            Backend::Cpu => true,
            Backend::Metal => cfg!(target_os = "macos"),
            Backend::Gl => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColourBy {
    Scene,
    Kind,
    Value,
    Layer,
}

impl ColourBy {
    pub fn parse(s: &str) -> Option<ColourBy> {
        Some(match s {
            "scene" | "default" => ColourBy::Scene,
            "kind" => ColourBy::Kind,
            "value" | "activation" => ColourBy::Value,
            "layer" => ColourBy::Layer,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            ColourBy::Scene => "scene",
            ColourBy::Kind => "kind",
            ColourBy::Value => "value",
            ColourBy::Layer => "layer",
        }
    }
}

/// What the user changed (undo/redo restores these, not the camera).
#[derive(Clone, Debug, PartialEq, Default)]
struct Edit {
    selected: Vec<String>,
    isolated: Option<Vec<String>>,
    hidden: Vec<String>,
    pinned: Vec<String>,
    colour: Option<&'static str>,
}

/// An intervention the scene asks Live to run (Live turns it into `intervene`).
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    Ablate { layer: usize, head: Option<usize> },
    Steer { layer: usize, unit: usize, scale: f32 },
    Patch { layer: usize, source: String },
    /// Show this token (the timeline scrubber); Live moves the shared clock.
    Seek(usize),
}

/// Dense real data of the token on stage that only the GPU draws (too many for the node list):
/// every MLP intermediate neuron per dense layer, the residual stream per state, the KV cache.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dense {
    /// (layer, every neuron's act(gate)·up).
    pub neurons: Vec<(usize, Vec<f32>)>,
    /// Residual stream per state (embedding first), full hidden size.
    pub residual: Vec<Vec<f32>>,
    /// Per attention layer: each cached key's size, one per position.
    pub kv: Vec<Vec<f32>>,
    /// Per attention layer: this token's raw key and value (sampled).
    pub kv_raw: Vec<(Vec<f32>, Vec<f32>)>,
}

/// What a dense point stands for (for the click readout).
#[derive(Clone, Copy, Debug)]
struct DenseInfo {
    kind: u8,
    layer: u16,
    index: u32,
    value: f32,
}

/// The token timeline shown in the scene: token texts (prompt flag) and the one on stage.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline {
    pub tokens: Vec<(String, bool)>,
    pub head: Option<usize>,
}

struct Grab {
    id: String,
    /// Screen point where the grab started and the depth scale there.
    from: (f32, f32),
    scale: f32,
    base: [f32; 3],
}

pub struct Scene3d {
    pub scene: Option<Arc<Scene>>,
    /// The stage rectangle of the last draw (for `where` and tests that aim at a part).
    last_rect: Rect,
    /// The camera must be set so that every part fills the stage (new scene, or `reset`).
    fit: bool,
    /// Target and distance of the last automatic fit: while the camera still has them nobody has
    /// moved it, so a stage that changes size is fitted again.
    fitted: Option<([f32; 3], f32)>,
    pub key: String,
    pub built: f64,
    /// Positions before the last rebuild, for morphing.
    prev: HashMap<String, [f32; 3]>,
    morph: f32,
    // Camera.
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: [f32; 3],
    pub first_person: bool,
    /// Double-click is handled by the owner (focus) instead of resetting the camera.
    pub double_focus: bool,
    /// The page shows what is chosen itself: no card over the stage.
    pub quiet: bool,
    /// The page writes its own line about moving around: only the number of parts is said here.
    pub guided: bool,
    eye: [f32; 3],
    look: (f32, f32),
    // Edits.
    edit: Edit,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
    colour: ColourBy,
    // Physics: grabbed parts follow the pointer, then spring back (k, damping).
    offsets: HashMap<String, ([f32; 3], [f32; 3])>,
    grab: Option<Grab>,
    drag: Option<(f32, f32)>,
    pan: Option<(f32, f32)>,
    hover: Option<String>,
    /// Last frame's projected nodes for picking: (index, x, y, radius).
    picks: Vec<(usize, f32, f32, f32)>,
    pub requests: Vec<Request>,
    pub patch_source: String,
    /// `MODELDIVE_SCENE_OPS` was applied.
    pub scripted: bool,
    // Measurements.
    frames: Vec<f32>,
    pressed_at: Option<Instant>,
    pub latency_ms: f32,
    pub drawn: usize,
    backend: Backend,
    gpu: Option<SceneGpu>,
    gpu_tried: bool,
    /// What the static GPU buffers were built from (scene, colour mode, theme, build time).
    gpu_key: (usize, &'static str, bool, u64),
    /// Signature of selection / hover / hidden / isolate / pin last written to the flags.
    gpu_sig: u64,
    /// Nodes whose spring offset is non-zero in the GPU buffer.
    gpu_off: Vec<usize>,
    /// For every cell instance after the nodes: the node it belongs to.
    gpu_kids: Vec<u32>,
    gpu_px: Vec<u32>,
    pub gpu_ms: f32,
    /// Static rebuilds and flag rewrites so far (tests check drags do not rebuild).
    pub gpu_uploads: (usize, usize),
    // Round three.
    pub dense: Dense,
    dense_pts: Vec<GPt>,
    dense_info: Vec<DenseInfo>,
    /// What the uploaded points were built from (scene, theme).
    dense_key: (usize, bool, usize),
    /// Points drawn last frame and the level-of-detail stride.
    pub dense_drawn: (usize, u32),
    dense_hit: Option<(String, (f32, f32))>,
    pub timeline: Timeline,
    scrubbing: bool,
    /// Orbit spin (radians per second; `spin` op) for frame-rate runs.
    spin: f32,
    /// A press waiting for the frame that shows it: (event time, frame number it changed).
    lat_pending: Option<(f64, u64)>,
    frame_no: u64,
    /// Press → GPU frame finished, press → frame on screen (ms), last measured.
    pub latency_gpu_ms: f32,
    pub latency_screen_ms: f32,
    lat_samples: Vec<(f32, f32)>,
    /// On-screen times of presented frames (window path), for the real frame rate.
    presents: Vec<f64>,
    last_present: f64,
    /// When each frame was drawn (uptime), for the drawn-frame rate on any path.
    draws: Vec<f64>,
    log_at: u64,
}

impl Default for Scene3d {
    fn default() -> Self {
        Scene3d {
            scene: None,
            last_rect: Rect::new(0.0, 0.0, 0.0, 0.0),
            fit: false,
            fitted: None,
            key: String::new(),
            built: 0.0,
            prev: HashMap::new(),
            morph: 1.0,
            yaw: 0.7,
            pitch: 0.35,
            dist: 3.2,
            target: [0.0, 0.7, 0.0],
            first_person: false,
            double_focus: false,
            quiet: false,
            guided: false,
            eye: [0.0, 0.6, 2.2],
            look: (std::f32::consts::PI, 0.0),
            edit: Edit::default(),
            undo: Vec::new(),
            redo: Vec::new(),
            colour: ColourBy::Scene,
            offsets: HashMap::new(),
            grab: None,
            drag: None,
            pan: None,
            hover: None,
            picks: Vec::new(),
            requests: Vec::new(),
            patch_source: String::new(),
            scripted: false,
            frames: Vec::new(),
            pressed_at: None,
            latency_ms: 0.0,
            drawn: 0,
            backend: Backend::Cpu,
            gpu: None,
            gpu_tried: false,
            gpu_key: (0, "", false, 0),
            gpu_sig: 0,
            gpu_off: Vec::new(),
            gpu_kids: Vec::new(),
            gpu_px: Vec::new(),
            gpu_ms: 0.0,
            gpu_uploads: (0, 0),
            dense: Dense::default(),
            dense_pts: Vec::new(),
            dense_info: Vec::new(),
            dense_key: (0, false, 0),
            dense_drawn: (0, 1),
            dense_hit: None,
            timeline: Timeline::default(),
            scrubbing: false,
            spin: 0.0,
            lat_pending: None,
            frame_no: 0,
            latency_gpu_ms: 0.0,
            latency_screen_ms: 0.0,
            lat_samples: Vec::new(),
            presents: Vec::new(),
            last_present: 0.0,
            draws: Vec::new(),
            log_at: 0,
        }
    }
}

fn rgb(c: [u8; 3]) -> Color {
    Color::hex(((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-6);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Whether something solid stands between the eye and a part, so that its name would float on it.
fn covered(sc: &Scene, pos: &[[f32; 3]], eye: [f32; 3], i: usize) -> bool {
    let mut to = pos[i];
    to[1] += sc.nodes[i].box_size.map_or(sc.nodes[i].size, |h| h[1]);
    let d = sub(to, eye);
    sc.nodes.iter().enumerate().any(|(j, n)| {
        let Some(h) = n.box_size.filter(|h| j != i && h[0].max(h[1]).max(h[2]) > 0.15 && h[1] > 0.05) else { return false };
        // The part of the line that is inside the box, between the eye (0) and just before the part (1).
        let (mut a, mut b) = (0.0f32, 0.97f32);
        for k in 0..3 {
            let (lo, hi) = (pos[j][k] - h[k] - eye[k], pos[j][k] + h[k] - eye[k]);
            if d[k].abs() < 1e-6 {
                if lo > 0.0 || hi < 0.0 {
                    return false;
                }
                continue;
            }
            let (p, q) = (lo / d[k], hi / d[k]);
            (a, b) = (a.max(p.min(q)), b.min(p.max(q)));
        }
        a < b
    })
}

/// A camera: eye, orthonormal basis and focal length in pixels.
struct Cam {
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
    focal: f32,
    cx: f32,
    cy: f32,
}

impl Cam {
    /// Screen x, y and view depth (None when behind the eye).
    fn at(&self, p: [f32; 3]) -> Option<(f32, f32, f32)> {
        let d = sub(p, self.eye);
        let z = dot(d, self.fwd);
        if z < 0.03 {
            return None;
        }
        Some((self.cx + dot(d, self.right) * self.focal / z, self.cy - dot(d, self.up) * self.focal / z, z))
    }
}

/// A rule like `kind=head layer>=3 layer<=5 label~attn` (all must hold).
pub fn rule_matches(rule: &str, n: &Node) -> bool {
    rule.split_whitespace().all(|term| {
        let ops = [">=", "<=", "!=", "=", ">", "<", "~"];
        let Some((op, at)) = ops.iter().find_map(|op| term.find(op).map(|i| (*op, i))) else { return n.label.contains(term) || n.id == term };
        let (k, v) = (&term[..at], &term[at + op.len()..]);
        let num = match k {
            "layer" => n.pick.layer.map(|x| x as f64),
            "head" => n.pick.head.map(|x| x as f64),
            "token" => n.pick.token.map(|x| x as f64),
            "unit" => n.pick.unit.map(|x| x as f64),
            "size" => Some(n.size as f64),
            "value" => n.values.iter().map(|v| v.abs()).fold(None, |m: Option<f32>, v| Some(m.map_or(v, |m| m.max(v)))).map(|v| v as f64),
            _ => None,
        };
        let text = match k {
            "kind" => n.kind.to_string(),
            "label" => n.label.clone(),
            "id" => n.id.clone(),
            _ => String::new(),
        };
        if op == "~" {
            return text.to_lowercase().contains(&v.to_lowercase());
        }
        if let (Some(a), Ok(b)) = (num, v.parse::<f64>()) {
            return match op {
                ">=" => a >= b,
                "<=" => a <= b,
                ">" => a > b,
                "<" => a < b,
                "!=" => a != b,
                _ => a == b,
            };
        }
        match op {
            "!=" => text != v,
            "=" => text == v,
            _ => false,
        }
    })
}

/// `key=value key=value…` into JSON args; a value runs to the next ` word=` (rules have spaces).
pub fn parse_args(s: &str) -> modeldive_core::Json {
    let mut o = modeldive_core::Json::object();
    let words: Vec<&str> = s.split_whitespace().collect();
    let keys = ["rule", "id", "add", "by", "scale", "source", "yaw", "pitch", "dist", "x", "y", "z"];
    let mut i = 0;
    while i < words.len() {
        let Some((k, v)) = words[i].split_once('=').filter(|(k, _)| keys.contains(k)) else { i += 1; continue };
        let mut val = v.to_string();
        i += 1;
        while i < words.len() && !words[i].split_once('=').is_some_and(|(k, _)| keys.contains(&k)) {
            val.push(' ');
            val.push_str(words[i]);
            i += 1;
        }
        if let Ok(n) = val.parse::<f64>() {
            o.insert(k, n);
        } else if val == "true" || val == "false" {
            o.insert(k, val == "true");
        } else {
            o.insert(k, val.as_str());
        }
    }
    o
}

impl Scene3d {
    /// Take a freshly built scene; parts keep their place and morph to the new one.
    /// Where the eye is now (first person) or the orbit camera's position.
    pub fn eye_now(&self) -> [f32; 3] {
        if self.first_person {
            self.eye
        } else {
            let (cy, sy, cp, sp) = (self.yaw.cos(), self.yaw.sin(), self.pitch.cos(), self.pitch.sin());
            [self.target[0] + self.dist * cp * sy, self.target[1] + self.dist * sp, self.target[2] + self.dist * cp * cy]
        }
    }

    /// The part under the pointer (last frame).
    /// The part being dragged (grabbed) and how far it has moved from its place, in scene units.
    pub fn grabbed(&self) -> Option<(&str, [f32; 3])> {
        let g = self.grab.as_ref()?;
        Some((g.id.as_str(), self.offsets.get(&g.id).map_or([0.0; 3], |o| o.0)))
    }
    pub fn hovered(&self) -> Option<&str> {
        self.hover.as_deref()
    }

    /// The parts clicked last (shift adds).
    pub fn selected(&self) -> &[String] {
        &self.edit.selected
    }

    /// Parts pinned in the scene editor.
    pub fn pinned(&self) -> &[String] {
        &self.edit.pinned
    }

    /// True when the inspector card is shown on the top-left of the stage.
    pub fn has_selection(&self) -> bool {
        !self.edit.selected.is_empty()
    }

    pub fn set_scene(&mut self, key: String, s: Scene, now: f64) {
        if let Some(old) = &self.scene {
            self.prev = old.nodes.iter().map(|n| (n.id.clone(), n.p)).collect();
            self.morph = 0.0;
            // Another text gives another scene: framed again while nobody has moved the camera.
            let span = |s: &Scene| {
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                for n in &s.nodes {
                    for k in 0..3 {
                        lo[k] = lo[k].min(n.p[k]);
                        hi[k] = hi[k].max(n.p[k]);
                    }
                }
                (0..3).map(|k| hi[k] - lo[k]).fold(0.2f32, f32::max)
            };
            let filled = |s: &Scene| s.nodes.iter().map(|n| n.cells.len()).sum::<usize>();
            let (was, is) = (span(old), span(&s));
            if !self.first_person && self.fitted == Some((self.target, self.dist)) && (!(0.8..1.25).contains(&(is / was)) || filled(&s) > 2 * filled(old)) {
                self.frame_all(&s);
            }
        } else {
            self.frame_all(&s);
        }
        self.key = key;
        self.built = now;
        self.scene = Some(Arc::new(s));
    }

    fn frame_all(&mut self, s: &Scene) {
        if s.nodes.is_empty() {
            return;
        }
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for n in &s.nodes {
            for k in 0..3 {
                lo[k] = lo[k].min(n.p[k]);
                hi[k] = hi[k].max(n.p[k]);
            }
        }
        self.target = [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5);
        let span = (0..3).map(|k| hi[k] - lo[k]).fold(0.2f32, f32::max);
        self.dist = span * 1.5;
        self.fit = true;
    }

    /// Bring every part inside the stage and as large as it allows, from the present angle.
    fn fit_stage(&mut self, r: Rect) {
        let Some(sc) = self.scene.clone() else { return };
        if sc.nodes.is_empty() || r.w < 60.0 || r.h < 60.0 {
            return;
        }
        let middle = {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for n in &sc.nodes {
                for k in 0..3 {
                    lo[k] = lo[k].min(n.p[k]);
                    hi[k] = hi[k].max(n.p[k]);
                }
            }
            [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5)
        };
        // Room for names around the parts, and for the status line and token timeline below them.
        let below: f32 = if self.timeline_bar(r).is_some() { 84.0 } else { 40.0 };
        let (left, right) = (r.x + r.w * 0.07, r.right() - r.w * 0.07);
        let (top, bottom) = (r.y + r.h * 0.07, r.bottom() - below.max(r.h * 0.07).min(r.h * 0.3));
        // The best framing met on the way is the one kept: a deep scene can swing past it.
        let mut best: Option<(f32, [f32; 3], f32)> = None;
        for _ in 0..60 {
            let cam = self.camera(r);
            let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            let mut behind = false;
            for n in &sc.nodes {
                // A box counts with all its corners.
                let mut h = n.box_size.unwrap_or([0.0; 3]);
                h[1] = n.cells.iter().map(|c| c.d[1] + c.h[1]).fold(h[1], f32::max);
                for corner in 0..if n.box_size.is_some() { 8 } else { 1 } {
                    let s = [0, 1, 2].map(|k| if corner >> k & 1 == 1 { 1.0f32 } else { -1.0 });
                    match cam.at([n.p[0] + s[0] * h[0], n.p[1] + s[1] * h[1], n.p[2] + s[2] * h[2]]) {
                        Some((x, y, _)) => {
                            x0 = x0.min(x);
                            x1 = x1.max(x);
                            y0 = y0.min(y);
                            y1 = y1.max(y);
                        }
                        None => behind = true,
                    }
                }
            }
            if behind || x0 > x1 {
                self.dist = (self.dist * 1.6).min(50.0);
                self.target = middle;
                continue;
            }
            let out = (left - x0).max(x1 - right).max(top - y0).max(y1 - bottom).max(0.0) / r.w.max(1.0);
            let size = ((x1 - x0) / (right - left).max(1.0)).max((y1 - y0) / (bottom - top).max(1.0));
            let score = out * 4.0 + (1.0 - size).max(0.0);
            if best.is_none_or(|b| score < b.0) {
                best = Some((score, self.target, self.dist));
            }
            // Put the middle of what is seen in the middle of the room there is.
            let (dx, dy) = ((x0 + x1 - left - right) * 0.5 / cam.focal, (y0 + y1 - top - bottom) * 0.5 / cam.focal);
            self.target = [0, 1, 2].map(|k| self.target[k] + (cam.right[k] * dx - cam.up[k] * dy) * self.dist * 0.7);
            let k = ((x1 - x0) / (right - left).max(1.0)).max((y1 - y0) / (bottom - top).max(1.0));
            self.dist = (self.dist * k.clamp(0.4, 2.5).sqrt()).clamp(0.3, 50.0);
        }
        if let Some((_, target, dist)) = best {
            (self.target, self.dist) = (target, dist);
        }
        self.fitted = Some((self.target, self.dist));
    }

    fn push(&mut self) {
        self.undo.push(self.edit.clone());
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }
    pub fn redo_depth(&self) -> usize {
        self.redo.len()
    }
    pub fn undo(&mut self) -> bool {
        let Some(e) = self.undo.pop() else { return false };
        self.redo.push(std::mem::replace(&mut self.edit, e));
        self.apply_colour();
        true
    }
    pub fn redo(&mut self) -> bool {
        let Some(e) = self.redo.pop() else { return false };
        self.undo.push(std::mem::replace(&mut self.edit, e));
        self.apply_colour();
        true
    }
    fn apply_colour(&mut self) {
        self.colour = self.edit.colour.and_then(ColourBy::parse).unwrap_or(ColourBy::Scene);
    }

    fn node(&self, id: &str) -> Option<&Node> {
        self.scene.as_ref()?.nodes.iter().find(|n| n.id == id)
    }

    /// The typed operations behind the `scene` action (palette, API, MCP, CLI, assistant).
    pub fn op(&mut self, op: &str, args: &modeldive_core::Json) -> Result<String, String> {
        use modeldive_core::Json;
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let f = |k: &str| args.get(k).and_then(Json::as_f64).map(|v| v as f32);
        let ids: Vec<String> = {
            let id = s("id");
            let rule = s("rule");
            match &self.scene {
                _ if args.get("ids").and_then(Json::as_array).is_some() => args.get("ids").and_then(Json::as_array).unwrap_or_default().iter().filter_map(|v| v.as_str().map(String::from)).collect(),
                Some(sc) if !rule.is_empty() => sc.nodes.iter().filter(|n| rule_matches(&rule, n)).map(|n| n.id.clone()).collect(),
                Some(sc) if !id.is_empty() => sc.nodes.iter().filter(|n| n.id == id).map(|n| n.id.clone()).collect(),
                // A walk or orbit with a position and no id goes to that position, not the selection.
                _ if matches!(op, "walk" | "orbit") && ["x", "yaw", "dist", "look_yaw"].iter().any(|k| args.get(k).is_some()) => Vec::new(),
                _ => self.edit.selected.clone(),
            }
        };
        match op {
            "select" => {
                self.push();
                if args.get("add").and_then(Json::as_bool) == Some(true) {
                    for i in ids {
                        if !self.edit.selected.contains(&i) {
                            self.edit.selected.push(i);
                        }
                    }
                } else {
                    self.edit.selected = ids;
                }
                Ok(format!("{} selected", self.edit.selected.len()))
            }
            "isolate" => {
                self.push();
                self.edit.isolated = Some(ids.clone());
                Ok(format!("isolated {}", ids.len()))
            }
            "hide" => {
                self.push();
                self.edit.hidden.extend(ids.iter().cloned());
                Ok(format!("hid {}", ids.len()))
            }
            "show_all" => {
                self.push();
                self.edit.isolated = None;
                self.edit.hidden.clear();
                Ok("all shown".into())
            }
            "pin" => {
                self.push();
                for i in ids {
                    if let Some(p) = self.edit.pinned.iter().position(|x| *x == i) {
                        self.edit.pinned.remove(p);
                    } else {
                        self.edit.pinned.push(i);
                    }
                }
                Ok(format!("{} pinned", self.edit.pinned.len()))
            }
            "colour" => {
                let by = ColourBy::parse(&s("by")).ok_or("by: scene, kind, value or layer")?;
                self.push();
                self.edit.colour = Some(by.name());
                self.colour = by;
                Ok(format!("colour by {}", by.name()))
            }
            "undo" => Ok(if self.undo() { "undone" } else { "nothing to undo" }.into()),
            "redo" => Ok(if self.redo() { "redone" } else { "nothing to redo" }.into()),
            "walk" => {
                self.first_person = true;
                if let (Some(x), Some(y), Some(z)) = (f("x"), f("y"), f("z")) {
                    self.eye = [x, y, z];
                }
                if let Some(v) = f("look_yaw") {
                    self.look.0 = v;
                }
                if let Some(v) = f("look_pitch") {
                    self.look.1 = v.clamp(-1.4, 1.4);
                }
                if let Some(id) = ids.first() {
                    if let Some(n) = self.node(id) {
                        let p = n.p;
                        self.eye = [p[0], p[1], p[2] + n.size * 4.0 + 0.15];
                        self.look = (std::f32::consts::PI, 0.0);
                    }
                }
                Ok(format!("inside at {:.2},{:.2},{:.2}", self.eye[0], self.eye[1], self.eye[2]))
            }
            "orbit" => {
                self.first_person = false;
                if let Some(v) = f("yaw") {
                    self.yaw = v;
                }
                if let Some(v) = f("pitch") {
                    self.pitch = v.clamp(-1.4, 1.4);
                }
                if let Some(v) = f("dist") {
                    self.dist = v.clamp(0.05, 50.0);
                    self.fit = false;
                }
                if let Some(n) = ids.first().and_then(|i| self.node(i)) {
                    self.target = n.p;
                    self.fit = false;
                }
                Ok("orbit".into())
            }
            "reset" => {
                self.first_person = false;
                if let Some(sc) = self.scene.clone() {
                    self.frame_all(&sc);
                }
                Ok("reset".into())
            }
            "ablate" | "steer" | "patch" => {
                let scale = f("scale").unwrap_or(4.0);
                let mut n = 0;
                for id in &ids {
                    let Some((layer, head, unit, kind)) = self.node(id).and_then(|n| Some((n.pick.layer?, n.pick.head, n.pick.unit, n.kind))) else { continue };
                    let r = match op {
                        "ablate" => Request::Ablate { layer, head },
                        "steer" => match unit.filter(|_| kind == "neuron") {
                            Some(unit) => Request::Steer { layer, unit, scale },
                            None => continue,
                        },
                        _ => {
                            let src = s("source");
                            if !src.is_empty() {
                                self.patch_source = src;
                            }
                            if self.patch_source.is_empty() {
                                return Err("patch needs source (the other prompt)".into());
                            }
                            Request::Patch { layer, source: self.patch_source.clone() }
                        }
                    };
                    if !self.requests.contains(&r) {
                        self.requests.push(r);
                        n += 1;
                    }
                }
                if n == 0 {
                    return Err("no selected part with a layer (and a unit for steer)".into());
                }
                Ok(format!("{op}: {n} part(s), re-running"))
            }
            "stats" => Ok(self.stats()),
            // Where a part is on screen (points) at the last drawn camera: scripts aim pointer input with it.
            "where" => {
                let id = ids.first().ok_or("where: id")?;
                let n = self.node(id).ok_or_else(|| format!("no part {id}"))?;
                let r = self.last_rect;
                let (x, y, _) = self.camera(r).at(n.p).ok_or("behind the camera")?;
                Ok(format!("{id} at {x:.1},{y:.1}; hovered {}", self.hover.as_deref().unwrap_or("-")))
            }
            "spin" => {
                self.spin = f("rate").unwrap_or(0.5);
                Ok(format!("spin {:.2} rad/s", self.spin))
            }
            "bloom" => {
                let v = f("amount").unwrap_or(0.8).clamp(0.0, 4.0);
                if let Some(g) = self.gpu.as_mut() {
                    g.bloom = v;
                }
                Ok(format!("bloom {v:.2}"))
            }
            "seek" => {
                let k = f("token").map(|v| v.max(0.0) as usize).ok_or("seek needs token=N")?;
                self.requests.push(Request::Seek(k));
                Ok(format!("seek token {k}"))
            }
            _ => Err(format!("unknown op {op:?}")),
        }
    }

    pub fn stats(&self) -> String {
        let mut f = self.frames.clone();
        f.sort_by(|a, b| a.total_cmp(b));
        let med = f.get(f.len() / 2).copied().unwrap_or(0.0);
        let p95 = f.get(f.len() * 95 / 100).copied().unwrap_or(0.0);
        let n = self.scene.as_ref().map_or(0, |s| s.nodes.len() + s.edges.len());
        let direct = self.gpu.as_ref().is_some_and(|g| g.direct);
        format!(
            "backend {:?}{} · {n} elements, {} drawn · dense points {} ({} drawn, LOD stride {}) · frame median {med:.2} ms, p95 {p95:.2} ms · gpu {:.2} ms · window fps {} · click→feedback {:.2} ms (in-frame), press→gpu done {:.1} ms, press→on screen {:.1} ms · selected {} · undo {}",
            self.backend,
            if direct { " direct" } else { " readback" },
            self.drawn,
            self.dense_pts.len(),
            self.dense_drawn.0,
            self.dense_drawn.1,
            self.gpu_ms,
            self.window_fps().map_or("-".to_string(), |f| format!("{f:.1}")),
            self.latency_ms,
            self.latency_gpu_ms,
            self.latency_screen_ms,
            self.edit.selected.len(),
            self.undo.len()
        )
    }

    /// Frames per second the window actually showed (presented drawables, last ~2 s).
    pub fn window_fps(&self) -> Option<f32> {
        let p = &self.presents;
        if p.len() < 10 {
            return None;
        }
        let span = p[p.len() - 1] - p[0];
        (span > 0.0).then(|| ((p.len() - 1) as f64 / span) as f32)
    }

    /// The dense points as GPU records (and what each is), laid out next to the layer they
    /// belong to (found from the scene's MLP-output fields `F{l}`, which sit at the layer height).
    fn build_dense(&mut self, sc: &Scene, ui: &Ui) {
        self.dense_pts.clear();
        self.dense_info.clear();
        let th = ui.theme;
        let mut layer_y: HashMap<usize, (f32, f32)> = HashMap::new();
        for n in &sc.nodes {
            if let (Some(rest), Some(h)) = (n.id.strip_prefix('F'), n.box_size) {
                if let Ok(l) = rest.parse::<usize>() {
                    let step = h[1] / 0.1;
                    layer_y.insert(l, (n.p[1] + step * 0.12, step));
                }
            }
        }
        // A `cloud` node (xr::spaces: the whole vocabulary, three embedding coordinates per
        // token id in `values`) becomes one dense point per token, placed as the headset does.
        for n in sc.nodes.iter().filter(|n| n.kind == "cloud") {
            let r = n.values.chunks_exact(3).map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt()).fold(1e-9f32, f32::max);
            for (i, g) in n.values.chunks_exact(3).enumerate() {
                let p = crate::xr::spaces::flat([g[0], g[1], g[2]]);
                let t = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt() / r;
                let c = th.sequential(0.15 + 0.8 * t);
                self.dense_pts.push(GPt { p, v: 0.35 + 0.4 * t, color: pack_rgba(c.r, c.g, c.b, 1.0), _pad: [0; 3] });
                self.dense_info.push(DenseInfo { kind: 5, layer: 0, index: i as u32, value: t });
            }
        }
        if layer_y.is_empty() {
            return;
        }
        let col = |c: Color| pack_rgba(c.r, c.g, c.b, 1.0);
        let (pos_c, neg_c) = (col(th.diverge[1]), col(th.diverge[0]));
        let push = |pts: &mut Vec<GPt>, info: &mut Vec<DenseInfo>, p: [f32; 3], v: f32, c: u32, kind: u8, layer: usize, index: usize, value: f32| {
            pts.push(GPt { p, v: v.clamp(0.0, 1.0), color: c, _pad: [0; 3] });
            info.push(DenseInfo { kind, layer: layer as u16, index: index as u32, value });
        };
        let (pts, info) = (&mut self.dense_pts, &mut self.dense_info);
        // Every MLP neuron: a sheet in front of the layer, height and glow by |act|.
        for (l, field) in &self.dense.neurons {
            let Some(&(y, step)) = layer_y.get(l) else { continue };
            let w = field.len();
            if w == 0 {
                continue;
            }
            let m = field.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
            let cols = ((w as f32 * 0.6 / 0.14).sqrt().ceil() as usize).max(1);
            let rows = w.div_ceil(cols);
            for (i, &a) in field.iter().enumerate() {
                let (cx, cz) = (i % cols, i / cols);
                let v = (a.abs() / m).sqrt();
                let x = -0.3 + 0.6 * (cx as f32 + 0.5) / cols as f32;
                let z = 0.30 + 0.14 * (cz as f32 + 0.5) / rows as f32;
                push(pts, info, [x, y + a / m * step * 0.3, z], v, if a >= 0.0 { pos_c } else { neg_c }, 0, *l, i, a);
            }
        }
        // Residual stream: every hidden channel per state, a sheet behind the layer.
        let res_c = col(th.sequential(0.75));
        for (si, v) in self.dense.residual.iter().enumerate().skip(1) {
            let l = si - 1;
            let Some(&(y, step)) = layer_y.get(&l) else { continue };
            let w = v.len();
            if w == 0 {
                continue;
            }
            let m = v.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
            let cols = ((w as f32 * 0.52 / 0.1).sqrt().ceil() as usize).max(1);
            let rows = w.div_ceil(cols);
            for (i, &a) in v.iter().enumerate() {
                let (cx, cz) = (i % cols, i / cols);
                let x = -0.26 + 0.52 * (cx as f32 + 0.5) / cols as f32;
                let z = -0.32 + 0.1 * (cz as f32 + 0.5) / rows as f32;
                push(pts, info, [x, y + step * 0.12 + a / m * step * 0.25, z], (a.abs() / m).sqrt(), if a >= 0.0 { res_c } else { neg_c }, 1, l, i, a);
            }
        }
        // KV cache: per layer a wall of cached keys (one column per position, its size), and this
        // token's raw key and value as two small grids.
        let (k_c, v_c) = (pack_rgba(90.0 / 255.0, 220.0 / 255.0, 170.0 / 255.0, 1.0), pack_rgba(170.0 / 255.0, 140.0 / 255.0, 1.0, 1.0));
        for (l, norms) in self.dense.kv.iter().enumerate() {
            let Some(&(y, step)) = layer_y.get(&l) else { continue };
            let m = norms.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
            let n = norms.len().max(1);
            for (pos, &k) in norms.iter().enumerate() {
                let x = -0.95 + 0.55 * (pos as f32 + 0.5) / n as f32;
                let hgt = 1 + ((k / m) * 6.0) as usize;
                for j in 0..hgt {
                    push(pts, info, [x, y - step * 0.3 + j as f32 * step * 0.1, -0.42], (k / m).sqrt(), k_c, 2, l, pos, k);
                }
            }
        }
        for (l, (k, v)) in self.dense.kv_raw.iter().enumerate() {
            let Some(&(y, step)) = layer_y.get(&l) else { continue };
            for (kind, vals, z, c) in [(3u8, k, -0.46, k_c), (4u8, v, -0.5, v_c)] {
                let m = vals.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
                let cols = 32;
                for (i, &a) in vals.iter().enumerate() {
                    let x = -0.95 + 0.55 * ((i % cols) as f32 + 0.5) / cols as f32;
                    let yy = y + step * 0.12 + (i / cols) as f32 * step * 0.05;
                    push(pts, info, [x, yy, z], (a.abs() / m).sqrt(), if a >= 0.0 { c } else { neg_c }, kind, l, i, a);
                }
            }
        }
    }

    /// The dense point nearest the pointer (all points projected; only on a click).
    fn pick_dense(&self, cam: &Cam, mx: f32, my: f32) -> Option<String> {
        let mut best = (6.0f32, usize::MAX);
        for (k, p) in self.dense_pts.iter().enumerate() {
            if let Some((x, y, _)) = cam.at(p.p) {
                let d = ((x - mx).powi(2) + (y - my).powi(2)).sqrt();
                if d < best.0 {
                    best = (d, k);
                }
            }
        }
        let i = self.dense_info.get(best.1)?;
        let what = match i.kind {
            0 => tr("MLP neuron"),
            1 => tr("residual stream"),
            2 => tr("KV cache"),
            3 => tr("raw key"),
            5 => return Some(format!("{} #{}", tr("token id"), i.index)),
            _ => tr("raw value"),
        };
        Some(format!("{what} L{} #{} · {:+.3}", i.layer, i.index, i.value))
    }

    fn visible(&self, n: &Node, hidden: &HashSet<&str>, iso: Option<&HashSet<&str>>) -> bool {
        !hidden.contains(n.id.as_str()) && iso.is_none_or(|i| i.contains(n.id.as_str()))
    }

    fn colour_of(&self, n: &Node, ui: &Ui, layers: usize) -> Color {
        match self.colour {
            ColourBy::Scene => rgb(n.color),
            ColourBy::Kind => {
                let h = n.kind.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32));
                ui.theme.palette[(h % 8) as usize]
            }
            ColourBy::Value => {
                let m = n.values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                ui.theme.sequential((m / (1.0 + m)).clamp(0.0, 1.0))
            }
            ColourBy::Layer => match n.pick.layer {
                Some(l) => ui.theme.sequential(l as f32 / layers.max(1) as f32),
                None => ui.theme.muted,
            },
        }
    }

    fn camera(&self, r: Rect) -> Cam {
        let focal = r.h.min(r.w) * 1.1;
        let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
        if self.first_person {
            let (y, p) = self.look;
            let fwd = [p.cos() * y.sin(), p.sin(), p.cos() * y.cos()];
            let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
            let up = cross(right, fwd);
            return Cam { eye: self.eye, right, up, fwd, focal, cx, cy };
        }
        // Flat (the app's 2-D switch): straight on from so far away that depth no longer shows.
        if crate::dims::flat() {
            let far = 60.0;
            let eye = [self.target[0], self.target[1], self.target[2] + self.dist * far];
            return Cam { eye, right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fwd: [0.0, 0.0, -1.0], focal: focal * far, cx, cy };
        }
        let (y, p) = (self.yaw, self.pitch);
        let eye = [self.target[0] + self.dist * p.cos() * y.sin(), self.target[1] + self.dist * p.sin(), self.target[2] + self.dist * p.cos() * y.cos()];
        let fwd = norm(sub(self.target, eye));
        let right = norm(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        Cam { eye, right, up, fwd, focal, cx, cy }
    }

    fn input(&mut self, ui: &mut Ui, r: Rect, controls: &[Rect], cam: &Cam, dt: f32) {
        let (mx, my) = ui.input.mouse;
        let over = ui.hover(r) && !controls.iter().any(|c| c.contains(mx, my));
        let dt = dt.clamp(0.0, 0.1);
        // Keyboard: WASD / arrows walk or orbit, Q/E down/up, F first person, Esc back to orbit,
        // U/R undo/redo, I isolate, H hide, P pin, 0 show all. Only while nothing has focus.
        if ui.state.focus.is_none() && !ui.input.command {
            let text = ui.input.text.clone();
            let speed = if ui.input.shift { 1.6 } else { 0.6 } * dt * 4.0;
            let mut mv = [0.0f32; 3];
            for ch in text.chars() {
                match ch {
                    'w' | 'W' => mv[2] += 1.0,
                    's' | 'S' => mv[2] -= 1.0,
                    'a' | 'A' => mv[0] -= 1.0,
                    'd' | 'D' => mv[0] += 1.0,
                    'q' | 'Q' => mv[1] -= 1.0,
                    'e' | 'E' => mv[1] += 1.0,
                    'f' | 'F' => self.first_person = !self.first_person,
                    'u' => {
                        self.undo();
                    }
                    'r' => {
                        self.redo();
                    }
                    'i' => {
                        let _ = self.op("isolate", &modeldive_core::Json::object());
                    }
                    'h' => {
                        let _ = self.op("hide", &modeldive_core::Json::object());
                    }
                    'p' => {
                        let _ = self.op("pin", &modeldive_core::Json::object());
                    }
                    '0' => {
                        let _ = self.op("show_all", &modeldive_core::Json::object());
                    }
                    _ => {}
                }
            }
            for k in &ui.input.keys {
                match k {
                    Key::Up => mv[2] += 1.0,
                    Key::Down => mv[2] -= 1.0,
                    Key::Escape => self.first_person = false,
                    _ => {}
                }
            }
            if mv != [0.0; 3] {
                if self.first_person {
                    let step = |v: [f32; 3], s: f32| v.map(|c| c * s * speed);
                    let fwd = [cam.fwd[0], 0.0, cam.fwd[2]];
                    for (v, s) in [(fwd, mv[2]), (cam.right, mv[0]), ([0.0, 1.0, 0.0], mv[1])] {
                        let d = step(v, s);
                        self.eye = [self.eye[0] + d[0], self.eye[1] + d[1], self.eye[2] + d[2]];
                    }
                } else {
                    self.yaw -= mv[0] * 0.08;
                    self.pitch = (self.pitch + mv[1] * 0.08).clamp(-1.4, 1.4);
                    self.dist = (self.dist * (1.0 - mv[2] * 0.08)).clamp(0.05, 50.0);
                }
            }
        }
        // Hover pick.
        self.hover = None;
        if over {
            let mut best = f32::MAX;
            let mut best_rad = -1.0f32;
            if let Some(sc) = &self.scene {
                for &(i, x, y, rad) in &self.picks {
                    // Nearest relative to the part's size; ties favour larger handles so a big
                    // handle drawn over a small point (the steering tip on its token) wins even
                    // dead-centre on the point.
                    let r = rad.max(5.0);
                    let d = ((x - mx).powi(2) + (y - my).powi(2)).sqrt() / r;
                    if d < 1.0 && (d < best - 1e-4 || ((d - best).abs() <= 1e-4 && r >= best_rad)) {
                        best = d;
                        best_rad = r;
                        self.hover = sc.nodes.get(i).map(|n| n.id.clone());
                    }
                }
            }
            if std::env::var("MODELDIVE_DEBUG_PICK").is_ok() && (ui.input.pressed || ui.input.down) {
                let near = self.picks.iter().map(|&(i, x, y, rad)| (((x - mx).powi(2) + (y - my).powi(2)).sqrt(), rad, i)).min_by(|a, b| a.0.total_cmp(&b.0));
                eprintln!("pick at {mx:.1},{my:.1}: hover {:?}, {} picks, nearest {near:?}", self.hover, self.picks.len());
            }
            let wheel = ui.input.scroll.1;
            if wheel != 0.0 || ui.input.zoom != 0.0 {
                if self.first_person {
                    let s = -wheel * 0.004 + ui.input.zoom;
                    self.eye = [0, 1, 2].map(|k| self.eye[k] + cam.fwd[k] * s);
                } else {
                    // Zoom toward the cursor: the orbit target slides toward the point under the
                    // pointer at the target's depth by the same fraction the distance shrinks.
                    let before = self.dist;
                    self.dist = (self.dist * (wheel * 0.004).exp() * (1.0 - ui.input.zoom)).clamp(0.05, 50.0);
                    let shrink = 1.0 - self.dist / before.max(1e-6);
                    if over && shrink.abs() > 1e-6 {
                        let (sx, sy) = ((mx - cam.cx) / cam.focal, (cam.cy - my) / cam.focal);
                        let under = [0, 1, 2].map(|k| self.target[k] + (cam.right[k] * sx + cam.up[k] * sy) * before);
                        self.target = [0, 1, 2].map(|k| self.target[k] + (under[k] - self.target[k]) * shrink);
                    }
                }
            }
            if ui.input.double && !self.double_focus {
                let _ = self.op("reset", &modeldive_core::Json::object());
            } else if ui.input.right {
                self.pan = Some((mx, my));
            } else if ui.input.pressed {
                self.pressed_at = Some(Instant::now());
                if ui.input.event_time > 0.0 {
                    self.lat_pending = Some((ui.input.event_time, self.frame_no));
                }
                if ui.input.option || (ui.input.shift && self.hover.is_none()) {
                    // Alt/Option-drag or Shift-drag on empty space pans the camera target/eye.
                    self.pan = Some((mx, my));
                } else {
                    self.dense_hit = if self.hover.is_none() && !self.dense_pts.is_empty() { self.pick_dense(cam, mx, my).map(|t| (t, (mx, my))) } else { None };
                    if let Some(h) = self.hover.clone() {
                        // Click selects (shift adds); dragging a part grabs it.
                        self.push();
                        if ui.input.shift {
                            if let Some(p) = self.edit.selected.iter().position(|x| *x == h) {
                                self.edit.selected.remove(p);
                            } else {
                                self.edit.selected.push(h.clone());
                            }
                        } else {
                            self.edit.selected = vec![h.clone()];
                        }
                        let base = self.node(&h).map(|n| n.p).unwrap_or_default();
                        let z = cam.at(base).map_or(1.0, |p| p.2);
                        self.grab = Some(Grab { id: h, from: (mx, my), scale: z / cam.focal, base });
                    } else {
                        self.drag = Some((mx, my));
                    }
                }
            }
        }
        if let Some((lx, ly)) = self.pan {
            if !ui.input.down && !ui.input.right {
                self.pan = None;
            } else {
                let (dx, dy) = (mx - lx, my - ly);
                let scale = (if self.first_person { 1.5 } else { self.dist }) / cam.focal.max(1.0);
                let shift = [0, 1, 2].map(|k| -cam.right[k] * dx * scale + cam.up[k] * dy * scale);
                if self.first_person {
                    for k in 0..3 {
                        self.eye[k] += shift[k];
                    }
                } else {
                    for k in 0..3 {
                        self.target[k] += shift[k];
                    }
                }
                self.pan = Some((mx, my));
                ui.set_cursor(Cursor::Grab);
            }
        }
        if let Some(g) = &self.grab {
            if !ui.input.down {
                self.grab = None;
            } else {
                let (dx, dy) = ((mx - g.from.0) * g.scale, (my - g.from.1) * g.scale);
                let off = [0, 1, 2].map(|k| cam.right[k] * dx - cam.up[k] * dy);
                let e = self.offsets.entry(g.id.clone()).or_insert(([0.0; 3], [0.0; 3]));
                e.0 = off;
                e.1 = [0.0; 3];
                let _ = g.base;
                ui.set_cursor(Cursor::Grab);
            }
        }
        if let Some((lx, ly)) = self.drag {
            if !ui.input.down {
                self.drag = None;
            } else {
                let (dx, dy) = (mx - lx, my - ly);
                if self.first_person {
                    self.look.0 -= dx * 0.005;
                    self.look.1 = (self.look.1 - dy * 0.005).clamp(-1.45, 1.45);
                } else {
                    self.yaw -= dx * 0.008;
                    self.pitch = (self.pitch + dy * 0.008).clamp(-1.4, 1.4);
                }
                self.drag = Some((mx, my));
                ui.set_cursor(Cursor::Grab);
            }
        }
        // Springs: released parts swing back (critically under-damped, k 90, c 9).
        let grabbed = self.grab.as_ref().map(|g| g.id.clone());
        self.offsets.retain(|id, (o, v)| {
            if Some(id) == grabbed.as_ref() {
                return true;
            }
            for k in 0..3 {
                let a = -90.0 * o[k] - 9.0 * v[k];
                v[k] += a * dt;
                o[k] += v[k] * dt;
            }
            dot(*o, *o) > 1e-8 || dot(*v, *v) > 1e-6
        });
    }

    pub fn animating(&self) -> bool {
        self.morph < 1.0 || !self.offsets.is_empty() || self.drag.is_some() || self.pan.is_some() || self.grab.is_some() || self.spin != 0.0 || self.lat_pending.is_some()
    }

    /// Draw the scene in `r`. `controls` are overlay rects the pointer does not steer through.
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, controls: &[Rect], dt: f32) {
        crate::dims::note_stage();
        let t0 = Instant::now();
        let resized = (self.last_rect.w - r.w).abs() > 1.0 || (self.last_rect.h - r.h).abs() > 1.0;
        self.last_rect = r;
        if !self.first_person && (self.fit || (resized && self.fitted == Some((self.target, self.dist)))) {
            self.fit_stage(r);
            self.fit = false;
        }
        let th = ui.theme;
        let (page, ink, muted) = (th.page, th.ink, th.muted);
        let Some(sc) = self.scene.clone() else {
            ui.canvas.fill_rect(r, page);
            ui.label_center(r, &tr("Run a prompt to build the 3-D scene"), 13.0, Font::Medium, muted);
            return;
        };
        if self.spin != 0.0 && !self.first_person {
            self.yaw += self.spin * dt.clamp(0.0, 0.1);
        }
        // Timeline scrubber (bottom of the stage): its own control, not a camera drag.
        let bar = self.timeline_bar(r);
        let mut controls = controls.to_vec();
        if let Some(b) = bar {
            controls.push(b);
            self.scrub(ui, b);
        }
        let controls = &controls[..];
        let cam0 = self.camera(r);
        self.input(ui, r, controls, &cam0, dt);
        let cam = self.camera(r);
        self.morph = (self.morph + dt.clamp(0.0, 0.1) / 0.35).min(1.0);
        let ease = 1.0 - (1.0 - self.morph).powi(3);
        let edit = self.edit.clone();
        let hidden: HashSet<&str> = edit.hidden.iter().map(String::as_str).collect();
        let iso: Option<HashSet<&str>> = edit.isolated.as_ref().map(|v| v.iter().map(String::as_str).collect());
        let selected: HashSet<&str> = edit.selected.iter().map(String::as_str).collect();
        let pinned: HashSet<&str> = edit.pinned.iter().map(String::as_str).collect();
        let layers = sc.nodes.iter().filter_map(|n| n.pick.layer).max().unwrap_or(0) + 1;
        // World positions this frame (morph + spring offsets).
        let pos: Vec<[f32; 3]> = sc
            .nodes
            .iter()
            .map(|n| {
                let mut p = n.p;
                if ease < 1.0 {
                    if let Some(q) = self.prev.get(&n.id) {
                        p = [0, 1, 2].map(|k| q[k] + (n.p[k] - q[k]) * ease);
                    }
                }
                if let Some((o, _)) = self.offsets.get(&n.id) {
                    p = [p[0] + o[0], p[1] + o[1], p[2] + o[2]];
                }
                p
            })
            .collect();
        let index: HashMap<&str, usize> = sc.nodes.iter().enumerate().map(|(i, n)| (n.id.as_str(), i)).collect();
        let far = (self.dist * 2.5).max(3.0);
        let fog = |z: f32| ((z - 0.3) / far).clamp(0.0, 0.8);
        let light = norm([-0.4, 0.8, 0.45]);
        let gpu = self.gpu_frame(ui, r, &sc, &cam, ease, far, light, layers, iso.is_some());
        if gpu {
            self.gpu_overlay(ui, r, &sc, &cam, &pos, &hidden, iso.as_ref(), &selected, &pinned);
            if let Some((t, (x, y))) = &self.dense_hit {
                let w = ui.text_width(t, 10.0, Font::Medium) + 12.0;
                let b = Rect::new((x + 10.0).min(r.right() - w - 4.0), y - 24.0, w, 18.0);
                ui.canvas.fill_round_rect(b, 4.0, th.surface.with_alpha(0.92));
                ui.label(b.pad(6.0, 0.0, 0.0, 0.0), t, 10.0, Font::Medium, th.ink);
            }
        } else {
        // Background: theme page with a soft vertical wash (horizon).
        ui.canvas.fill_rect(r, page);
        // Horizon wash: one band (full-screen alpha passes are what the CPU canvas pays for).
        if !self.quiet {
            ui.canvas.fill_rect(Rect::new(r.x, r.y + r.h * 0.45, r.w, r.h * 0.3), th.wash.with_alpha(0.25));
        }

        // Ribbons first (behind the bodies they join): arcs as tapered polylines.
        for e in &sc.edges {
            let (Some(&a), Some(&b)) = (index.get(e.a.as_str()), index.get(e.b.as_str())) else { continue };
            if !self.visible(&sc.nodes[a], &hidden, iso.as_ref()) || !self.visible(&sc.nodes[b], &hidden, iso.as_ref()) {
                continue;
            }
            let (pa, pb) = (pos[a], pos[b]);
            let seg = if e.arc != 0.0 { 10 } else { 1 };
            let mut pts = Vec::with_capacity(seg + 1);
            let mut zsum = 0.0;
            for i in 0..=seg {
                let t = i as f32 / seg as f32;
                let lift = e.arc * 4.0 * t * (1.0 - t);
                let p = [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t + lift, pa[2] + (pb[2] - pa[2]) * t];
                if let Some(s) = cam.at(p) {
                    pts.push((s.0, s.1));
                    zsum += s.2;
                }
            }
            if pts.len() < 2 {
                continue;
            }
            let z = zsum / pts.len() as f32;
            let hot = selected.contains(e.a.as_str()) || selected.contains(e.b.as_str());
            let col = rgb(e.color).mix(page, fog(z));
            let w = (0.6 + e.w * 2.4) * (1.5 / z).clamp(0.4, 2.5);
            if hot {
                ui.canvas.polyline(&pts, w * 3.5, col.with_alpha(0.18));
            }
            ui.canvas.polyline(&pts, w, col.with_alpha((0.25 + 0.6 * e.w) * if hot { 1.0 } else { 0.8 }));
        }

        // Bodies, far to near.
        let mut order: Vec<(f32, usize, f32, f32)> = Vec::with_capacity(sc.nodes.len());
        for (i, n) in sc.nodes.iter().enumerate() {
            if !self.visible(n, &hidden, iso.as_ref()) {
                continue;
            }
            if let Some((x, y, z)) = cam.at(pos[i]) {
                if r.inset(-40.0).contains(x, y) {
                    // A floor seen from above lies behind everything that stands on it.
                    let floor = n.cells.is_empty() && n.box_size.is_some_and(|h| h[1] < 0.1 * h[0].min(h[2]) && h[0] * h[2] > 0.01) && cam.eye[1] > pos[i][1];
                    let z = if floor { n.box_size.map_or(z, |h| z + (h[0] * h[0] + h[2] * h[2]).sqrt()) } else { z };
                    order.push((z, i, x, y));
                }
            }
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.picks.clear();
        self.drawn = order.len();
        let dim = !selected.is_empty() || iso.is_some();
        for &(z, i, x, y) in &order {
            let n = &sc.nodes[i];
            let sel = selected.contains(n.id.as_str());
            let hov = self.hover.as_deref() == Some(n.id.as_str());
            let base = self.colour_of(n, ui, layers).mix(page, fog(z));
            let a = n.alpha * if dim && !sel && iso.is_none() { 0.45 } else { 1.0 };
            let rad = n.size * cam.focal / z;
            if let Some(h) = n.box_size {
                // Panels take the theme's surface and show their real values in place.
                let fill = if n.kind == "panel" { th.surface.mix(page, fog(z)) } else { base };
                self.draw_box(ui, &cam, pos[i], h, fill, a, light, z, fog(z), page);
                if !n.cells.is_empty() && h[0] * cam.focal / z > 14.0 {
                    let mut cells: Vec<(f32, &crate::xr::scene::Cell)> = n.cells.iter().filter(|c| (c.d[1] > 0.0) == (cam.eye[1] > pos[i][1])).map(|c| {
                        let v = sub([pos[i][0] + c.d[0], pos[i][1] + c.d[1], pos[i][2] + c.d[2]], cam.eye);
                        // What the others stand on comes first.
                        (if c.h[0] > h[0] * 0.9 { f32::MAX } else { dot(v, v) }, c)
                    }).collect();
                    cells.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for (_, c) in cells {
                        let at = [pos[i][0] + c.d[0], pos[i][1] + c.d[1], pos[i][2] + c.d[2]];
                        self.draw_box(ui, &cam, at, c.h, Color::rgb(c.c[0], c.c[1], c.c[2]).mix(page, fog(z)), a, light, z, fog(z), page);
                    }
                }
                if n.kind == "panel" && !n.values.is_empty() {
                    let (w, hh) = (h[0] * cam.focal / z, h[1] * cam.focal / z);
                    if w > 6.0 && hh > 4.0 {
                        let vr = Rect::new(x - w * 0.9, y - hh * 0.8, w * 1.8, hh * 1.6);
                        let m = n.values.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                        if let Some([gr, gc]) = n.grid {
                            let (gr, gc) = (gr.max(1) as usize, gc.max(1) as usize);
                            let (cw, ch) = (vr.w / gc as f32, vr.h / gr as f32);
                            for (k, v) in n.values.iter().enumerate().take(gr * gc) {
                                let c = th.sequential((v.abs() / m).clamp(0.0, 1.0)).mix(page, fog(z));
                                ui.canvas.fill_rect(Rect::new(vr.x + (k % gc) as f32 * cw, vr.y + (k / gc) as f32 * ch, cw + 0.5, ch + 0.5), c);
                            }
                        } else {
                            let k = n.values.len().min(vr.w.max(1.0) as usize).max(1);
                            let bw = vr.w / k as f32;
                            for j in 0..k {
                                let v = n.values[j * n.values.len() / k] / m;
                                let bh = v.abs() * vr.h;
                                ui.canvas.fill_rect(Rect::new(vr.x + j as f32 * bw, vr.bottom() - bh, bw.max(1.0), bh.max(0.5)), th.diverge[usize::from(v >= 0.0)].mix(page, fog(z)));
                            }
                        }
                    }
                }
                let rr = (h[0].max(h[1]) * cam.focal / z).max(4.0);
                self.picks.push((i, x, y, rr));
                if sel || hov {
                    let w = h[0] * cam.focal / z;
                    let hh = h[1] * cam.focal / z;
                    ui.canvas.stroke_round_rect(Rect::new(x - w - 3.0, y - hh - 3.0, 2.0 * w + 6.0, 2.0 * hh + 6.0), 4.0, if sel { 2.0 } else { 1.0 }, th.selection);
                }
            } else if rad < 1.6 {
                // Dense fields (neurons, channels): glowing points.
                ui.canvas.point(x, y, rad.max(0.9) * 1.4, base.with_alpha(a * 0.85));
                self.picks.push((i, x, y, 3.0));
            } else {
                // Shaded sphere: rim, body, lit cap, specular glint; glow when chosen.
                if sel || hov {
                    ui.canvas.fill_circle(x, y, rad * 2.2, th.selection.with_alpha(0.16));
                    ui.canvas.fill_circle(x, y, rad * 1.5, th.selection.with_alpha(0.22));
                }
                let shade = base.mix(Color::hex(0x000000), 0.45 * (1.0 - fog(z)));
                ui.canvas.fill_circle(x, y, rad, shade.with_alpha(a));
                let (lx, ly) = (-light[0] * rad * 0.28, -light[1] * rad * 0.28);
                ui.canvas.fill_circle(x + lx * 0.5, y + ly * 0.5, rad * 0.82, base.with_alpha(a));
                ui.canvas.fill_circle(x + lx, y + ly, rad * 0.5, base.mix(Color::hex(0xffffff), 0.25 * (1.0 - fog(z))).with_alpha(a));
                if rad > 4.0 {
                    ui.canvas.fill_circle(x + lx * 1.5, y + ly * 1.5, rad * 0.16, Color::hex(0xffffff).with_alpha(0.55 * a * (1.0 - fog(z))));
                }
                self.picks.push((i, x, y, rad));
            }
            if (pinned.contains(n.id.as_str()) || sel || (hov && !n.label.is_empty())) && !n.label.is_empty() && !matches!(sc.style.as_str(), "world" | "table") && super::f3d_labels::mode() != 2 {
                let w = ui.text_width(&n.label, 10.0, Font::Medium) + 10.0;
                let b = Rect::new(x + rad.max(4.0) + 4.0, y - 9.0, w, 18.0);
                ui.canvas.fill_round_rect(b, 4.0, th.surface.with_alpha(0.9));
                ui.label(b.pad(5.0, 0.0, 0.0, 0.0), &n.label, 10.0, Font::Medium, ink);
            }
        }
        }
        // `cloud` nodes (a whole vocabulary as points) on the CPU path: every k-th point, up to
        // 40,000 a frame, placed and coloured as the GPU dense points are.
        for n in sc.nodes.iter().filter(|n| n.kind == "cloud") {
            let count = n.values.len() / 3;
            let step = count.div_ceil(40_000).max(1);
            let rmax = n.values.chunks_exact(3).step_by(step).map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt()).fold(1e-9f32, f32::max);
            for g in n.values.chunks_exact(3).step_by(step) {
                let p = crate::xr::spaces::flat([g[0], g[1], g[2]]);
                if let Some((x, y, z)) = cam.at(p) {
                    if r.contains(x, y) {
                        let t = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt() / rmax;
                        ui.canvas.point(x, y, (0.0012 * cam.focal / z).clamp(0.6, 3.0), th.sequential(0.15 + 0.8 * t).mix(page, fog(z)).with_alpha(0.7));
                    }
                }
            }
        }
        if matches!(sc.style.as_str(), "world" | "table") {
            let vis = |i: usize| self.visible(&sc.nodes[i], &hidden, iso.as_ref()) && !(sc.family == "way" && covered(&sc, &pos, cam.eye, i));
            let kept = |id: &str| selected.contains(id) || pinned.contains(id);
            super::f3d_labels::draw(ui, r, controls, &sc, &pos, &vis, &|p| cam.at(p), self.hover.as_deref(), &kept);
        }
        // Inspector for the first selected part; buttons are the same ops as the action.
        let insp = self.edit.selected.first().filter(|_| !self.quiet).and_then(|id| sc.nodes.iter().find(|n| n.id == *id)).cloned();
        let mut ctl: Vec<Rect> = controls.to_vec();
        if let Some(n) = insp {
            let pr = Rect::new(r.x + 10.0, r.y + 10.0, 270.0f32.min(r.w * 0.45), 210.0f32.min(r.h - 20.0));
            ctl.push(pr);
            ui.canvas.fill_round_rect(pr, 8.0, th.surface.with_alpha(0.94));
            ui.canvas.stroke_round_rect(pr, 8.0, 1.0, th.border);
            let inner = pr.inset(10.0);
            ui.label(Rect::new(inner.x, inner.y, inner.w, 16.0), &format!("{} · {}", n.label, n.kind), 12.0, Font::Medium, ink);
            let more = if self.edit.selected.len() > 1 { trf("{} selected", &[&self.edit.selected.len()]) } else { String::new() };
            ui.label(Rect::new(inner.x, inner.y + 17.0, inner.w, 14.0), &more, 10.0, Font::Mono, muted);
            let info: String = n.info.lines().take(3).collect::<Vec<_>>().join(" · ");
            ui.paragraph(Rect::new(inner.x, inner.y + 32.0, inner.w, 40.0), &info, 10.0, Font::Regular, th.ink2);
            // Values: a bar strip.
            if !n.values.is_empty() {
                let vr = Rect::new(inner.x, inner.y + 76.0, inner.w, 34.0);
                let m = n.values.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let k = n.values.len().min(inner.w as usize);
                let bw = vr.w / k as f32;
                for j in 0..k {
                    let v = n.values[j * n.values.len() / k] / m;
                    let h = v.abs() * vr.h * 0.5;
                    let y0 = if v >= 0.0 { vr.y + vr.h * 0.5 - h } else { vr.y + vr.h * 0.5 };
                    ui.canvas.fill_rect(Rect::new(vr.x + j as f32 * bw, y0, bw.max(1.0), h.max(0.5)), th.diverge[if v >= 0.0 { 1 } else { 0 }]);
                }
            }
            let ops: [(&str, &str); 8] = [(mark("Isolate"), "isolate"), (mark("Hide"), "hide"), (mark("Pin"), "pin"), (mark("Walk here"), "walk"), (mark("Ablate"), "ablate"), (mark("Steer +"), "steer"), (mark("Steer −"), "steer-"), (mark("Patch"), "patch")];
            let bw = (inner.w - 6.0) / 4.0;
            for (j, (label, op)) in ops.iter().enumerate() {
                let b = Rect::new(inner.x + (j % 4) as f32 * (bw + 2.0), inner.y + 118.0 + (j / 4) as f32 * 28.0, bw, 24.0);
                let enabled = match *op {
                    "ablate" => n.pick.layer.is_some(),
                    "steer" | "steer-" => n.pick.layer.is_some() && n.pick.unit.is_some() && n.kind == "neuron",
                    "patch" => n.pick.layer.is_some() && !self.patch_source.is_empty(),
                    _ => true,
                };
                if ui.button_enabled(b, &tr(label), ButtonKind::Normal, enabled) {
                    let args = if *op == "steer-" { modeldive_core::obj! { "scale" => -4.0 } } else { modeldive_core::Json::object() };
                    let _ = self.op(op.trim_end_matches('-'), &args);
                }
            }
        }
        // Status line: how many parts, and how to move. Only what fits beside the "Labels" button.
        // Each piece is drawn as its own run so a right-to-left language keeps the reading order
        // (Arabic words with Latin "WASD", numbers and "ms" in one string reorder badly).
        let count = trf("{} parts", &[&self.drawn]);
        {
            use modeldive_ui::a11y::{Node, Role};
            let mut n = Node::new(modeldive_ui::id("scene-3d"), Role::Image, &tr("3-D scene"), r);
            n.value = Some(count.clone());
            ui.a11y_node(n);
        }
        let parts = if self.first_person {
            [count, tr("drag to look around"), tr("W A S D to walk"), tr("F to go back outside")]
        } else {
            [count, tr("drag to turn"), tr("scroll to come closer"), tr("click a part to read it")]
        };
        let (y, rtl) = (r.bottom() - 24.0, ui.state.rtl || crate::lang::rtl());
        let mut room = r.w - 150.0;
        let mut x = if rtl { r.right() - 10.0 } else { r.x + 10.0 };
        for (k, p) in parts.iter().enumerate().take(if self.guided { 1 } else { 4 }) {
            let p = if k > 0 { format!("·  {p}") } else { p.clone() };
            let w = ui.text_width(&p, 11.0, Font::Regular).ceil() + 4.0;
            room -= w + 6.0;
            if room < 0.0 {
                break;
            }
            let b = if rtl { Rect::new(x - w, y, w, 16.0) } else { Rect::new(x, y, w, 16.0) };
            ui.label(b, &p, 11.0, Font::Regular, muted);
            x += if rtl { -(w + 6.0) } else { w + 6.0 };
        }
        // Accessibility: selected and pinned parts are Tab stops; activating one selects it.
        if let Some(sc) = &self.scene {
            let mut stops = Vec::new();
            for &(i, px, py, rad) in &self.picks {
                let n = &sc.nodes[i];
                let sel = self.edit.selected.contains(&n.id);
                if sel || self.edit.pinned.contains(&n.id) {
                    stops.push((n.id.clone(), format!("{} · {}", n.label, n.kind), Rect::new(px - rad.max(6.0), py - rad.max(6.0), 2.0 * rad.max(6.0), 2.0 * rad.max(6.0)), sel));
                }
            }
            for (id, label, b, sel) in stops {
                if ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &label, sel) {
                    self.push();
                    self.edit.selected = vec![id];
                }
            }
        }
        if let Some(b) = bar {
            self.draw_timeline(ui, b);
        }
        if let Some(p) = self.pressed_at.take() {
            self.latency_ms = p.elapsed().as_secs_f32() * 1000.0;
        }
        self.measure();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.frames.push(ms);
        if self.frames.len() > 240 {
            self.frames.remove(0);
        }
        if self.animating() {
            ui.state.animating = true;
        }
    }

    /// Draw the 3-D part of the frame on the GPU into `r` (pasted into the canvas). False when
    /// the GPU path is off or failed (the CPU path then draws).
    #[allow(clippy::too_many_arguments)]
    fn gpu_frame(&mut self, ui: &mut Ui, r: Rect, sc: &Arc<Scene>, cam: &Cam, ease: f32, far: f32, light: [f32; 3], layers: usize, isolating: bool) -> bool {
        if !self.gpu_tried {
            self.gpu_tried = true;
            self.gpu = if modeldive_engine::gpu::gpu_disabled() { None } else { SceneGpu::new() };
            if self.gpu.is_some() {
                self.backend = Backend::Metal;
            }
        }
        if self.backend != Backend::Metal || self.gpu.is_none() {
            return false;
        }
        let th = ui.theme;
        // Static buffers: only when the scene, colour mode or theme change.
        let key = (Arc::as_ptr(sc) as usize, self.colour.name(), th.dark, self.built.to_bits());
        if key != self.gpu_key {
            let mut inst = Vec::with_capacity(sc.nodes.len());
            let (mut sph, mut boxes) = (Vec::new(), Vec::new());
            let mut atlas: Vec<f32> = Vec::new();
            let mut rows = 0usize;
            for (i, n) in sc.nodes.iter().enumerate() {
                let c = self.colour_of(n, ui, layers);
                let kind = match n.box_size {
                    Some(_) if n.kind == "panel" => 2,
                    Some(_) => 1,
                    None => 0,
                };
                let mut g = GInst { p: n.p, size: n.size, q: self.prev.get(&n.id).copied().unwrap_or(n.p), kind, h: n.box_size.unwrap_or([0.0; 3]), color: pack_rgba(c.r, c.g, c.b, 1.0), alpha: n.alpha.clamp(0.0, 1.0), row: -1, grid: 0, nvals: 0 };
                if kind == 2 && !n.values.is_empty() {
                    let m = n.values.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                    let k = n.values.len().min(ATLAS_W);
                    atlas.extend(n.values[..k].iter().map(|v| v / m));
                    atlas.resize((rows + 1) * ATLAS_W, 0.0);
                    g.row = rows as i32;
                    rows += 1;
                    g.nvals = k as u32;
                    if let Some([gr, gc]) = n.grid {
                        g.grid = (gr.max(1) as u32) << 16 | gc.max(1) as u32;
                    }
                }
                if kind == 0 {
                    sph.push(i as u32);
                } else {
                    boxes.push(i as u32);
                }
                inst.push(g);
            }
            // What parts are built of: boxes of their own that do what their part does.
            self.gpu_kids.clear();
            for (i, n) in sc.nodes.iter().enumerate().filter(|(_, n)| !n.cells.is_empty()) {
                let was = inst[i].q;
                for c in &n.cells {
                    let at = |p: [f32; 3]| [p[0] + c.d[0], p[1] + c.d[1], p[2] + c.d[2]];
                    boxes.push(inst.len() as u32);
                    self.gpu_kids.push(i as u32);
                    inst.push(GInst { p: at(n.p), q: at(was), size: c.h[1], kind: 3, h: c.h, color: pack_rgba(f32::from(c.c[0]) / 255.0, f32::from(c.c[1]) / 255.0, f32::from(c.c[2]) / 255.0, 1.0), alpha: n.alpha.clamp(0.0, 1.0), row: -1, grid: 0, nvals: 0 });
                }
            }
            if rows == 0 {
                atlas.resize(ATLAS_W, 0.0);
            }
            let index: HashMap<&str, u32> = sc.nodes.iter().enumerate().map(|(i, n)| (n.id.as_str(), i as u32)).collect();
            let segs: Vec<GSeg> = sc
                .edges
                .iter()
                .filter_map(|e| Some(GSeg { a: *index.get(e.a.as_str())?, b: *index.get(e.b.as_str())?, arc: e.arc, w: e.w, color: pack_rgba(e.color[0] as f32 / 255.0, e.color[1] as f32 / 255.0, e.color[2] as f32 / 255.0, 1.0), _pad: [0; 3] }))
                .collect();
            let ok = self.gpu.as_mut().is_some_and(|g| g.set_static(&inst, &sph, &boxes, &segs, &atlas, rows.max(1)));
            if !ok {
                self.backend = Backend::Cpu;
                return false;
            }
            self.gpu_key = key;
            self.gpu_sig = 0;
            self.gpu_off.clear();
            self.gpu_uploads.0 += 1;
        }
        // Flags: rewritten only when what they encode changes.
        let sig = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (&self.edit.selected, &self.edit.hidden, &self.edit.isolated, &self.edit.pinned, &self.hover, self.gpu_uploads.0).hash(&mut h);
            h.finish() | 1
        };
        let dim_any = !self.edit.selected.is_empty() || isolating;
        let Some(g) = self.gpu.as_mut() else { return false };
        let d = g.dyn_mut();
        if sig != self.gpu_sig {
            let hidden: HashSet<&str> = self.edit.hidden.iter().map(String::as_str).collect();
            let iso: Option<HashSet<&str>> = self.edit.isolated.as_ref().map(|v| v.iter().map(String::as_str).collect());
            let selected: HashSet<&str> = self.edit.selected.iter().map(String::as_str).collect();
            let pinned: HashSet<&str> = self.edit.pinned.iter().map(String::as_str).collect();
            let dim = !selected.is_empty() && self.gpu_kids.is_empty() || isolating;
            for (k, n) in sc.nodes.iter().enumerate().take(d.len()) {
                let id = n.id.as_str();
                let sel = selected.contains(id);
                let mut f = 0;
                if sel {
                    f |= F_SEL;
                }
                if self.hover.as_deref() == Some(id) {
                    f |= F_HOVER;
                }
                if hidden.contains(id) || iso.as_ref().is_some_and(|i| !i.contains(id)) {
                    f |= F_HIDDEN;
                }
                if dim && !sel && !isolating {
                    f |= F_DIM;
                }
                if pinned.contains(id) {
                    f |= F_PIN;
                }
                d[k].flags = f;
            }
            self.gpu_sig = sig;
            self.gpu_uploads.1 += 1;
        }
        // Offsets: only the parts that move (and the ones that just stopped).
        for &k in &self.gpu_off {
            if let Some(x) = d.get_mut(k) {
                x.off = [0.0; 3];
            }
        }
        self.gpu_off.clear();
        if !self.offsets.is_empty() {
            for (k, n) in sc.nodes.iter().enumerate().take(d.len()) {
                if let Some((o, _)) = self.offsets.get(&n.id) {
                    d[k].off = *o;
                    self.gpu_off.push(k);
                }
            }
        }
        for (j, &k) in self.gpu_kids.iter().enumerate() {
            let own = d[k as usize];
            if let Some(x) = d.get_mut(sc.nodes.len() + j) {
                *x = GDyn { off: own.off, flags: own.flags & !(F_SEL | F_HOVER) };
            }
        }
        let _: &[GDyn] = d;
        // Frame constants and the pixel box of `r`.
        let s = ui.canvas.scale;
        let x0 = (r.x * s).floor().max(0.0) as usize;
        let y0 = (r.y * s).floor().max(0.0) as usize;
        let x1 = ((r.right() * s).ceil().max(0.0) as usize).min(ui.canvas.w);
        let y1 = ((r.bottom() * s).ceil().max(0.0) as usize).min(ui.canvas.h);
        if x0 >= x1 || y0 >= y1 {
            return true;
        }
        let c4 = |c: Color| [c.r, c.g, c.b, c.a];
        let v3 = |a: [f32; 3], w: f32| [a[0], a[1], a[2], w];
        let mut ramp = [[0.0; 4]; 8];
        for (k, e) in ramp.iter_mut().enumerate() {
            *e = c4(th.sequential(k as f32 / 7.0));
        }
        let u = Uniforms {
            eye: v3(cam.eye, cam.focal * s),
            right: v3(cam.right, ease),
            up: v3(cam.up, far),
            fwd: v3(cam.fwd, s),
            vp: [(x1 - x0) as f32, (y1 - y0) as f32, cam.cx * s - x0 as f32, cam.cy * s - y0 as f32],
            light: [dot(light, cam.right), dot(light, cam.up), dot(light, cam.fwd), if th.dark { 1.0 } else { 0.0 }],
            light_w: v3(light, 0.0),
            page: c4(th.page),
            sel: c4(th.selection),
            surface: c4(th.surface),
            wash: c4(if self.quiet { th.page } else { th.wash }),
            ramp,
            div: [c4(th.diverge[0]), c4(th.diverge[1])],
            // time, dim amount, (old halo bloom: off, the blur chain replaces it), opacity of
            // dimmed parts (drawn as order-independent transparency).
            misc: [0.0, 0.55, 0.0, 0.28],
        };
        // Dense fields: uploaded when the data, scene or theme change; level of detail from the
        // projected spacing of the neuron sheets (~0.003 world units apart).
        let dkey = (Arc::as_ptr(sc) as usize, th.dark, self.dense.neurons.len() + self.dense.residual.len() * 1000 + self.dense.kv.len() * 1_000_000);
        if dkey != self.dense_key {
            self.dense_key = dkey;
            self.build_dense(sc, ui);
            let pts = std::mem::take(&mut self.dense_pts);
            if let Some(g) = self.gpu.as_mut() {
                g.set_points(&pts);
            }
            self.dense_pts = pts;
        }
        let Some(g) = self.gpu.as_mut() else { return false };
        let d = if self.first_person { 0.6 } else { self.dist.max(0.05) };
        let spacing = 0.003 * cam.focal * s / d;
        let stride = if spacing >= 0.9 { 1 } else { ((0.9 / spacing).powi(2).ceil() as u32).clamp(1, 64) };
        g.points_draw = PtParams { stride, count: self.dense_pts.len() as u32, size: 0.0012, dim: if dim_any { 0.6 } else { 0.0 } };
        self.dense_drawn = (self.dense_pts.len().div_ceil(stride as usize), stride);
        g.bloom = if g.bloom == 0.8 && !th.dark { 0.55 } else { g.bloom };
        g.tag = self.frame_no;
        let (w, h) = (x1 - x0, y1 - y0);
        let rect = Rect::new(x0 as f32 / s, y0 as f32 / s, w as f32 / s, h as f32 / s);
        let ok = match modeldive_ui::surface::layer(rect, (w, h)) {
            // In a window: straight into the CAMetalLayer under the canvas; the canvas keeps the
            // box transparent so the window server shows the GPU frame through it.
            Some(layer) if g.present(layer, w, h, &u) => {
                ui.canvas.clear_px((x0, y0, x1, y1));
                true
            }
            _ => {
                let mut px = std::mem::take(&mut self.gpu_px);
                let ok = g.render(w, h, &u, &mut px);
                if ok {
                    ui.canvas.paste((x0, y0, x1, y1), &px);
                }
                self.gpu_px = px;
                ok
            }
        };
        self.gpu_ms = g.gpu_ms;
        if !ok {
            self.backend = Backend::Cpu;
        }
        ok
    }

    fn timeline_bar(&self, r: Rect) -> Option<Rect> {
        (self.timeline.tokens.len() > 1).then(|| Rect::new(r.x + 10.0, r.bottom() - 66.0, (r.w - 20.0).min(900.0), 22.0))
    }

    /// Press or drag on the timeline: show that token (Live moves the shared clock).
    fn scrub(&mut self, ui: &mut Ui, b: Rect) {
        let (mx, my) = ui.input.mouse;
        if ui.input.pressed && b.contains(mx, my) {
            self.scrubbing = true;
        }
        if !ui.input.down {
            self.scrubbing = false;
        }
        if self.scrubbing {
            let n = self.timeline.tokens.len();
            let rtl = ui.state.rtl || crate::lang::rtl();
            let t = ((mx - b.x) / b.w).clamp(0.0, 0.9999);
            let k = ((if rtl { 1.0 - t } else { t }) * n as f32) as usize;
            if Some(k) != self.timeline.head && !self.requests.contains(&Request::Seek(k)) {
                self.requests.retain(|r| !matches!(r, Request::Seek(_)));
                self.requests.push(Request::Seek(k));
                self.timeline.head = Some(k);
            }
            ui.set_cursor(Cursor::ResizeH);
        }
    }

    fn draw_timeline(&self, ui: &mut Ui, b: Rect) {
        let th = ui.theme;
        let n = self.timeline.tokens.len().max(1);
        let rtl = ui.state.rtl || crate::lang::rtl();
        ui.canvas.fill_round_rect(b, 5.0, th.surface.with_alpha(0.88));
        let x_of = |k: usize| {
            let t = (k as f32 + 0.5) / n as f32;
            b.x + 6.0 + (b.w - 12.0) * if rtl { 1.0 - t } else { t }
        };
        for (k, (_, prompt)) in self.timeline.tokens.iter().enumerate() {
            let h = if *prompt { 6.0 } else { 10.0 };
            ui.canvas.fill_rect(Rect::new(x_of(k) - 0.5, b.y + (b.h - h) / 2.0, 1.0, h), if *prompt { th.muted } else { th.ink });
        }
        if let Some(k) = self.timeline.head.filter(|k| *k < self.timeline.tokens.len()) {
            let x = x_of(k);
            ui.canvas.fill_round_rect(Rect::new(x - 3.0, b.y + 2.0, 6.0, b.h - 4.0), 3.0, th.selection);
            let text = format!("{} {k} · {}", tr("token"), self.timeline.tokens[k].0.trim());
            let w = ui.text_width(&text, 10.0, Font::Medium) + 10.0;
            let lb = Rect::new((x - w / 2.0).clamp(b.x, (b.right() - w).max(b.x)), b.y - 18.0, w, 16.0);
            ui.canvas.fill_round_rect(lb, 4.0, th.surface.with_alpha(0.92));
            ui.label(lb.pad(5.0, 0.0, 0.0, 0.0), &text, 10.0, Font::Medium, th.ink);
        }
        ui.a11y_control(modeldive_ui::a11y::Role::Slider, b, &tr("Token timeline"), false);
    }

    /// Frame-rate and latency bookkeeping from the GPU's own clocks (window path: when frames
    /// reached the screen), and the `MODELDIVE_SCENE_LOG` file for real-window runs.
    fn measure(&mut self) {
        let f = self.frame_no;
        self.frame_no += 1;
        let now = modeldive_ui::surface::uptime();
        self.draws.push(now);
        while self.draws.len() > 2 && now - self.draws[0] > 2.0 {
            self.draws.remove(0);
        }
        let Some(g) = self.gpu.as_mut() else { return };
        let done = std::mem::take(&mut g.done);
        let shown = std::mem::take(&mut g.shown);
        let direct = g.direct;
        for &(_, t) in &shown {
            if t > self.last_present {
                self.last_present = t;
                self.presents.push(t);
            }
        }
        // Keep about two seconds of presents.
        while self.presents.len() > 2 && self.presents[self.presents.len() - 1] - self.presents[0] > 2.0 {
            self.presents.remove(0);
        }
        if let Some((ev, at)) = self.lat_pending {
            let end = done.iter().find(|d| d.0 >= at).map(|d| d.1);
            let scr = shown.iter().find(|d| d.0 >= at).map(|d| d.1);
            if let Some(e) = end {
                self.latency_gpu_ms = ((e - ev) * 1000.0) as f32;
            }
            if let Some(t) = scr {
                self.latency_screen_ms = ((t - ev) * 1000.0) as f32;
            }
            let readback = !direct && end.is_some();
            if scr.is_some() || readback || f > at + 8 {
                self.lat_pending = None;
                if readback {
                    // The canvas path: the frame is on screen after AppKit's blit (not observable
                    // here); report press → end of this frame instead.
                    self.latency_screen_ms = ((modeldive_ui::surface::uptime() - ev) * 1000.0) as f32;
                }
                self.lat_samples.push((self.latency_gpu_ms, self.latency_screen_ms));
            }
        }
        if let Some(path) = std::env::var_os("MODELDIVE_SCENE_LOG") {
            if f >= self.log_at + 60 {
                self.log_at = f;
                let mut fr = self.frames.clone();
                fr.sort_by(|a, b| a.total_cmp(b));
                let med = fr.get(fr.len() / 2).copied().unwrap_or(0.0);
                let p95 = fr.get(fr.len() * 95 / 100).copied().unwrap_or(0.0);
                let line = format!(
                    "{{\"frame\":{f},\"direct\":{},\"drawn_fps\":{:.1},\"window_fps\":{},\"frame_ms_median\":{med:.2},\"frame_ms_p95\":{p95:.2},\"gpu_ms\":{:.2},\"dense_points\":{},\"dense_drawn\":{},\"stride\":{},\"nodes\":{},\"latency\":[{}]}}\n",
                    direct,
                    if self.draws.len() > 1 { (self.draws.len() - 1) as f64 / (now - self.draws[0]).max(1e-6) } else { 0.0 },
                    self.window_fps().map_or("null".into(), |v| format!("{v:.1}")),
                    self.gpu_ms,
                    self.dense_pts.len(),
                    self.dense_drawn.0,
                    self.dense_drawn.1,
                    self.scene.as_ref().map_or(0, |s| s.nodes.len() + s.edges.len()),
                    self.lat_samples.iter().map(|(a, b)| format!("[{a:.2},{b:.2}]")).collect::<Vec<_>>().join(",")
                );
                use std::io::Write;
                if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = fh.write_all(line.as_bytes());
                }
            }
        }
    }

    /// After a GPU frame: picking targets, label chips and counts (CPU, cheap).
    #[allow(clippy::too_many_arguments)]
    fn gpu_overlay(&mut self, ui: &mut Ui, r: Rect, sc: &Scene, cam: &Cam, pos: &[[f32; 3]], hidden: &HashSet<&str>, iso: Option<&HashSet<&str>>, selected: &HashSet<&str>, pinned: &HashSet<&str>) {
        self.picks.clear();
        let mut drawn = 0;
        let mut labels = Vec::new();
        let wide = r.inset(-40.0);
        for (i, n) in sc.nodes.iter().enumerate() {
            if !self.visible(n, hidden, iso) {
                continue;
            }
            let Some((x, y, z)) = cam.at(pos[i]) else { continue };
            if !wide.contains(x, y) {
                continue;
            }
            drawn += 1;
            let rad = match n.box_size {
                Some(h) => (h[0].max(h[1]) * cam.focal / z).max(4.0),
                None => (n.size * cam.focal / z).max(1.6),
            };
            self.picks.push((i, x, y, if rad < 1.6 { 3.0 } else { rad }));
            let id = n.id.as_str();
            if !n.label.is_empty() && !matches!(sc.style.as_str(), "world" | "table") && super::f3d_labels::mode() != 2 && (pinned.contains(id) || selected.contains(id) || self.hover.as_deref() == Some(id)) {
                labels.push((i, x, y, rad));
            }
        }
        self.drawn = drawn;
        let th = ui.theme;
        for (i, x, y, rad) in labels {
            let n = &sc.nodes[i];
            let w = ui.text_width(&n.label, 10.0, Font::Medium) + 10.0;
            let b = Rect::new(x + rad.max(4.0) + 4.0, y - 9.0, w, 18.0);
            ui.canvas.fill_round_rect(b, 4.0, th.surface.with_alpha(0.9));
            ui.label(b.pad(5.0, 0.0, 0.0, 0.0), &n.label, 10.0, Font::Medium, th.ink);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_box(&self, ui: &mut Ui, cam: &Cam, c: [f32; 3], h: [f32; 3], col: Color, a: f32, light: [f32; 3], _z: f32, fog: f32, page: Color) {
        let corner = |sx: f32, sy: f32, sz: f32| [c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]];
        // Faces: normal and four corners.
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([1.0, 0.0, 0.0], [corner(1.0, -1.0, -1.0), corner(1.0, 1.0, -1.0), corner(1.0, 1.0, 1.0), corner(1.0, -1.0, 1.0)]),
            ([-1.0, 0.0, 0.0], [corner(-1.0, -1.0, 1.0), corner(-1.0, 1.0, 1.0), corner(-1.0, 1.0, -1.0), corner(-1.0, -1.0, -1.0)]),
            ([0.0, 1.0, 0.0], [corner(-1.0, 1.0, -1.0), corner(-1.0, 1.0, 1.0), corner(1.0, 1.0, 1.0), corner(1.0, 1.0, -1.0)]),
            ([0.0, -1.0, 0.0], [corner(-1.0, -1.0, 1.0), corner(-1.0, -1.0, -1.0), corner(1.0, -1.0, -1.0), corner(1.0, -1.0, 1.0)]),
            ([0.0, 0.0, 1.0], [corner(-1.0, -1.0, 1.0), corner(1.0, -1.0, 1.0), corner(1.0, 1.0, 1.0), corner(-1.0, 1.0, 1.0)]),
            ([0.0, 0.0, -1.0], [corner(1.0, -1.0, -1.0), corner(-1.0, -1.0, -1.0), corner(-1.0, 1.0, -1.0), corner(1.0, 1.0, -1.0)]),
        ];
        for (nrm, q) in faces {
            let centre = [0, 1, 2].map(|k| (q[0][k] + q[2][k]) * 0.5);
            if dot(nrm, sub(cam.eye, centre)) <= 0.0 {
                continue;
            }
            let Some(p) = q.iter().map(|v| cam.at(*v).map(|s| (s.0, s.1))).collect::<Option<Vec<_>>>() else { continue };
            let lam = 0.45 + 0.55 * dot(nrm, light).max(0.0);
            let fc = col.mix(Color::hex(0x000000), (1.0 - lam) * 0.6 * (1.0 - fog)).mix(page, fog * 0.3).with_alpha(a);
            ui.canvas.fill_triangle([p[0], p[1], p[2]], fc);
            ui.canvas.fill_triangle([p[0], p[2], p[3]], fc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xr::scene::Pick;

    fn scene() -> Scene {
        let mut s = Scene { source: "Live".into(), style: "tokens".into(), title: "t".into(), family: "text".into(), nodes: Vec::new(), edges: Vec::new(), timeline: None };
        for l in 0..4 {
            for h in 0..2 {
                s.nodes.push(Node::sphere(format!("H{l}.{h}"), "head", [l as f32, h as f32, 0.0], 0.05, [200, 100, 50]).pick(Pick { layer: Some(l), head: Some(h), ..Default::default() }).label(format!("L{l} H{h}")));
            }
            s.nodes.push(Node::sphere(format!("U{l}"), "neuron", [l as f32, 2.0, 0.0], 0.01, [10, 10, 10]).pick(Pick { layer: Some(l), unit: Some(7), ..Default::default() }));
        }
        s
    }

    #[test]
    fn rules_select_undo_redo_and_requests() {
        let mut v = Scene3d::default();
        v.set_scene("k".into(), scene(), 0.0);
        let j = |rule: &str| modeldive_core::obj! { "rule" => rule };
        assert_eq!(v.op("select", &j("kind=head layer>=2")).unwrap(), "4 selected");
        assert_eq!(v.op("select", &j("kind=head layer>=2 head=1")).unwrap(), "2 selected");
        v.op("isolate", &modeldive_core::Json::object()).unwrap();
        assert!(v.undo());
        assert!(v.edit.isolated.is_none());
        assert!(v.redo());
        assert!(v.edit.isolated.is_some());
        v.op("ablate", &modeldive_core::Json::object()).unwrap();
        assert_eq!(v.requests, vec![Request::Ablate { layer: 2, head: Some(1) }, Request::Ablate { layer: 3, head: Some(1) }]);
        assert!(v.op("steer", &modeldive_core::Json::object()).is_err());
        v.op("select", &j("kind=neuron layer=1")).unwrap();
        v.op("steer", &modeldive_core::obj! { "scale" => 2.0 }).unwrap();
        assert!(v.requests.contains(&Request::Steer { layer: 1, unit: 7, scale: 2.0 }));
        assert!(v.op("colour", &modeldive_core::obj! { "by" => "layer" }).is_ok());
        assert!(v.op("colour", &modeldive_core::obj! { "by" => "nope" }).is_err());
        assert!(v.op("walk", &j("id=H0.0")).unwrap().starts_with("inside"));
        assert!(v.first_person);
    }

    #[test]
    fn morph_keeps_old_positions() {
        let mut v = Scene3d::default();
        v.set_scene("a".into(), scene(), 0.0);
        let mut s2 = scene();
        s2.nodes[0].p = [9.0, 9.0, 9.0];
        v.set_scene("b".into(), s2, 1.0);
        assert_eq!(v.morph, 0.0);
        assert_eq!(v.prev.get("H0.0"), Some(&[0.0, 0.0, 0.0]));
    }

    #[test]
    fn projection_behind_eye_is_culled() {
        let v = Scene3d::default();
        let cam = v.camera(Rect::new(0.0, 0.0, 800.0, 600.0));
        assert!(cam.at(v.target).is_some());
        let behind = [0, 1, 2].map(|k| cam.eye[k] - cam.fwd[k]);
        assert!(cam.at(behind).is_none());
    }
}
