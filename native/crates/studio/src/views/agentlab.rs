//! Agent lab (ROADMAP 6t): prompts and agent work as a live node graph — cards with named ports,
//! live values and status chips, wires that light up as data passes (hover one for its payload,
//! click a card for its full input and output), pan/zoom and auto-layout — over a bottom strip
//! of per-model panels, the team set-up, the run log, dispatch and session cost. Further tabs do
//! prompt engineering: the assembled prompt by part and token with cache reads/writes, A/B
//! variants on eval sets with output diffs and scores, attribution of a local model's answer to
//! prompt parts, versioned templates and eval sets. Runs come from the assistant (live), canvas
//! pipelines, A/B runs, saved recordings and imported traces; any run replays on a timeline.

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use crate::agentlab::layout::{card_h, layout_fit, CARD_W};
use crate::agentlab::prompt::{self, Answer, EvalSet, Op, Template};
use crate::agentlab::{self as lab, kfmt, money, Kind, Node, Run, State, Tokens};
use crate::components::act;
use crate::components::stagecraft::{self, Sign};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::Ctx;

const TABS: [&str; 5] = [mark("Graph"), mark("Prompt"), mark("A/B"), mark("Evals"), mark("Templates")];
const TAB_SLUGS: [&str; 5] = ["graph", "prompt", "ab", "evals", "templates"];
const SAMPLES: [(&str, &str, &str); 3] = [
    ("sample:claude-code", mark("Sample · Claude Code transcript"), include_str!("../../assets/agentlab/claude_code.jsonl")),
    ("sample:otel", mark("Sample · OpenTelemetry trace"), include_str!("../../assets/agentlab/otel_trace.json")),
    ("sample:langsmith", mark("Sample · LangSmith runs"), include_str!("../../assets/agentlab/langsmith_runs.json")),
];
const STRIP_H: f32 = 196.0;
const PULSE: f64 = 1.4;

enum AbMsg {
    Answer(usize, usize, Answer),
    Attr(Vec<(String, f64, usize)>),
    Failed(String),
}

pub struct AgentLab {
    tab: usize,
    /// Which run is shown: "live", "session:N", "file:PATH", "pipeline:ID", "sample:…", "ab".
    key: String,
    run: Run,
    seen_version: u64,
    pos: Vec<(f32, f32)>,
    laid_for: (String, usize),
    pan: (f32, f32),
    zoom: f32,
    need_fit: bool,
    dragging: bool,
    selected: Option<usize>,
    /// The playhead (seconds); None follows the end (live).
    scrub: Option<f64>,
    /// Replay: (wall time it started, run time it started from, speed).
    playing: Option<(f64, f64, f64)>,
    strip: bool,
    /// The samples as drawn on an empty canvas, and which of them is shown.
    samples: Vec<(Run, Vec<(f32, f32)>)>,
    sample: usize,
    choices: Vec<(String, String)>,
    choices_at: f64,
    choosing_file: bool,
    note: Option<String>,
    // Prompt engineering
    lib: Option<(Vec<Template>, Vec<EvalSet>)>,
    scores: Vec<(String, usize, String, f64, String)>,
    ab_pick: [usize; 2],
    eval_pick: usize,
    target: usize,
    max_tokens: i64,
    ab: Vec<[Option<Answer>; 2]>,
    ab_job: Option<Stream<AbMsg>>,
    ab_case: usize,
    ab_model: String,
    /// An A/B run on the open model waits for its engine to load.
    ab_pending: bool,
    attr: Vec<(String, f64, usize)>,
    request_pick: Option<usize>,
    edit_tpl: usize,
    edit: (String, String, String),
    edit_eval: usize,
    eval_text: String,
    eval_name: String,
    eval_raw_mode: bool,
    edit_loaded: (usize, usize),
    frame_ms: Vec<f32>,
}

impl Default for AgentLab {
    fn default() -> Self {
        AgentLab {
            tab: 0,
            key: "live".into(),
            run: Run::default(),
            seen_version: u64::MAX,
            pos: Vec::new(),
            laid_for: (String::new(), usize::MAX),
            pan: (0.0, 0.0),
            zoom: 1.0,
            need_fit: true,
            dragging: false,
            selected: None,
            scrub: None,
            playing: None,
            strip: true,
            samples: Vec::new(),
            sample: 0,
            choices: Vec::new(),
            choices_at: -100.0,
            choosing_file: false,
            note: None,
            lib: None,
            scores: Vec::new(),
            ab_pick: [0, 1],
            eval_pick: 0,
            target: 0,
            max_tokens: 120,
            ab: Vec::new(),
            ab_job: None,
            ab_case: 0,
            ab_model: String::new(),
            ab_pending: false,
            attr: Vec::new(),
            request_pick: None,
            edit_tpl: 0,
            edit: Default::default(),
            edit_eval: 0,
            eval_text: String::new(),
            eval_name: String::new(),
            eval_raw_mode: false,
            edit_loaded: (usize::MAX, usize::MAX),
            frame_ms: Vec::new(),
        }
    }
}

fn kind_color(t: &modeldive_ui::Theme, k: Kind) -> Color {
    match k {
        Kind::Prompt => t.palette[4],
        Kind::Agent => t.palette[0],
        Kind::Model => t.palette[2],
        Kind::Tool => t.palette[1],
        Kind::Gate => t.palette[5],
        Kind::Plan => t.palette[7],
        Kind::Diff => t.palette[3],
        Kind::Watcher => t.critical,
        Kind::Queue => t.palette[7],
        Kind::Verdict => t.good,
    }
}

fn kind_label(k: Kind) -> String {
    tr(match k {
        Kind::Prompt => mark("prompt"),
        Kind::Agent => mark("agent"),
        Kind::Model => mark("model"),
        Kind::Tool => mark("tool"),
        Kind::Gate => mark("gate"),
        Kind::Plan => mark("plan"),
        Kind::Diff => mark("diff"),
        Kind::Watcher => mark("watcher"),
        Kind::Queue => mark("queue"),
        Kind::Verdict => mark("verdict"),
    })
}

fn state_label(s: State) -> String {
    tr(match s {
        State::Waiting => mark("waiting"),
        State::Running => mark("running"),
        State::Done => mark("done"),
        State::Failed => mark("failed"),
    })
}

fn chip_color(t: &modeldive_ui::Theme, c: &str) -> Color {
    let l = c.to_ascii_lowercase();
    if l.contains("fail") || l.contains("error") || l.contains("reject") {
        t.critical
    } else if l.ends_with('?') || l.contains("retry") || l.contains("fix") {
        t.warning
    } else if l.contains("pass") || l.contains("approve") || l.contains("done") || l.contains("ok") || l.contains("end_turn") {
        t.good
    } else {
        t.series
    }
}

fn clock(s: f64) -> String {
    let s = s.max(0.0);
    format!("{:02}:{:04.1}", (s / 60.0) as u64, s % 60.0)
}

fn bezier(p0: (f32, f32), p1: (f32, f32), u: f32) -> (f32, f32) {
    let dx = ((p1.0 - p0.0).abs() * 0.5).max(36.0);
    let (c0, c1) = ((p0.0 + dx, p0.1), (p1.0 - dx, p1.1));
    let v = 1.0 - u;
    (v * v * v * p0.0 + 3.0 * v * v * u * c0.0 + 3.0 * v * u * u * c1.0 + u * u * u * p1.0, v * v * v * p0.1 + 3.0 * v * v * u * c0.1 + 3.0 * v * u * u * c1.1 + u * u * u * p1.1)
}

impl AgentLab {
    fn now(&self) -> f64 {
        self.scrub.unwrap_or(self.run.duration)
    }

    fn library(&mut self) -> &mut (Vec<Template>, Vec<EvalSet>) {
        self.lib.get_or_insert_with(prompt::load_library)
    }

    fn save_library(&mut self) {
        if let Some((t, e)) = &self.lib {
            prompt::save_library(t, e);
        }
    }

    fn refresh_choices(&mut self, now: f64) {
        if now - self.choices_at < 3.0 && !self.choices.is_empty() {
            return;
        }
        self.choices_at = now;
        let mut c = vec![("live".to_string(), tr("Live · the assistant"))];
        for (i, r) in lab::finished().iter().enumerate().rev().take(12) {
            c.push((format!("session:{i}"), format!("{} · {}", tr("This session"), r.title)));
        }
        for (p, title, source, when) in lab::saved().into_iter().take(30) {
            c.push((format!("file:{}", p.display()), format!("{} · {title} · {source} · {when}", tr("Recorded"))));
        }
        for r in crate::results::load("pipeline").into_iter().rev().take(10) {
            c.push((format!("pipeline:{}", r.id), format!("{} · {} · {}", tr("Canvas"), r.title, r.when)));
        }
        for (k, title, _) in SAMPLES {
            c.push((k.to_string(), tr_sample(title)));
        }
        if self.key.starts_with("import:") || self.key.starts_with("result:") || self.key == "ab" {
            c.push((self.key.clone(), self.run.title.clone()));
        }
        self.choices = c;
    }

    /// Show a run by key; Err when it cannot be read.
    fn open(&mut self, key: &str) -> Result<(), String> {
        let run = if key == "live" {
            lab::live_run().unwrap_or_default()
        } else if let Some(i) = key.strip_prefix("session:") {
            lab::finished().get(i.parse::<usize>().map_err(|e| e.to_string())?).cloned().ok_or("no such run")?
        } else if let Some(p) = key.strip_prefix("file:").or_else(|| key.strip_prefix("import:")) {
            lab::load(std::path::Path::new(p))?
        } else if let Some(id) = key.strip_prefix("result:") {
            let rec = crate::results::load("").into_iter().find(|r| r.id == id).ok_or("no such result")?;
            lab::from_record(&rec).ok_or("this result has no steps to trace")?
        } else if let Some(id) = key.strip_prefix("pipeline:") {
            let rec = crate::results::load("pipeline").into_iter().find(|r| r.id == id).ok_or("no such pipeline run")?;
            lab::from_pipeline(&rec).ok_or("the record has no pipeline")?
        } else if let Some((_, _, text)) = SAMPLES.iter().find(|s| s.0 == key) {
            lab::import::any(text, key.trim_start_matches("sample:"))?
        } else {
            return Err(format!("unknown run {key}"));
        };
        self.key = key.to_string();
        self.run = run;
        self.seen_version = lab::version();
        self.selected = None;
        self.scrub = None;
        self.playing = None;
        self.need_fit = true;
        self.request_pick = None;
        self.choices_at = -100.0;
        Ok(())
    }

    fn sync_live(&mut self) {
        if self.key != "live" {
            return;
        }
        let v = lab::version();
        if v != self.seen_version {
            self.seen_version = v;
            if let Some(r) = lab::live_run() {
                let grew = r.nodes.len() != self.run.nodes.len() || r.id != self.run.id;
                if r.id != self.run.id {
                    self.need_fit = true;
                    self.selected = None;
                }
                self.run = r;
                if grew && self.run.nodes.len() < 40 {
                    self.need_fit = true;
                }
            }
        } else if self.run.live {
            // The clock moves while the run is live.
            if let Some(r) = lab::live_run() {
                self.run.duration = r.duration;
            }
        }
    }

    fn relayout(&mut self, aspect: f32) {
        let k = (self.run.id.clone(), self.run.nodes.len() * 1000 + self.run.edges.len());
        if self.laid_for != k {
            self.pos = layout_fit(&self.run, aspect);
            self.laid_for = k;
        }
    }

    fn fit(&mut self, area: Rect) {
        if self.pos.is_empty() {
            self.zoom = 1.0;
            self.pan = (0.0, 0.0);
            return;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for (i, p) in self.pos.iter().enumerate() {
            x0 = x0.min(p.0);
            y0 = y0.min(p.1);
            x1 = x1.max(p.0 + CARD_W);
            y1 = y1.max(p.1 + card_h(&self.run.nodes[i]));
        }
        let z = ((area.w - 40.0) / (x1 - x0).max(1.0)).min((area.h - 40.0) / (y1 - y0).max(1.0)).clamp(0.25, 1.25);
        self.zoom = z;
        self.pan = (area.w / 2.0 - (x0 + x1) / 2.0 * z, area.h / 2.0 - (y0 + y1) / 2.0 * z);
    }

    fn screen(&self, area: Rect, i: usize) -> Rect {
        let (x, y) = self.pos.get(i).copied().unwrap_or_default();
        Rect::new(area.x + self.pan.0 + x * self.zoom, area.y + self.pan.1 + y * self.zoom, CARD_W * self.zoom, card_h(&self.run.nodes[i]) * self.zoom)
    }

    // -----------------------------------------------------------------------------------------
    // Graph

    fn draw_graph(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(area, 8.0, t.inset);
        self.relayout(area.w / area.h.max(1.0));
        if std::mem::take(&mut self.need_fit) {
            self.fit(area);
        }
        let now_t = ui.input.time;
        if let Some((w0, from, speed)) = self.playing {
            // An action started it: the clock is the first frame's.
            let w0 = if w0.is_nan() { self.playing = Some((now_t, from, speed)); now_t } else { w0 };
            let at = from + (now_t - w0) * speed;
            if at >= self.run.duration {
                self.playing = None;
                self.scrub = None;
            } else {
                self.scrub = Some(at);
            }
            ui.state.animating = true;
        }
        let tt = self.now();
        let z = self.zoom;
        // Pointer: drag to pan, wheel to pan, ⌘-wheel / pinch to zoom about the pointer.
        let inp = ui.input;
        let (mx, my) = inp.mouse;
        let inside = area.contains(mx, my) && ui.blocked.is_none_or(|b| !b.contains(mx, my));
        let over_card = inside && (0..self.run.nodes.len()).any(|i| self.run.nodes[i].t0 <= tt + 1e-9 && self.screen(area, i).contains(mx, my));
        if inside {
            let zoom_by = if inp.command && inp.scroll.1 != 0.0 { (1.0 + inp.scroll.1 * 0.01).clamp(0.8, 1.25) } else if inp.zoom != 0.0 { 1.0 + inp.zoom } else { 1.0 };
            if zoom_by != 1.0 {
                let nz = (self.zoom * zoom_by).clamp(0.15, 2.5);
                let (gx, gy) = ((mx - area.x - self.pan.0) / self.zoom, (my - area.y - self.pan.1) / self.zoom);
                self.zoom = nz;
                self.pan = (mx - area.x - gx * nz, my - area.y - gy * nz);
            } else if inp.scroll != (0.0, 0.0) {
                self.pan.0 += inp.scroll.0;
                self.pan.1 += inp.scroll.1;
            }
            if inp.pressed && !over_card {
                self.dragging = true;
                ui.state.drag_start = (mx, my);
            }
        }
        if self.dragging {
            if inp.down {
                let (sx, sy) = ui.state.drag_start;
                self.pan.0 += mx - sx;
                self.pan.1 += my - sy;
                ui.state.drag_start = (mx, my);
                ui.set_cursor(Cursor::Grab);
            } else {
                self.dragging = false;
            }
        }
        ui.canvas.push_clip(area);
        // Dot grid.
        let step = 24.0 * z;
        if step >= 9.0 {
            let dot = t.ink.with_alpha(if t.dark { 0.07 } else { 0.09 });
            let ox = (area.x + self.pan.0).rem_euclid(step);
            let oy = (area.y + self.pan.1).rem_euclid(step);
            let mut y = area.y + oy;
            while y < area.bottom() {
                let mut x = area.x + ox;
                while x < area.right() {
                    ui.canvas.fill_dot(x, y, 0.9, dot);
                    x += step;
                }
                y += step;
            }
        }
        let n = self.run.nodes.len();
        let visible: Vec<bool> = self.run.nodes.iter().map(|nd| nd.t0 <= tt + 1e-9).collect();
        let rects: Vec<Rect> = (0..n).map(|i| self.screen(area, i)).collect();
        // Wires first.
        let mut hover_edge: Option<(usize, f32)> = None;
        let mut pulses = 0;
        let sel = self.selected;
        for (ei, e) in self.run.edges.iter().enumerate() {
            if e.t > tt + 1e-9 || !visible[e.from] || !visible[e.to] {
                continue;
            }
            let (a, b) = (rects[e.from], rects[e.to]);
            let bx0 = a.x.min(b.x) - 60.0;
            let bx1 = a.right().max(b.right()) + 60.0;
            let by0 = a.y.min(b.y);
            let by1 = a.bottom().max(b.bottom());
            if bx1 < area.x || bx0 > area.right() || by1 < area.y || by0 > area.bottom() {
                continue;
            }
            let p0 = (a.right(), a.y + 22.0 * z);
            let p1 = (b.x, b.y + 22.0 * z);
            let segs = ((((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs()) / 16.0) as usize).clamp(6, 36);
            let pts: Vec<(f32, f32)> = (0..=segs).map(|k| bezier(p0, p1, k as f32 / segs as f32)).collect();
            let age = tt - e.t;
            let hot = (0.0..PULSE).contains(&age);
            let related = sel.is_some_and(|s| s == e.from || s == e.to);
            let base = kind_color(&t, self.run.nodes[e.from].kind);
            let alpha = if hot || related { 0.95 } else if sel.is_some() { 0.12 } else { 0.32 };
            ui.canvas.polyline(&pts, if hot || related { 1.6 } else { 1.0 }, base.with_alpha(alpha));
            if hot {
                pulses += 1;
                let u = (age / PULSE) as f32;
                let (px, py) = bezier(p0, p1, u.min(1.0));
                ui.canvas.fill_circle(px, py, 3.2 * z.max(0.6), base);
                ui.canvas.fill_circle(px, py, 6.5 * z.max(0.6), base.with_alpha(0.25));
            } else if self.run.nodes[e.to].state == State::Running && self.run.live {
                // Data still flowing in: dashes travel along the wire.
                let phase = (now_t * 0.8).fract() as f32;
                for k in 0..4 {
                    let u = ((k as f32 + phase) / 4.0).fract();
                    let (px, py) = bezier(p0, p1, u);
                    ui.canvas.fill_dot(px, py, 1.6, base.with_alpha(0.8));
                }
                ui.state.animating = true;
            }
            if inside && !over_card && !self.dragging {
                let d = pts.windows(2).map(|w| seg_dist((mx, my), w[0], w[1])).fold(f32::MAX, f32::min);
                if d < 5.0 && hover_edge.is_none_or(|h| d < h.1) {
                    hover_edge = Some((ei, d));
                }
            }
        }
        if let Some((ei, _)) = hover_edge {
            let e = self.run.edges[ei].clone();
            let (a, b) = (rects[e.from], rects[e.to]);
            let p0 = (a.right(), a.y + 22.0 * z);
            let p1 = (b.x, b.y + 22.0 * z);
            let pts: Vec<(f32, f32)> = (0..=24).map(|k| bezier(p0, p1, k as f32 / 24.0)).collect();
            ui.canvas.polyline(&pts, 2.4, t.series_strong);
            let payload = if e.payload.trim().is_empty() { tr("(nothing recorded)") } else { lab::clip(&e.payload, 600) };
            ui.tip(format!("{} → {} · {} · {}\n{}", self.run.nodes[e.from].title, self.run.nodes[e.to].title, e.label, clock(e.t), payload), Rect::new(mx - 4.0, my - 4.0, 8.0, 8.0));
        }
        if pulses > 0 || self.run.live {
            ui.state.animating = true;
        }
        // Cards.
        let mut clicked = None;
        for i in 0..n {
            if !visible[i] {
                continue;
            }
            let r = rects[i];
            if r.right() < area.x || r.x > area.right() || r.bottom() < area.y || r.y > area.bottom() {
                continue;
            }
            let hovered = inside && r.contains(mx, my);
            self.card(ui, r, i, hovered, now_t, tt);
            if hovered {
                ui.set_cursor(Cursor::Hand);
                if ui.clicked(r) {
                    clicked = Some(i);
                }
            }
        }
        if let Some(i) = clicked {
            self.selected = if self.selected == Some(i) { None } else { Some(i) };
        } else if inp.released && inside && !over_card && hover_edge.is_none() && {
            let (sx, sy) = ui.state.drag_start;
            (sx - mx).abs() + (sy - my).abs() < 3.0
        } {
            // A click on the background (not a drag) clears the selection.
            self.selected = None;
        }
        if n == 0 {
            self.waiting_stage(ui, area);
        }
        // Legend and zoom.
        let mut x = area.x + 10.0;
        for k in Kind::ALL {
            if !self.run.nodes.iter().any(|nd| nd.kind == k) {
                continue;
            }
            let l = kind_label(k);
            let w = ui.text_width(&l, 10.5, Font::Medium) + 18.0;
            ui.canvas.fill_round_rect(Rect::new(x, area.y + 8.0, w, 18.0), 9.0, t.surface.with_alpha(0.9));
            ui.canvas.fill_circle(x + 8.0, area.y + 17.0, 3.0, kind_color(&t, k));
            ui.label(Rect::new(x + 14.0, area.y + 8.0, w - 14.0, 18.0), &l, 10.5, Font::Medium, t.ink2);
            x += w + 4.0;
        }
        if n > 0 {
            let zl = format!("{:.0}%", self.zoom * 100.0);
            ui.label_right(Rect::new(area.right() - 90.0, area.y + 8.0, 80.0, 18.0), &zl, 10.5, Font::Mono, t.muted);
        }
        ui.canvas.pop_clip();
    }

    /// Nothing recorded yet: a sample run fills the canvas, its steps lit in the order they
    /// happened. Pointing at a sample's card shows that one; pressing it, or the picture, opens it.
    fn waiting_stage(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let time = super::build_parts::clock(ui);
        if self.samples.is_empty() {
            self.samples = SAMPLES
                .iter()
                .map(|(key, _, text)| {
                    let run = lab::import::any(text, key.trim_start_matches("sample:")).unwrap_or_default();
                    let pos = layout_fit(&run, 2.0);
                    (run, pos)
                })
                .collect();
        }
        let rtl = std::mem::replace(&mut ui.state.rtl, crate::lang::rtl());
        let a = area.pad(18.0, 14.0, 18.0, 12.0);
        ui.label(ui.at(a, 0.0, a.w, a.y, 26.0), &tr("Watch an agent work"), 18.0, Font::Bold, t.ink);
        let text = if self.key == "live" {
            tr("Ask the assistant something and each step it takes appears here as it happens: what was sent, which tools it called, what came back, how long it took and what it cost. A sample shows a finished run.")
        } else {
            tr("This run has no recorded steps yet. A sample shows a finished run.")
        };
        let mut y = a.y + 30.0;
        if area.h >= 300.0 {
            y += ui.paragraph(ui.at(a, 0.0, a.w.min(820.0), y, 20.0), &text, 12.5, Font::Regular, t.ink2) + 12.0;
        } else {
            ui.tooltip(ui.at(a, 0.0, a.w, a.y, 26.0), text);
        }
        // The samples, on as many rows as they need.
        let signs = [Sign::States, Sign::Reads, Sign::Tree];
        let mut opened = None;
        let mut x = 0.0;
        for (k, (_, title, _)) in SAMPLES.iter().enumerate() {
            let label = tr(title);
            let w = stagecraft::card_width(ui, &label).min(a.w);
            if x > 0.0 && x + w > a.w {
                x = 0.0;
                y += 42.0;
            }
            let b = ui.at(a, x, w, y, 36.0);
            if ui.hover(b) {
                self.sample = k;
            }
            modeldive_ui::audit::bind("source");
            if stagecraft::card(ui, b, &label, signs[k], t.palette[[4, 2, 1][k]], self.sample == k, "") {
                opened = Some(k);
            }
            x += w + 8.0;
        }
        y += 48.0;
        ui.state.rtl = false;
        let stage = Rect::new(a.x, y, a.w, a.bottom() - y);
        if stage.h >= 60.0 {
            let (run, pos) = &self.samples[self.sample];
            let list: Vec<super::build_parts::Step> = run.nodes.iter().zip(pos).map(|(n, p)| super::build_parts::Step { at: *p, name: n.title.clone(), color: kind_color(&t, n.kind) }).collect();
            let links: Vec<(usize, usize)> = run.edges.iter().map(|e| (e.from, e.to)).collect();
            // One step after another, in the order they began.
            let mut order: Vec<usize> = (0..list.len()).collect();
            order.sort_by(|a, b| run.nodes[*a].t0.total_cmp(&run.nodes[*b].t0));
            let lit = order.get((time / 0.7) as usize % order.len().max(1)).copied();
            super::build_parts::steps(ui, stage, &list, &links, time, lit);
            if ui.hover(stage) {
                ui.set_cursor(Cursor::Hand);
                if ui.clicked(stage) {
                    opened = Some(self.sample);
                }
            }
        }
        ui.state.rtl = rtl;
        if let Some(k) = opened {
            let _ = self.open(SAMPLES[k].0);
        }
    }

    fn card(&self, ui: &mut Ui, r: Rect, i: usize, hovered: bool, wall: f64, tt: f64) {
        let t = ui.theme.clone();
        let nd: &Node = &self.run.nodes[i];
        let z = self.zoom;
        let c = kind_color(&t, nd.kind);
        let selected = self.selected == Some(i);
        let running = nd.state == State::Running && (self.run.live || nd.t1 > tt) || (nd.t1 > tt + 1e-9 && nd.t0 <= tt);
        let fresh = (0.0..0.6).contains(&(tt - nd.t0));
        let rad = 6.0 * z.min(1.0);
        ui.canvas.fill_round_rect(r, rad, t.surface);
        if fresh {
            ui.canvas.fill_round_rect(r.inset(-3.0), rad + 3.0, c.with_alpha(0.18 * (1.0 - ((tt - nd.t0) / 0.6) as f32)));
            ui.state.animating = true;
        }
        let edge = if selected { t.series_strong } else if hovered { c } else { c.with_alpha(0.55) };
        ui.canvas.stroke_round_rect(r, rad, if selected { 2.0 } else { 1.0 }, edge);
        // Title bar.
        let bar = Rect::new(r.x, r.y, r.w, (20.0 * z).max(6.0));
        ui.canvas.fill_round_rect(bar, rad, c.with_alpha(if t.dark { 0.26 } else { 0.16 }));
        if z < 0.42 {
            return;
        }
        let fs = 10.5 * z;
        let dot = match (running, nd.state) {
            (true, _) => t.warning.with_alpha(0.6 + 0.4 * ((wall * 5.0).sin() as f32 * 0.5 + 0.5)),
            (_, State::Failed) => t.critical,
            (_, State::Done) => t.good,
            _ => t.muted,
        };
        if running {
            ui.state.animating = true;
        }
        ui.canvas.fill_circle(r.x + 9.0 * z, bar.y + bar.h / 2.0, 3.0 * z, dot);
        let kl = kind_label(nd.kind);
        let kw = ui.text_width(&kl, 8.5 * z, Font::Medium) + 6.0 * z;
        ui.label(Rect::new(r.x + 16.0 * z, bar.y, r.w - 22.0 * z - kw, bar.h), &nd.title, fs, Font::Bold, t.ink);
        ui.label_right(Rect::new(r.right() - kw - 5.0 * z, bar.y, kw, bar.h), &kl, 8.5 * z, Font::Medium, c);
        let mut y = bar.bottom() + 2.0 * z;
        let sub = if !nd.sub.is_empty() { nd.sub.clone() } else { nd.model.clone() };
        let cost = nd.cost();
        let right = if cost > 0.0 { money(cost) } else if nd.t1 > nd.t0 { format!("{:.1}s", nd.t1 - nd.t0) } else { String::new() };
        ui.label(Rect::new(r.x + 7.0 * z, y, r.w * 0.66, 12.0 * z), &sub, 8.5 * z, Font::Regular, t.muted);
        ui.label_right(Rect::new(r.x + r.w * 0.5, y, r.w * 0.5 - 7.0 * z, 12.0 * z), &right, 8.5 * z, Font::Mono, t.ink2);
        y += 13.0 * z;
        let rows = nd.ins.len().max(nd.outs.len()).max(1);
        for k in 0..rows {
            let ry = y + k as f32 * 15.0 * z;
            if let Some(p) = nd.ins.get(k) {
                ui.canvas.fill_circle(r.x, ry + 7.0 * z, 2.6 * z, c);
                ui.label(Rect::new(r.x + 7.0 * z, ry, r.w * 0.5 - 8.0 * z, 14.0 * z), &format!("{} {}", p.name, p.value), 8.5 * z, Font::Mono, t.ink2);
            }
            if let Some(p) = nd.outs.get(k) {
                ui.canvas.fill_circle(r.right(), ry + 7.0 * z, 2.6 * z, c);
                let s = format!("{} {}", p.name, p.value);
                ui.label_right(Rect::new(r.x + r.w * 0.45, ry, r.w * 0.55 - 7.0 * z, 14.0 * z), &s, 8.5 * z, Font::Mono, t.ink);
            }
        }
        if !nd.chips.is_empty() {
            let mut x = r.x + 6.0 * z;
            let cy = r.bottom() - 17.0 * z;
            for chip in nd.chips.iter().take(4) {
                let w = ui.text_width(chip, 8.0 * z, Font::Medium) + 10.0 * z;
                if x + w > r.right() - 4.0 {
                    break;
                }
                let cc = chip_color(&t, chip);
                ui.canvas.fill_round_rect(Rect::new(x, cy, w, 13.0 * z), 6.5 * z, cc.with_alpha(0.18));
                ui.label_center(Rect::new(x, cy, w, 13.0 * z), chip, 8.0 * z, Font::Medium, cc);
                x += w + 4.0 * z;
            }
        }
        if nd.retries > 0 {
            ui.label_right(Rect::new(r.right() - 50.0 * z, r.bottom() - 17.0 * z, 44.0 * z, 13.0 * z), &format!("↻{}", nd.retries), 8.5 * z, Font::Mono, t.warning);
        }
    }

    fn inspector(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let Some(i) = self.selected.filter(|&i| i < self.run.nodes.len()) else { return };
        ui.canvas.fill_round_rect(r, 8.0, t.surface);
        ui.canvas.stroke_round_rect(r, 8.0, 1.0, t.border);
        let nd = self.run.nodes[i].clone();
        let close = Rect::new(r.right() - 30.0, r.y + 8.0, 22.0, 22.0);
        modeldive_ui::audit::bind("select");
        if ui.button(close, "×", ButtonKind::Ghost) {
            self.selected = None;
            return;
        }
        let ins: Vec<String> = self.run.edges.iter().filter(|e| e.to == i).map(|e| format!("← {} · {}", self.run.nodes[e.from].title, e.label)).collect();
        let outs: Vec<String> = self.run.edges.iter().filter(|e| e.from == i).map(|e| format!("→ {} · {}", self.run.nodes[e.to].title, e.label)).collect();
        let inner = r.inset(12.0);
        ui.scroll(id("agentlab-inspector"), inner, |ui, a| {
            let mut y = a.y;
            ui.label(Rect::new(a.x, y, a.w - 30.0, 22.0), &nd.title, 15.0, Font::Bold, t.ink);
            y += 24.0;
            let c = kind_color(&t, nd.kind);
            let bw = ui.badge(a.x, y, &kind_label(nd.kind), c);
            ui.badge(a.x + bw + 6.0, y, &state_label(nd.state), if nd.state == State::Failed { t.critical } else { t.muted });
            y += 26.0;
            let mut pairs: Vec<(String, String)> = vec![(tr("When"), format!("{} → {} ({:.2} s)", clock(nd.t0), clock(nd.t1), nd.t1 - nd.t0))];
            if !nd.model.is_empty() {
                pairs.push((tr("Model"), nd.model.clone()));
            }
            if !nd.sub.is_empty() && nd.sub != nd.model {
                pairs.push((tr("Role"), nd.sub.clone()));
            }
            if nd.tokens.total() > 0 {
                pairs.push((tr("Tokens"), format!("{} in ({} cached, {} written) · {} out", kfmt(nd.tokens.total_in()), kfmt(nd.tokens.cache_read), kfmt(nd.tokens.cache_write), kfmt(nd.tokens.output))));
                pairs.push((tr("Cost"), nd.tokens.cost(&nd.model).map(money).unwrap_or_else(|| tr("unknown prices"))));
            }
            if nd.retries > 0 {
                pairs.push((tr("Retries"), nd.retries.to_string()));
            }
            for (k, v) in pairs {
                ui.label(Rect::new(a.x, y, 90.0, 18.0), &k, 11.5, Font::Medium, t.muted);
                let h = ui.paragraph(Rect::new(a.x + 92.0, y, a.w - 92.0, 18.0), &v, 11.5, Font::Mono, t.ink);
                y += h.max(18.0) + 3.0;
            }
            for (title, list) in [(tr("Wires in"), &ins), (tr("Wires out"), &outs)] {
                if list.is_empty() {
                    continue;
                }
                y += 6.0;
                ui.label(Rect::new(a.x, y, a.w, 18.0), &title, 11.5, Font::Bold, t.ink2);
                y += 19.0;
                for l in list.iter().take(30) {
                    ui.label(Rect::new(a.x, y, a.w, 16.0), l, 10.5, Font::Mono, t.ink2);
                    y += 16.0;
                }
            }
            for (title, text) in [(tr("Input"), &nd.input), (tr("Output"), &nd.output)] {
                if text.trim().is_empty() {
                    continue;
                }
                y += 8.0;
                ui.label(Rect::new(a.x, y, a.w, 18.0), &title, 11.5, Font::Bold, t.ink2);
                y += 20.0;
                let shown = lab::clip(text, 6000);
                let h = ui.paragraph_height(a.w - 12.0, &shown, 10.5, Font::Mono);
                ui.canvas.fill_round_rect(Rect::new(a.x, y, a.w, h + 10.0), 5.0, t.inset);
                ui.paragraph(Rect::new(a.x + 6.0, y + 5.0, a.w - 12.0, h), &shown, 10.5, Font::Mono, t.ink);
                y += h + 14.0;
            }
            y - a.y
        });
    }

    fn timeline(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let dur = self.run.duration.max(0.001);
        let playing = self.playing.is_some();
        let pl = if playing { tr("Pause") } else { format!("▶ {}", tr("Replay")) };
        let pw = ui.button_width(&pl);
        if act::button(ui, "replay", Rect::new(r.x, r.y + 3.0, pw, 26.0), &pl, ButtonKind::Normal) {
            if playing {
                self.playing = None;
            } else {
                let from = self.scrub.filter(|&s| s < dur - 0.05).unwrap_or(0.0);
                self.playing = Some((ui.input.time, from, 1.0));
            }
        }
        let ll = tr("Now");
        let lw = ui.button_width(&ll);
        if act::button_enabled(ui, "scrub", Rect::new(r.x + pw + 6.0, r.y + 3.0, lw, 26.0), &ll, ButtonKind::Ghost, self.scrub.is_some()) {
            self.scrub = None;
            self.playing = None;
        }
        let label = format!("{} / {}", clock(self.now()), clock(dur));
        let tw = (ui.text_width(&label, 11.5, Font::Mono) + 12.0).max(126.0);
        let track = Rect::new(r.x + pw + lw + 20.0, r.y + 8.0, (r.w - pw - lw - tw - 30.0).max(40.0), 16.0);
        ui.canvas.fill_round_rect(Rect::new(track.x, track.y + 6.0, track.w, 4.0), 2.0, t.track);
        for nd in &self.run.nodes {
            let x = track.x + (nd.t0 / dur) as f32 * track.w;
            ui.canvas.fill_rect(Rect::new(x, track.y + 1.0, 1.0, 14.0), kind_color(&t, nd.kind).with_alpha(0.6));
        }
        let hx = track.x + (self.now() / dur).clamp(0.0, 1.0) as f32 * track.w;
        ui.canvas.fill_rect(Rect::new(track.x, track.y + 6.0, hx - track.x, 4.0), t.series);
        ui.canvas.fill_circle(hx, track.y + 8.0, 6.0, t.series_strong);
        let wid = id("agentlab-scrub");
        modeldive_ui::audit::bind("scrub");
        let (mx, _) = ui.input.mouse;
        if ui.hover(track.inset(-6.0)) {
            ui.set_cursor(Cursor::Hand);
            if ui.input.pressed {
                ui.state.active = Some(wid);
            }
        }
        if ui.state.active == Some(wid) {
            if ui.input.down {
                self.playing = None;
                let k = ((mx - track.x) / track.w).clamp(0.0, 1.0) as f64;
                self.scrub = if k >= 0.999 { None } else { Some(k * dur) };
            } else {
                ui.state.active = None;
            }
        }
        ui.label_right(Rect::new(r.right() - tw, r.y + 3.0, tw, 26.0), &label, 11.5, Font::Mono, t.ink2);
    }

    // -----------------------------------------------------------------------------------------
    // Bottom strip

    fn strip(&mut self, ui: &mut Ui, r: Rect) {
        let tt = self.now();
        let w = r.w;
        let gap = 8.0;
        let (models_w, setup_w, log_w, disp_w) = if w > 1300.0 { (w * 0.30, w * 0.14, w * 0.21, w * 0.18) } else { (w * 0.30, 0.0, w * 0.23, w * 0.23) };
        let cost_w = w - models_w - setup_w - log_w - disp_w - gap * if setup_w > 0.0 { 4.0 } else { 3.0 };
        let mut x = r.x;
        let mut take = |ww: f32| {
            let rr = Rect::new(x, r.y, ww, r.h);
            x += ww + gap;
            rr
        };
        let pm = take(models_w);
        let ps = if setup_w > 0.0 { Some(take(setup_w)) } else { None };
        let pl = take(log_w);
        let pd = take(disp_w);
        let pc = take(cost_w);
        let models = self.run.models(tt);
        self.models_panel(ui, pm, &models);
        if let Some(ps) = ps {
            self.setup_panel(ui, ps, &models);
        }
        self.log_panel(ui, pl, tt);
        self.dispatch_panel(ui, pd, tt);
        self.cost_panel(ui, pc, tt, &models);
    }

    fn panel(ui: &mut Ui, r: Rect, title: &str) -> Rect {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(r, 10.0, t.surface);
        ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
        let low = title.to_ascii_lowercase();
        let col = if low.contains("cost") {
            Color::hex(0x10B981)
        } else if low.contains("dispatch") {
            Color::hex(0xF59E0B)
        } else if low.contains("log") {
            Color::hex(0x8B5CF6)
        } else {
            Color::hex(0x3B82F6)
        };
        let dot = ui.at(r, 10.0, 7.0, r.y + 11.5, 7.0);
        ui.canvas.fill_circle(dot.x + 3.5, dot.y + 3.5, 3.2, col);
        ui.label(ui.at(r, 22.0, (r.w - 30.0).max(40.0), r.y + 7.0, 16.0), &title.to_uppercase(), 10.0, Font::Bold, t.ink2);
        ui.canvas.fill_rect(Rect::new(r.x + 10.0, r.y + 27.0, (r.w - 20.0).max(0.0), 1.0), t.border.with_alpha(0.5));
        Rect::new(r.x + 10.0, r.y + 33.0, (r.w - 20.0).max(20.0), (r.h - 40.0).max(16.0))
    }

    fn models_panel(&self, ui: &mut Ui, r: Rect, models: &[lab::ModelStat]) {
        let t = ui.theme.clone();
        let a = Self::panel(ui, r, &tr("Models"));
        if models.is_empty() {
            ui.label(Rect::new(a.x, a.y, a.w, 18.0), &tr("No model requests yet."), 11.5, Font::Regular, t.muted);
            return;
        }
        let n = models.len().min(4);
        let cw = (a.w - 8.0 * (n as f32 - 1.0)) / n as f32;
        let dur = self.now().max(0.001);
        for (k, m) in models.iter().take(n).enumerate() {
            let c = Rect::new(a.x + k as f32 * (cw + 8.0), a.y, cw, a.h);
            ui.canvas.fill_round_rect(c, 6.0, t.inset);
            let col = t.palette[(k + 2) % 8];
            ui.canvas.fill_rect(Rect::new(c.x, c.y + 6.0, 3.0, c.h - 12.0), col);
            let x = c.x + 10.0;
            let iw = c.w - 16.0;
                        ui.label(Rect::new(x, c.y + 20.0, iw, 14.0), &m.role, 9.5, Font::Regular, t.muted);
            let (st, sc) = if m.running { (tr("running"), t.warning) } else if m.failed > 0 { (trf("{} failed", &[&m.failed]), t.critical) } else { (tr("idle"), t.good) };
            ui.label_right(Rect::new(x, c.y + 4.0, iw, 16.0), &st, 9.5, Font::Medium, sc);
            let sw = ui.text_width(&st, 9.5, Font::Medium) + 6.0;
            ui.label(Rect::new(x, c.y + 4.0, (iw - sw).max(20.0), 16.0), &lab::short_model(&m.model), 11.5, Font::Bold, t.ink);
            let rows = [(tr("$/M"), format!("{:.2}", m.per_m())), (tr("spent"), money(m.cost)), (tr("tokens"), kfmt(m.tokens.total())), (tr("requests"), m.requests.to_string()), (tr("load"), format!("{:.0}%", (m.busy / dur * 100.0).min(100.0)))];
            let mut y = c.y + 38.0;
            for (kk, v) in rows {
                if y + 14.0 > c.bottom() - 30.0 {
                    break;
                }
                ui.label(Rect::new(x, y, iw * 0.5, 14.0), &kk, 9.5, Font::Regular, t.muted);
                ui.label_right(Rect::new(x, y, iw, 14.0), &v, 10.0, Font::Mono, t.ink);
                y += 14.0;
            }
            // Sparkline: tokens per request.
            let sp = Rect::new(x, c.bottom() - 26.0, iw, 20.0);
            let hi = m.spark.iter().cloned().fold(1.0, f32::max);
            if m.spark.len() >= 2 {
                let pts: Vec<(f32, f32)> = m.spark.iter().enumerate().map(|(i, v)| (sp.x + i as f32 / (m.spark.len() - 1) as f32 * sp.w, sp.bottom() - v / hi * sp.h)).collect();
                ui.canvas.fill_under(&pts, sp.bottom(), col.with_alpha(0.15));
                ui.canvas.polyline(&pts, 1.2, col);
            } else if let Some(v) = m.spark.first() {
                ui.canvas.fill_rect(Rect::new(sp.x, sp.bottom() - v / hi * sp.h, 4.0, v / hi * sp.h), col);
            }
        }
    }

    fn setup_panel(&self, ui: &mut Ui, r: Rect, models: &[lab::ModelStat]) {
        let t = ui.theme.clone();
        let a = Self::panel(ui, r, "team.setup");
        let agents = self.run.nodes.iter().filter(|n| n.kind == Kind::Agent).count();
        let tools: std::collections::BTreeSet<&str> = self.run.nodes.iter().filter(|n| n.kind == Kind::Tool).map(|n| n.title.as_str()).collect();
        let mut lines: Vec<(String, Color)> = vec![(format!("source  = {}", self.run.source), t.ink2)];
        for m in models.iter().take(4) {
            let role = m.role.split(" · ").next().unwrap_or("").to_string();
            lines.push((format!("{:<7} = {}", if role.is_empty() { "model" } else { &role }, lab::short_model(&m.model)), t.ink));
        }
        lines.push((format!("agents  = {agents}"), t.ink2));
        lines.push((format!("tools   = {}", tools.len()), t.ink2));
        let cached: i64 = self.run.tokens(f64::MAX).cache_read;
        lines.push((format!("cache   = {}", if cached > 0 { "on" } else { "off" }), t.ink2));
        lines.push((format!("record  = {}", if lab::recording() { "on" } else { "off" }), t.ink2));
        for (k, (l, c)) in lines.iter().enumerate() {
            let y = a.y + k as f32 * 15.0;
            if y + 14.0 > a.bottom() {
                break;
            }
            ui.label(Rect::new(a.x, y, a.w, 14.0), l, 10.0, Font::Mono, *c);
        }
    }

    fn log_panel(&self, ui: &mut Ui, r: Rect, tt: f64) {
        let t = ui.theme.clone();
        let a = Self::panel(ui, r, &tr("Run log"));
        let lines: Vec<&lab::LogLine> = self.run.log.iter().filter(|l| l.t <= tt + 1e-9).collect();
        let fit = (a.h / 14.0) as usize;
        let start = lines.len().saturating_sub(fit);
        for (k, l) in lines[start..].iter().enumerate() {
            let y = a.y + k as f32 * 14.0;
            let fresh = tt - l.t < 1.0;
            let c = if l.result.starts_with("error") || l.result.contains("fail") || l.result.contains("FAIL") { t.critical } else if fresh { t.ink } else { t.ink2 };
            let s = format!("{} {} {} → {}{}", clock(l.t), lab::short_model(&l.model), l.event, l.result, if l.retries > 0 { format!(" ↻{}", l.retries) } else { String::new() });
            ui.label(Rect::new(a.x, y, a.w, 14.0), &s, 9.5, Font::Mono, c);
        }
    }

    fn dispatch_panel(&self, ui: &mut Ui, r: Rect, tt: f64) {
        let t = ui.theme.clone();
        let a = Self::panel(ui, r, &tr("Dispatch"));
        let agents: Vec<&Node> = self.run.nodes.iter().filter(|n| n.kind == Kind::Agent && n.t0 <= tt).collect();
        let active = |n: &Node| n.t0 <= tt && (n.t1 > tt || (n.state == State::Running && self.run.live));
        let parallel = agents.iter().filter(|n| active(n)).count();
        let queued: i64 = self.run.nodes.iter().filter(|n| n.kind == Kind::Queue && n.t0 <= tt).filter_map(|n| n.outs.first().and_then(|p| p.value.parse::<i64>().ok())).sum();
        let head = trf("{} parallel · {} serial · queue {}", &[&parallel, &agents.len().saturating_sub(parallel), &queued]);
        let hh = ui.paragraph(Rect::new(a.x, a.y, a.w, 30.0), &head, 9.5, Font::Mono, t.ink2);
        let mut y = a.y + hh.max(14.0) + 4.0;
        for (k, ag) in agents.iter().enumerate() {
            if y + 22.0 > a.bottom() {
                break;
            }
            let work: Vec<&Node> = self.run.nodes.iter().filter(|n| n.agent == Some(ag.id) && n.t0 <= tt && n.kind != Kind::Prompt).collect();
            let done = work.iter().filter(|n| n.t1 <= tt && n.state != State::Running).count();
            let total = work.len().max(1);
            let k01 = if active(ag) { done as f32 / total as f32 } else { 1.0 };
            ui.label(Rect::new(a.x, y, a.w * 0.7, 12.0), &ag.title, 9.5, Font::Medium, t.ink);
            ui.label_right(Rect::new(a.x, y, a.w, 12.0), &format!("{:.0}%", k01 * 100.0), 9.5, Font::Mono, t.ink2);
            let bar = Rect::new(a.x, y + 13.0, a.w, 5.0);
            ui.canvas.fill_round_rect(bar, 2.5, t.track);
            ui.canvas.fill_round_rect(Rect::new(bar.x, bar.y, bar.w * k01, bar.h), 2.5, if ag.state == State::Failed { t.critical } else { t.palette[k % 8] });
            y += 24.0;
        }
    }

    fn cost_panel(&self, ui: &mut Ui, r: Rect, tt: f64, models: &[lab::ModelStat]) {
        let t = ui.theme.clone();
        let a = Self::panel(ui, r, &tr("Session cost"));
        let curve = self.run.cost_curve(tt);
        let (total, base) = curve.last().map(|c| (c.1, c.2)).unwrap_or((0.0, 0.0));
        let tok = self.run.tokens(tt);
        ui.label(Rect::new(a.x, a.y, a.w, 30.0), &money(total), 24.0, Font::Bold, t.ink);
        let blended = if tok.total() > 0 { total / tok.total() as f64 * 1e6 } else { 0.0 };
        let advisor = models.iter().filter(|m| m.role.contains("advisor")).map(|m| m.requests).sum::<usize>();
        let lines = [
            trf("{} input tokens ({} cached)", &[&kfmt(tok.total_in()), &kfmt(tok.cache_read)]),
            trf("blended ${}/M · advisor calls {}", &[&format!("{blended:.2}"), &advisor]),
            if base > 0.0 { trf("{} if all on the top model ({}% saved)", &[&money(base), &format!("{:.0}", (1.0 - total / base) * 100.0)]) } else { String::new() },
        ];
        let mut y = a.y + 32.0;
        for l in lines {
            ui.label(Rect::new(a.x, y, a.w, 13.0), &l, 9.5, Font::Mono, t.ink2);
            y += 13.0;
        }
        // Share per model.
        let all: f64 = models.iter().map(|m| m.cost).sum();
        if all > 0.0 {
            let mut x = a.x;
            for (k, m) in models.iter().enumerate() {
                let w = (m.cost / all) as f32 * a.w;
                ui.canvas.fill_rect(Rect::new(x, y + 2.0, w, 5.0), t.palette[(k + 2) % 8]);
                x += w;
            }
            y += 10.0;
        }
        let ch = Rect::new(a.x, y + 2.0, a.w, (a.bottom() - y - 2.0).max(10.0));
        ui.canvas.fill_round_rect(ch, 4.0, t.inset);
        let dur = self.run.duration.max(0.001);
        let hi = curve.iter().map(|c| c.2.max(c.1)).fold(1e-9, f64::max);
        let pt = |s: f64, v: f64| (ch.x + (s / dur) as f32 * ch.w, ch.bottom() - 2.0 - (v / hi) as f32 * (ch.h - 4.0));
        let mut cur: Vec<(f32, f32)> = Vec::new();
        let mut bas: Vec<(f32, f32)> = Vec::new();
        for c in &curve {
            if let Some(l) = cur.last().copied() {
                cur.push((pt(c.0, c.1).0, l.1));
                bas.push((pt(c.0, c.2).0, bas.last().map(|b: &(f32, f32)| b.1).unwrap_or(l.1)));
            }
            cur.push(pt(c.0, c.1));
            bas.push(pt(c.0, c.2));
        }
        let end = tt.min(dur);
        if let (Some(l), Some(b)) = (cur.last().copied(), bas.last().copied()) {
            cur.push((pt(end, 0.0).0, l.1));
            bas.push((pt(end, 0.0).0, b.1));
        }
        ui.canvas.polyline(&bas, 1.0, t.muted);
        ui.canvas.fill_under(&cur, ch.bottom() - 2.0, t.series.with_alpha(0.18));
        ui.canvas.polyline(&cur, 1.6, t.series);
    }

    // -----------------------------------------------------------------------------------------
    // Prompt tab: the assembled prompt of one request

    fn request_parts(&self, req: usize) -> (Vec<(String, String)>, Tokens, String) {
        let r = &self.run.nodes[req];
        let mut parts: Vec<(String, String)> = Vec::new();
        // Prompt-part nodes and earlier results wired into this request, in wire order; for later
        // rounds the first round's parts come first (the conversation is resent).
        let first = self.run.nodes.iter().position(|n| n.kind == Kind::Model && n.agent == r.agent);
        let mut feeders: Vec<usize> = Vec::new();
        if let Some(f) = first.filter(|&f| f != req) {
            feeders.extend(self.run.edges.iter().filter(|e| e.to == f).map(|e| e.from));
            for n in self.run.nodes.iter().filter(|n| n.id > f && n.id < req && n.agent == r.agent && matches!(n.kind, Kind::Model | Kind::Tool | Kind::Gate | Kind::Diff | Kind::Plan | Kind::Agent)) {
                feeders.push(n.id);
            }
        }
        feeders.extend(self.run.edges.iter().filter(|e| e.to == req).map(|e| e.from));
        let mut seen = std::collections::HashSet::new();
        for f in feeders {
            if !seen.insert(f) {
                continue;
            }
            let n = &self.run.nodes[f];
            let text = match n.kind {
                Kind::Prompt => n.output.clone(),
                Kind::Model => n.output.clone(),
                _ => format!("{}\n{}", n.input, n.output),
            };
            if text.trim().is_empty() {
                continue;
            }
            let name = match n.kind {
                Kind::Prompt => n.title.clone(),
                Kind::Model => format!("{} · {}", tr("answer"), n.title),
                _ => format!("{} · {}", kind_label(n.kind), n.title),
            };
            parts.push((name, text));
        }
        if parts.is_empty() && !r.input.trim().is_empty() {
            parts.push((tr("input"), r.input.clone()));
        }
        (parts, r.tokens, r.model.clone())
    }

    fn prompt_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let reqs: Vec<usize> = self.run.nodes.iter().filter(|n| n.kind == Kind::Model).map(|n| n.id).collect();
        if reqs.is_empty() {
            if crate::components::empty_button(ui, r, &tr("No model request in this run"), &tr("Every request the assistant sends is taken apart here: the instructions, the tools it was offered, the messages, and how many tokens each of them costs. A sample shows a finished run."), &tr("Open the sample run")) {
                if let Err(e) = self.open(SAMPLES[0].0) {
                    self.note = Some(e);
                }
            }
            return;
        }
        let pick = self.request_pick.filter(|p| reqs.contains(p)).or(self.selected.filter(|s| reqs.contains(s))).unwrap_or(reqs[0]);
        let names: Vec<String> = reqs.iter().map(|&i| format!("{} · {}", self.run.nodes[i].title, clock(self.run.nodes[i].t0))).collect();
        let at = reqs.iter().position(|&x| x == pick).unwrap_or(0);
        ui.label(Rect::new(r.x, r.y, 80.0, 28.0), &tr("Request"), 12.0, Font::Medium, t.ink2);
        if let Some(k) = act::dropdown(ui, "request", id("agentlab-req"), Rect::new(r.x + 80.0, r.y, 320.0, 28.0), &names, at) {
            self.request_pick = Some(reqs[k]);
        }
        let (parts, tokens, model) = self.request_parts(pick);
        // The open model's tokenizer measures parts when it is loaded.
        let engine = ctx.model.as_mut().and_then(|m| if m.engine.as_mut().is_some_and(|j| j.done().is_some_and(|r| r.is_ok())) { m.engine() } else { None });
        let measured: Option<Vec<usize>> = if self.run.source == "local" || tokens.total_in() == 0 { engine.as_ref().map(|e| parts.iter().map(|p| e.tokenizer.encode_bare(&p.1).len()).collect()) } else { None };
        let split = prompt::split(&parts, &tokens, measured.as_deref());
        let total: f64 = split.iter().map(|p| p.tokens).sum();
        let src = if tokens.total_in() > 0 { tr("token counts from the provider, shared over the parts by size") } else if measured.is_some() { tr("measured with the open model's tokenizer") } else { tr("estimated (≈ 4 characters a token)") };
        ui.label(Rect::new(r.x + 412.0, r.y, r.w - 412.0, 28.0), &format!("{} {} · {}", kfmt(total.round() as i64), tr("tokens in"), src), 11.5, Font::Regular, t.muted);
        // Bar of parts with the cached share.
        let bar = Rect::new(r.x, r.y + 40.0, r.w, 26.0);
        let mut x = bar.x;
        for (k, p) in split.iter().enumerate() {
            let w = if total > 0.0 { (p.tokens / total) as f32 * bar.w } else { 0.0 };
            let c = t.palette[k % 8];
            ui.canvas.fill_rect(Rect::new(x, bar.y, w, bar.h), c.with_alpha(0.35));
            let cw = if p.tokens > 0.0 { (p.cached / p.tokens) as f32 * w } else { 0.0 };
            ui.canvas.fill_rect(Rect::new(x, bar.y, cw, bar.h), c);
            let ww = if p.tokens > 0.0 { (p.written / p.tokens) as f32 * w } else { 0.0 };
            for sx in (0..(ww as i32)).step_by(4) {
                ui.canvas.fill_rect(Rect::new(x + cw + sx as f32, bar.y, 1.5, bar.h), c.with_alpha(0.9));
            }
            if w > 40.0 {
                ui.label(Rect::new(x + 4.0, bar.y, w - 8.0, bar.h), &p.name, 10.0, Font::Medium, t.ink);
            }
            ui.tooltip(Rect::new(x, bar.y, w, bar.h), format!("{} · {} tokens · {} cached · {} written", p.name, kfmt(p.tokens.round() as i64), kfmt(p.cached.round() as i64), kfmt(p.written.round() as i64)));
            x += w;
        }
        ui.label(Rect::new(r.x, bar.bottom() + 2.0, r.w, 16.0), &tr("solid = read from the cache · striped = written to the cache · light = plain input"), 10.0, Font::Regular, t.muted);
        // Table.
        let mut y = bar.bottom() + 24.0;
        let cols = [0.0, 0.34, 0.48, 0.60, 0.72, 0.86];
        let heads = [tr("Part"), tr("Tokens"), tr("Share"), tr("Cached"), tr("Written"), tr("Cost")];
        for (k, h) in heads.iter().enumerate() {
            ui.label(Rect::new(r.x + cols[k] * r.w.min(900.0), y, 120.0, 16.0), h, 10.5, Font::Bold, t.muted);
        }
        y += 18.0;
        for (k, p) in split.iter().enumerate() {
            let vals = [p.name.clone(), kfmt(p.tokens.round() as i64), format!("{:.1}%", if total > 0.0 { p.tokens / total * 100.0 } else { 0.0 }), kfmt(p.cached.round() as i64), kfmt(p.written.round() as i64), money(prompt::part_cost(p, &model))];
            ui.canvas.fill_rect(Rect::new(r.x, y + 4.0, 8.0, 8.0), t.palette[k % 8]);
            for (c, v) in vals.iter().enumerate() {
                ui.label(Rect::new(r.x + 14.0 * (c == 0) as i32 as f32 + cols[c] * r.w.min(900.0), y, if c == 0 { 280.0 } else { 120.0 }, 16.0), v, 11.0, if c == 0 { Font::Medium } else { Font::Mono }, t.ink);
            }
            y += 17.0;
            if y > r.y + 300.0 {
                break;
            }
        }
        // Token view.
        y += 8.0;
        ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("Tokens of the assembled prompt (colour = part; darker = from the cache)"), 11.5, Font::Bold, t.ink2);
        y += 22.0;
        let area = Rect::new(r.x, y, r.w, r.bottom() - y);
        let mut budget = 2400usize;
        let pieces: Vec<(usize, String, bool)> = {
            let mut v = Vec::new();
            for (k, p) in split.iter().enumerate() {
                let n = budget.min(if k + 1 == split.len() { budget } else { 900 });
                let ps: Vec<String> = match &engine {
                    Some(e) => e.tokenizer.encode_bare(&p.text).into_iter().take(n).map(|i| e.tokenizer.decode(&[i], false)).collect(),
                    None => prompt::pieces(&p.text, n),
                };
                let cached_n = if p.tokens > 0.0 { (p.cached / p.tokens * ps.len() as f64) as usize } else { 0 };
                budget = budget.saturating_sub(ps.len());
                for (j, s) in ps.into_iter().enumerate() {
                    v.push((k, s, j < cached_n));
                }
            }
            v
        };
        ui.scroll(id("agentlab-tokens"), area, |ui, a| {
            let (mut x, mut y) = (a.x, a.y);
            for (k, s, cached) in &pieces {
                let shown: String = s.replace('\n', "⏎").chars().take(24).collect();
                let w = ui.text_width(&shown, 10.5, Font::Mono) + 4.0;
                if x + w > a.right() {
                    x = a.x;
                    y += 16.0;
                }
                let c = t.palette[*k % 8];
                ui.canvas.fill_round_rect(Rect::new(x, y + 1.0, w, 14.0), 3.0, c.with_alpha(if *cached { 0.38 } else { 0.14 }));
                ui.label(Rect::new(x + 2.0, y, w, 16.0), &shown, 10.5, Font::Mono, t.ink);
                x += w + 1.0;
            }
            y - a.y + 20.0
        });
    }

    // -----------------------------------------------------------------------------------------
    // A/B tab

    fn start_ab(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        if self.ab_job.is_some() {
            return Err(tr("A test is already running."));
        }
        let (tpls, evals) = self.library().clone();
        let a = tpls.get(self.ab_pick[0]).cloned().ok_or("no template A")?;
        let b = tpls.get(self.ab_pick[1]).cloned().ok_or("no template B")?;
        let set = evals.get(self.eval_pick).cloned().ok_or("no eval set")?;
        let max = self.max_tokens;
        self.ab = vec![[None, None]; set.cases.len()];
        self.attr.clear();
        if self.target == 1 {
            let Some(m) = ctx.model.as_mut() else { return Err(tr("Open a text-generation model (and wait for it to load) to run variants on it.")) };
            let Some(e) = m.engine() else {
                if m.engine.is_some() {
                    self.ab_pending = true;
                    return Ok(tr("Loading the open model; the test starts when it is ready."));
                }
                return Err(tr("Open a text-generation model (and wait for it to load) to run variants on it."));
            };
            self.ab_pending = false;
            self.ab_job = Some(
                Stream::spawn_model(
                    move |send, progress| {
                    let total = set.cases.len() * 2;
                    for (ci, case) in set.cases.iter().enumerate() {
                        for (vi, tpl) in [&a, &b].iter().enumerate() {
                            if progress.cancelled() {
                                return;
                            }
                            progress.set((ci * 2 + vi) as f32 / total as f32, format!("{} {}", tpl.name, ci + 1));
                            let started = std::time::Instant::now();
                            let ans = match prompt::ask_local(&e, &tpl.parts(&case.input), max as usize, &|| progress.cancelled()) {
                                Ok((text, tokens)) => Answer { score: prompt::score(&text, case), text, tokens, seconds: started.elapsed().as_secs_f64(), error: None },
                                Err(x) => Answer { error: Some(x), ..Default::default() },
                            };
                            if !send(AbMsg::Answer(ci, vi, ans)) {
                                return;
                            }
                        }
                    }
                },
                    AbMsg::Failed,
                )
                .named(&tr("A/B prompt test")),
            );
            return Ok(trf("running {} cases × 2 variants on the open model", &[&self.ab.len()]));
        }
        let p = ctx.settings.provider().clone();
        if p.kind == crate::settings::ApiKind::Local {
            return Err(tr("The assistant's provider is the open model: choose \"Open model\" here, or a hosted provider in Settings."));
        }
        if p.kind == crate::settings::ApiKind::Cli {
            return Err(tr("The A/B test needs a provider with an API, because command-line tools do not report comparable numbers. Choose one in Settings › Assistant, or use the open model."));
        }
        let key = p.key(&ctx.settings);
        if p.needs_key && key.is_empty() {
            return Err(trf("Add your {} API key in Settings › Assistant first.", &[&p.name]));
        }
        if (modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some()) && !p.base_url.contains("localhost") && !p.base_url.contains("127.0.0.1") {
            return Err(tr("Offline: hosted providers are switched off."));
        }
        let pname = p.name.clone();
        self.ab_job = Some(
            Stream::spawn(move |send, progress| {
                let total = set.cases.len() * 2;
                for (ci, case) in set.cases.iter().enumerate() {
                    for (vi, tpl) in [&a, &b].iter().enumerate() {
                        if progress.cancelled() {
                            return;
                        }
                        progress.set((ci * 2 + vi) as f32 / total as f32, format!("{} {}", tpl.name, ci + 1));
                        let parts = tpl.parts(&case.input);
                        let system = parts.iter().filter(|p| p.0 == "system").map(|p| p.1.clone()).collect::<Vec<_>>().join("\n\n");
                        let user = parts.iter().filter(|p| p.0 != "system").map(|p| p.1.clone()).collect::<Vec<_>>().join("\n\n");
                        let started = std::time::Instant::now();
                        let ans = match prompt::ask_hosted(&p, &key, &system, &user, max) {
                            Ok((text, tokens)) => Answer { score: prompt::score(&text, case), text, tokens, seconds: started.elapsed().as_secs_f64(), error: None },
                            Err(x) => Answer { error: Some(x), ..Default::default() },
                        };
                        if !send(AbMsg::Answer(ci, vi, ans)) {
                            return;
                        }
                    }
                }
            })
            .named(&tr("A/B prompt test")),
        );
        Ok(trf("running {} cases × 2 variants on {}", &[&self.ab.len(), &pname]))
    }

    fn start_attr(&mut self, ctx: &mut Ctx, case: usize) -> Result<String, String> {
        if self.ab_job.is_some() {
            return Err(tr("A test is already running."));
        }
        let (tpls, evals) = self.library().clone();
        let a = tpls.get(self.ab_pick[0]).cloned().ok_or("no template A")?;
        let set = evals.get(self.eval_pick).cloned().ok_or("no eval set")?;
        let c = set.cases.get(case).cloned().ok_or("no such case")?;
        let answer = self.ab.get(case).and_then(|x| x[0].as_ref()).map(|a| a.text.clone()).filter(|t| !t.trim().is_empty()).ok_or_else(|| tr("Run the A/B test on the open model first: attribution explains variant A's answer."))?;
        let e = ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("Open a text-generation model (and wait for it to load) to run variants on it."))?;
        // Parts: the template's system, its instructions around the input, and the input itself.
        let mut parts: Vec<(String, String)> = Vec::new();
        if !a.system.trim().is_empty() {
            parts.push(("system".into(), a.system.clone()));
        }
        let wrapper = a.user.replace("{input}", "").trim().to_string();
        if !wrapper.is_empty() {
            parts.push(("instructions".into(), wrapper));
        }
        parts.push(("input".into(), c.input.clone()));
        self.ab_case = case;
        self.ab_job = Some(
            Stream::spawn_model(
                move |send, progress| {
                progress.set(0.0, tr("Attributing the answer to the prompt parts"));
                match prompt::attribute(&e, &parts, &answer, &|| progress.cancelled()) {
                    Ok(v) => {
                        send(AbMsg::Attr(v));
                    }
                    Err(x) => {
                        send(AbMsg::Failed(x));
                    }
                }
            },
                AbMsg::Failed,
            )
            .named(&tr("Prompt attribution")),
        );
        Ok(tr("attributing variant A's answer to its prompt parts"))
    }

    fn pump_ab(&mut self, ui: &mut Ui) {
        let Some(job) = self.ab_job.as_mut() else { return };
        job.pump();
        let open = job.open;
        let items = std::mem::take(&mut job.items);
        for m in items {
            match m {
                AbMsg::Answer(c, v, a) => {
                    if let Some(row) = self.ab.get_mut(c) {
                        row[v] = Some(a);
                    }
                }
                AbMsg::Attr(v) => self.attr = v,
                AbMsg::Failed(e) => self.note = Some(e),
            }
        }
        if open {
            ui.state.animating = true;
        } else {
            self.ab_job = None;
            if self.ab.iter().any(|r| r[0].is_some() || r[1].is_some()) && self.attr.is_empty() {
                self.finish_ab();
            }
        }
    }

    /// A finished A/B test becomes a run (graph, costs, log), recorded like the assistant's.
    fn finish_ab(&mut self) {
        let (tpls, evals) = self.library().clone();
        let (Some(a), Some(b), Some(set)) = (tpls.get(self.ab_pick[0]), tpls.get(self.ab_pick[1]), evals.get(self.eval_pick)) else { return };
        let model = if self.target == 1 { "open model".to_string() } else { String::new() };
        let mut run = Run::new(if self.target == 1 { "local" } else { "ab" }, &format!("A/B · {} vs {} · {}", a.name, b.name, set.name));
        let mut t = 0.0;
        let mut rates = [0.0f64; 2];
        for (vi, tpl) in [a, b].iter().enumerate() {
            let mut agent = Node::new(0, Kind::Agent, &format!("{} · {} v{}", ["A", "B"][vi], tpl.name, tpl.version()), 0.0);
            agent.state = State::Done;
            let ag = run.add(agent);
            let mut sys = Node::new(0, Kind::Prompt, "system", 0.0);
            sys.output = tpl.system.clone();
            sys.state = State::Done;
            sys.agent = Some(ag);
            let s = run.add(sys);
            run.wire(ag, s, "system", &tpl.system, 0.0);
            let mut gate = Node::new(0, Kind::Gate, &format!("{} · {}", ["A", "B"][vi], tr("checks")), 0.0);
            gate.agent = Some(ag);
            let g_ix = run.add(gate);
            let mut passed = 0usize;
            for (ci, case) in set.cases.iter().enumerate() {
                let Some(ans) = self.ab.get(ci).and_then(|r| r[vi].clone()) else { continue };
                let mut u = Node::new(0, Kind::Prompt, &format!("case {}", ci + 1), t);
                u.output = tpl.parts(&case.input).last().map(|p| p.1.clone()).unwrap_or_default();
                u.state = State::Done;
                u.agent = Some(ag);
                let ui_ = run.add(u);
                let mut m = Node::new(0, Kind::Model, &format!("{} · {}", ["A", "B"][vi], ci + 1), t);
                m.model = if model.is_empty() { self.ab_model.clone() } else { model.clone() };
                m.tokens = ans.tokens;
                m.t1 = t + ans.seconds;
                m.output = ans.error.clone().unwrap_or(ans.text.clone());
                m.state = if ans.error.is_some() { State::Failed } else { State::Done };
                m.agent = Some(ag);
                m.outs = vec![lab::Port { name: tr("score"), value: format!("{:.0}%", ans.score * 100.0) }];
                m.chips = vec![if ans.score >= 0.999 { "passes".into() } else { "fails".into() }];
                passed += (ans.score >= 0.999) as usize;
                let mi = run.add(m);
                run.wire(s, mi, "system", &tpl.system, t);
                run.wire(ui_, mi, "user", &case.input, t);
                run.wire(mi, g_ix, "answer", &ans.text, t + ans.seconds);
                run.log(t + ans.seconds, &run.nodes[mi].model.clone(), &format!("{} case {}", ["A", "B"][vi], ci + 1), &format!("score {:.0}%", ans.score * 100.0), 0);
                t += ans.seconds;
            }
            let rate = passed as f64 / set.cases.len().max(1) as f64;
            rates[vi] = rate;
            let gn = &mut run.nodes[g_ix];
            gn.t0 = t;
            gn.t1 = t;
            gn.state = State::Done;
            gn.outs = vec![lab::Port { name: tr("pass rate"), value: format!("{:.0}%", rate * 100.0) }];
            gn.chips = vec![format!("{passed}/{} {}", set.cases.len(), if rate >= 0.999 { "passes" } else { "fix?" })];
            self.scores.push((tpl.name.clone(), tpl.version(), set.name.clone(), rate, crate::bench::now_string()));
        }
        let mut v = Node::new(0, Kind::Verdict, &tr("A/B verdict"), t);
        v.state = State::Done;
        v.chips = vec![if rates[0] > rates[1] { "A wins".into() } else if rates[1] > rates[0] { "B wins".into() } else { "tie?".into() }];
        let vi = run.add(v);
        let gates: Vec<usize> = run.nodes.iter().filter(|n| n.kind == Kind::Gate).map(|n| n.id).collect();
        for g in gates {
            run.wire(g, vi, "pass rate", &run.nodes[g].outs.first().map(|p| p.value.clone()).unwrap_or_default(), t);
        }
        run.duration = t;
        run.nodes.iter_mut().filter(|n| n.kind == Kind::Agent).for_each(|n| n.t1 = t);
        if lab::recording() {
            lab::save(&run);
        }
        self.key = "ab".into();
        self.run = run;
        self.need_fit = true;
        self.selected = None;
        self.scrub = None;
        self.choices_at = -100.0;
    }

    fn ab_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let (tpls, evals) = self.library().clone();
        if tpls.is_empty() || evals.is_empty() {
            ui.label(Rect::new(r.x, r.y, r.w, 20.0), &tr("Add a template and an eval set first."), 12.5, Font::Regular, t.muted);
            return;
        }
        let names: Vec<String> = tpls.iter().map(|t| format!("{} · v{}", t.name, t.version())).collect();
        let enames: Vec<String> = evals.iter().map(|e| format!("{} · {} {}", e.name, e.cases.len(), tr("cases"))).collect();
        // The three menus share what the two fixed controls leave.
        let run_w = ui.button_width(&tr("Run A/B")).max(ui.button_width(&tr("Stop")));
        let pick_w = ((r.w - 250.0 - run_w - 80.0) / 3.0).clamp(110.0, 220.0);
        let mut x = r.x;
        for (vi, l) in ["A", "B"].iter().enumerate() {
            ui.label(Rect::new(x, r.y, 20.0, 28.0), l, 13.0, Font::Bold, t.palette[vi]);
            if let Some(k) = act::dropdown(ui, "ab_run", id(&format!("agentlab-ab{vi}")), Rect::new(x + 20.0, r.y, pick_w, 28.0), &names, self.ab_pick[vi].min(names.len() - 1)) {
                self.ab_pick[vi] = k;
            }
            x += pick_w + 30.0;
        }
        if let Some(k) = act::dropdown(ui, "ab_run", id("agentlab-eval"), Rect::new(x, r.y, pick_w, 28.0), &enames, self.eval_pick.min(enames.len() - 1)) {
            self.eval_pick = k;
        }
        x += pick_w + 10.0;
        let targets = [tr("Hosted provider"), tr("Open model")];
        if let Some(k) = act::tabs(ui, "ab_run", Rect::new(x, r.y, 250.0, 28.0), &[targets[0].as_str(), targets[1].as_str()], self.target) {
            self.target = k;
        }
        x += 260.0;
        let running = self.ab_job.is_some();
        let rl = if running { tr("Stop") } else { tr("Run A/B") };
        let rw = ui.button_width(&rl);
        if act::button(ui, "ab_run", Rect::new(x, r.y, rw, 28.0), &rl, ButtonKind::Primary) {
            if running {
                if let Some(j) = self.ab_job.take() {
                    j.progress.cancel();
                }
            } else {
                self.ab_model = ctx.settings.provider().model.clone();
                if self.ab_model.is_empty() {
                    self.ab_model = "claude-sonnet-5-6".into();
                }
                match self.start_ab(ctx) {
                    Ok(m) => self.note = Some(m),
                    Err(e) => self.note = Some(e),
                }
            }
        }
        let sub = if self.target == 0 { trf("{} · {} · up to {} output tokens per answer", &[&ctx.settings.provider().name, &ctx.settings.provider().model, &self.max_tokens]) } else { tr("the open model, greedy") };
        ui.label(Rect::new(r.x, r.y + 32.0, r.w, 16.0), &sub, 10.5, Font::Regular, t.muted);
        // Totals.
        let mut y = r.y + 54.0;
        let colw = (r.w - 20.0) / 2.0;
        for vi in 0..2 {
            let got: Vec<&Answer> = self.ab.iter().filter_map(|row| row[vi].as_ref()).collect();
            let pass = got.iter().filter(|a| a.score >= 0.999).count();
            let mut tk = Tokens::default();
            for a in &got {
                tk.add(&a.tokens);
            }
            let cost = if self.target == 0 { tk.cost(&self.ab_model).map(money).unwrap_or_default() } else { String::new() };
            let tpl = tpls.get(self.ab_pick[vi]).map(|t| t.name.clone()).unwrap_or_default();
            let s = if got.is_empty() { format!("{} · {tpl}", ["A", "B"][vi]) } else { format!("{} · {tpl}: {} {}/{} · {} in · {} out {}", ["A", "B"][vi], tr("passes"), pass, got.len(), kfmt(tk.total_in()), kfmt(tk.output), cost) };
            ui.label(Rect::new(r.x + vi as f32 * (colw + 20.0), y, colw, 18.0), &s, 11.5, Font::Bold, t.palette[vi]);
        }
        y += 24.0;
        let rows = self.ab.clone();
        let cases = evals.get(self.eval_pick).map(|e| e.cases.clone()).unwrap_or_default();
        let attr = self.attr.clone();
        let local = self.target == 1;
        let mut attribute_case = None;
        ui.scroll(id("agentlab-ab"), Rect::new(r.x, y, r.w, r.bottom() - y), |ui, a| {
            let mut y = a.y;
            for (ci, case) in cases.iter().enumerate() {
                let row = rows.get(ci).cloned().unwrap_or([None, None]);
                ui.label(Rect::new(a.x, y, a.w - 160.0, 18.0), &format!("{}. {}", ci + 1, case.input), 12.0, Font::Medium, t.ink);
                ui.label_right(Rect::new(a.x, y, a.w, 18.0), &case.expect.join(" · "), 10.0, Font::Mono, t.muted);
                y += 20.0;
                let mut hmax: f32 = 18.0;
                for vi in 0..2 {
                    let cx = a.x + vi as f32 * (colw + 20.0);
                    let (text, col) = match &row[vi] {
                        Some(ans) => match &ans.error {
                            Some(e) => (format!("⚠ {e}"), t.critical),
                            None => (format!("[{:.0}%] {}", ans.score * 100.0, ans.text.trim()), t.ink),
                        },
                        None if running => ("…".into(), t.muted),
                        None => (tr("not asked yet"), t.muted),
                    };
                    let h = ui.paragraph(Rect::new(cx, y, colw, 18.0), &lab::clip(&text, 700), 11.0, Font::Regular, col);
                    hmax = hmax.max(h);
                }
                y += hmax + 4.0;
                if let (Some(x0), Some(x1)) = (&row[0], &row[1]) {
                    // Word diff, A → B.
                    let d = prompt::diff(x0.text.trim(), x1.text.trim());
                    let (mut x, mut yy) = (a.x, y);
                    ui.label(Rect::new(x, yy, 60.0, 16.0), &format!("{} {:.0}%", tr("same"), prompt::similarity(&x0.text, &x1.text) * 100.0), 10.0, Font::Mono, t.muted);
                    x += 70.0;
                    for (op, w) in d.iter().take(200) {
                        for word in w.split(' ') {
                            let ww = ui.text_width(word, 10.5, Font::Regular) + 4.0;
                            if x + ww > a.right() {
                                x = a.x + 70.0;
                                yy += 15.0;
                            }
                            let (bg, fg) = match op {
                                Op::Same => (None, t.ink2),
                                Op::Added => (Some(t.good.with_alpha(0.18)), t.good),
                                Op::Removed => (Some(t.critical.with_alpha(0.16)), t.critical),
                            };
                            if let Some(bg) = bg {
                                ui.canvas.fill_round_rect(Rect::new(x - 1.0, yy + 1.0, ww, 13.0), 3.0, bg);
                            }
                            ui.label(Rect::new(x, yy, ww, 15.0), word, 10.5, Font::Regular, fg);
                            x += ww;
                        }
                    }
                    y = yy + 18.0;
                    if local {
                        let l = tr("Attribute A's answer to prompt parts");
                        let w = ui.button_width(&l);
                        modeldive_ui::audit::bind("attribute");
                        if ui.button(Rect::new(a.x, y, w, 24.0), &l, ButtonKind::Ghost) {
                            attribute_case = Some(ci);
                        }
                        y += 28.0;
                    }
                }
                if local && !attr.is_empty() && self.ab_case == ci {
                    let hi = attr.iter().map(|x| x.1.abs()).fold(1e-6, f64::max);
                    for (k, (name, d, ntok)) in attr.iter().enumerate() {
                        ui.label(Rect::new(a.x, y, 140.0, 16.0), &format!("{name} ({ntok} tok)"), 10.5, Font::Medium, t.ink2);
                        let w = (d.abs() / hi) as f32 * (a.w * 0.4);
                        ui.canvas.fill_rect(Rect::new(a.x + 150.0, y + 3.0, w, 10.0), if *d >= 0.0 { t.palette[k % 8] } else { t.critical });
                        ui.label(Rect::new(a.x + 156.0 + w, y, 220.0, 16.0), &format!("{d:+.2} nats"), 10.0, Font::Mono, t.ink2);
                        y += 17.0;
                    }
                    ui.label(Rect::new(a.x, y, a.w, 15.0), &tr("drop in the answer's log-probability when the part is left out (larger = the answer leans on it more)"), 9.5, Font::Regular, t.muted);
                    y += 18.0;
                }
                ui.divider_h(a.x, a.right(), y + 3.0);
                y += 10.0;
            }
            y - a.y
        });
        if let Some(c) = attribute_case {
            match self.start_attr(ctx, c) {
                Ok(m) | Err(m) => self.note = Some(m),
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // Evals and templates

    fn evals_tab(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let evals = self.library().1.clone();
        let (list_card, body_wrap) = ui.lead(r, 256.0f32.min(r.w * 0.30).max(200.0));
        let body = if ui.state.rtl { body_wrap.pad(0.0, 0.0, 12.0, 0.0) } else { body_wrap.pad(12.0, 0.0, 0.0, 0.0) };

        // Left Framed Eval Sets & Pass Rates Card.
        ui.canvas.fill_round_rect(list_card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(list_card, 10.0, 1.0, t.border);
        let lp = list_card.pad(12.0, 12.0, 12.0, 12.0);
        let mut y = lp.y;
        let ic = ui.at(lp, 0.0, 22.0, y, 22.0);
        let ecol = Color::hex(0x10B981);
        ui.canvas.fill_round_rect(ic, 6.0, ecol.with_alpha(if t.dark { 0.22 } else { 0.12 }));
        ui.canvas.line(ic.x + 6.0, ic.y + 11.0, ic.x + 9.5, ic.y + 14.5, 1.6, ecol);
        ui.canvas.line(ic.x + 9.5, ic.y + 14.5, ic.x + 16.0, ic.y + 7.5, 1.6, ecol);
        ui.label(ui.at(lp, 28.0, (lp.w - 28.0).max(40.0), y + 2.0, 18.0), &tr("Eval sets"), 12.5, Font::Bold, t.ink);
        y += 30.0;

        for (k, e) in evals.iter().enumerate() {
            let rr = Rect::new(lp.x, y, lp.w, 34.0);
            let sel = k == self.edit_eval;
            let hov = ui.hover(rr);
            ui.canvas.fill_round_rect(rr, 7.0, if sel { t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else if hov { t.wash } else { t.chrome });
            ui.canvas.stroke_round_rect(rr, 7.0, 1.0, if sel { t.series.with_alpha(0.45) } else { t.border.with_alpha(0.6) });
            if hov {
                ui.set_cursor(Cursor::Hand);
            }
            let cnt = format!("{}", e.cases.len());
            let cw = (ui.text_width(&cnt, 10.0, Font::Mono) + 12.0).max(24.0);
            let cr = ui.at(rr, rr.w - cw - 8.0, cw, rr.y + 8.0, 18.0);
            ui.canvas.fill_round_rect(cr, 9.0, if sel { t.series.with_alpha(0.22) } else { t.surface });
            ui.label_center(cr, &cnt, 10.0, Font::Mono, if sel { t.series_strong } else { t.muted });
            ui.label(ui.at(rr, 10.0, (rr.w - cw - 24.0).max(40.0), rr.y, rr.h), &e.name, 12.0, if sel { Font::Bold } else { Font::Medium }, if sel { t.series_strong } else { t.ink });
            modeldive_ui::audit::bind("eval_save");
            if ui.clicked(rr) {
                self.edit_eval = k;
            }
            y += 40.0;
        }
        let nl = format!("+ {}", tr("New eval set"));
        if act::button(ui, "eval_save", Rect::new(lp.x, y + 2.0, lp.w, 30.0), &nl, ButtonKind::Normal) {
            let lib = self.library();
            lib.1.push(EvalSet { name: format!("Eval {}", lib.1.len() + 1), cases: Vec::new() });
            self.edit_eval = self.library().1.len() - 1;
            self.save_library();
        }
        y += 46.0;
        ui.canvas.fill_rect(Rect::new(lp.x, y, lp.w, 1.0), t.border.with_alpha(0.55));
        y += 10.0;
        ui.label(Rect::new(lp.x, y, lp.w, 18.0), &tr("Recent pass rates").to_uppercase(), 10.0, Font::Bold, t.muted);
        y += 22.0;
        if self.scores.is_empty() {
            ui.paragraph(Rect::new(lp.x, y, lp.w, 48.0), &tr("Run an A/B prompt test to record eval pass rates here."), 11.0, Font::Regular, t.muted);
        } else {
            for (name, ver, set, rate, when) in self.scores.iter().rev().take(10) {
                if y + 24.0 > lp.bottom() {
                    break;
                }
                let row = Rect::new(lp.x, y, lp.w, 22.0);
                let scol = if *rate >= 0.8 { t.good } else if *rate >= 0.5 { t.warning } else { t.critical };
                let pct = format!("{:.0}%", rate * 100.0);
                let pw = 40.0;
                let pr = ui.at(row, 0.0, pw, row.y + 2.0, 18.0);
                ui.canvas.fill_round_rect(pr, 5.0, scol.with_alpha(if t.dark { 0.20 } else { 0.12 }));
                ui.label_center(pr, &pct, 10.0, Font::Mono, scol);
                ui.label(ui.at(row, pw + 6.0, (row.w - pw - 6.0).max(40.0), row.y, row.h), &format!("{name} v{ver} · {set} {}", when.get(11..16).unwrap_or("")), 10.5, Font::Regular, t.ink2);
                y += 25.0;
            }
        }

        if self.edit_loaded.1 != self.edit_eval {
            self.edit_loaded.1 = self.edit_eval;
            if let Some(e) = evals.get(self.edit_eval) {
                self.eval_name = e.name.clone();
                self.eval_text = e.cases.iter().map(|c| format!("{} | {}", c.input, c.expect.join(" ; "))).collect::<Vec<_>>().join("\n");
            }
        }

        // Right Framed Visual Eval Cases Builder Card.
        ui.canvas.fill_round_rect(body, 10.0, t.surface);
        ui.canvas.stroke_round_rect(body, 10.0, 1.0, t.border);
        let b = body.pad(14.0, 12.0, 14.0, 12.0);

        // Top toolbar inside Eval Builder card: Name field + Visual/Raw switcher + Add Case + Save.
        let save_l = tr("Save");
        let add_l = format!("+ {}", tr("Add case"));
        let sw = ui.button_width(&save_l).max(76.0);
        let aw = ui.button_width(&add_l).max(96.0);
        let mode_w = 136.0;
        let name_w = (b.w - sw - aw - mode_w - 24.0).clamp(130.0, 320.0);
        let hdr = Rect::new(b.x, b.y, b.w, 30.0);
        act::text_field(ui, "eval_save", id("agentlab-evalname"), ui.at(hdr, 0.0, name_w, hdr.y, 30.0), &mut self.eval_name, &tr("Eval set name"));
        if let Some(m) = crate::components::segmented_fit(ui, ui.at(hdr, hdr.w - sw - aw - mode_w - 16.0, mode_w, hdr.y, 30.0), &[mark("Visual"), mark("Raw")], usize::from(self.eval_raw_mode)) {
            self.eval_raw_mode = m == 1;
        }
        let add_case = act::button(ui, "eval_save", ui.at(hdr, hdr.w - sw - aw - 8.0, aw, hdr.y, 30.0), &add_l, ButtonKind::Normal);
        let save = act::button(ui, "eval_save", ui.at(hdr, hdr.w - sw, sw, hdr.y, 30.0), &save_l, ButtonKind::Primary);
        if add_case {
            if !self.eval_text.trim().is_empty() && !self.eval_text.ends_with('\n') {
                self.eval_text.push('\n');
            }
            self.eval_text.push_str("New test question? | contains:answer");
        }

        // Assertion syntax chips strip.
        let hint_y = b.y + 38.0;
        let hint_tags = ["contains:text", "not:text", "equals:text", "starts:text", "max_words:n", "min_words:n", "json"];
        let hws: Vec<f32> = hint_tags.iter().map(|s| ui.text_width(s, 10.0, Font::Mono) + 14.0).collect();
        let htot: f32 = hws.iter().sum::<f32>() + (hint_tags.len() - 1) as f32 * 5.0;
        let lbl_checks = tr("Supported checks:");
        let lcw = ui.text_width(&lbl_checks, 10.5, Font::Medium) + 8.0;
        ui.label(ui.at(Rect::new(b.x, hint_y, b.w, 20.0), 0.0, lcw, hint_y, 20.0), &lbl_checks, 10.5, Font::Medium, t.muted);
        crate::components::hstrip(ui, id("agentlab-check-hints"), ui.at(Rect::new(b.x, hint_y, b.w, 22.0), lcw, (b.w - lcw).max(60.0), hint_y, 22.0), htot, t.surface, |ui, sr, sx| {
            let mut ox = 0.0f32;
            for (&tag, &w) in hint_tags.iter().zip(&hws) {
                let cr = ui.at(sr, ox - sx, w, sr.y + 1.0, 19.0);
                ui.canvas.fill_round_rect(cr, 5.0, t.chrome);
                ui.canvas.stroke_round_rect(cr, 5.0, 1.0, t.border.with_alpha(0.7));
                ui.label_center(cr, tag, 10.0, Font::Mono, t.ink2);
                ox += w + 5.0;
            }
        });
        ui.canvas.fill_rect(Rect::new(b.x, hint_y + 27.0, b.w, 1.0), t.border.with_alpha(0.55));

        let content_r = Rect::new(b.x, hint_y + 35.0, b.w, (b.bottom() - (hint_y + 35.0)).max(60.0));
        if self.eval_raw_mode {
            act::text_area(ui, "eval_save", id("agentlab-evaltext"), content_r, &mut self.eval_text, "What is 2+2? | contains:4");
        } else {
            // Structured Visual Test Case Cards (bidirectional live sync with `self.eval_text`!).
            let mut parsed = parse_eval(&self.eval_name, &self.eval_text).cases;
            let mut changed = false;
            let mut delete_idx: Option<usize> = None;
            ui.scroll(id("agentlab-eval-cards"), content_r, |ui, a| {
                let mut cy = a.y;
                if parsed.is_empty() {
                    let empty_r = Rect::new(a.x, cy, (a.w - 8.0).max(160.0), 84.0);
                    ui.canvas.fill_round_rect(empty_r, 8.0, t.chrome);
                    ui.label_center(empty_r, &tr("No test cases yet — click + Add case above to build your eval suite."), 12.0, Font::Regular, t.muted);
                    return 92.0;
                }
                let card_w = (a.w - 8.0).max(200.0);
                for (ci, case) in parsed.iter_mut().enumerate() {
                    let ch = 96.0;
                    let card = Rect::new(a.x, cy, card_w, ch);
                    ui.canvas.fill_round_rect(card, 9.0, t.chrome);
                    ui.canvas.stroke_round_rect(card, 9.0, 1.0, t.border);
                    let cp = card.pad(12.0, 10.0, 12.0, 10.0);

                    // Top row: Case badge + Prompt text field + Delete button.
                    let num_lbl = format!("#{}", ci + 1);
                    let nbw = 32.0;
                    let nbadge = ui.at(cp, 0.0, nbw, cp.y + 3.0, 22.0);
                    ui.canvas.fill_round_rect(nbadge, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                    ui.label_center(nbadge, &num_lbl, 10.5, Font::Bold, t.series_strong);
                    let del_w = 28.0;
                    let input_w = (cp.w - nbw - del_w - 16.0).max(100.0);
                    let prev_in = case.input.clone();
                    act::text_field(ui, "eval_save", id(&format!("eval-case-in-{ci}")), ui.at(cp, nbw + 8.0, input_w, cp.y, 28.0), &mut case.input, &tr("Prompt input…"));
                    if case.input != prev_in {
                        changed = true;
                    }
                    if ui.button(ui.at(cp, cp.w - del_w, del_w, cp.y, 28.0), "×", ButtonKind::Ghost) {
                        delete_idx = Some(ci);
                    }

                    // Bottom row: Colored Assertion Chips + quick preset "+ contains" / "+ max_words" pills.
                    let row2_y = cp.y + 38.0;
                    let mut checks_str = case.expect.join(" ; ");
                    let prev_ck = checks_str.clone();
                    let chk_lbl = tr("Checks");
                    let clw = ui.text_width(&chk_lbl, 10.5, Font::Bold) + 8.0;
                    ui.label(ui.at(Rect::new(cp.x, row2_y, cp.w, 26.0), 0.0, clw, row2_y, 26.0), &chk_lbl, 10.5, Font::Bold, t.muted);

                    // Render colored preview chips + editable assertion field beside them.
                    let mut chip_x = clw + 4.0;
                    let max_chips_x = cp.w * 0.56;
                    for exp in &case.expect {
                        let col = if exp.starts_with("not:") {
                            Color::hex(0xEF4444)
                        } else if exp.starts_with("max_words:") || exp.starts_with("min_words:") {
                            Color::hex(0xF59E0B)
                        } else if exp == "json" {
                            Color::hex(0x8B5CF6)
                        } else {
                            Color::hex(0x10B981)
                        };
                        let ew = (ui.text_width(exp, 10.5, Font::Mono) + 14.0).min(150.0);
                        if chip_x + ew > max_chips_x {
                            break;
                        }
                        let cr = ui.at(Rect::new(cp.x, row2_y, cp.w, 26.0), chip_x, ew, row2_y + 2.0, 22.0);
                        ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                        ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(0.32));
                        ui.label_center(cr, exp, 10.0, Font::Mono, col);
                        chip_x += ew + 5.0;
                    }
                    let edit_x = chip_x.max(clw + 6.0);
                    let edit_w = (cp.w - edit_x).max(110.0);
                    act::text_field(ui, "eval_save", id(&format!("eval-case-ck-{ci}")), ui.at(Rect::new(cp.x, row2_y, cp.w, 26.0), edit_x, edit_w, row2_y, 26.0), &mut checks_str, "contains:Paris ; max_words:40");
                    if checks_str != prev_ck {
                        case.expect = checks_str.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                        changed = true;
                    }
                    cy += ch + 8.0;
                }
                cy - a.y + 8.0
            });
            if let Some(di) = delete_idx {
                if di < parsed.len() {
                    parsed.remove(di);
                    changed = true;
                }
            }
            if changed {
                self.eval_text = parsed.iter().map(|c| format!("{} | {}", c.input, c.expect.join(" ; "))).collect::<Vec<_>>().join("\n");
            }
        }

        if save {
            let set = parse_eval(&self.eval_name, &self.eval_text);
            let k = self.edit_eval;
            let lib = self.library();
            if k < lib.1.len() {
                lib.1[k] = set;
            }
            self.save_library();
            self.note = Some(tr("Eval set saved."));
        }
    }

    fn templates_tab(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let tpls = self.library().0.clone();
        let (list, body) = r.take_left(240.0);
        let mut y = list.y;
        for (k, tp) in tpls.iter().enumerate() {
            let rr = Rect::new(list.x, y, list.w - 10.0, 26.0);
            if k == self.edit_tpl {
                ui.canvas.fill_round_rect(rr, 5.0, t.selection);
            }
            ui.label(rr.inset(6.0), &format!("{} · v{}", tp.name, tp.version()), 12.0, Font::Medium, t.ink);
            modeldive_ui::audit::bind("template_save");
            if ui.clicked(rr) {
                self.edit_tpl = k;
            }
            y += 28.0;
        }
        let nl = format!("+ {}", tr("New template"));
        let nw = ui.button_width(&nl);
        if act::button(ui, "template_save", Rect::new(list.x, y + 4.0, nw, 26.0), &nl, ButtonKind::Ghost) {
            let lib = self.library();
            lib.0.push(Template { name: format!("Template {}", lib.0.len() + 1), system: String::new(), user: "{input}".into(), versions: Vec::new() });
            self.edit_tpl = self.library().0.len() - 1;
            self.save_library();
        }
        if self.edit_loaded.0 != self.edit_tpl {
            self.edit_loaded.0 = self.edit_tpl;
            if let Some(tp) = tpls.get(self.edit_tpl) {
                self.edit = (tp.name.clone(), tp.system.clone(), tp.user.clone());
            }
        }
        let b = body.pad(10.0, 0.0, 0.0, 0.0);
        act::text_field(ui, "template_save", id("agentlab-tplname"), Rect::new(b.x, b.y, 300.0, 28.0), &mut self.edit.0, &tr("Name"));
        let sl = tr("Save as new version");
        let sw = ui.button_width(&sl);
        let save = act::button(ui, "template_save", Rect::new(b.x + 310.0, b.y, sw, 28.0), &sl, ButtonKind::Primary);
        let half = (b.h - 90.0) * 0.45;
        ui.label(Rect::new(b.x, b.y + 36.0, b.w, 16.0), &tr("System"), 11.0, Font::Bold, t.ink2);
        act::text_area(ui, "template_save", id("agentlab-tplsys"), Rect::new(b.x, b.y + 54.0, b.w, half), &mut self.edit.1, &tr("System prompt"));
        let uy = b.y + 60.0 + half;
        ui.label(Rect::new(b.x, uy, b.w, 16.0), &tr("User turn ({input} is replaced by each case)"), 11.0, Font::Bold, t.ink2);
        act::text_area(ui, "template_save", id("agentlab-tpluser"), Rect::new(b.x, uy + 18.0, b.w, 70.0), &mut self.edit.2, "{input}");
        let tk = prompt::estimate_tokens(&self.edit.1) + prompt::estimate_tokens(&self.edit.2);
        let mut y = uy + 94.0;
        ui.label(Rect::new(b.x, y, b.w, 16.0), &trf("≈ {} tokens before the input", &[&tk]), 10.5, Font::Mono, t.muted);
        y += 20.0;
        if let Some(tp) = tpls.get(self.edit_tpl) {
            ui.label(Rect::new(b.x, y, b.w, 16.0), &tr("Versions"), 11.0, Font::Bold, t.ink2);
            y += 18.0;
            for (k, (when, sys, _)) in tp.versions.iter().enumerate().rev().take(((b.bottom() - y) / 18.0).max(0.0) as usize) {
                let d = prompt::diff(sys, &tp.system);
                let changed: usize = d.iter().filter(|x| x.0 != Op::Same).map(|x| x.1.split_whitespace().count()).sum();
                ui.label(Rect::new(b.x, y, b.w - 100.0, 16.0), &format!("v{} · {when} · {} {}", k + 1, changed, tr("words changed since")), 10.5, Font::Mono, t.ink2);
                let rl = tr("Restore");
                modeldive_ui::audit::bind("template_save");
                if ui.button(Rect::new(b.right() - 90.0, y - 2.0, 90.0, 20.0), &rl, ButtonKind::Link) {
                    self.edit.1 = tp.versions[k].1.clone();
                    self.edit.2 = tp.versions[k].2.clone();
                }
                y += 18.0;
            }
        }
        if save {
            let (name, sys, user) = self.edit.clone();
            let k = self.edit_tpl;
            let lib = self.library();
            if let Some(tp) = lib.0.get_mut(k) {
                tp.name = name;
                tp.update(&sys, &user);
            }
            self.save_library();
            self.note = Some(tr("Template saved as a new version."));
        }
    }
}

fn tr_sample(title: &'static str) -> String {
    tr(title)
}

fn parse_eval(name: &str, text: &str) -> EvalSet {
    let cases = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (input, checks) = l.split_once('|').unwrap_or((l, ""));
            prompt::Case { input: input.trim().to_string(), expect: checks.split(';').map(|c| c.trim().to_string()).filter(|c| !c.is_empty()).collect() }
        })
        .collect();
    EvalSet { name: name.trim().to_string(), cases }
}

fn seg_dist(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l = dx * dx + dy * dy;
    let u = if l > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l).clamp(0.0, 1.0) } else { 0.0 };
    let (x, y) = (a.0 + u * dx - p.0, a.1 + u * dy - p.1);
    (x * x + y * y).sqrt()
}

impl super::View for AgentLab {
    fn name(&self) -> &'static str {
        mark("Agent lab")
    }
    fn group(&self) -> &'static str {
        "Test"
    }
    fn hint(&self) -> &'static str {
        mark("Prompts and agent work as a live graph: costs, cache, A/B tests, evals")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.ab_job.is_some() || self.ab_pending
    }
    fn wants_path(&self) -> bool {
        self.choosing_file
    }
    fn cancel_path(&mut self) {
        self.choosing_file = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing_file = false;
        let key = format!("import:{path}");
        if let Err(e) = self.open(&key) {
            self.note = Some(e);
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let started = modeldive_ui::cputime::thread_cpu_ms().unwrap_or(0.0);
        if self.seen_version == u64::MAX {
            if let Ok(k) = std::env::var("MODELDIVE_AGENTLAB_RUN") {
                if let Err(e) = self.open(&k) {
                    self.note = Some(e);
                }
            }
            if let Some(k) = std::env::var("MODELDIVE_AGENTLAB_TAB").ok().and_then(|t| TAB_SLUGS.iter().position(|s| *s == t)) {
                self.tab = k;
            }
            if self.seen_version == u64::MAX {
                self.seen_version = 0;
            }
        }
        // A trace asked for from elsewhere (the assistant panel, the results history).
        if let Some(k) = lab::take_request() {
            self.tab = 0;
            if let Err(e) = self.open(&k) {
                self.note = Some(e);
            }
        }
        self.sync_live();
        if self.ab_pending {
            ui.state.animating = true;
            if ctx.model.as_mut().is_some_and(|m| m.engine.as_mut().is_some_and(|j| j.done().is_some())) {
                self.ab_pending = false;
                if let Err(e) = self.start_ab(ctx) {
                    self.note = Some(e);
                }
            }
        }
        self.pump_ab(ui);
        let t = ui.theme.clone();
        self.refresh_choices(ui.input.time);
        let sub = tr("Prompts and agent work as a live node graph: what each request sends and costs, what the cache saves, and how prompt variants compare.");
        let body = super::header(ui, r, &tr("Agent lab"), &sub);
        let tabs: Vec<String> = TABS.iter().map(|s| tr_dyn_tab(s)).collect();
        let tab_refs: Vec<&str> = tabs.iter().map(String::as_str).collect();
        let sl = if self.strip { tr("Hide panels") } else { tr("Show panels") };
        let sw = ui.button_width(&sl).max(86.0);
        let fl = tr("Fit");
        let fw = ui.button_width(&fl).max(46.0);
        let rec_lbl = tr("Record");
        let rec_w = (ui.text_width(&rec_lbl, 12.0, Font::Medium) + 30.0).max(74.0);
        let il = tr("Import trace…");
        let iw = ui.button_width(&il).max(98.0);
        let actions_w = iw + 8.0 + rec_w + if self.tab == 0 { 6.0 + fw + 6.0 + sw } else { 0.0 };
        let tabs_w_single = 356.0f32.min(body.w * 0.42);
        let two_row = body.w < tabs_w_single + 136.0 + actions_w + 16.0;
        let (bar, bar2, body) = if two_row {
            let (b1, rest) = body.take_top(34.0);
            let (b2, rest) = rest.pad(0.0, 4.0, 0.0, 0.0).take_top(34.0);
            (b1, Some(b2), rest)
        } else {
            let (b1, rest) = body.take_top(34.0);
            (b1, None, rest)
        };
        let tabs_w = if two_row { 380.0f32.min(bar.w * 0.62) } else { tabs_w_single };
        if let Some(k) = act::tabs(ui, "tab", ui.at(bar, 0.0, tabs_w, bar.y + 1.0, 30.0), &tab_refs, self.tab) {
            self.tab = k;
        }
        let labels: Vec<String> = self.choices.iter().map(|c| c.1.clone()).collect();
        let at = self.choices.iter().position(|c| c.0 == self.key).unwrap_or(0);
        let dw = if two_row {
            (bar.w - tabs_w - 10.0).max(110.0)
        } else {
            (bar.w - tabs_w - actions_w - 18.0).max(120.0)
        };
        if let Some(k) = act::dropdown(ui, "source", id("agentlab-source"), ui.at(bar, tabs_w + 8.0, dw, bar.y + 1.0, 30.0), &labels, at) {
            let key = self.choices[k].0.clone();
            if let Err(e) = self.open(&key) {
                self.note = Some(e);
            }
        }
        // Lay out trailing controls on row 1 (wide) or row 2 (compact) so nothing ever clips or overlaps.
        let abar = bar2.unwrap_or(bar);
        let mut right_used = 0.0f32;
        if self.tab == 0 {
            if act::button(ui, "panels", ui.at(abar, abar.w - right_used - sw, sw, abar.y + 1.0, 30.0), &sl, ButtonKind::Normal) {
                self.strip = !self.strip;
            }
            right_used += sw + 6.0;
            if act::button(ui, "fit", ui.at(abar, abar.w - right_used - fw, fw, abar.y + 1.0, 30.0), &fl, ButtonKind::Normal) {
                self.need_fit = true;
            }
            right_used += fw + 6.0;
        }
        let mut rec = lab::recording();
        if act::checkbox(ui, "record", ui.at(abar, abar.w - right_used - rec_w, rec_w, abar.y + 5.0, 22.0), &rec_lbl, &mut rec) {
            lab::set_record(rec);
        }
        right_used += rec_w + 6.0;
        if act::button(ui, "import", ui.at(abar, abar.w - right_used - iw, iw, abar.y + 1.0, 30.0), &il, ButtonKind::Normal) {
            self.choosing_file = true;
            modeldive_ui::request_open(false);
        }
        let body = body.pad(0.0, 6.0, 0.0, 0.0);
        let body = if let Some(n) = self.note.clone() {
            let (nr, rest) = body.take_top(22.0);
            ui.label(nr, &n, 11.5, Font::Regular, t.ink2);
            let cl = Rect::new(nr.right() - 20.0, nr.y, 20.0, 20.0);
            modeldive_ui::audit::bind("tab");
            if ui.button(cl, "×", ButtonKind::Ghost) {
                self.note = None;
            }
            rest
        } else {
            body
        };
        match self.tab {
            0 => {
                let (graph_r, strip_r) = if self.strip && !self.run.nodes.is_empty() && body.h > STRIP_H + 220.0 { let (s, g) = body.take_bottom(STRIP_H); (g, Some(s)) } else { (body, None) };
                let (tl, graph_r) = graph_r.take_bottom(34.0);
                let rtl = ui.state.rtl;
                ui.state.rtl = false;
                let (graph_area, insp) = if self.selected.is_some() { let (i, g) = graph_r.take_right(360.0); (g.pad(0.0, 0.0, 8.0, 0.0), Some(i)) } else { (graph_r, None) };
                self.draw_graph(ui, graph_area);
                if let Some(i) = insp {
                    self.inspector(ui, i);
                }
                ui.state.rtl = rtl;
                self.timeline(ui, tl.pad(0.0, 2.0, 0.0, 0.0));
                if let Some(s) = strip_r {
                    self.strip(ui, s.pad(0.0, 6.0, 0.0, 0.0));
                }
            }
            1 => self.prompt_tab(ui, ctx, body),
            2 => self.ab_tab(ui, ctx, body),
            3 => self.evals_tab(ui, body),
            _ => self.templates_tab(ui, body),
        }
        let ms = (modeldive_ui::cputime::thread_cpu_ms().unwrap_or(0.0) - started) as f32;
        self.frame_ms.push(ms);
        if self.frame_ms.len() > 120 {
            self.frame_ms.remove(0);
        }
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let r = &self.run;
        let m = r.models(f64::MAX);
        let tk = r.tokens(f64::MAX);
        let cost: f64 = m.iter().map(|x| x.cost).sum();
        let mut s = format!("Agent lab, tab {}. Run \"{}\" (source {}, {} nodes, {} wires, {:.1} s{}). Tokens: {} in ({} from cache, {} written), {} out; cost ≈ {}.", TAB_SLUGS[self.tab], r.title, r.source, r.nodes.len(), r.edges.len(), r.duration, if r.live { ", live" } else { "" }, tk.total_in(), tk.cache_read, tk.cache_write, tk.output, money(cost));
        for x in &m {
            s.push_str(&format!(" Model {} ({}): {} requests, {} tokens, {}.", x.model, x.role, x.requests, x.tokens.total(), money(x.cost)));
        }
        if let Some(n) = self.selected.and_then(|i| r.nodes.get(i)) {
            s.push_str(&format!(" Selected: {} {} \"{}\" ({}), input: {} output: {}", kind_label(n.kind), n.id, n.title, state_label(n.state), lab::clip(&n.input, 600), lab::clip(&n.output, 600)));
        }
        s
    }

    fn data(&self, _ctx: &Ctx) -> Json {
        let r = &self.run;
        let tt = self.now();
        let models = Json::Array(r.models(tt).iter().map(|m| obj! { "model" => m.model.clone(), "role" => m.role.clone(), "requests" => m.requests, "running" => m.running, "input_tokens" => m.tokens.total_in(), "output_tokens" => m.tokens.output, "cache_read_tokens" => m.tokens.cache_read, "cache_write_tokens" => m.tokens.cache_write, "cost_usd" => m.cost, "per_million_usd" => m.per_m() }).collect());
        let curve = r.cost_curve(tt);
        let (cost, base) = curve.last().map(|c| (c.1, c.2)).unwrap_or((0.0, 0.0));
        let kinds = Json::Object(Kind::ALL.iter().map(|k| (k.slug().to_string(), Json::from(r.nodes.iter().filter(|n| n.kind == *k && n.t0 <= tt).count()))).collect());
        let nodes = Json::Array(r.nodes.iter().filter(|n| n.t0 <= tt).take(400).map(|n| obj! { "id" => n.id, "kind" => n.kind.slug(), "title" => n.title.clone(), "state" => n.state.slug(), "model" => n.model.clone(), "t0" => n.t0, "t1" => n.t1, "tokens" => n.tokens.total(), "chips" => Json::Array(n.chips.iter().map(|c| Json::from(c.clone())).collect()) }).collect());
        let ab = Json::Array(
            self.ab
                .iter()
                .enumerate()
                .map(|(i, row)| obj! { "case" => i, "a" => row[0].as_ref().map(|a| obj! { "text" => a.text.clone(), "score" => a.score, "error" => a.error.clone().map(Json::from).unwrap_or(Json::Null), "input_tokens" => a.tokens.total_in(), "output_tokens" => a.tokens.output }).unwrap_or(Json::Null), "b" => row[1].as_ref().map(|a| obj! { "text" => a.text.clone(), "score" => a.score, "error" => a.error.clone().map(Json::from).unwrap_or(Json::Null), "input_tokens" => a.tokens.total_in(), "output_tokens" => a.tokens.output }).unwrap_or(Json::Null) })
                .collect(),
        );
        let ms: Vec<f32> = {
            let mut v = self.frame_ms.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v
        };
        obj! {
            "tab" => TAB_SLUGS[self.tab], "run" => self.key.clone(), "title" => r.title.clone(), "source" => r.source.clone(), "live" => r.live,
            "duration" => r.duration, "playhead" => tt, "nodes_by_kind" => kinds, "wires" => r.edges.iter().filter(|e| e.t <= tt).count(),
            "models" => models, "cost_usd" => cost, "baseline_cost_usd" => base, "log" => Json::Array(r.log.iter().rev().take(20).rev().map(|l| Json::from(format!("{} {} {} → {}", clock(l.t), l.model, l.event, l.result))).collect()),
            "selected" => self.selected.map(Json::from).unwrap_or(Json::Null), "nodes" => nodes, "ab" => ab,
            "attribution" => Json::Array(self.attr.iter().map(|(n, d, k)| obj! { "part" => n.clone(), "nats" => *d, "tokens" => *k }).collect()),
            "recording" => lab::recording(), "frame_cpu_ms_median" => ms.get(ms.len() / 2).copied().unwrap_or(0.0),
        }
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("source", mark("Show a run"), "Show a run in the lab: \"live\" (the assistant's current or last run), \"session:N\", \"file:PATH\" (a recording), \"pipeline:ID\" (a canvas pipeline run from the results store), \"result:ID\" (any results-history run with steps: pipelines, guided investigations, model surgery), or a sample: \"sample:claude-code\", \"sample:otel\", \"sample:langsmith\".").str("run", "Run key, e.g. live or sample:claude-code.").req(),
            A::new("import", mark("Import a trace"), "Import a trace file: OpenTelemetry JSON (OTLP resourceSpans with gen_ai.* attributes), LangSmith runs (a list or {runs: [...]}) or a Claude Code / Agent SDK JSONL transcript, or a saved lab run.").path("path", "The trace file.").req(),
            A::new("tab", mark("Switch the lab tab"), "Show a tab of the lab: graph (live node graph and panels), prompt (the assembled prompt by part and token with cache reads/writes), ab (A/B variants), evals, templates.").choice("tab", "Which tab.", &TAB_SLUGS).req(),
            A::new("select", mark("Inspect a node"), "Select a node of the run's graph by id (its full input and output show in the inspector and in the view's context); -1 clears.").int("node", "Node id (from data.nodes), or -1.").req(),
            A::new("scrub", mark("Move the playhead"), "Move the run's playhead to a time in seconds (the graph, panels and log show the run as it was then); omit `t` to follow the end (live).").num("t", "Seconds from the run's start."),
            A::new("replay", mark("Replay the run"), "Replay the run from the start (or from `from` seconds) at `speed` × real time.").num("from", "Start time in seconds.").num("speed", "Speed, 0.1 to 20 (default 1)."),
            A::new("fit", mark("Fit the graph"), "Lay out the graph again and fit it in view."),
            A::new("panels", mark("Show or hide the panels"), "Show or hide the bottom strip (models, team set-up, run log, dispatch, session cost).").bool("on", "Show the panels."),
            A::new("record", mark("Record runs"), "Turn recording of finished assistant and A/B runs on or off (saved under <settings>/agentlab/runs for replay).").bool("on", "Record.").req(),
            A::new("request", mark("Choose a request for the prompt view"), "Choose which model request (node id) the Prompt tab breaks down.").int("node", "Node id of a model request.").req(),
            A::new("ab_run", mark("Run an A/B prompt test"), "Run two prompt templates (indices into the library) on every case of an eval set, on the assistant's hosted provider or the open model; answers, scores, output diffs and token counts appear in the A/B tab and the test becomes a run in the graph. Hosted runs cost money (short answers, max_tokens).")
                .int("a", "Template index for variant A.")
                .int("b", "Template index for variant B.")
                .int("eval", "Eval set index.")
                .choice("target", "Where to run.", &["hosted", "local"])
                .int("max_tokens", "Answer length limit, 16 to 1024 (default 120).")
                .range(16.0, 1024.0)
                .long(),
            A::new("attribute", mark("Attribute an answer to prompt parts"), "For the open model: how much variant A's answer to a case leans on each prompt part (system, instructions, input) — the drop in the answer's log-probability when the part is left out. Run ab_run with target local first.").int("case", "Case index.").req().long().kinds(&["text-generation"]),
            A::new("template_save", mark("Save a prompt template"), "Create or update a template (a new version when the text changes). `{input}` in `user` is replaced by each case's input.").str("name", "Template name (an existing name updates it).").req().str("system", "System prompt.").str("user", "User turn with {input}."),
            A::new("eval_save", mark("Save an eval set"), "Create or replace an eval set. Checks per case: contains:x, not:x, equals:x, starts:x, max_words:n, min_words:n, json; plain text means contains.").str("name", "Eval set name.").req().list("cases", "Cases: [{input, expect: [checks]}].").req(),
            A::new("export", mark("Export the run"), "Write the shown run as lab JSON (replayable, importable).").path("path", "Where to write (.json).").req().bool("overwrite", "Replace an existing file."),
            A::new("read", mark("Read the lab"), "What the lab shows, as data: the run, nodes by kind, per-model tokens and cost, the cost against an all-top-model baseline, the log tail, A/B answers and attribution.").read_only(),
        ]
    }

    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let f = |k: &str| args.get(k).and_then(Json::as_f64);
        match action {
            "source" => {
                let k = s("run")?;
                Some(match self.open(&k) {
                    Ok(()) => format!("showing {} ({} nodes)", self.run.title, self.run.nodes.len()),
                    Err(e) => format!("error: {e}"),
                })
            }
            "import" => {
                let p = s("path")?;
                Some(match self.open(&format!("import:{p}")) {
                    Ok(()) => format!("imported {} ({} nodes, {} wires, source {})", self.run.title, self.run.nodes.len(), self.run.edges.len(), self.run.source),
                    Err(e) => format!("error: {e}"),
                })
            }
            "tab" => {
                let k = TAB_SLUGS.iter().position(|x| Some(*x) == s("tab").as_deref())?;
                self.tab = k;
                Some(format!("tab {}", TAB_SLUGS[k]))
            }
            "select" => {
                let n = args.get("node").and_then(Json::as_i64)?;
                self.selected = if n >= 0 && (n as usize) < self.run.nodes.len() { Some(n as usize) } else { None };
                Some(match self.selected {
                    Some(i) => format!("selected {} \"{}\"", self.run.nodes[i].kind.slug(), self.run.nodes[i].title),
                    None => "selection cleared".into(),
                })
            }
            "scrub" => {
                self.playing = None;
                self.scrub = f("t").map(|t| t.clamp(0.0, self.run.duration));
                Some(format!("playhead {}", clock(self.now())))
            }
            "replay" => {
                let from = f("from").unwrap_or(0.0).clamp(0.0, self.run.duration);
                let speed = f("speed").unwrap_or(1.0).clamp(0.1, 20.0);
                // The wall clock is the frame's; the next draw picks it up.
                self.playing = Some((f64::NAN, from, speed));
                self.scrub = Some(from);
                Some(format!("replaying from {} at {speed}×", clock(from)))
            }
            "fit" => {
                self.laid_for.1 = usize::MAX;
                self.need_fit = true;
                Some("fitted".into())
            }
            "panels" => {
                self.strip = args.get("on").and_then(Json::as_bool).unwrap_or(!self.strip);
                Some(format!("panels {}", if self.strip { "shown" } else { "hidden" }))
            }
            "record" => {
                let on = args.get("on").and_then(Json::as_bool)?;
                lab::set_record(on);
                Some(format!("recording {}", if on { "on" } else { "off" }))
            }
            "request" => {
                let n = args.get("node").and_then(Json::as_i64)? as usize;
                if self.run.nodes.get(n).is_some_and(|x| x.kind == Kind::Model) {
                    self.request_pick = Some(n);
                    self.tab = 1;
                    Some(format!("prompt of {}", self.run.nodes[n].title))
                } else {
                    Some("error: not a model request".into())
                }
            }
            "ab_run" => {
                let n = self.library().0.len();
                let m = self.library().1.len();
                if let Some(a) = args.get("a").and_then(Json::as_i64) {
                    self.ab_pick[0] = (a.max(0) as usize).min(n.saturating_sub(1));
                }
                if let Some(b) = args.get("b").and_then(Json::as_i64) {
                    self.ab_pick[1] = (b.max(0) as usize).min(n.saturating_sub(1));
                }
                if let Some(e) = args.get("eval").and_then(Json::as_i64) {
                    self.eval_pick = (e.max(0) as usize).min(m.saturating_sub(1));
                }
                if let Some(t) = s("target") {
                    self.target = (t == "local") as usize;
                }
                if let Some(x) = args.get("max_tokens").and_then(Json::as_i64) {
                    self.max_tokens = x.clamp(16, 1024);
                }
                self.tab = 2;
                self.ab_model = ctx.settings.provider().model.clone();
                if self.ab_model.is_empty() {
                    self.ab_model = "claude-sonnet-5-6".into();
                }
                Some(match self.start_ab(ctx) {
                    Ok(m) => m,
                    Err(e) => format!("error: {e}"),
                })
            }
            "attribute" => {
                let c = args.get("case").and_then(Json::as_i64)?.max(0) as usize;
                self.tab = 2;
                Some(match self.start_attr(ctx, c) {
                    Ok(m) => m,
                    Err(e) => format!("error: {e}"),
                })
            }
            "template_save" => {
                let name = s("name")?;
                let lib = self.library();
                let msg = match lib.0.iter_mut().find(|t| t.name == name) {
                    Some(t) => {
                        let sys = s("system").unwrap_or(t.system.clone());
                        let user = s("user").unwrap_or(t.user.clone());
                        if t.update(&sys, &user) {
                            format!("template {name} is now v{}", t.version())
                        } else {
                            format!("template {name} unchanged (v{})", t.version())
                        }
                    }
                    None => {
                        lib.0.push(Template { name: name.clone(), system: s("system").unwrap_or_default(), user: s("user").unwrap_or("{input}".into()), versions: Vec::new() });
                        format!("template {name} created (index {})", lib.0.len() - 1)
                    }
                };
                self.edit_loaded.0 = usize::MAX;
                self.save_library();
                Some(msg)
            }
            "eval_save" => {
                let name = s("name")?;
                let mut set = EvalSet::from_json(&obj! { "name" => name.clone(), "cases" => args.get("cases").cloned().unwrap_or(Json::Array(Vec::new())) });
                set.name = name.clone();
                let n = set.cases.len();
                let lib = self.library();
                let at = match lib.1.iter().position(|e| e.name == name) {
                    Some(i) => {
                        lib.1[i] = set;
                        i
                    }
                    None => {
                        lib.1.push(set);
                        lib.1.len() - 1
                    }
                };
                self.edit_loaded.1 = usize::MAX;
                self.save_library();
                Some(format!("eval set {name} saved with {n} cases (index {at})"))
            }
            "export" => {
                let p = s("path")?;
                let path = std::path::Path::new(&p);
                if path.exists() && !args.get("overwrite").and_then(Json::as_bool).unwrap_or(false) {
                    return Some(format!("error: {p} exists (pass overwrite)"));
                }
                Some(match std::fs::write(path, self.run.to_json().to_pretty()) {
                    Ok(()) => format!("wrote {p}"),
                    Err(e) => format!("error: {e}"),
                })
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
}

fn tr_dyn_tab(s: &str) -> String {
    crate::lang::tr_dyn(s)
}
