//! The Life tab of the Bioinformatics view: the processes of life itself, worked out for real
//! from a DNA sequence by `analysis::bio5` and drawn both flat (the page) and in 3-D (the stage
//! here and the headset's `View::scene`). Every shape says what it is: a double helix with two
//! backbones and coloured base pairs, a ribosome of two subunits with its A, P and E sites, tRNA
//! with its anticodon facing the codon, amino acids as a labelled chain, a gel with its bands.
//! Nothing is a row of bars.

use modeldive_analysis::bio5::{self, Run, Step};
use modeldive_analysis::life::{self, Chart, ParamKind, Shape};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::lang::{mark, tr, tr_dyn, trf};
use crate::xr::scene::{Cell, Edge, Node, Pick, Scene};
use crate::Ctx;

/// How many bases of the sequence the 3-D scene shows at once (a window around the step's place).
const WINDOW: usize = 44;
/// How long a sequence may be (the action and the page both hold to this).
pub const MAX_DNA: usize = 600;

/// Where the scene is centred, in metres.
const CY: f32 = 1.2;
const CZ: f32 = -0.75;
/// How wide the helix is drawn.
const SPAN: f32 = 2.3;
/// Radius of the double helix.
const RAD: f32 = 0.15;

/// The colour of one base: A green, T red, G amber, C blue, U violet.
pub fn base_rgb(c: char) -> [u8; 3] {
    match c.to_ascii_uppercase() {
        'A' => [86, 200, 128],
        'T' => [232, 92, 82],
        'G' => [240, 172, 64],
        'C' => [84, 152, 234],
        'U' => [198, 112, 206],
        _ => [150, 156, 168],
    }
}

/// The full name of a base, for the part's own explanation.
fn base_name(c: char) -> &'static str {
    match c.to_ascii_uppercase() {
        'A' => mark("adenine"),
        'T' => mark("thymine"),
        'G' => mark("guanine"),
        'C' => mark("cytosine"),
        'U' => mark("uracil"),
        _ => mark("unknown base"),
    }
}

/// What a base pairs with, and with how many hydrogen bonds.
fn pair_note(c: char) -> String {
    match c.to_ascii_uppercase() {
        'A' | 'T' => tr("A and T hold each other with two hydrogen bonds."),
        'G' | 'C' => tr("G and C hold each other with three hydrogen bonds, which makes that pair the stronger one."),
        _ => tr("This letter has no partner of its own."),
    }
}

/// An amino acid's colour: water-fearing ones warm, water-loving ones cool.
fn amino_rgb(aa: char) -> [u8; 3] {
    if bio5::hydrophobic(aa) {
        [236, 166, 74]
    } else if matches!(aa, 'D' | 'E') {
        [228, 92, 110]
    } else if matches!(aa, 'K' | 'R' | 'H') {
        [92, 148, 236]
    } else if aa == '*' {
        [200, 70, 70]
    } else {
        [120, 198, 178]
    }
}

/// The Life tab's own state.
pub struct Life {
    /// Which process, as an index into `life::ALL`.
    pub process: usize,
    /// The DNA the processes are run on.
    pub dna: String,
    /// Which step is shown, from 0.
    pub step: usize,
    /// The mutation to make (kind, 1-based position, replacement base).
    pub mut_kind: usize,
    pub mut_pos: usize,
    /// The letter to put there; without one, the process picks its own.
    mut_base: Option<char>,
    /// The CRISPR repair template (empty = repair by end joining, which loses bases).
    pub template: String,
    /// The settings of the processes, as far as they were changed.
    params: life::Params,
    /// Walking through the steps by itself, since when, and how fast (0 slow, 2 fast).
    playing: bool,
    played_at: f64,
    pace: usize,
    run: Run,
    stage: super::f3d::Stage,
    stage_down: Option<(f32, f32)>,
}

impl Default for Life {
    fn default() -> Self {
        let mut l = Life {
            process: 0,
            dna: bio5::example("replication").to_string(),
            step: 0,
            mut_kind: 0,
            mut_pos: 20,
            mut_base: None,
            template: String::new(),
            params: life::Params::default(),
            playing: false,
            played_at: 0.0,
            pace: 1,
            run: Run::default(),
            stage: super::f3d::Stage::with_nav(),
            stage_down: None,
        };
        l.compute();
        l
    }
}

impl Life {
    pub fn key(&self) -> &'static str {
        self.of().key()
    }
    fn of(&self) -> &'static dyn life::Process {
        life::ALL[self.process.min(life::ALL.len() - 1)]
    }
    fn name(&self) -> String {
        tr_dyn(self.of().name())
    }
    fn about(&self) -> String {
        tr_dyn(self.of().about())
    }

    /// Run the chosen process on the sequence again (and keep the step inside it).
    pub fn compute(&mut self) {
        let dna: String = bio5::clean_dna(&self.dna).chars().take(MAX_DNA).collect();
        if dna.is_empty() {
            self.dna = self.of().example().to_string();
        } else {
            self.dna = dna;
        }
        let pos = self.mut_pos.clamp(1, self.dna.len().max(1));
        self.mut_pos = pos;
        if self.key() == "mutation" {
            self.params.set_number("kind_number", self.mut_kind as f64);
            self.params.set_number("position", pos as f64);
            self.params.set_letters("base", &self.mut_base.map(String::from).unwrap_or_default());
        }
        self.params.set_letters("template", &self.template);
        self.run = life::run(self.key(), &self.dna, &self.params).unwrap_or_default();
        self.step = self.step.min(self.run.steps.len().saturating_sub(1));
    }

    /// Choose a process; its own example sequence is loaded when nothing has been typed for it.
    pub fn choose(&mut self, k: usize, fresh: bool) {
        self.process = k.min(life::ALL.len() - 1);
        self.step = 0;
        if fresh {
            self.dna = self.of().example().to_string();
        }
        self.compute();
    }

    pub fn steps(&self) -> usize {
        self.run.steps.len()
    }

    fn at(&self) -> &Step {
        static EMPTY: std::sync::OnceLock<Step> = std::sync::OnceLock::new();
        self.run.steps.get(self.step).unwrap_or_else(|| EMPTY.get_or_init(Step::default))
    }

    /// Step to `k` (clamped); used by the `step` action and the arrows.
    pub fn go(&mut self, k: usize) {
        self.step = k.min(self.steps().saturating_sub(1));
    }

    /// What the view reports about this tab.
    pub fn data(&self) -> Json {
        obj! {
            "process" => self.key(),
            "name" => self.name(),
            "step" => self.step + 1,
            "steps" => self.steps(),
            "stage" => self.at().stage,
            "note" => self.at().note.as_str(),
            "sequence" => self.dna.as_str(),
            "results" => self.run.out.clone(),
        }
    }

    pub fn context(&self) -> String {
        format!("Life tab: {} on {} bases, step {} of {} — {}", self.key(), self.dna.len(), self.step + 1, self.steps(), self.at().note)
    }

    /// The `life` action.
    pub fn act(&mut self, args: &Json) -> Result<String, String> {
        if let Some(p) = args.get("process").and_then(Json::as_str) {
            let k = life::keys().iter().position(|x| *x == p).ok_or_else(|| trf("There is no process called {}", &[&p]))?;
            let had = args.get("sequence").and_then(Json::as_str).is_some();
            self.choose(k, !had);
        }
        if let Some(s) = args.get("sequence").and_then(Json::as_str) {
            let clean = bio5::clean_dna(s);
            if clean.chars().count() != s.trim().chars().count() {
                return Err(tr("A sequence may only hold the letters A, C, G and T (U is read as T)."));
            }
            if clean.is_empty() || clean.len() > MAX_DNA {
                return Err(trf("A sequence must be between 1 and {} letters long.", &[&MAX_DNA]));
            }
            self.dna = clean;
            self.step = 0;
        }
        if let Some(k) = args.get("kind").and_then(Json::as_str) {
            self.mut_kind = bio5::MUTATIONS.iter().position(|x| *x == k).ok_or_else(|| trf("A mutation is one of {}", &[&bio5::MUTATIONS.join(", ")]))?;
        }
        if let Some(p) = args.get("position").and_then(Json::as_i64) {
            if p < 1 || p as usize > self.dna.len() {
                return Err(trf("The position must lie in 1–{}", &[&self.dna.len()]));
            }
            self.mut_pos = p as usize;
        }
        self.mut_base = args.get("base").and_then(Json::as_str).and_then(|b| bio5::clean_dna(b).chars().next());
        if let Some(t) = args.get("template").and_then(Json::as_str) {
            self.template = bio5::clean_dna(t);
        }
        // The settings of the processes: a number inside its range, or letters of DNA.
        // (Each process has its own range for a setting of the same name; another's settings are let be.)
        for prm in self.of().params() {
            let Some(v) = args.get(prm.name) else { continue };
            match prm.kind {
                ParamKind::Number { min, max, .. } => {
                    // The place along the sequence is checked against the sequence itself, above.
                    let Some(x) = v.as_f64().filter(|x| x.is_finite() && (prm.name == "position" || (*x >= min && *x <= max))) else {
                        return Err(trf("{} must be a number from {} to {}", &[&prm.name, &min, &max]));
                    };
                    self.params.set_number(prm.name, x);
                }
                ParamKind::Letters { max } => {
                    let text = v.as_str().unwrap_or_default();
                    let clean = bio5::clean_dna(text);
                    if clean.chars().count() != text.trim().chars().count() || clean.len() > max {
                        return Err(trf("{} takes at most {} letters of A, C, G and T", &[&prm.name, &max]));
                    }
                    self.params.set_letters(prm.name, &clean);
                }
            }
        }
        if let Some(k) = args.get("kind_number").and_then(Json::as_f64) {
            self.mut_kind = (k as usize).min(2);
        }
        self.compute();
        if let Some(s) = args.get("step").and_then(Json::as_i64) {
            self.go((s.max(1) as usize) - 1);
        }
        Ok(self.data().to_compact())
    }

    /// The flat page.
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        // The processes, in their three groups, as pills.
        let mut y = r.y;
        let mut chosen: Option<usize> = None;
        for g in life::Group::ALL {
            let head = tr_dyn(g.name());
            let hw = ui.text_width(&head, 11.0, Font::Bold) + 10.0;
            ui.label(ui.at(r, 0.0, hw, y + 6.0, 16.0), &head, 11.0, Font::Bold, t.muted);
            let mut x = hw;
            for (k, p) in life::ALL.iter().enumerate().filter(|(_, p)| p.group() == g) {
                let l = tr_dyn(p.name());
                let w = ui.button_width(&l).min(r.w);
                if x + w > r.w {
                    x = hw;
                    y += 28.0;
                }
                if ui.button(ui.at(r, x, w, y, 26.0), &l, if k == self.process { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                    chosen = Some(k);
                }
                x += w + 5.0;
            }
            y += 30.0;
        }
        if let Some(k) = chosen {
            self.choose(k, true);
        }
        y -= 30.0;
        y += 34.0;
        // The sequence itself: it can be edited here.
        let mut seq = self.dna.clone();
        let fw = (r.w * 0.52).clamp(180.0, 520.0);
        let entered = ui.text_field(id("bio-life-dna"), ui.at(r, 0.0, fw, y, 30.0), &mut seq, &tr("DNA letters (A, C, G, T)"));
        if seq != self.dna {
            self.dna = seq;
            if entered || bio5::clean_dna(&self.dna).len() == self.dna.len() {
                self.compute();
            }
        }
        let ex = tr("Example");
        let ew = ui.button_width(&ex);
        if ui.button(ui.at(r, fw + 8.0, ew, y, 30.0), &ex, ButtonKind::Normal) {
            self.dna = self.of().example().to_string();
            self.step = 0;
            self.compute();
        }
        let mut bx = fw + ew + 16.0;
        if self.key() == "mutation" {
            for (k, m) in bio5::MUTATIONS.iter().enumerate() {
                let l = tr(match *m {
                    "substitution" => mark("Change a letter"),
                    "insertion" => mark("Add a letter"),
                    _ => mark("Remove a letter"),
                });
                let w = ui.button_width(&l);
                if bx + w <= r.w && ui.button(ui.at(r, bx, w, y + 2.0, 26.0), &l, if k == self.mut_kind { ButtonKind::Primary } else { ButtonKind::Ghost }) {
                    self.mut_kind = k;
                    self.compute();
                }
                bx += w + 5.0;
            }
            let pl = trf("At base {}", &[&self.mut_pos]);
            let pw = ui.button_width(&pl) + 4.0;
            if bx + pw + 60.0 <= r.w {
                ui.label(ui.at(r, bx, pw, y + 8.0, 20.0), &pl, 12.0, Font::Medium, t.ink2);
                bx += pw;
                for (lbl, d) in [("−", -1i64), ("+", 1)] {
                    let w = 26.0;
                    if ui.button(ui.at(r, bx, w, y + 2.0, 26.0), lbl, ButtonKind::Ghost) {
                        self.mut_pos = (self.mut_pos as i64 + d).clamp(1, self.dna.len() as i64) as usize;
                        self.compute();
                    }
                    bx += w + 4.0;
                }
            }
        }
        if self.key() != "mutation" {
            let mut changed = false;
            for prm in self.of().params() {
                match prm.kind {
                    ParamKind::Number { min, max, whole, .. } => {
                        let v = self.params.number(self.of(), prm.name);
                        let shown = if whole { format!("{v:.0}") } else { format!("{v:.2}") };
                        let l = format!("{} {}", tr_dyn(prm.label), crate::lang::digits(&shown));
                        let w = ui.text_width(&l, 12.0, Font::Medium) + 10.0;
                        if bx + w + 60.0 > r.w {
                            bx = 0.0;
                            y += 32.0;
                        }
                        ui.label(ui.at(r, bx, w, y + 8.0, 20.0), &l, 12.0, Font::Medium, t.ink2);
                        bx += w;
                        // Twenty presses from one end to the other; whole numbers go one by one where that is fewer.
                        let d = if whole { ((max - min) / 20.0).round().max(1.0) } else { (max - min) / 20.0 };
                        for (lbl, sign) in [("−", -1.0), ("+", 1.0)] {
                            let b = ui.at(r, bx, 26.0, y + 2.0, 26.0);
                            if ui.button(b, lbl, ButtonKind::Ghost) {
                                self.params.set_number(prm.name, (v + sign * d).clamp(min, max));
                                changed = true;
                            }
                            bx += 30.0;
                        }
                        bx += 8.0;
                    }
                    ParamKind::Letters { max } => {
                        if bx + 200.0 > r.w {
                            bx = 0.0;
                            y += 32.0;
                        }
                        let mut text = self.params.letters(self.of(), prm.name);
                        let before = text.clone();
                        let w = (r.w - bx).clamp(160.0, 320.0);
                        ui.text_field(id(prm.name), ui.at(r, bx, w, y, 30.0), &mut text, &tr_dyn(prm.label));
                        if text != before {
                            let clean: String = bio5::clean_dna(&text).chars().take(max).collect();
                            if prm.name == "template" {
                                self.template = clean.clone();
                            }
                            self.params.set_letters(prm.name, &clean);
                            changed = true;
                        }
                        bx += w + 8.0;
                    }
                }
            }
            if changed {
                self.compute();
            }
        }
        y += 38.0;
        // The steps.
        let n = self.steps();
        let back = tr("Previous");
        let fwd = tr("Next");
        let (bw, nw) = (ui.button_width(&back), ui.button_width(&fwd));
        if ui.button(ui.at(r, 0.0, bw, y, 28.0), &back, ButtonKind::Ghost) && self.step > 0 {
            self.step -= 1;
        }
        if ui.button(ui.at(r, bw + 6.0, nw, y, 28.0), &fwd, ButtonKind::Normal) {
            self.go(self.step + 1);
        }
        // Walk through by itself, at one of three speeds.
        let play = tr(if self.playing { mark("Pause") } else { mark("Play") });
        let pw = ui.button_width(&play);
        if ui.button(ui.at(r, bw + nw + 12.0, pw, y, 28.0), &play, if self.playing { ButtonKind::Primary } else { ButtonKind::Normal }) {
            self.playing = !self.playing;
            self.played_at = ui.input.time;
            if self.playing && self.step + 1 >= n {
                self.step = 0;
            }
        }
        let pace = tr([mark("Slow"), mark("Normal"), mark("Fast")][self.pace.min(2)]);
        let cw = ui.button_width(&pace);
        if ui.button(ui.at(r, bw + nw + pw + 18.0, cw, y, 28.0), &pace, ButtonKind::Ghost) {
            self.pace = (self.pace + 1) % 3;
        }
        if self.playing {
            if ui.input.time - self.played_at > [3.2, 1.6, 0.7][self.pace.min(2)] {
                self.played_at = ui.input.time;
                if self.step + 1 < n {
                    self.step += 1;
                } else {
                    self.playing = false;
                }
            }
            ui.state.animating = true;
        }
        let counter = trf("Step {} of {}", &[&(self.step + 1), &n]);
        let cx = bw + nw + pw + cw + 30.0;
        ui.label(ui.at(r, cx, 130.0, y + 7.0, 18.0), &counter, 12.0, Font::Bold, t.ink);
        // The steps as a rail: press anywhere on it to go there.
        if r.w - cx - 140.0 > 80.0 && n > 1 {
            let mut at = self.step as f32;
            ui.slider(id("bio-life-step"), ui.at(r, cx + 136.0, (r.w - cx - 140.0).min(360.0), y + 3.0, 22.0), &mut at, 0.0, (n - 1) as f32);
            if at.round() as usize != self.step {
                self.step = (at.round() as usize).min(n - 1);
                self.playing = false;
            }
        }
        y += 34.0;
        // What this step is, in plain words: the title first, so nobody is lost.
        let head = Rect::new(r.x, y, r.w, 52.0);
        ui.canvas.fill_round_rect(head, 8.0, t.surface);
        ui.canvas.stroke_round_rect(head, 8.0, 1.0, t.border.with_alpha(0.8));
        ui.label(Rect::new(head.x + 10.0, head.y + 5.0, head.w - 20.0, 16.0), &format!("{} · {}", self.name(), self.at().stage), 12.5, Font::Bold, t.ink);
        ui.paragraph(Rect::new(head.x + 10.0, head.y + 23.0, head.w - 20.0, 26.0), &self.at().note, 12.0, Font::Regular, t.ink2);
        y += 58.0;
        ui.paragraph(Rect::new(r.x, y, r.w, 18.0), &self.about(), 11.5, Font::Regular, t.muted);
        y += 22.0;
        // The results, as plain lines.
        let mut facts: Vec<String> = Vec::new();
        if let Json::Object(o) = &self.run.out {
            for (k, v) in o.iter().take(5) {
                let text = match v {
                    Json::Str(s) => super::f3d::short(s, 72),
                    other => super::f3d::short(&other.to_compact(), 72),
                };
                facts.push(format!("{}: {text}", k.replace('_', " ")));
            }
        }
        for (i, f) in facts.iter().enumerate() {
            if y + 16.0 > r.bottom() - 220.0 {
                break;
            }
            ui.label(Rect::new(r.x, y + i as f32 * 16.0, r.w, 15.0), f, 11.0, Font::Mono, t.ink2);
        }
        y += facts.len().min(5) as f32 * 16.0 + 8.0;
        // The 3-D scene of this step.
        let mut area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(140.0));
        // A chart of the step stands beside the picture, at the trailing side.
        if let Some(c) = self.at().chart.clone().filter(|_| area.w > 560.0) {
            let cw = (area.w * 0.36).min(380.0);
            let plot = ui.at(area, area.w - cw, cw, area.y, area.h.min(300.0));
            area = ui.at(area, 0.0, area.w - cw - 10.0, area.y, area.h);
            chart(ui, plot, &c);
        }
        let key = format!("life|{}|{}|{}|{}|{:?}", self.key(), self.step, self.dna.len(), self.dna, self.params);
        if self.stage.needs_key(&key) {
            if let Some(mut sc) = self.scene() {
                // On the page the title and the step's words already stand above the picture.
                sc.nodes.retain(|n| n.id != "P.life");
                self.stage.set(key, sc, ui.input.time);
                // Face on: a helix read across the page, not seen from the corner.
                let _ = self.stage.op(&obj! { "op" => "orbit", "yaw" => 0.0, "pitch" => 0.12 });
            }
        }
        let ctl = self.stage.draw_controls_rects(area);
        let (mx, my) = ui.input.mouse;
        let on_ctl = ctl.iter().any(|c| c.contains(mx, my));
        if ui.input.pressed && ui.hover(area) && !on_ctl {
            self.stage_down = Some((mx, my));
        }
        self.stage.draw(ui, ctx, area, &ctl, false);
        self.stage.draw_controls(ui, area);
        if ui.input.released {
            if let Some((px, py)) = self.stage_down.take() {
                if (mx - px).abs() + (my - py).abs() < 6.0 && ui.hover(area) && !on_ctl {
                    if let Some(hid) = self.stage.s3.hovered() {
                        // Pressing a part says what it is, in the line under the picture.
                        if let Some(nd) = self.stage.s3.scene.as_ref().and_then(|sc| sc.nodes.iter().find(|x| x.id == hid)) {
                            let msg = if nd.info.is_empty() { nd.label.clone() } else { nd.info.clone() };
                            if !msg.is_empty() {
                                ctx.notify(modeldive_ui::NoticeKind::Info, msg);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The scene of the step shown: the real letters, as real shapes.
    pub fn scene(&self) -> Option<Scene> {
        let s = self.at();
        let mut b = Build::default();
        b.panel(&self.name(), &s.note, self.step + 1, self.steps());
        match self.key() {
            _ if !s.sketch.is_empty() => b.sketch(&s.sketch),
            "replication" => self.draw_replication(&mut b, s),
            "transcription" => self.draw_transcription(&mut b, s),
            "splicing" => self.draw_splicing(&mut b, s),
            "translation" => self.draw_translation(&mut b, s),
            "folding" => self.draw_folding(&mut b, s),
            "mutation" => self.draw_mutation(&mut b, s),
            "pcr" => self.draw_pcr(&mut b, s),
            "digest" => self.draw_digest(&mut b, s),
            "crispr" => self.draw_crispr(&mut b, s),
            // A process without a picture of its own still shows its letters.
            _ => b.strand("a", &s.a, window(&s.a, s.at), CY, &s.spans, tr("The letters this step works on.")),
        }
        Some(Scene {
            source: "Bioinformatics".into(),
            style: "world".into(),
            title: format!("{} — {}", self.name(), super::f3d::short(&s.note, 60)),
            family: format!("life-{}", self.key()),
            nodes: b.nodes,
            edges: b.edges,
            timeline: Some((self.steps().max(1), self.step + 1)),
        })
    }

    // ------------------------------------------------------------ the ten processes

    fn draw_replication(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        b.helix("d", &s.a, w, CY + 0.25, &s.spans, tr("One turn of the double helix: two backbones winding round each other, with a pair of bases on every rung."));
        // The fork: how far it has opened.
        let open = s.spans.iter().find(|x| x.2 == "open").map(|x| x.1).unwrap_or(0);
        if matches!(s.stage, "fork" | "leading" | "okazaki") {
            b.enzyme("helicase", at_x(open, w), CY + 0.25, [120, 210, 236], 0.09, &tr("Helicase"), &tr("Helicase: the wedge that runs between the two strands and prises them apart, one base pair at a time."));
        }
        if !s.b.trim().is_empty() {
            let letters: Vec<char> = s.b.chars().collect();
            b.strand("n", &s.b, w, CY - 0.35, &s.spans, tr("A new strand, written base by base as the partner of the one above it."));
            if let Some(last) = letters.iter().enumerate().filter(|(_, c)| **c != ' ').map(|(k, _)| k).next_back() {
                b.enzyme("pol", at_x(last, w), CY - 0.35, [246, 196, 86], 0.075, &tr("DNA polymerase"), &tr("DNA polymerase: it reads the old strand and lays down the matching base, always working in one direction."));
            }
        }
        if s.stage == "ligase" {
            b.enzyme("ligase", 0.0, CY - 0.35, [148, 232, 160], 0.07, &tr("Ligase"), &tr("Ligase: it seals the gaps between the pieces into one unbroken strand."));
        }
    }

    fn draw_transcription(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        b.helix("d", &s.a, w, CY + 0.25, &s.spans, tr("The gene in its double helix. The lower strand is the one the polymerase reads."));
        if let Some(t) = s.spans.iter().find(|x| x.2 == "tata") {
            b.marker("tata", at_x(t.0, w), CY + 0.52, [250, 210, 90], &tr("TATA box"), &tr("The TATA box: a short word in the DNA that says a gene begins nearby. The polymerase holds on here."));
        }
        if !s.b.is_empty() {
            b.strand("r", &s.b, w, CY - 0.4, &[], tr("The messenger RNA as it is written: the same letters as the upper strand, with U in place of T."));
            b.enzyme("pol", at_x(s.at.saturating_sub(w.0), w), CY + 0.02, [128, 184, 248], 0.11, &tr("RNA polymerase"), &tr("RNA polymerase: it holds the bubble open, reads one strand and threads the new RNA out behind it."));
        }
    }

    fn draw_splicing(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        b.strand("r", &s.a, w, CY + 0.2, &s.spans, tr("The raw RNA copy of the gene, exons and introns together."));
        // Introns are lifted into loops: that is the shape the spliceosome makes.
        for (i, &(from, to, what)) in s.spans.iter().enumerate() {
            if what != "intron" && what != "cutting" {
                continue;
            }
            let (a, c) = (at_x(from.saturating_sub(w.0), w), at_x(to.saturating_sub(w.0), w));
            let mid = (a + c) / 2.0;
            let lit = what == "cutting";
            b.nodes.push(
                Node::sphere(format!("lariat{i}"), "lariat", [mid, CY + 0.52, CZ], 0.05, if lit { [250, 180, 90] } else { [150, 140, 190] })
                    .label(if lit { tr("intron being cut") } else { tr("intron") })
                    .info(tr("An intron: it begins with GU and ends with AG. The spliceosome bends it into a loop, cuts it out and throws it away.")),
            );
        }
        if s.stage == "cap" || s.stage == "tail" {
            b.marker("cap", -SPAN / 2.0 - 0.12, CY + 0.2, [250, 230, 120], &tr("cap"), &tr("The cap: a modified G stuck on the front of the copy. The ribosome looks for it."));
            b.marker("polya", SPAN / 2.0 + 0.12, CY + 0.2, [160, 220, 140], &tr("poly-A"), &tr("The poly-A tail: a long run of A's that keeps the copy alive longer in the cell."));
        }
    }

    fn draw_translation(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        b.strand("r", &s.a, w, CY - 0.1, &s.spans, tr("The messenger RNA, read three letters at a time."));
        let x = at_x(s.at.saturating_sub(w.0) + 1, w);
        // The ribosome: two subunits, the large one above the RNA and the small one below it.
        b.nodes.push(
            Node::sphere("ribo_large", "ribosome", [x, CY + 0.24, CZ - 0.02], 0.22, [168, 150, 214])
                .label(tr("large subunit"))
                .info(tr("The large subunit of the ribosome: it ties each new amino acid to the chain and lets the chain out through a tunnel.")),
        );
        b.nodes.push(
            Node::sphere("ribo_small", "ribosome", [x, CY - 0.26, CZ - 0.02], 0.16, [196, 182, 226])
                .label(tr("small subunit"))
                .info(tr("The small subunit: it holds the messenger RNA and checks that each tRNA really fits the codon.")),
        );
        for (k, (name, dx)) in [(mark("E"), -0.14f32), (mark("P"), 0.0), (mark("A"), 0.14)].into_iter().enumerate() {
            b.nodes.push(
                Node::sphere(format!("site_{k}"), "marker", [x + dx, CY + 0.06, CZ + 0.14], 0.016, [250, 220, 140])
                    .label(tr(name))
                    .info(match name {
                        "A" => tr("The A site: where a new tRNA arrives and is checked against the codon."),
                        "P" => tr("The P site: where the tRNA holding the growing chain sits."),
                        _ => tr("The E site: where a tRNA that has given up its amino acid leaves."),
                    }),
            );
        }
        // The tRNA at the codon: an L of stems with its anticodon facing the three bases.
        if s.stage == "codon" {
            let codon: String = s.a.chars().skip(s.at).take(3).collect();
            let anti = bio5::anticodon(&codon);
            let aa = bio5::codon_aa(&codon);
            let mut prev: Option<String> = None;
            for k in 0..4 {
                let id = format!("trna_stem{k}");
                let p = [x + 0.1 - 0.03 * k as f32, CY + 0.02 - 0.075 * k as f32, CZ + 0.2];
                b.nodes.push(Node::sphere(id.clone(), "trna", p, 0.026, [120, 206, 196]).info(tr("The body of the tRNA: one folded RNA strand, shaped like an L.")));
                if let Some(p) = prev {
                    b.edges.push(Edge::new(format!("tr{k}"), p, id.clone(), 1.6, [120, 206, 196]));
                }
                prev = Some(id);
            }
            for (k, c) in anti.chars().enumerate() {
                let bx = x - 0.045 + 0.045 * k as f32;
                b.nodes.push(
                    Node::sphere(format!("anti{k}"), "base", [bx, CY - 0.1, CZ + 0.14], 0.022, base_rgb(c))
                        .label(c.to_string())
                        .info(trf("{} of the anticodon. It pairs with the codon's own base, which is how the right amino acid is chosen.", &[&tr(base_name(c))])),
                );
                if let Some(p) = &prev {
                    b.edges.push(Edge::new(format!("ac{k}"), p.clone(), format!("anti{k}"), 1.0, [120, 206, 196]));
                }
            }
            b.nodes.push(
                Node::sphere("trna_cargo", "amino", [x + 0.02, CY + 0.08, CZ + 0.2], 0.04, amino_rgb(aa))
                    .label(aa.to_string())
                    .info(trf("The amino acid this tRNA carries: {} ({}). The codon {} asks for it.", &[&bio5::amino_name(aa), &aa, &codon])),
            );
        }
        // The chain made so far, growing away from the ribosome.
        b.chain("aa", &s.b, [x - 0.1, CY + 0.5, CZ], [-0.075, 0.0, 0.0]);
    }

    fn draw_folding(&self, b: &mut Build, s: &Step) {
        let pts: Vec<(f32, f32)> = s.nums.chunks_exact(2).map(|c| (c[0] as f32, c[1] as f32)).collect();
        let seq: Vec<char> = s.a.chars().collect();
        if pts.is_empty() {
            return;
        }
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &(x, y) in &pts {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let step = (SPAN / (x1 - x0 + 1.0).max(1.0)).min(0.5 / (y1 - y0 + 1.0).max(1.0)).clamp(0.05, 0.18);
        let place = |p: (f32, f32)| [(p.0 - (x0 + x1) / 2.0) * step, CY + (p.1 - (y0 + y1) / 2.0) * step, CZ];
        for (k, &p) in pts.iter().enumerate() {
            let aa = seq.get(k).copied().unwrap_or('?');
            let hot = bio5::hydrophobic(aa);
            b.nodes.push(
                Node::sphere(format!("f{k}"), "amino", place(p), if hot { 0.042 } else { 0.034 }, amino_rgb(aa))
                    .label(aa.to_string())
                    .pick(Pick { token: Some(k), ..Default::default() })
                    .info(trf("Amino acid {} of the chain: {} ({}). {}", &[&(k + 1), &bio5::amino_name(aa), &aa, &if hot { tr("It fears water, so folding pulls it inside.") } else { tr("It is happy in water, so it stays on the outside.") }])),
            );
            if k > 0 {
                b.edges.push(Edge::new(format!("fc{k}"), format!("f{}", k - 1), format!("f{k}"), 2.0, [160, 170, 190]));
            }
        }
        // The contacts that hold the fold together.
        let h: Vec<bool> = seq.iter().map(|c| bio5::hydrophobic(*c)).collect();
        let mut c = 0;
        for i in 0..pts.len() {
            for j in i + 2..pts.len() {
                if h[i] && h[j] && (pts[i].0 - pts[j].0).abs() + (pts[i].1 - pts[j].1).abs() == 1.0 {
                    b.edges.push(Edge::new(format!("fh{c}"), format!("f{i}"), format!("f{j}"), 1.2, [240, 160, 80]).arc(0.02));
                    c += 1;
                }
            }
        }
        b.nodes.push(
            Node::sphere("fold_note", "label", [0.0, CY - 0.45, CZ], 0.004, [140, 150, 165])
                .label(trf("{} buried pairs", &[&c]))
                .info(tr("Each amber line is a pair of water-fearing parts that have come to touch. This is a simplified grid model of folding, not a prediction of the real structure.")),
        );
    }

    fn draw_mutation(&self, b: &mut Build, s: &Step) {
        let before = self.run.out.get("dna_before").and_then(Json::as_str).unwrap_or("").to_string();
        let after = self.run.out.get("dna_after").and_then(Json::as_str).unwrap_or("").to_string();
        let w = window(&before, s.at);
        b.helix("d", &before, w, CY + 0.42, &s.spans, tr("The sequence as it was."));
        let w2 = window(&after, s.at);
        b.helix("e", &after, w2, CY - 0.12, &s.spans, tr("The sequence after the change."));
        b.marker("changed", at_x(s.at.saturating_sub(w.0), w), CY + 0.16, [250, 120, 110], &trf("base {}", &[&(s.at + 1)]), &tr("The letter that was changed, added or removed. Everything the change did to the protein follows from here."));
        let p0 = self.run.out.get("protein_before").and_then(Json::as_str).unwrap_or("").to_string();
        let p1 = self.run.out.get("protein_after").and_then(Json::as_str).unwrap_or("").to_string();
        b.chain("pa", &p0, [-SPAN / 2.0, CY - 0.55, CZ], [0.075, 0.0, 0.0]);
        b.chain("pb", &p1, [-SPAN / 2.0, CY - 0.72, CZ], [0.075, 0.0, 0.0]);
        b.nodes.push(
            Node::sphere("verdict", "label", [0.0, CY - 0.9, CZ], 0.004, [230, 170, 90])
                .label(class_word(self.run.out.get("class").and_then(Json::as_str).unwrap_or("")))
                .info(self.run.out.get("explanation").and_then(Json::as_str).unwrap_or("").to_string()),
        );
    }

    fn draw_pcr(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        let apart = s.stage == "denature";
        if apart {
            b.strand("p1", &s.a, w, CY + 0.35, &s.spans, tr("One strand of the piece, loose in the hot water."));
            b.strand("p2", &bio5::complement_str(&s.a), w, CY - 0.05, &s.spans, tr("The other strand: the heat has broken every hydrogen bond between them."));
        } else {
            b.helix("d", &s.a, w, CY + 0.2, &s.spans, tr("The piece of DNA being copied, between the two primers."));
        }
        // The copies in the tube, as little double helices standing in rows.
        let copies = s.nums.first().copied().unwrap_or(1.0).min(64.0) as usize;
        for k in 0..copies.min(64) {
            let (col, row) = (k % 16, k / 16);
            b.nodes.push(
                Node::cube(format!("cp{k}"), "copy", [-0.6 + col as f32 * 0.08, CY - 0.55 - row as f32 * 0.07, CZ + 0.1], [0.012, 0.026, 0.012], [120, 190, 236])
                    .info(trf("One copy of the piece. After this step the tube holds {} of them.", &[&copies])),
            );
        }
        if copies > 0 {
            b.nodes.push(
                Node::sphere("copies", "label", [0.0, CY - 0.44, CZ + 0.1], 0.004, [140, 190, 230])
                    .label(trf("{} copies", &[&copies]))
                    .info(tr("Every cycle doubles what is there: one becomes two, two become four, and so on.")),
            );
        }
    }

    fn draw_digest(&self, b: &mut Build, s: &Step) {
        let w = (0usize, s.a.chars().count().min(WINDOW * 2));
        b.helix("d", &s.a, w, CY + 0.35, &s.spans, tr("The DNA with the words the enzymes look for marked on it."));
        for (i, &(from, _, what)) in s.spans.iter().enumerate() {
            if what == "site" {
                b.marker(&format!("site{i}"), at_x(from, w), CY + 0.62, [250, 200, 100], &tr("site"), &tr("A restriction site: the six letters one enzyme recognises. It cuts inside its own word, nowhere else."));
            }
        }
        // The gel: a board with a well per piece and its band where its length puts it.
        if matches!(s.stage, "pieces" | "gel") {
            let lens: Vec<f64> = s.nums.clone();
            let top = CY - 0.05;
            let h = 0.75f32;
            b.nodes.push(
                Node::panel("gel", [0.0, top - h / 2.0, CZ + 0.02], 1.2, h)
                    .label(tr("gel"))
                    .info(tr("The gel: an electric current pulls the pieces through a mesh. Short pieces slip through faster, so they end up further down.")),
            );
            let mx = lens.iter().cloned().fold(1.0, f64::max);
            let mn = lens.iter().cloned().fold(mx, f64::min).max(1.0);
            for (k, &l) in lens.iter().enumerate() {
                // Further down the longer it has to travel: by the logarithm of its length, as on a real gel.
                let f = ((mx / l.max(1.0)).ln() / (mx / mn).max(1.2).ln()) as f32;
                let x = -0.45 + 0.9 * (k as f32 / lens.len().max(2).saturating_sub(1) as f32);
                b.nodes.push(
                    Node::cube(format!("band{k}"), "band", [x, top - 0.08 - f * (h - 0.2), CZ + 0.04], [0.06, 0.012, 0.004], [230, 236, 250])
                        .label(trf("{} bp", &[&(l as i64)]))
                        .info(trf("A band of pieces {} bases long. The longest pieces stay nearest the top.", &[&(l as i64)])),
                );
            }
        }
    }

    fn draw_crispr(&self, b: &mut Build, s: &Step) {
        let w = window(&s.a, s.at);
        b.helix("d", &s.a, w, CY + 0.2, &s.spans, tr("The DNA Cas9 is aimed at."));
        if let Some(g) = s.spans.iter().find(|x| x.2 == "guide") {
            let x = at_x((g.0 + 10).saturating_sub(w.0), w);
            // Cas9: two lobes holding the DNA between them.
            b.nodes.push(
                Node::sphere("cas_lobe1", "enzyme", [x, CY + 0.46, CZ], 0.2, [142, 164, 236])
                    .label(tr("Cas9"))
                    .info(tr("Cas9: the enzyme that holds the guide RNA. It only cuts where the guide matches and an NGG tag stands next to it.")),
            );
            b.nodes.push(
                Node::sphere("cas_lobe2", "enzyme", [x + 0.1, CY - 0.06, CZ], 0.16, [118, 140, 216])
                    .label(tr("blades"))
                    .info(tr("The cutting half of Cas9: two blades, one for each strand, which is why the break goes clean through.")),
            );
            if !s.b.is_empty() && s.stage == "guide" {
                b.strand("g", &s.b, (0, s.b.chars().count()), CY + 0.78, &[], tr("The guide RNA: twenty letters written to match this one place in the whole genome."));
            }
        }
        if let Some(p) = s.spans.iter().find(|x| x.2 == "pam") {
            b.marker("pam", at_x(p.0.saturating_sub(w.0), w), CY + 0.44, [250, 190, 90], &tr("PAM"), &tr("The PAM: any base, then two G's. Cas9 will not cut without it, which is what keeps it off its own guide-making DNA."));
        }
        if let Some(c) = s.spans.iter().find(|x| x.2 == "cut" || x.2 == "repaired") {
            b.marker("cut_mark", at_x(c.0.saturating_sub(w.0), w), CY - 0.12, [250, 110, 100], &tr("cut"), &tr("Where both strands are cut: three bases in from the PAM. The cell must now repair it."));
        }
    }
}

/// Where in the sequence the window shown begins and ends.
fn window(seq: &str, at: usize) -> (usize, usize) {
    let n = seq.chars().count();
    if n <= WINDOW {
        return (0, n);
    }
    let from = at.saturating_sub(WINDOW / 2).min(n - WINDOW);
    (from, from + WINDOW)
}

/// Where base `k` of the window sits along x, in metres.
fn at_x(k: usize, w: (usize, usize)) -> f32 {
    let n = (w.1 - w.0).max(1);
    -SPAN / 2.0 + SPAN * (k.min(n) as f32 / n as f32)
}

/// A scene being put together.
#[derive(Default)]
struct Build {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

impl Build {
    /// The board that says which process this is and what is happening now.
    fn panel(&mut self, title: &str, note: &str, step: usize, steps: usize) {
        self.nodes.push(
            Node::panel("P.life", [0.0, CY + 0.95, CZ - 0.05], 2.2, 0.3)
                .label(format!("{title} — {step}/{steps}"))
                .info(note.to_string()),
        );
    }

    /// A real double helix: two backbones winding round each other, a coloured pair of bases on
    /// every rung, and a hydrogen bond between them.
    fn helix(&mut self, p: &str, seq: &str, w: (usize, usize), y: f32, spans: &[(usize, usize, &'static str)], about: String) {
        let letters: Vec<char> = seq.chars().skip(w.0).take(w.1.saturating_sub(w.0)).collect();
        let n = letters.len().max(1);
        for (k, &c) in letters.iter().enumerate() {
            let a = k as f32 * 0.52;
            let x = at_x(k, w);
            let (cy, sy) = (a.cos(), a.sin());
            let open = spans.iter().any(|s| s.2 == "open" && (w.0 + k) >= s.0 && (w.0 + k) < s.1);
            // An opened fork pushes the two strands apart.
            let spread = if open { 1.7 } else { 1.0 };
            let up = [x, y + RAD * cy * spread, CZ + RAD * sy];
            let dn = [x, y - RAD * cy * spread, CZ - RAD * sy];
            let tag = span_of(spans, w.0 + k);
            self.nodes.push(Node::sphere(format!("{p}1{k}"), "backbone", up, 0.02, [150, 160, 180]).info(tr("The sugar-and-phosphate backbone: the rail the bases hang from.")));
            self.nodes.push(Node::sphere(format!("{p}2{k}"), "backbone", dn, 0.02, [132, 142, 162]).info(tr("The second backbone, running the opposite way to the first.")));
            let mid_up = [x, y + RAD * cy * spread * 0.45, CZ + RAD * sy * 0.45];
            let mid_dn = [x, y - RAD * cy * spread * 0.45, CZ - RAD * sy * 0.45];
            let partner = bio5::complement(c);
            let label = if n <= 30 || k % 4 == 0 { c.to_string() } else { String::new() };
            self.nodes.push(
                Node::sphere(format!("{p}b1{k}"), "base", mid_up, if tag.is_some() { 0.03 } else { 0.025 }, base_rgb(c))
                    .label(label)
                    .pick(Pick { token: Some(w.0 + k), ..Default::default() })
                    .info(format!("{} {}", trf("Base {} of the sequence: {} ({}). {}", &[&(w.0 + k + 1), &tr(base_name(c)), &c, &pair_note(c)]), tag.map(span_note).unwrap_or_default())),
            );
            self.nodes.push(
                Node::sphere(format!("{p}b2{k}"), "base", mid_dn, 0.025, base_rgb(partner))
                    .label(if n <= 30 { partner.to_string() } else { String::new() })
                    .info(trf("Its partner on the other strand: {} ({}).", &[&tr(base_name(partner)), &partner])),
            );
            if !open {
                self.edges.push(Edge::new(format!("{p}hb{k}"), format!("{p}b1{k}"), format!("{p}b2{k}"), if matches!(c.to_ascii_uppercase(), 'G' | 'C') { 1.4 } else { 0.9 }, [210, 216, 230]));
            }
            if k > 0 {
                self.edges.push(Edge::new(format!("{p}bb1{k}"), format!("{p}1{}", k - 1), format!("{p}1{k}"), 2.2, [150, 160, 180]));
                self.edges.push(Edge::new(format!("{p}bb2{k}"), format!("{p}2{}", k - 1), format!("{p}2{k}"), 2.2, [132, 142, 162]));
            }
        }
        self.nodes.push(
            Node::sphere(format!("{p}_name"), "label", [-SPAN / 2.0 - 0.18, y, CZ], 0.004, [140, 150, 165])
                .label(trf("{} bases", &[&seq.chars().count()]))
                .info(about),
        );
    }

    /// One strand on its own: RNA, a new DNA strand, or a guide.
    fn strand(&mut self, p: &str, seq: &str, w: (usize, usize), y: f32, spans: &[(usize, usize, &'static str)], about: String) {
        let letters: Vec<char> = seq.chars().skip(w.0).take(w.1.saturating_sub(w.0)).collect();
        let n = letters.len().max(1);
        let mut prev: Option<String> = None;
        for (k, &c) in letters.iter().enumerate() {
            if c == ' ' {
                prev = None;
                continue;
            }
            let x = at_x(k, w);
            let wave = (k as f32 * 0.45).sin() * 0.03;
            let tag = span_of(spans, w.0 + k);
            let col = match tag {
                Some("intron") | Some("cutting") => [150, 140, 190],
                Some("primer_f") | Some("primer_r") => [250, 206, 120],
                _ => base_rgb(c),
            };
            let id = format!("{p}{k}");
            self.nodes.push(
                Node::sphere(id.clone(), "base", [x, y + wave, CZ + 0.06], if tag.is_some() { 0.03 } else { 0.024 }, col)
                    .label(if n <= 32 || k % 4 == 0 { c.to_string() } else { String::new() })
                    .pick(Pick { token: Some(w.0 + k), ..Default::default() })
                    .info(format!("{} {}", trf("Letter {} of this strand: {} ({}).", &[&(w.0 + k + 1), &tr(base_name(c)), &c]), tag.map(span_note).unwrap_or_default())),
            );
            if let Some(q) = prev {
                self.edges.push(Edge::new(format!("{p}l{k}"), q, id.clone(), 1.8, [170, 180, 200]));
            }
            prev = Some(id);
        }
        self.nodes.push(
            Node::sphere(format!("{p}_name"), "label", [-SPAN / 2.0 - 0.18, y, CZ + 0.06], 0.004, [140, 150, 165])
                .label(trf("{} letters", &[&letters.iter().filter(|c| **c != ' ').count()]))
                .info(about),
        );
    }

    /// A chain of amino acids, each with its one letter.
    fn chain(&mut self, p: &str, protein: &str, from: [f32; 3], step: [f32; 3]) {
        for (k, aa) in protein.chars().take(60).enumerate() {
            let pos = [0, 1, 2].map(|i| from[i] + step[i] * k as f32);
            let id = format!("{p}{k}");
            self.nodes.push(
                Node::sphere(id.clone(), "amino", pos, 0.034, amino_rgb(aa))
                    .label(aa.to_string())
                    .pick(Pick { token: Some(k), ..Default::default() })
                    .info(trf("Amino acid {} of the chain: {} ({}).", &[&(k + 1), &bio5::amino_name(aa), &aa])),
            );
            if k > 0 {
                self.edges.push(Edge::new(format!("{p}p{k}"), format!("{p}{}", k - 1), id, 2.0, [190, 196, 210]));
            }
        }
    }

    /// An enzyme: a body built of blocks, so it reads as a machine and not as a ball.
    fn enzyme(&mut self, id: &str, x: f32, y: f32, color: [u8; 3], size: f32, label: &str, info: &str) {
        let mut n = Node::sphere(id.to_string(), "enzyme", [x, y, CZ + 0.02], size, color).label(label.to_string()).info(info.to_string());
        let d = size * 0.8;
        for (k, (dx, dy)) in [(-d, d), (d, d), (-d, -d), (d, -d)].into_iter().enumerate() {
            let _ = k;
            n.cells.push(Cell { d: [dx, dy, 0.0], h: [size * 0.5, size * 0.5, size * 0.4], c: color });
        }
        self.nodes.push(n);
    }

    /// A step's own sketch (see `analysis::life::Shape`): the board is 2.3 m wide and 1.24 m high.
    fn sketch(&mut self, shapes: &[Shape]) {
        let place = |at: &[f32; 3]| [at[0] * SPAN / 2.0, CY + at[1] * 0.62, CZ + at[2]];
        for sh in shapes {
            match sh {
                Shape::Block { id, at, half, color, label, info } => self.nodes.push(Node::cube(id.clone(), "block", place(at), [half[0] * SPAN / 2.0, half[1] * 0.62, 0.012], *color).label(label.clone()).info(info.clone())),
                Shape::Dot { id, at, r, color, label, info } => self.nodes.push(Node::sphere(id.clone(), "dot", place(at), (r * 0.6).clamp(0.006, 0.09), *color).label(label.clone()).info(info.clone())),
                Shape::Text { id, at, label, info } => self.nodes.push(Node::sphere(id.clone(), "label", place(at), 0.004, [150, 170, 200]).label(label.clone()).info(info.clone())),
                Shape::Enzyme { id, at, r, color, label, info } => {
                    let p = place(at);
                    self.enzyme(id, p[0], p[1], *color, (r * 0.6).clamp(0.04, 0.2), label, info);
                }
                Shape::Helix { id, seq, y, info } => {
                    let w = (0, seq.chars().count().min(WINDOW * 2));
                    self.helix(&id.to_string(), seq, w, CY + y * 0.62, &[], info.clone());
                }
                Shape::Strand { id, seq, x, y, step, info } => {
                    let letters: Vec<char> = seq.chars().take(120).collect();
                    let dx = if *step > 0.0 { *step } else { 2.0 / letters.len().max(1) as f32 };
                    let mut prev: Option<String> = None;
                    for (k, &c) in letters.iter().enumerate() {
                        let bx = x + dx * (k as f32 + 0.5);
                        if c == ' ' || bx > 1.02 {
                            prev = None;
                            continue;
                        }
                        let nid = format!("{id}{k}");
                        self.nodes.push(
                            Node::sphere(nid.clone(), "base", place(&[bx, *y, 0.06]), (dx * 0.42 * SPAN / 2.0).clamp(0.008, 0.026), life::base_color(c))
                                .label(if letters.len() <= 40 || k % 4 == 0 { c.to_string() } else { String::new() })
                                .pick(Pick { token: Some(k), ..Default::default() })
                                .info(if k == 0 { info.clone() } else { trf("Letter {} of this strand: {} ({}).", &[&(k + 1), &tr(base_name(c)), &c]) }),
                        );
                        if let Some(q) = prev {
                            self.edges.push(Edge::new(format!("{id}l{k}"), q, nid.clone(), 1.8, [170, 180, 200]));
                        }
                        prev = Some(nid);
                    }
                }
                Shape::Link { .. } => {}
            }
        }
        let ids: std::collections::HashSet<String> = self.nodes.iter().map(|n| n.id.clone()).collect();
        for sh in shapes {
            if let Shape::Link { id, a, b, color } = sh {
                if ids.contains(a) && ids.contains(b) {
                    self.edges.push(Edge::new(id.clone(), a.clone(), b.clone(), 1.4, *color));
                }
            }
        }
    }

    /// A small flag that names one place along the sequence.
    fn marker(&mut self, id: &str, x: f32, y: f32, color: [u8; 3], label: &str, info: &str) {
        self.nodes.push(Node::cube(id.to_string(), "marker", [x, y, CZ + 0.1], [0.012, 0.05, 0.012], color).label(label.to_string()).info(info.to_string()));
    }
}

fn span_of(spans: &[(usize, usize, &'static str)], k: usize) -> Option<&'static str> {
    spans.iter().find(|s| k >= s.0 && k < s.1 && s.2 != "open").map(|s| s.2)
}

/// The name of a mutation's class, in the app's language.
fn class_word(key: &str) -> String {
    tr(match key {
        "silent" => mark("silent"),
        "missense" => mark("missense"),
        "nonsense" => mark("nonsense"),
        "frameshift" => mark("frameshift"),
        _ => mark("start codon lost"),
    })
}

/// What a marked region of the sequence is.
fn span_note(what: &str) -> String {
    match what {
        "tata" => tr("This is the TATA box of the promoter."),
        "gene" => tr("This part is the gene that is copied."),
        "intron" => tr("This piece is an intron and will be cut out."),
        "cutting" => tr("This intron is being cut out now."),
        "exon" => tr("This piece is an exon and stays in the finished copy."),
        "codon" => tr("This is the codon being read now."),
        "start" => tr("This is the start codon, AUG."),
        "stop" => tr("This is the stop codon: no amino acid fits it."),
        "guide" => tr("The twenty letters the guide RNA matches."),
        "pam" => tr("The PAM tag that lets Cas9 cut."),
        "cut" | "repaired" => tr("The break Cas9 made."),
        "site" => tr("A restriction site: one enzyme's own word."),
        "primer_f" | "primer_r" => tr("A primer sticks here."),
        "leading" | "written" => tr("Already written."),
        "okazaki" => tr("One Okazaki fragment."),
        "changed" => tr("The letter that was changed."),
        _ => String::new(),
    }
}

/// A step's chart on the page: lines and points over two axes, with the step's place marked.
fn chart(ui: &mut Ui, r: Rect, c: &Chart) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 8.0, t.surface);
    ui.canvas.stroke_round_rect(r, 8.0, 1.0, t.border.with_alpha(0.8));
    ui.label(Rect::new(r.x + 10.0, r.y + 6.0, r.w - 20.0, 16.0), &tr_dyn(&c.title), 12.0, Font::Bold, t.ink);
    let plot = r.pad(38.0, 30.0, 12.0, 30.0);
    let all = || c.lines.iter().flat_map(|l| l.2.iter().copied()).chain(c.points.iter().map(|p| (p.0, p.1))).filter(|p| p.0.is_finite() && p.1.is_finite());
    let (mut x0, mut x1, mut y0, mut y1) = all().fold((f64::MAX, f64::MIN, f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0), m.2.min(p.1), m.3.max(p.1)));
    if x0 > x1 {
        return;
    }
    if x1 - x0 < 1e-9 {
        (x0, x1) = (x0 - 1.0, x1 + 1.0);
    }
    if y1 - y0 < 1e-9 {
        (y0, y1) = (y0 - 1.0, y1 + 1.0);
    }
    // Read from the right in a right-to-left language, as the page is.
    let rtl = ui.state.rtl;
    let px = |x: f64| { let f = ((x - x0) / (x1 - x0)) as f32; plot.x + plot.w * if rtl { 1.0 - f } else { f } };
    let py = |y: f64| plot.bottom() - plot.h * ((y - y0) / (y1 - y0)) as f32;
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.border);
    let ax = if rtl { plot.right() } else { plot.x };
    ui.canvas.line(ax, plot.y, ax, plot.bottom(), 1.0, t.border);
    if (y0..=y1).contains(&0.0) && y0 < 0.0 {
        ui.canvas.line(plot.x, py(0.0), plot.right(), py(0.0), 1.0, t.border.with_alpha(0.5));
    }
    let col = |c: [u8; 3]| modeldive_ui::Color::rgb(c[0], c[1], c[2]);
    for (_, color, pts) in &c.lines {
        let line: Vec<(f32, f32)> = pts.iter().filter(|p| p.0.is_finite() && p.1.is_finite()).map(|p| (px(p.0), py(p.1))).collect();
        ui.canvas.polyline(&line, 1.8, col(*color));
    }
    for (x, y, color) in c.points.iter().filter(|p| p.0.is_finite() && p.1.is_finite()) {
        ui.canvas.fill_circle(px(*x), py(*y), 3.0, col(*color));
    }
    if let Some(m) = c.mark.filter(|m| (x0..=x1).contains(m)) {
        ui.canvas.line(px(m), plot.y, px(m), plot.bottom(), 1.2, t.series_strong.with_alpha(0.7));
    }
    let num = |v: f64| crate::lang::digits(&if v.abs() >= 100.0 || v.fract().abs() < 1e-9 { format!("{v:.0}") } else { format!("{v:.2}") });
    ui.label(Rect::new(r.x + 2.0, plot.y - 6.0, 34.0, 14.0), &num(y1), 10.0, Font::Regular, t.muted);
    ui.label(Rect::new(r.x + 2.0, plot.bottom() - 8.0, 34.0, 14.0), &num(y0), 10.0, Font::Regular, t.muted);
    let (lo, hi) = if rtl { (num(x1), num(x0)) } else { (num(x0), num(x1)) };
    ui.label(Rect::new(plot.x, plot.bottom() + 2.0, 60.0, 14.0), &lo, 10.0, Font::Regular, t.muted);
    ui.label_right(Rect::new(plot.right() - 60.0, plot.bottom() + 2.0, 60.0, 14.0), &hi, 10.0, Font::Regular, t.muted);
    ui.label_center(Rect::new(plot.x + 60.0, plot.bottom() + 12.0, (plot.w - 120.0).max(10.0), 14.0), &format!("{} · {}", tr_dyn(&c.x), tr_dyn(&c.y)), 10.5, Font::Regular, t.ink2);
    // The names of the lines, when there are several.
    if c.lines.len() > 1 {
        let mut lx = plot.x + 4.0;
        for (name, color, _) in &c.lines {
            let n = tr_dyn(name);
            let w = ui.text_width(&n, 10.0, Font::Regular);
            if lx + w + 16.0 > plot.right() {
                break;
            }
            ui.canvas.fill_circle(lx + 4.0, plot.y + 5.0, 3.0, col(*color));
            ui.label(Rect::new(lx + 10.0, plot.y - 2.0, w + 4.0, 14.0), &n, 10.0, Font::Regular, t.ink2);
            lx += w + 22.0;
        }
    }
}

/// The settings of every process, for the action (the names live as long as the program).
fn param_words() -> &'static [(&'static str, &'static str, bool)] {
    static WORDS: std::sync::OnceLock<Vec<(&'static str, &'static str, bool)>> = std::sync::OnceLock::new();
    WORDS.get_or_init(|| life::all_params().iter().filter(|p| !matches!(p.name, "position" | "template")).map(|p| (p.name, p.about, matches!(p.kind, ParamKind::Number { .. }))).collect())
}

/// The `life` action and the words it needs.
pub fn action(data: Json) -> super::ActionSpec {
    let mut spec = super::ActionSpec::new(
        "life",
        mark("Run a process of life"),
        "Work one of the live processes out from a DNA sequence, step by step: in the cell (replication, transcription, splicing, protein synthesis, folding on a simplified grid, mutation, repair, reverse transcription, evolution in a population, enzyme kinetics), in the lab (PCR, a restriction digest with its gel, CRISPR-Cas9, sequencing) and with the data (assembly, variant calling, alignment, database search, motifs, reading frames, RNA folding, differential expression). Everything shown is computed from the sequence given; what is simulated says so.",
    )
    .choice("process", "The process.", life::keys())
    .req()
    .str("sequence", "DNA (letters A, C, G, T; U is read as T), at most 600 letters. Left out, each process opens with its own example.")
    .choice("kind", "Mutation only: what to do to the letter.", &bio5::MUTATIONS)
    .int("position", "Mutation and repair: which letter, counting from 1.")
    .str("base", "Mutation only: the letter to put there (A, C, G or T).")
    .str("template", "CRISPR only: the letters to put in at the cut; left out, the break is repaired by end joining, which loses bases.")
    .int("step", "Which step to show, counting from 1.");
    for (name, about, number) in param_words() {
        spec = if *number { spec.num(name, about) } else { spec.str(name, about) };
    }
    spec.returns("data", data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_process_draws_a_scene_that_says_what_it_is() {
        for (k, p) in life::keys().iter().enumerate() {
            let mut l = Life::default();
            l.choose(k, true);
            assert_eq!(l.key(), *p);
            assert!(l.steps() > 0, "{p}");
            for step in 0..l.steps() {
                l.go(step);
                let sc = l.scene().expect("a scene");
                assert!(sc.nodes.len() <= 1500, "{p} step {step}: {} nodes", sc.nodes.len());
                assert!(sc.nodes.len() > 3, "{p} step {step} is nearly empty");
                assert_eq!(sc.timeline, Some((l.steps(), step + 1)));
                // Every part says what it is, and nothing wanders out of the room.
                for n in &sc.nodes {
                    assert!(!n.info.trim().is_empty() || !n.label.is_empty(), "{p}: {} says nothing", n.id);
                    assert!(n.p[0].abs() < 2.0 && n.p[1] > 0.0 && n.p[1] < 2.6, "{p}: {} is at {:?}", n.id, n.p);
                }
                // Both ends of every edge are really there.
                let ids: std::collections::HashSet<&str> = sc.nodes.iter().map(|n| n.id.as_str()).collect();
                for e in &sc.edges {
                    assert!(ids.contains(e.a.as_str()) && ids.contains(e.b.as_str()), "{p}: edge {} hangs loose", e.id);
                }
                assert!(sc.nodes.iter().any(|n| n.id == "P.life" && !n.info.is_empty()), "{p} has no panel");
            }
        }
    }

    #[test]
    fn the_shapes_are_the_real_thing() {
        let mut l = Life::default();
        let of = |key: &str| life::keys().iter().position(|k| *k == key).unwrap();
        l.choose(of("translation"), true);
        // Walk to a codon step: the ribosome, its sites, a tRNA with its anticodon and the chain.
        let codon = (0..l.steps()).find(|k| l.run.steps[*k].stage == "codon").unwrap();
        l.go(codon + 1);
        let sc = l.scene().unwrap();
        let has = |id: &str| sc.nodes.iter().any(|n| n.id == id);
        assert!(has("ribo_large") && has("ribo_small"), "no ribosome");
        assert!(has("site_0") && has("site_2"), "no A/P/E sites");
        assert!(has("anti0") && has("anti2") && has("trna_cargo"), "no tRNA with an anticodon");
        assert!(sc.nodes.iter().filter(|n| n.kind == "amino").count() >= 2, "no growing chain");
        // The anticodon really pairs with the codon on the RNA.
        let s = &l.run.steps[l.step];
        let c: String = s.a.chars().skip(s.at).take(3).collect();
        let anti: String = (0..3).filter_map(|k| sc.nodes.iter().find(|n| n.id == format!("anti{k}")).map(|n| n.label.clone())).collect();
        assert_eq!(anti, bio5::anticodon(&c));
        // The double helix has two backbones and a hydrogen bond per pair.
        l.choose(of("replication"), true);
        l.go(1);
        let rep = l.scene().unwrap();
        assert!(rep.nodes.iter().filter(|n| n.kind == "backbone").count() >= 40);
        assert!(rep.edges.iter().any(|e| e.id.starts_with("dhb")));
        assert!(rep.nodes.iter().any(|n| n.kind == "enzyme" && n.id == "helicase"));
        // The gel's bands are ordered by length, the longest nearest the top.
        l.choose(of("digest"), true);
        l.go(l.steps() - 1);
        let gel = l.scene().unwrap();
        let bands: Vec<(f32, String)> = gel.nodes.iter().filter(|n| n.kind == "band").map(|n| (n.p[1], n.label.clone())).collect();
        assert!(bands.len() >= 2);
        assert!(bands[0].0 >= bands[1].0, "the longest band should sit highest");
    }

    #[test]
    fn the_action_checks_what_it_is_given() {
        let mut l = Life::default();
        assert!(l.act(&obj! { "process" => "translation" }).is_ok());
        assert_eq!(l.key(), "translation");
        assert!(l.act(&obj! { "process" => "photosynthesis" }).is_err());
        assert!(l.act(&obj! { "sequence" => "ACGTX" }).is_err());
        assert!(l.act(&obj! { "sequence" => "A".repeat(601) }).is_err());
        assert!(l.act(&obj! { "process" => "mutation", "sequence" => "ATGGTGCACCTGACTCCTGAGGAGAAG", "kind" => "substitution", "position" => 20 }).is_ok());
        assert_eq!(l.data().get("results").and_then(|r| r.get("class")).and_then(Json::as_str), Some("missense"));
        assert!(l.act(&obj! { "position" => 999 }).is_err());
        // Stepping stays inside the run.
        let r = l.act(&obj! { "step" => 9999 }).unwrap();
        assert!(r.contains("\"step\""));
        assert_eq!(l.step, l.steps() - 1);
    }
}
