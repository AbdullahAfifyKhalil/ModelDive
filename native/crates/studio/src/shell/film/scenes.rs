//! What each shot of the film looks like. One camera and one cloud of dots (`forms`) run through
//! the whole film; the words, arcs, bars and windows drawn here come and go around them.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{bezier, ease, hash01, lerp, looped, phase, pulse, wave, Ease, Path};
use modeldive_ui::{Font, Ui};

use super::forms::{self, dot, Form};
use super::script::{headline, Plan, Shot, LINES};
use super::stage::*;
use super::synth::{chosen_at, LOGO_LOCK};
use crate::lang::{mark, tr, tr_s};

/// The sentence, its real token ids, what the last token looks at (the mean over the heads of the
/// last layer) and some of the scores for the next word. Measured with Qwen2.5 1.5B Instruct
/// (`modeldive call runner.attention` and `runner.next_token` on "The cat sat on the").
const WORDS: [(&str, u32, f32); 5] = [("The", 785, 0.194), ("cat", 8251, 0.073), ("sat", 7578, 0.071), ("on", 389, 0.259), ("the", 279, 0.403)];
const NEXT: [(&str, f32); 4] = [("mat", 0.268), ("windows", 0.075), ("fence", 0.035), ("sofa", 0.019)];

/// The plan with what is worked out from it once: which formation starts when.
pub struct Show {
    pub plan: Plan,
    forms: Vec<(f32, Form)>,
    kinds: Vec<f32>,
    change: Vec<f32>,
}

const KINDS: [(Form, &str); 6] = [
    (Form::Page, mark("Not only text")),
    (Form::Picture, mark("Pictures")),
    (Form::Sound, mark("Sound")),
    (Form::Graph, mark("Graphs")),
    (Form::Helix, mark("Bioinformatics")),
    (Form::Sort, mark("Algorithms")),
];
const CHANGE: [(Form, &str); 6] = [
    (Form::Slab, mark("Make it your own")),
    (Form::Twin, mark("Compare")),
    (Form::Slab, mark("Edit")),
    (Form::Loss, mark("Fine-tune")),
    (Form::Small, mark("Make it smaller")),
    (Form::Score, mark("Measure")),
];
const LESSONS: [&str; forms::STEPS] = [mark("Numbers"), mark("A neuron"), mark("A layer"), mark("Tokens"), mark("Attention"), mark("A whole model")];

fn at(shot: Shot) -> usize {
    LINES.iter().position(|l| l.shot == shot).unwrap_or(0)
}

/// Where the film's parts go in a window: the headline above, the picture, the caption and the
/// controls below.
pub struct Layout {
    pub all: Rect,
    pub head: Rect,
    pub head_size: f32,
    pub stage: Rect,
    pub caption_bottom: f32,
    pub caption_size: f32,
}

impl Layout {
    pub fn new(all: Rect) -> Layout {
        let head_size = (all.w / 24.0).min(all.h / 14.5).clamp(22.0, 58.0);
        let caption_size = (all.w / 52.0).min(all.h / 34.0).clamp(14.0, 25.0);
        // The title bar's height is left free: window buttons and Skip are there.
        let head = Rect::new(all.x + 24.0, all.y + 46.0 + (all.h - 480.0).max(0.0) * 0.03, all.w - 48.0, head_size * 1.35);
        let caption_bottom = all.bottom() - 54.0 - (all.h - 480.0).max(0.0) * 0.02;
        let caption_h = caption_size * 1.42 * 2.0 + 12.0;
        let top = head.bottom() + 8.0;
        let stage = Rect::new(all.x + 24.0, top, all.w - 48.0, (caption_bottom - caption_h - 10.0 - top).max(80.0));
        Layout { all, head, head_size, stage, caption_bottom, caption_size }
    }
}

struct Set<'a, 'b> {
    ui: &'a mut Ui<'b>,
    words: &'a mut Words,
    pal: Pal,
    view: View,
    stage: Rect,
    t: f32,
    amb: f32,
    flip: f32,
}

impl Set<'_, '_> {
    fn text(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, font: Font, c: Color) -> Rect {
        self.words.line(self.ui, Rect::new(x - w * 0.5, y - size * 0.7, w, size * 1.4), s, size, font, c, Stand::Middle)
    }
    fn spark(&mut self, x: f32, y: f32, r: f32, hard: f32, c: Color) {
        spark(self.ui.canvas, self.pal.dark, x, y, r, hard, c);
    }
    /// A small rounded box with text in the middle.
    fn chip(&mut self, r: Rect, s: &str, size: f32, font: Font, color: Color, a: f32) {
        if a <= 0.01 {
            return;
        }
        let round = (r.h * 0.32).min(14.0);
        self.ui.canvas.fill_round_rect(r, round, self.pal.surface.mix(color, 0.13).with_alpha(0.94 * a));
        self.ui.canvas.stroke_round_rect(r, round, 1.2, color.with_alpha(0.75 * a));
        self.words.line(self.ui, r.pad(5.0, 0.0, 5.0, 0.0), s, size, font, self.pal.ink.with_alpha(a), Stand::Middle);
    }
}

impl Show {
    pub fn new(plan: Plan) -> Show {
        let part = |shot: Shot| {
            let b = plan.beats[at(shot)];
            (0..6).map(|i| if i == 0 { b.start } else { b.say + super::script::list_step(b.said) * i as f32 }).collect::<Vec<f32>>()
        };
        let (kinds, change) = (part(Shot::Kinds), part(Shot::Change));
        let mut forms: Vec<(f32, Form)> = Vec::new();
        for (l, b) in LINES.iter().zip(&plan.beats) {
            let f = match l.shot {
                Shot::Talk => Form::Bubble,
                Shot::Question => Form::Box,
                Shot::Unfold => Form::Layers,
                Shot::Numbers => Form::Open,
                Shot::Tokens => Form::Sea,
                Shot::World => Form::World,
                Shot::Equation => Form::Stream,
                Shot::Break => Form::Tower,
                Shot::Ask => Form::Dust,
                Shot::Zero => Form::Zero,
                Shot::Lessons => Form::Stairs,
                Shot::Open => Form::Laptop,
                Shot::Logo => Form::Logo,
                Shot::Kinds => {
                    forms.extend(kinds.iter().zip(KINDS).map(|(&t, k)| (t, k.0)));
                    continue;
                }
                Shot::Change => {
                    forms.extend(change.iter().zip(CHANGE).map(|(&t, k)| (t, k.0)));
                    continue;
                }
                // These go on with what is there.
                Shot::Attention | Shot::NextWord | Shot::Headset | Shot::Tools | Shot::Yours => continue,
            };
            forms.push((b.start, f));
        }
        Show { plan, forms, kinds, change }
    }

    fn beat(&self, shot: Shot) -> (f32, f32) {
        let b = self.plan.beats[at(shot)];
        (b.start, b.end)
    }

    fn cam(&self, i: usize, t: f32) -> Cam {
        let b = self.plan.beats[i];
        let (s, k) = (t - b.start, (t - b.start) / (b.end - b.start));
        let sway = |a: f32, p: f32| a * (s * std::f32::consts::TAU / p).sin();
        match LINES[i].shot {
            Shot::Talk => Cam::new(-0.16 + 0.05 * s, 0.05, 3.7 - 0.12 * s),
            Shot::Question => Cam::new(0.45 + 0.2 * s, 0.42, 3.7 - 0.14 * s),
            Shot::Unfold => Cam::new(1.1 + 0.09 * s, 0.4, 3.55 + 0.1 * s),
            Shot::Numbers => {
                let e = ease(Ease::InOutCubic, k * 1.15);
                Cam::new(1.45 + 0.07 * s, lerp(0.42, 0.62, e), lerp(3.6, 1.5, e)).to([0.0, lerp(0.0, -0.72, e), lerp(0.0, -0.1, e)])
            }
            Shot::Tokens | Shot::Attention | Shot::NextWord => Cam::new(sway(0.05, 19.0), 0.13, 3.1),
            Shot::World => Cam::new(sway(0.16, 7.5), 0.03 + sway(0.03, 5.0), 0.5).to([sway(0.22, 6.0), 0.0, lerp(-6.4, 0.9, ease(Ease::InOutQuad, k))]),
            Shot::Headset => {
                let near = smooth(k, 0.46, 0.2);
                let far = Cam::new(0.34 + 0.1 * s, 0.14, 9.0);
                far.mix(Cam::new(sway(0.1, 6.0), 0.02, 0.5).to([0.0, 0.0, -4.3 + 0.32 * s]), near)
            }
            Shot::Kinds => Cam::new(sway(0.3, 7.0), 0.08, 3.1),
            Shot::Equation => Cam::new(0.0, 0.0, 3.0),
            Shot::Change => Cam::new(sway(0.13, 6.5), 0.05, 3.05),
            Shot::Break => Cam::new(0.32 + sway(0.12, 11.0), 0.24, 3.6),
            Shot::Ask | Shot::Tools => Cam::new(sway(0.2, 16.0), 0.05, 3.2),
            Shot::Zero => Cam::new(-0.35 + 0.16 * s, 0.06, 3.3 - 0.1 * s),
            Shot::Lessons => Cam::new(sway(0.08, 9.0), 0.04, 3.1),
            Shot::Open | Shot::Yours => Cam::new(sway(0.1, 11.0), 0.0, 3.1),
            Shot::Logo => Cam::new(0.0, 0.0, 3.0),
        }
    }

    /// Draw the picture at `t` seconds. `amb` is time for what always moves a little.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, ui: &mut Ui, words: &mut Words, lay: &Layout, t: f32, amb: f32, captions: bool, logo_alpha: f32) {
        let pal = Pal::new(ui.theme.dark);
        let i = self.plan.beat_at(t);
        // The camera glides from one shot's path to the next.
        let ahead = self.plan.beat_at(t + 0.3);
        let mut cam = self.cam(ahead, t);
        if ahead > 0 {
            let k = smooth(t + 0.3, self.plan.beats[ahead].start, 1.5);
            if k < 1.0 {
                cam = self.cam(ahead - 1, t).mix(cam, k);
            }
        }
        let rtl = ui.state.rtl;
        let mut set = Set { view: View::new(cam, lay.stage), ui, words, pal, stage: lay.stage, t, amb, flip: if rtl { -1.0 } else { 1.0 } };
        self.lights(&mut set, ahead, lay.all);
        self.under(&mut set);
        self.dots(&mut set);
        self.sentence(&mut set);
        self.numbers(&mut set);
        self.world(&mut set);
        self.kinds(&mut set);
        self.equation(&mut set);
        self.change(&mut set);
        self.broken(&mut set);
        self.window(&mut set);
        self.lessons(&mut set);
        self.home(&mut set);
        self.logo(&mut set, logo_alpha);
        self.heads(&mut set, lay);
        if captions && LINES[i].shot != Shot::Logo {
            let b = self.plan.beats[i];
            let a = shown(t, b.start + 0.1, b.end + 0.12, 0.35);
            set.words.caption(set.ui, &pal, lay.all, lay.caption_bottom, tr_s(LINES[i].text), lay.caption_size, a);
        }
    }

    /// The backdrop, with lights that take each chapter's colours.
    fn lights(&self, set: &mut Set, ahead: usize, all: Rect) {
        let pal = set.pal;
        let pair = |c: usize| [(pal.blue, pal.violet), (pal.teal, pal.blue), (pal.blue, pal.teal), (pal.violet, pal.blue), (pal.teal, pal.violet), (pal.blue, pal.amber), (pal.teal, pal.blue), (pal.violet, pal.teal), (pal.blue, pal.teal), (pal.teal, pal.blue)][c];
        let c = LINES[ahead].chapter;
        let k = smooth(set.t + 0.3, self.plan.chapter_start(c), 2.2);
        let (a0, b0) = pair(c.saturating_sub(1));
        let (a1, b1) = pair(c);
        let power = if pal.dark { 0.24 } else { 0.2 };
        let drift = |p: f32, o: f32| 0.07 * wave(set.amb, p, o);
        let lights = [
            Light { at: (0.24 + drift(17.0, 0.0), 0.3 + drift(13.0, 0.3)), reach: 0.85, color: a0.mix(a1, k).with_alpha(power) },
            Light { at: (0.8 + drift(19.0, 0.5), 0.68 + drift(15.0, 0.1)), reach: 0.8, color: b0.mix(b1, k).with_alpha(power * 0.8) },
        ];
        let _ = all;
        backdrop(set.ui.canvas, &pal, &lights);
    }

    /// Flat things that stand behind the dots.
    fn under(&self, set: &mut Set) {
        let pal = set.pal;
        // The light inside the sealed box, and the plates of the layers.
        let (q0, q1) = self.beat(Shot::Question);
        let core = shown(set.t, q0 + 0.5, q1 + 1.4, 1.2);
        if core > 0.01 {
            let (x, y) = set.view.center;
            let r = set.view.unit * (0.55 + 0.05 * pulse(set.amb, 2.2));
            set.spark(x, y, r, 1.0, pal.teal.with_alpha(0.42 * core));
        }
        let (u0, _) = self.beat(Shot::Unfold);
        let (_, n1) = self.beat(Shot::Numbers);
        let a = shown(set.t, u0 + 0.9, n1 + 0.2, 0.8);
        if a > 0.01 {
            let g = forms::gap(set.t - u0);
            for l in (0..forms::LAYERS).rev() {
                let y = (l as f32 - 3.0) * g;
                let e = 0.93;
                let q = [[-e, y, -e], [e, y, -e], [e, y, e], [-e, y, e]].map(|p| set.view.at(p));
                let [Some(p0), Some(p1), Some(p2), Some(p3)] = q else { continue };
                let q = [p0, p1, p2, p3].map(|p| (p.x, p.y));
                let c = pal.blue.mix(pal.teal, l as f32 / 6.0);
                plate(set.ui.canvas, q, c.with_alpha(a * if pal.dark { 0.055 } else { 0.07 }));
                for k in 0..4 {
                    let (p, r) = (q[k], q[(k + 1) % 4]);
                    set.ui.canvas.line(p.0, p.1, r.0, r.1, 1.0, c.with_alpha(0.4 * a));
                }
            }
        }
        // The headset, seen from the front.
        if let Some((r, u, body)) = self.visor(set) {
            let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
            let shell = pal.surface.mix(pal.ink2, if pal.dark { 0.16 } else { 0.1 });
            // Straps to both sides, then the shell with its glass.
            for side in [-1.0, 1.0] {
                let r = Rect::new(cx + side * u * 0.98 - u * 0.2, cy - u * 0.14, u * 0.4, u * 0.28);
                set.ui.canvas.fill_round_rect(r, u * 0.09, shell.mix(pal.bottom, 0.35).with_alpha(body));
            }
            set.ui.canvas.fill_round_rect(r, u * 0.42, shell.with_alpha(body));
            set.ui.canvas.stroke_round_rect(r, u * 0.42, 1.5, pal.ink.with_alpha(0.22 * body));
            let glass = r.inset(u * 0.075);
            // In the light theme the glass clears as we go through, so dark words stay readable.
            let (h0, h1) = self.beat(Shot::Headset);
            let clear = smooth((set.t - h0) / (h1 - h0), 0.42, 0.07);
            let inner = if pal.dark { Color::hex(0x070a11) } else { Color::hex(0x18233a).mix(pal.page(), clear) };
            set.ui.canvas.fill_round_rect(glass, u * 0.35, inner.with_alpha(body));
            set.ui.canvas.stroke_round_rect(glass, u * 0.35, 1.2, pal.teal.with_alpha(0.55 * body));
        }
    }

    /// The headset's front, its size, and how solid it is. It grows until we are through it.
    fn visor(&self, set: &Set) -> Option<(Rect, f32, f32)> {
        let (h0, h1) = self.beat(Shot::Headset);
        let k = (set.t - h0) / (h1 - h0);
        let on = smooth(k, 0.06, 0.2);
        let body = on * (1.0 - smooth(k, 0.56, 0.1));
        if body <= 0.01 || !(0.0..1.0).contains(&k) {
            return None;
        }
        let u = set.view.unit * (1.0 + 7.0 * phase(k, 0.44, 0.24, Ease::InQuad)) * lerp(0.92, 1.0, on);
        let (cx, cy) = (set.view.center.0, set.view.center.1 + (1.0 - on) * 40.0);
        Some((Rect::new(cx - u * 0.98, cy - u * 0.56, u * 1.96, u * 1.12), u, body))
    }

    fn dots(&self, set: &mut Set) {
        let (t, amb, pal, flip) = (set.t, set.amb, set.pal, set.flip);
        let ahead = t + 0.25;
        let j = self.forms.iter().rposition(|f| ahead >= f.0).unwrap_or(0);
        let (start, form) = self.forms[j];
        let next = self.forms.get(j + 1).map_or(f32::MAX, |f| f.0);
        // Quick parts turn faster, so each has time to be seen.
        // A formation that only goes on (the open layers) does not fly apart in between.
        let same = j > 0 && self.forms[j - 1].1 == Form::Layers && form == Form::Open;
        let turn = (1.5f32).min((next - start) * 0.5);
        let k = (ahead - start) / turn;
        let from = (j > 0 && k < 1.0 && !same).then(|| self.forms[j - 1]);
        let base = (set.view.unit / 300.0).clamp(0.55, 1.7);
        // The dots give way to the logo as it locks into place.
        let (l0, _) = self.beat(Shot::Logo);
        let give = 1.0 - smooth(t, l0 + LOGO_LOCK - 0.1, 0.7);
        // At the very start they gather out of the dark.
        let gather = phase(t, -0.4, 1.8, Ease::OutCubic);
        let stage = set.ui.canvas.size();
        // Seen on the dark glass of the headset, from outside.
        let (h0, h1) = self.beat(Shot::Headset);
        let through = if pal.dark { 0.56 } else { 0.47 };
        // The dots turn bright only once there is dark glass behind them.
        let lit = if pal.dark { 0.1 } else { (h1 - h0) * 0.13 };
        let glass = shown(t, h0 + lit, h0 + (h1 - h0) * through, 0.4);
        // Only what is behind the glass is seen, as a rounded shape with soft edges.
        let window = self.visor(set).map(|(r, u, body)| (r.x + r.w * 0.5, r.y + r.h * 0.5, r.w * 0.5 - u * 0.1, r.h * 0.5 - u * 0.1, body));
        let bright = Pal::new(true);
        let (pal, dark) = if glass > 0.5 { (bright, true) } else { (pal, pal.dark) };
        let mut list = Vec::with_capacity(forms::N);
        for i in 0..forms::N {
            let mut d = dot(form, i, t - start, amb, flip, &pal);
            if let Some((s0, f0)) = from {
                let late = hash01(i as u32, 40) * 0.42;
                let e = ease(Ease::InOutCubic, (k * 1.42 - late).clamp(0.0, 1.0));
                if e < 1.0 {
                    let was = dot(f0, i, t - s0, amb, flip, &pal);
                    d = was.mix(d, e);
                    // On the way they swing out a little, so paths curve and never cross dead centre.
                    let swing = (e * std::f32::consts::PI).sin() * 0.24;
                    let a = hash01(i as u32, 41) * std::f32::consts::TAU + e * 2.2;
                    d.p[0] += a.cos() * swing;
                    d.p[1] += a.sin() * swing * 0.8;
                    d.p[2] += (hash01(i as u32, 42) - 0.5) * swing * 2.0;
                }
            } else if gather < 1.0 {
                let a = hash01(i as u32, 43) * std::f32::consts::TAU;
                let r = (1.0 - gather) * (0.7 + 1.3 * hash01(i as u32, 44));
                d.p[0] += a.cos() * r;
                d.p[1] += a.sin() * r;
                d.a *= gather;
            }
            let Some(s) = set.view.at(d.p) else { continue };
            // Far dots sink into the air; ones about to hit the camera melt away.
            let fog = lerp((1.45 - s.z * 0.12).clamp(0.16, 1.0), 1.0, glass) * ((s.z - 0.12) * 2.2).min(1.0);
            let mut a = d.a * fog * give;
            if let Some((cx, cy, rx, ry, body)) = window {
                let q = ((s.x - cx) / rx).powi(4) + ((s.y - cy) / ry).powi(4);
                a *= lerp(1.0, ((1.0 - q) * 6.0).clamp(0.0, 1.0), body);
            }
            let r = (d.size * base * 1.9 * s.k.powf(0.8) * (1.0 + 0.8 * glass)).min(12.0);
            if a < 0.02 || s.x < -r || s.y < -r || s.x > stage.0 + r || s.y > stage.1 + r {
                continue;
            }
            // Close dots are out of focus: larger and softer.
            let hard = if s.k > 2.6 { 1.2 } else { 2.4 };
            list.push(Glow { x: s.x, y: s.y, radius: r.max(0.7), hard, color: d.color.with_alpha(a.min(1.0) * if s.k > 2.6 { 0.5 } else { 1.0 }) });
        }
        sparks(set.ui.canvas, dark, &list);
    }

    /// Values standing on the top layer while the camera comes close.
    fn numbers(&self, set: &mut Set) {
        let (n0, n1) = self.beat(Shot::Numbers);
        let a = shown(set.t, n0 + 0.9, n1 + 0.1, 0.7);
        if a <= 0.01 {
            return;
        }
        let mut taken: Vec<Rect> = Vec::new();
        for r in (1..forms::SIDE).step_by(3) {
            for c in (1..forms::SIDE).step_by(3) {
                let i = r * forms::SIDE + c;
                let g = |n: usize| n as f32 / (forms::SIDE - 1) as f32 * 2.0 - 1.0;
                let Some(s) = set.view.at([g(c) * 0.86, -3.0 * forms::LAYER_GAP, g(r) * 0.86]) else { continue };
                let w = forms::weight(i);
                let size = if s.k > 2.0 { 19.0 } else if s.k > 1.45 { 15.0 } else { 12.0 };
                let edge = 60.0;
                let inside = ((s.x - set.stage.x).min(set.stage.right() - s.x) / edge).clamp(0.0, 1.0) * ((s.y - size - set.stage.y).min(set.stage.bottom() - s.y) / 30.0).clamp(0.0, 1.0);
                let come = phase(set.t, n0 + 0.9 + 0.7 * hash01(i as u32, 3), 0.5, Ease::OutCubic);
                let alpha = a * inside * come * ((s.k - 0.85) * 1.6).clamp(0.0, 1.0);
                let space = Rect::new(s.x - size * 1.9, s.y - size * 1.7, size * 3.8, size * 1.4);
                if alpha <= 0.02 || taken.iter().any(|q| q.intersect(&space).w > 0.0 && q.intersect(&space).h > 0.0) {
                    continue;
                }
                taken.push(space);
                let color = forms::tint(&set.pal, w).mix(set.pal.ink, 0.45);
                let v = format!("{}{:.4}", if w < 0.0 { "\u{2212}" } else { "" }, w.abs() * 0.05);
                set.text(s.x, s.y - size, size * 4.4, &v, size, Font::Mono, color.with_alpha(alpha));
            }
        }
    }

    /// "The cat sat on the": typed, cut into tokens, joined by attention, and finished.
    fn sentence(&self, set: &mut Set) {
        let ((t0, t1), (a0, a1), (n0, n1)) = (self.beat(Shot::Tokens), self.beat(Shot::Attention), self.beat(Shot::NextWord));
        let all = shown(set.t, t0 + 0.35, n1 + 0.1, 0.5);
        if all <= 0.01 {
            return;
        }
        let rtl = std::mem::replace(&mut set.ui.state.rtl, false);
        let (t, pal, stage) = (set.t, set.pal, set.stage);
        let kt = (t - t0) / (t1 - t0);
        let ka = (t - a0) / (a1 - a0);
        let kn = (t - n0) / (n1 - n0);
        let size = (stage.w / 21.0).min(stage.h / 7.5).clamp(16.0, 40.0);
        let font = Font::Medium;
        let hues = [pal.blue, pal.teal, pal.violet, pal.amber, pal.blue];
        let widths = WORDS.map(|w| set.ui.text_width(w.0, size, font));
        let space = set.ui.text_width(" ", size, font);
        let cut = smooth(kt, 0.5, 0.2);
        let answer = smooth(kn, 0.02, 0.2);
        let slot = set.ui.text_width(NEXT[0].0, size, font) + size * 1.1;
        let (pad, gap) = (size * 0.55 * cut, lerp(space, size * 0.42, cut));
        let row: f32 = widths.iter().map(|w| w + pad * 2.0).sum::<f32>() + gap * 4.0 + (slot + gap) * answer;
        let mid = stage.y + stage.h * 0.5;
        let y = lerp(lerp(mid, stage.y + stage.h * 0.72, smooth(ka, 0.0, 0.18)), stage.y + size * 1.1, answer);
        let h = size * 1.75;
        let mut x = stage.x + (stage.w - row) * 0.5;
        let mut chips = [Rect::default(); 5];
        for i in 0..5 {
            let w = widths[i] + pad * 2.0;
            chips[i] = Rect::new(x, y - h * 0.5, w, h);
            x += w + gap;
        }
        // Typing.
        let letters: usize = WORDS.iter().map(|w| w.0.len()).sum::<usize>() + 4;
        let typed = ((kt - 0.08) / 0.36 * letters as f32).max(0.0);
        let mut before = 0.0;
        let ids = shown(t, t0 + (t1 - t0) * 0.74, a0 + 0.25, 0.4);
        let looks = shown(t, a0 + (a1 - a0) * 0.3, n0 + 0.25, 0.4);
        for (i, (w, id, look)) in WORDS.iter().enumerate() {
            let r = chips[i];
            let drop = if cut > 0.0 && cut < 1.0 { ((cut * std::f32::consts::PI).sin() * size * 0.25) * if i % 2 == 0 { -1.0 } else { 1.0 } } else { 0.0 };
            let r = Rect::new(r.x, r.y + drop, r.w, r.h);
            if cut > 0.01 {
                let glow = if i == 4 { smooth(ka, 0.12, 0.15) * (1.0 - answer) } else { 0.0 };
                set.ui.canvas.fill_round_rect(r, h * 0.28, pal.surface.mix(hues[i], 0.16 + 0.2 * glow).with_alpha(0.95 * cut * all));
                set.ui.canvas.stroke_round_rect(r, h * 0.28, 1.3 + glow, hues[i].with_alpha((0.7 + 0.3 * glow) * cut * all));
            }
            let seen = ((typed - before) as usize).min(w.len());
            before += w.len() as f32 + 1.0;
            if seen > 0 {
                let c = pal.ink.with_alpha(all);
                let place = Rect::new(r.x + pad, r.y, widths[i] + 1.0, r.h);
                set.words.line(set.ui, place, &w[..seen], size, font, c, Stand::Left);
            }
            let under = Rect::new(r.x + r.w * 0.5 - size * 1.6, r.bottom() + size * 0.18, size * 3.2, size * 0.9);
            let small = (size * 0.52).max(12.0);
            if ids > 0.01 {
                let k = phase(kt, 0.74 + 0.03 * i as f32, 0.12, Ease::OutCubic);
                set.words.line(set.ui, under, &id.to_string(), small, Font::Mono, hues[i].mix(pal.ink, 0.25).with_alpha(ids * k), Stand::Middle);
            }
            if looks > 0.01 {
                let k = phase(ka, 0.34 + 0.05 * (4 - i) as f32, 0.12, Ease::OutCubic);
                set.words.line(set.ui, under, &format!("{:.0}%", look * 100.0), small * 1.08, Font::Bold, hues[i].mix(pal.ink, 0.25).with_alpha(looks * k), Stand::Middle);
            }
        }
        if typed > 0.0 && cut <= 0.0 {
            // The caret, after the last letter typed.
            let n = typed.min(letters as f32) as usize;
            let full: String = WORDS.map(|w| w.0).join(" ");
            let cx = chips[0].x + set.ui.text_width(&full[..n.min(full.len())], size, font);
            if pulse(set.amb, 0.9) > 0.35 {
                set.ui.canvas.fill_rect(Rect::new(cx + 2.0, y - size * 0.6, 2.0, size * 1.2), pal.teal.with_alpha(all));
            }
        }
        // Attention: the last token reaches back; what it finds flows to it.
        if looks > 0.01 {
            let from = chips[4];
            for (i, (_, _, look)) in WORDS.iter().enumerate() {
                let grow = phase(ka, 0.2 + 0.05 * (4 - i) as f32, 0.2, Ease::InOutCubic);
                if grow <= 0.0 {
                    continue;
                }
                let to = chips[i];
                let c = hues[i].with_alpha(looks);
                let start = (from.x + from.w * 0.5, from.y - 4.0);
                let path = if i == 4 {
                    // It looks at itself too: a small loop.
                    let r = size * 0.55;
                    Path::new((0..=28).map(|k| {
                        let a = std::f32::consts::FRAC_PI_2 + k as f32 / 28.0 * std::f32::consts::TAU;
                        (start.0 + r * a.cos(), start.1 - r + r * a.sin())
                    }).collect())
                } else {
                    let end = (to.x + to.w * 0.5, to.y - 4.0);
                    let up = ((start.0 - end.0) * 0.85).min((from.y - stage.y) * 1.85);
                    Path::new(bezier(start, ((start.0 + end.0) * 0.5, start.1 - up), end, 40))
                };
                let line = path.part(0.0, grow);
                let w = 1.0 + 11.0 * look;
                set.ui.canvas.polyline(&line, w, c.with_alpha(0.34));
                set.ui.canvas.polyline(&line, (w * 0.34).max(1.0), c.with_alpha(0.95));
                if grow >= 1.0 {
                    for n in 0..3 {
                        let k = looped(set.amb * 0.55 + n as f32 / 3.0 + i as f32 * 0.13, 1.0);
                        let (px, py) = path.at(1.0 - k);
                        set.spark(px, py, 4.0 + 9.0 * look, 1.6, hues[i].with_alpha(looks * (k * std::f32::consts::PI).sin()));
                    }
                }
            }
        }
        // The scores of the next word, and the one that is chosen.
        if answer > 0.01 {
            let a = all * answer;
            let place = Rect::new(chips[4].right() + gap, y - h * 0.5, slot, h);
            let fly = smooth(kn, chosen_at() - 0.06, 0.14);
            let landed = phase(kn, chosen_at() + 0.08, 0.08, Ease::OutCubic);
            set.ui.canvas.stroke_round_rect(place, h * 0.28, 1.3, pal.teal.mix(pal.muted, 1.0 - landed).with_alpha(a * (0.45 + 0.55 * landed)));
            if landed > 0.0 {
                set.ui.canvas.fill_round_rect(place, h * 0.28, pal.surface.mix(pal.teal, 0.25).with_alpha(a * landed));
                let ring = phase(kn, chosen_at() + 0.06, 0.2, Ease::OutCubic);
                set.spark(place.x + place.w * 0.5, y, slot * (0.7 + 0.8 * ring), 1.0, pal.teal.with_alpha(0.5 * (1.0 - ring)));
            }
            let top = y + h * 0.5 + stage.h * 0.07;
            let rh = ((stage.bottom() - top - 24.0) / 4.0).min(size * 1.7);
            let w = (stage.w * 0.86).min(size * 15.0);
            let left = stage.x + (stage.w - w) * 0.5;
            let (word_w, pct_w) = (w * 0.25, w * 0.15);
            let ts = (size * 0.72).max(13.0).min(rh * 0.7);
            for (i, (word, p)) in NEXT.iter().enumerate() {
                let come = phase(kn, 0.14 + 0.05 * i as f32, 0.14, Ease::OutCubic);
                let grow = phase(kn, 0.22 + 0.05 * i as f32, 0.26, Ease::OutCubic);
                let won = if i == 0 { smooth(kn, chosen_at() - 0.14, 0.1) } else { 0.0 };
                let dim = 1.0 - 0.55 * if i > 0 { smooth(kn, chosen_at() - 0.1, 0.12) } else { 0.0 };
                let ry = top + rh * i as f32;
                let bar = Rect::new(left + word_w + 10.0, ry + rh * 0.24, w - word_w - pct_w - 20.0, rh * 0.52);
                let c = if i == 0 { pal.teal } else { pal.blue };
                set.ui.canvas.fill_round_rect(bar, bar.h * 0.5, pal.line.with_alpha(0.5 * a * come));
                let fill = Rect::new(bar.x, bar.y, (bar.w * p / 0.3 * grow).max(bar.h), bar.h);
                set.ui.canvas.fill_round_rect(fill, bar.h * 0.5, c.with_alpha(a * come * dim * (0.75 + 0.25 * won)));
                if won > 0.0 {
                    set.spark(fill.right() - bar.h * 0.5, bar.y + bar.h * 0.5, bar.h * 1.6, 1.0, pal.teal.with_alpha(0.55 * won * a));
                }
                let ink = pal.ink.with_alpha(a * come * dim);
                set.words.line(set.ui, Rect::new(left, ry, word_w, rh), word, ts, if i == 0 { Font::Bold } else { Font::Medium }, ink, Stand::Left);
                set.words.line(set.ui, Rect::new(left + w - pct_w, ry, pct_w, rh), &format!("{:.0}%", p * 100.0), ts, Font::Medium, ink, Stand::Left);
            }
            if fly > 0.0 {
                let (sx, sy) = (left + widths[0] * 0.5, top + rh * 0.5);
                let (ex, ey) = (place.x + place.w * 0.5, y);
                let p = Path::new(bezier((sx, sy), ((sx + ex) * 0.5, sy.min(ey) - stage.h * 0.04), (ex, ey), 24)).at(fly);
                let s = lerp(ts, size, (fly * 6.0).round() / 6.0);
                let ww = set.ui.text_width(NEXT[0].0, s, Font::Bold);
                set.ui.label_center(Rect::new(p.0 - ww, p.1 - s * 0.7, ww * 2.0, s * 1.4), NEXT[0].0, s, Font::Bold, pal.ink.with_alpha(a));
            }
        }
        set.ui.state.rtl = rtl;
        let note = shown(t, t0 + (t1 - t0) * 0.76, n1 + 0.1, 0.5);
        if note > 0.01 {
            set.text(stage.x + stage.w * 0.5, stage.bottom() - 9.0, stage.w, tr_s("Real numbers from the model Qwen2.5 1.5B"), 11.5, Font::Regular, pal.muted.with_alpha(note));
        }
    }

    /// Links between the layers in 3-D, and the pointers inside the headset.
    fn world(&self, set: &mut Set) {
        let ((w0, w1), (h0, h1)) = (self.beat(Shot::World), self.beat(Shot::Headset));
        let a = shown(set.t, w0 + 0.7, h1 + 0.1, 0.7);
        if a <= 0.01 {
            return;
        }
        let _ = w1;
        let pal = set.pal;
        let g = |n: f32| n * 2.0 - 1.0;
        // Each link starts at one dot of the grid and goes on to one not far from it.
        let grid = |base: u32, i: u32, l: usize| ((hash01(i, base) * 17.0 + (hash01(i, base + 1 + l as u32) - 0.5) * 7.0).round().clamp(0.0, 17.0)) / 17.0;
        let cell = |l: usize, i: u32| [g(grid(60, i, l)) * 1.35, g(grid(80, i, l)) * 0.92, (l as f32 - 3.0) * 1.05];
        // The edge of every layer, like the frame of a door to walk through.
        let (h_on, h_off) = (smooth(set.t, h0, 0.5), smooth(set.t, h0 + (h1 - h0) * 0.6, 0.6));
        let frames = a * (1.0 - h_on * (1.0 - h_off));
        for l in (0..forms::LAYERS).rev() {
            let z = (l as f32 - 3.0) * 1.05;
            let q = [[-1.42, -0.99, z], [1.42, -0.99, z], [1.42, 0.99, z], [-1.42, 0.99, z]].map(|p| set.view.at(p));
            let [Some(p0), Some(p1), Some(p2), Some(p3)] = q else { continue };
            let near = (1.35 - p0.z * 0.12).clamp(0.12, 1.0) * ((p0.z - 0.3) * 1.5).clamp(0.0, 1.0);
            let c = pal.violet.mix(pal.teal, l as f32 / 6.0);
            let q = [p0, p1, p2, p3].map(|p| (p.x, p.y));
            // One that fills the window is not worth its cost.
            if p0.z > 1.6 {
                plate(set.ui.canvas, q, c.with_alpha(0.05 * frames * near));
            }
            for k in 0..4 {
                let (p, r) = (q[k], q[(k + 1) % 4]);
                set.ui.canvas.line(p.0, p.1, r.0, r.1, 1.6, c.with_alpha(0.7 * frames * near));
            }
        }
        for l in 0..forms::LAYERS - 1 {
            for i in 0..16u32 {
                let (Some(p), Some(q)) = (set.view.at(cell(l, i)), set.view.at(cell(l + 1, i))) else { continue };
                if p.k > 8.0 || q.k > 8.0 {
                    continue;
                }
                let near = (1.3 - p.z.min(q.z) * 0.13).clamp(0.1, 1.0);
                let c = [pal.teal, pal.blue, pal.violet][i as usize % 3];
                set.ui.canvas.line(p.x, p.y, q.x, q.y, 1.0, c.with_alpha(0.3 * a * near));
                let k = looped(set.amb * 0.7 + hash01(i, l as u32 + 7), 1.0);
                // In perspective a steady walk is not a straight mix of the two ends.
                let kk = k * q.k / (p.k + (q.k - p.k) * k).max(1e-3);
                let (x, y) = (lerp(p.x, q.x, kk.clamp(0.0, 1.0)), lerp(p.y, q.y, kk.clamp(0.0, 1.0)));
                set.spark(x, y, (3.5 * lerp(p.k, q.k, k).powf(0.7)).min(14.0), 1.4, c.with_alpha(a * near * (k * std::f32::consts::PI).sin()));
            }
        }
        // Inside the headset: two hands point into the model.
        let k = (set.t - h0) / (h1 - h0);
        let inside = shown(set.t, h0 + (h1 - h0) * 0.68, h1 + 0.1, 0.4);
        if inside > 0.01 {
            let (s, u) = (set.stage, set.view.unit);
            let aim = (s.x + s.w * 0.5 + u * 0.55 * wave(set.amb, 5.0, 0.0), s.y + s.h * 0.45 + u * 0.22 * wave(set.amb, 3.7, 0.2));
            for side in [-1.0f32, 1.0] {
                let hand = (s.x + s.w * 0.5 + side * u * 0.95, s.bottom() - u * 0.06);
                let end = if side > 0.0 { aim } else { (aim.0 - u * 0.62, aim.1 + u * 0.16) };
                set.ui.canvas.line(hand.0, hand.1, end.0, end.1, 5.0, pal.teal.with_alpha(0.16 * inside));
                set.ui.canvas.line(hand.0, hand.1, end.0, end.1, 1.4, pal.teal.with_alpha(0.85 * inside));
                set.ui.canvas.stroke_circle(end.0, end.1, u * (0.05 + 0.015 * pulse(set.amb, 1.1)), 2.0, pal.ink.with_alpha(0.9 * inside));
                set.spark(end.0, end.1, u * 0.16, 1.0, pal.teal.with_alpha(0.6 * inside));
                // A simple hand-held controller: a grip and a ring.
                let grip = (hand.0 + side * u * 0.05, hand.1 + u * 0.13);
                set.ui.canvas.line(hand.0, hand.1, grip.0, grip.1, u * 0.085, pal.ink2.with_alpha(inside));
                set.ui.canvas.stroke_circle(hand.0, hand.1 - u * 0.01, u * 0.075, u * 0.022, pal.ink2.with_alpha(inside));
            }
            let _ = k;
        }
    }

    fn kinds(&self, set: &mut Set) {
        let (_, k1) = self.beat(Shot::Kinds);
        // The graph's links, once its dots have gathered.
        let (from, to) = (self.kinds[3], self.kinds[4]);
        let a = shown(set.t, from + 0.35, to.min(k1), 0.35);
        if a > 0.01 {
            for &(i, j) in forms::edges() {
                let (Some(p), Some(q)) = (set.view.at(forms::node(i, set.amb)), set.view.at(forms::node(j, set.amb))) else { continue };
                set.ui.canvas.line(p.x, p.y, q.x, q.y, 1.1, set.pal.ink2.with_alpha(0.32 * a));
                let k = looped(set.amb * 0.8 + hash01(i as u32, j as u32), 1.0);
                set.spark(lerp(p.x, q.x, k), lerp(p.y, q.y, k), 3.2, 1.5, set.pal.teal.with_alpha(a * (k * std::f32::consts::PI).sin()));
            }
        }
    }

    /// w₁ × x₁ + w₂ × x₂ + b = y, first with names, then with numbers that keep moving.
    fn equation(&self, set: &mut Set) {
        let (e0, e1) = self.beat(Shot::Equation);
        let a = shown(set.t, e0 + 0.45, e1 + 0.1, 0.5);
        if a <= 0.01 {
            return;
        }
        let rtl = std::mem::replace(&mut set.ui.state.rtl, false);
        let (pal, stage) = (set.pal, set.stage);
        let k = (set.t - e0) / (e1 - e0);
        let size = (stage.w * 0.95 / 25.0).min(stage.h / 8.0).clamp(13.0, 34.0);
        let live = smooth(k, 0.72, 0.08);
        let (w1, w2, x2, b) = (0.8f32, -0.3f32, 1.0f32, 0.2f32);
        // One input starts to move at the end, and the answer moves with it.
        let x1 = 0.5 + 0.4 * live * (0.5 - 0.5 * ((k - 0.72) * 14.0).cos());
        // What is shown is worked out from the rounded number on screen, so it always adds up.
        let x1 = (x1 * 100.0).round() / 100.0;
        let y = w1 * x1 + w2 * x2 + b;
        let num = |v: f32, d: usize| format!("{}{:.*}", if v < 0.0 { "\u{2212}" } else { "" }, d, v.abs());
        let slot_w = size * 2.9;
        let op_w = size * 1.05;
        let slots = [("w\u{2081}", num(w1, 1), pal.blue, 0.24), ("x\u{2081}", num(x1, 2), pal.teal, 0.3), ("w\u{2082}", num(w2, 1), pal.blue, 0.36), ("x\u{2082}", num(x2, 1), pal.teal, 0.42), ("b", num(b, 1), pal.violet, 0.48), ("y", num(y, 2), pal.amber, 0.66)];
        let ops = ["\u{00d7}", "+", "\u{00d7}", "+", "="];
        let total = slot_w * 6.0 + op_w * 5.0;
        let mut x = stage.x + (stage.w - total) * 0.5;
        let cy = stage.y + stage.h * 0.43;
        let h = size * 2.0;
        let mut centers = [0.0; 6];
        for (i, (name, value, color, at)) in slots.iter().enumerate() {
            let come = phase(k, 0.05 + 0.025 * i as f32, 0.1, Ease::OutCubic);
            let r = Rect::new(x + 2.0, cy - h * 0.5 + (1.0 - come) * 18.0, slot_w - 4.0, h);
            centers[i] = x + slot_w * 0.5;
            let set_in = phase(k, *at, 0.07, Ease::OutCubic);
            let flash = set_in * (1.0 - phase(k, at + 0.05, 0.14, Ease::OutQuad));
            let moving = if i == 1 || i == 5 { live } else { 0.0 };
            let show = a * come;
            set.ui.canvas.fill_round_rect(r, h * 0.24, pal.surface.mix(*color, 0.1 + 0.25 * flash + 0.1 * moving).with_alpha(0.92 * show));
            set.ui.canvas.stroke_round_rect(r, h * 0.24, 1.3 + moving, color.with_alpha(show * (0.55 + 0.45 * set_in)));
            if flash > 0.01 || moving > 0.01 {
                set.spark(centers[i], cy, slot_w * 0.95, 1.0, color.with_alpha(show * (0.5 * flash + 0.2 * moving)));
            }
            // The name stands in the slot, then moves above it to make room for the number.
            let name_y = lerp(r.y + h * 0.5, r.y - size * 0.75, set_in);
            let name_size = lerp(size, size * 0.72, set_in).round();
            set.text(centers[i], name_y, slot_w, name, name_size, Font::Medium, color.mix(pal.ink, 0.2).with_alpha(show));
            // The number comes once its name has made room.
            let set_in = phase(k, *at + 0.03, 0.06, Ease::OutCubic);
            if set_in > 0.01 {
                // Numbers rise from below, so they never cross the name on its way up.
                let from = size * 1.6;
                set.text(centers[i], r.y + h * 0.5 + (1.0 - set_in) * from, slot_w - 10.0, value, size, Font::Bold, pal.ink.with_alpha(show * set_in));
            }
            x += slot_w;
            if i < 5 {
                set.text(x + op_w * 0.5, cy, op_w * 1.4, ops[i], size, Font::Medium, pal.muted.with_alpha(show));
                x += op_w;
            }
        }
        // The steps in between, under the parts they come from.
        let sum = phase(k, 0.54, 0.08, Ease::OutCubic) * a;
        if sum > 0.01 {
            let y2 = cy + h * 0.5 + size * 1.9;
            let mids = [(centers[0] + centers[1]) * 0.5, (centers[2] + centers[3]) * 0.5, centers[4]];
            let vals = [num(w1 * x1, 2), num(w2 * x2, 2), num(b, 2)];
            for i in 0..3 {
                let c = pal.ink2.with_alpha(sum);
                let top = cy + h * 0.5 + size * 0.25;
                let half = if i < 2 { (centers[1] - centers[0]) * 0.5 } else { 0.0 };
                for side in [-1.0, 1.0] {
                    let pts = bezier((mids[i] + half * side, top), (mids[i] + half * side * 0.7, top + size * 0.75), (mids[i], y2 - size * 0.75), 10);
                    set.ui.canvas.polyline(&pts, 1.2, pal.line.mix(pal.ink2, 0.35).with_alpha(sum));
                }
                set.text(mids[i], y2, slot_w * 1.2, &vals[i], size * 0.92, Font::Medium, c);
                if i < 2 {
                    set.text((mids[i] + mids[i + 1]) * 0.5, y2, op_w * 1.4, "+", size * 0.92, Font::Medium, pal.muted.with_alpha(sum));
                }
            }
            // From the sum to the answer.
            let go = phase(k, 0.6, 0.08, Ease::InOutCubic);
            let p = Path::new(bezier((centers[4] + slot_w * 0.5, y2), (centers[5], y2), (centers[5], cy + h * 0.5 + size * 0.3), 20));
            let part = p.part(0.0, go);
            if go > 0.01 {
                set.ui.canvas.polyline(&part, 1.6, pal.amber.with_alpha(0.8 * sum));
                for n in 0..2 {
                    let q = p.at(looped(set.amb * 0.9 + n as f32 * 0.5, 1.0) * go);
                    set.spark(q.0, q.1, size * 0.28, 1.4, pal.amber.with_alpha(sum));
                }
            }
        }
        set.ui.state.rtl = rtl;
        let note = shown(set.t, e0 + 1.0, e1 + 0.1, 0.5);
        set.text(stage.x + stage.w * 0.5, stage.bottom() - 9.0, stage.w, tr_s("One neuron: inputs times weights, added up"), 12.5, Font::Regular, pal.muted.with_alpha(note));
    }

    fn change(&self, set: &mut Set) {
        let (c0, c1) = self.beat(Shot::Change);
        if set.t < c0 || set.t > c1 + 0.3 {
            return;
        }
        let (pal, u, (cx, cy)) = (set.pal, set.view.unit, set.view.center);
        let small = (u * 0.075).clamp(12.0, 17.0);
        let low = cy + u * 0.66 + small * 1.5;
        let part = |i: usize| (self.change[i], self.change.get(i + 1).copied().unwrap_or(c1 + 0.1));
        let t = set.t;
        let seen = |i: usize, after: f32| shown(t, part(i).0 + after, part(i).1, 0.3);
        let a = seen(1, 0.35);
        if a > 0.01 {
            for (side, name) in [(-1.0, tr("Model A")), (1.0, tr("Model B"))] {
                set.text(cx + side * u * 0.72, low, u * 1.2, &name, small, Font::Medium, pal.ink2.with_alpha(a));
            }
        }
        let a = seen(2, 0.35);
        if a > 0.01 {
            // One number is picked and turned up.
            let i = 20 * 54 + 34;
            let p = dot(Form::Slab, i, 0.0, 0.0, 1.0, &pal).p;
            if let Some(s) = set.view.at(p) {
                let k = smooth(set.t, part(2).0 + 0.6, 0.5);
                let r = u * lerp(0.2, 0.085, phase(set.t, part(2).0 + 0.3, 0.4, Ease::OutCubic));
                set.ui.canvas.stroke_circle(s.x, s.y, r, 2.0, pal.ink.with_alpha(a));
                set.spark(s.x, s.y, u * (0.05 + 0.07 * k), 1.6, forms::tint(&pal, forms::weight(i)).mix(pal.teal, k).with_alpha(a));
                let was = forms::weight(i) * 0.05;
                let now = lerp(was, 0.05, (k * 12.0).round() / 12.0);
                let w = small * 9.0;
                let tag = Rect::new(s.x - w * 0.5, s.y - r - small * 2.6, w, small * 2.1);
                let rtl = std::mem::replace(&mut set.ui.state.rtl, false);
                let v = |v: f32| format!("{}{:.4}", if v < 0.0 { "\u{2212}" } else { "" }, v.abs());
                set.chip(tag, &v(now), small * 1.1, Font::Mono, pal.teal, a);
                set.ui.state.rtl = rtl;
            }
        }
        let a = seen(3, 0.35);
        if a > 0.01 {
            let x = smooth(set.t - part(3).0, 0.25, 1.9);
            if let Some(s) = set.view.at([(x * 2.0 - 1.0) * 1.15 * set.flip, 0.62 - forms::loss(x) * 1.15, 0.0]) {
                set.spark(s.x, s.y, u * 0.11, 1.2, pal.teal.with_alpha(a));
                set.ui.canvas.fill_circle(s.x, s.y, u * 0.022 + 1.5, pal.ink.with_alpha(a));
            }
            set.text(cx, low, u * 2.4, tr_s("Fewer mistakes with every step"), small, Font::Medium, pal.ink2.with_alpha(a));
        }
        let a = seen(4, 0.35);
        if a > 0.01 {
            let r = Rect::new(cx - u * 1.0, cy - u * 0.7, u * 2.0, u * 1.4);
            set.ui.canvas.stroke_round_rect(r, 8.0, 1.2, pal.muted.with_alpha(0.6 * a));
            set.text(cx, low, u * 2.6, tr_s("4 bits for each number instead of 16"), small, Font::Medium, pal.ink2.with_alpha(a));
        }
        let a = seen(5, 0.35);
        if a > 0.01 {
            for (side, name, c) in [(-1.0, tr("Before"), pal.dust), (1.0, tr("After"), pal.teal)] {
                let side = side * set.flip;
                let w = set.ui.text_width(&name, small, Font::Medium).min(u * 0.8);
                let x = cx + side * u * 0.5;
                set.ui.canvas.fill_circle(x - (w * 0.5 + 11.0) * set.flip, low, 4.5, c.with_alpha(a));
                set.text(x, low, u * 0.8, &name, small, Font::Medium, pal.ink2.with_alpha(a));
            }
        }
    }

    /// What the model answers before a block changes its place, and after.
    fn broken(&self, set: &mut Set) {
        let (b0, b1) = self.beat(Shot::Break);
        let a = shown(set.t, b0 + 0.9, b1 + 0.1, 0.4);
        if a <= 0.01 {
            return;
        }
        let (pal, u, (cx, cy)) = (set.pal, set.view.unit, set.view.center);
        let small = (u * 0.075).clamp(12.0, 17.0);
        let k = smooth(set.t, b0 + forms::ARRIVED, 0.7);
        let w = (u * 0.62).min(set.stage.w * 0.2);
        for (row, name, c, v) in [(-1.0, tr("Before"), pal.dust, [0.82, 0.3, 0.16]), (1.0, tr("After"), pal.teal, [lerp(0.82, 0.24, k), lerp(0.3, 0.74, k), lerp(0.16, 0.36, k)])] {
            // One above the other, on the side the block does not go to.
            let x = cx - set.flip * (set.stage.w * 0.5 - w * 0.72).min(u * 1.6);
            let cy = cy + row * small * 4.4 + small * 1.6;
            set.text(x, cy - small * 1.6, w * 1.4, &name, small, Font::Medium, pal.ink2.with_alpha(a));
            for (i, v) in v.into_iter().enumerate() {
                let bar = Rect::new(x - w * 0.5, cy + i as f32 * small * 1.7, w, small * 0.62);
                set.ui.canvas.fill_round_rect(bar, bar.h * 0.5, pal.line.with_alpha(0.55 * a));
                let long = w * v;
                let fill = Rect::new(if set.flip < 0.0 { bar.right() - long } else { bar.x }, bar.y, long, bar.h);
                set.ui.canvas.fill_round_rect(fill, bar.h * 0.5, c.with_alpha(a));
            }
        }
    }

    /// The app in small, with the assistant doing the work.
    fn window(&self, set: &mut Set) {
        let ((a0, a1), (t0, t1)) = (self.beat(Shot::Ask), self.beat(Shot::Tools));
        let a = shown(set.t, a0 + 0.45, t1 + 0.1, 0.5);
        if a <= 0.01 {
            return;
        }
        let (pal, stage) = (set.pal, set.stage);
        let (ka, kt) = ((set.t - a0) / (a1 - a0), (set.t - t0) / (t1 - t0));
        let narrow = stage.w < 720.0;
        let chips_h = if narrow { 62.0 } else { 40.0 };
        let h = (stage.h - chips_h - 14.0).min(stage.w * 0.5).min(470.0);
        let w = (h * 1.72).min(stage.w * 0.94);
        let rise = phase(set.t, a0 + 0.45, 0.9, Ease::OutCubic);
        let r = Rect::new(stage.x + (stage.w - w) * 0.5, stage.y + (stage.h - chips_h - 14.0 - h) * 0.5 + (1.0 - rise) * 36.0, w, h);
        let c = &mut set.ui.canvas;
        for i in 0..5 {
            let g = i as f32 * 5.0;
            c.fill_round_rect(Rect::new(r.x - g, r.y - g + 12.0, r.w + 2.0 * g, r.h + 2.0 * g), 14.0 + g, Color::BLACK.with_alpha(a * if pal.dark { 0.07 } else { 0.022 }));
        }
        c.fill_round_rect(r, 12.0, pal.surface.with_alpha(a));
        c.stroke_round_rect(r, 12.0, 1.0, pal.line.with_alpha(a));
        for (i, dot) in [0xe0635bu32, 0xe2b04a, 0x5bb870].into_iter().enumerate() {
            c.fill_circle(r.x + 15.0 + 13.0 * i as f32, r.y + 14.0, 4.0, Color::hex(dot).with_alpha(0.9 * a));
        }
        let body = r.pad(12.0, 28.0, 12.0, 12.0);
        let (panel, rest) = set.ui.trail(body, body.w * if narrow { 0.5 } else { 0.4 });
        let (side, main) = if narrow { (Rect::default(), rest.pad(0.0, 0.0, 0.0, 0.0)) } else { set.ui.lead(rest, body.w * 0.15) };
        let main = main.inset(8.0);
        let opened = smooth(kt, 0.1, 0.12);
        // The list of views; the pointer picks one.
        if !narrow {
            for i in 0..7 {
                let line = Rect::new(side.x + 4.0, side.y + 8.0 + i as f32 * side.h / 8.0, side.w - 8.0, (side.h / 13.0).min(14.0));
                let on = if i == 2 { opened } else { 0.0 };
                set.ui.canvas.fill_round_rect(line, line.h * 0.4, pal.line.mix(pal.teal, 0.8 * on).with_alpha(a * (0.65 + 0.35 * on)));
            }
        }
        // The view: empty lines, then two models side by side with their differences lit.
        let rows = 9;
        let rh = main.h / rows as f32;
        for i in 0..rows {
            let y = main.y + rh * (i as f32 + 0.28);
            let blank = Rect::new(main.x, y, main.w * [0.9, 0.7, 0.82, 0.55, 0.76, 0.64, 0.86, 0.5, 0.7][i], rh * 0.36);
            set.ui.canvas.fill_round_rect(blank, blank.h * 0.5, pal.line.with_alpha(0.6 * a * (1.0 - opened)));
            for half in 0..2 {
                let differs = matches!(i, 2 | 5 | 6);
                let full = main.w * 0.46;
                let len = full * (0.5 + 0.45 * hash01(i as u32, 21) + if differs && half == 1 { -0.28 } else { 0.0 });
                let grow = phase(kt, 0.16 + 0.018 * i as f32, 0.16, Ease::OutCubic) * opened;
                let lit = if differs { smooth(kt, 0.42, 0.1) } else { 0.0 };
                let bar = Rect::new(main.x + half as f32 * main.w * 0.52, y, (len * grow).max(0.0), rh * 0.4);
                if grow > 0.01 {
                    set.ui.canvas.fill_round_rect(bar, bar.h * 0.4, pal.teal.mix(pal.blue, half as f32).mix(pal.amber, lit).with_alpha(a * (0.5 + 0.5 * lit)));
                }
            }
        }
        // The conversation.
        set.ui.canvas.fill_round_rect(panel, 9.0, pal.top.mix(pal.bottom, 0.4).with_alpha(0.9 * a));
        let inner = panel.inset(9.0);
        let ts = (h / 25.0).clamp(11.0, 15.0);
        let ask = tr("What is different between these two models?");
        let typed = phase(ka, 0.3, 0.62, Ease::Linear);
        let lines = set.ui.text.wrap(&ask, inner.w * 0.88 - 18.0, ts, Font::Medium, set.ui.canvas.scale);
        let bubble_h = lines.len() as f32 * ts * 1.4 + 12.0;
        let (bubble, _) = set.ui.trail(Rect::new(inner.x, inner.y, inner.w, bubble_h), inner.w * 0.88);
        let b = a * smooth(ka, 0.22, 0.1);
        set.ui.canvas.fill_round_rect(bubble, 9.0, pal.blue.with_alpha(b * if pal.dark { 0.34 } else { 0.16 }));
        let letters: usize = lines.iter().map(|l| l.chars().count()).sum();
        let mut left = (typed * letters as f32) as usize;
        let stand = |r: Rect, w: f32, rtl: bool| if rtl { Rect::new(r.right() - w, r.y, w, r.h) } else { Rect::new(r.x, r.y, w, r.h) };
        for (i, l) in lines.iter().enumerate() {
            let n = l.chars().count().min(left);
            left -= n;
            let part: String = l.chars().take(n).collect();
            let place = Rect::new(bubble.x + 9.0, bubble.y + 6.0 + i as f32 * ts * 1.4, bubble.w - 18.0, ts * 1.4);
            let w = set.ui.text_width(&part, ts, Font::Medium).min(place.w);
            if n > 0 {
                set.words.line(set.ui, stand(place, w + 1.0, set.flip < 0.0), &part, ts, Font::Medium, pal.ink.with_alpha(b), Stand::Left);
            }
        }
        let steps = [(tr("Opening Compare"), 0.04, 0.18), (tr("Reading both models"), 0.22, 0.4), (tr("Marking what changed"), 0.42, 0.56)];
        let mut y = bubble.bottom() + ts * 0.9;
        for (name, from, done) in &steps {
            let k = a * phase(kt, *from, 0.08, Ease::OutCubic);
            if k > 0.01 && y + ts * 1.5 <= inner.bottom() {
                let line = Rect::new(inner.x, y, inner.w, ts * 1.5);
                let mark = set.ui.at(line, 0.0, ts, line.y, line.h);
                let (mx, my) = (mark.x + ts * 0.5, line.y + line.h * 0.5);
                let ok = phase(kt, *done, 0.05, Ease::OutCubic);
                if ok > 0.0 {
                    set.ui.canvas.fill_circle(mx, my, ts * 0.52, pal.teal.with_alpha(k * ok));
                    set.ui.canvas.polyline(&[(mx - ts * 0.22, my), (mx - ts * 0.05, my + ts * 0.17), (mx + ts * 0.24, my - ts * 0.18)], 1.6, pal.surface.with_alpha(k * ok));
                } else {
                    let q = set.amb * 6.0;
                    for n in 0..3 {
                        let g = q - n as f32 * 0.7;
                        set.ui.canvas.fill_circle(mx + g.cos() * ts * 0.36, my + g.sin() * ts * 0.36, 1.7, pal.teal.with_alpha(k * (1.0 - 0.3 * n as f32)));
                    }
                }
                let room = inner.w - ts * 1.5;
                let w = set.ui.text_width(name, ts, Font::Regular).min(room);
                let place = set.ui.at(line, ts * 1.5, w + 1.0, line.y, line.h);
                set.words.line(set.ui, place, name, ts, Font::Regular, pal.ink2.with_alpha(k), Stand::Left);
            }
            y += ts * 1.75;
        }
        // The pointer moves by itself.
        let ptr = a * shown(kt, 0.0, 0.8, 0.08);
        if ptr > 0.01 {
            let start = (panel.x + panel.w * 0.3, panel.bottom() - 26.0);
            let pick = if narrow { (main.x + main.w * 0.3, main.y + 8.0) } else { (side.x + side.w * 0.6, side.y + 12.0 + 2.0 * side.h / 8.0) };
            let look = (main.x + main.w * 0.62, main.y + rh * 5.7);
            let p1 = smooth(kt, 0.0, 0.12);
            let p2 = smooth(kt, 0.26, 0.16);
            let (px, py) = (lerp(lerp(start.0, pick.0, p1), look.0, p2), lerp(lerp(start.1, pick.1, p1), look.1, p2));
            let press = phase(kt, 0.11, 0.1, Ease::OutQuad);
            if press > 0.0 && press < 1.0 {
                set.ui.canvas.stroke_circle(px, py, 4.0 + 16.0 * press, 2.0, pal.teal.with_alpha(ptr * (1.0 - press)));
            }
            let m = (h / 26.0).clamp(12.0, 17.0);
            let tip = (px, py);
            for (grow, c) in [(1.5, pal.surface), (0.0, pal.ink)] {
                let (a1, b1) = ((px + m * 0.18, py + m * 1.15), (px + m * 0.84, py + m * 0.8));
                if grow > 0.0 {
                    set.ui.canvas.polyline(&[tip, a1, b1, tip], 3.0, c.with_alpha(ptr));
                } else {
                    set.ui.canvas.fill_triangle([tip, a1, b1], c.with_alpha(ptr));
                }
            }
        }
        // What it can work with: the tools the app already knows how to join, a key, or nothing.
        let names = ["Claude Code".to_string(), "Codex".into(), "Cursor".into(), "OpenCode".into(), tr("Your own key"), tr("A model on your computer")];
        let cs = if narrow { 12.0 } else { 13.5 };
        let widths: Vec<f32> = names.iter().map(|n| set.ui.text_width(n, cs, Font::Medium) + 26.0).collect();
        #[allow(clippy::single_range_in_vec_init)] // One row of all six.
        let per: &[std::ops::Range<usize>] = if widths.iter().sum::<f32>() + 40.0 > stage.w { &[0..4, 4..6] } else { &[0..6] };
        let mut y = stage.bottom() - chips_h + 4.0;
        for range in per {
            let total: f32 = widths[range.clone()].iter().sum::<f32>() + 8.0 * (range.len() - 1) as f32;
            let line = Rect::new(stage.x + (stage.w - total) * 0.5, y, total, 27.0);
            let mut x = 0.0;
            for i in range.clone() {
                let k = phase(kt, 0.36 + 0.05 * i as f32, 0.12, Ease::OutBack);
                let q = set.ui.at(line, x, widths[i], y + (1.0 - k) * 14.0, 27.0);
                set.chip(q, &names[i], cs, Font::Medium, if i < 4 { pal.blue } else { pal.teal }, a * k.clamp(0.0, 1.0));
                x += widths[i] + 8.0;
            }
            y += 32.0;
        }
    }

    /// Up the stairs, one idea at a time.
    fn lessons(&self, set: &mut Set) {
        let (l0, l1) = self.beat(Shot::Lessons);
        let a = shown(set.t, l0 + 0.7, l1 + 0.05, 0.4);
        if a <= 0.01 {
            return;
        }
        let (pal, u) = (set.pal, set.view.unit);
        let n = forms::STEPS;
        // It rests on every step and hops to the next.
        let go = ((set.t - l0 - 0.9) / (l1 - l0 - 1.5)).clamp(0.0, 0.999) * n as f32;
        let (j, f) = (go as usize, go.fract());
        let hop = if j + 1 < n { smooth(f, 0.72, 0.28) } else { 0.0 };
        let (p, q) = (forms::stair(j, set.flip), forms::stair((j + 1).min(n - 1), set.flip));
        let arc = (hop * std::f32::consts::PI).sin() * 0.14;
        let ball = [lerp(p[0], q[0], hop), lerp(p[1], q[1], hop) - 0.075 - arc, 0.0];
        for i in 0..n {
            let Some(s) = set.view.at(forms::stair(i, set.flip)) else { continue };
            let done = if i <= j { 1.0 } else { 0.0 };
            let size = (u * 0.085).clamp(11.0, 20.0);
            set.text(s.x, s.y + size * 1.05, u * 0.4, &crate::lang::number_digits(&(i + 1).to_string()), size, Font::Bold, pal.ink.with_alpha(a * (0.5 + 0.5 * done)));
        }
        let Some(s) = set.view.at(ball) else { return };
        set.spark(s.x, s.y, u * 0.2, 1.0, pal.amber.with_alpha(0.55 * a));
        set.ui.canvas.fill_circle(s.x, s.y, (u * 0.045).max(4.0), pal.amber.with_alpha(a));
        let size = (u * 0.12).clamp(14.0, 26.0);
        let name = tr(LESSONS[j]);
        let half = set.ui.text_width(&name, size, Font::Bold) * 0.5 + 16.0;
        let x = s.x.clamp(set.stage.x + half, (set.stage.right() - half).max(set.stage.x + half));
        let show = a * phase(f, if j == 0 { 0.0 } else { 0.02 }, 0.14, Ease::OutCubic) * (1.0 - smooth(f, 0.74, 0.12) * if j + 1 < n { 1.0 } else { 0.0 });
        let r = Rect::new(x - half, s.y - size * 2.6 - u * 0.05, half * 2.0, size * 1.75);
        set.chip(r, &name, size, Font::Bold, pal.amber, show);
    }

    /// Your computer, and the line that your work does not cross by itself.
    fn home(&self, set: &mut Set) {
        let ((o0, _), (y0, y1)) = (self.beat(Shot::Open), self.beat(Shot::Yours));
        let a = shown(set.t, o0 + 0.8, y1 - 0.05, 0.5);
        if a <= 0.01 {
            return;
        }
        let (pal, u, (cx, cy)) = (set.pal, set.view.unit, set.view.center);
        let safe = smooth(set.t, y0 + 0.2, 1.3);
        if safe > 0.01 {
            // A calm ring closes around the machine; dots travel along it, none leave it.
            let (rx, ry) = (u * 1.36, u * 0.84);
            let ring = |k: f32| {
                let a = (k - 0.25) * std::f32::consts::TAU;
                (cx + a.cos() * rx, cy - u * 0.05 + a.sin() * ry)
            };
            let pts: Vec<(f32, f32)> = (0..=72).map(|i| ring(i as f32 / 72.0 * safe)).collect();
            set.ui.canvas.polyline(&pts, 5.0, pal.teal.with_alpha(0.13 * a));
            set.ui.canvas.polyline(&pts, 1.6, pal.teal.with_alpha(0.85 * a));
            for i in 0..7 {
                let k = looped(set.amb * 0.045 + i as f32 / 7.0, 1.0);
                if k < safe {
                    let p = ring(k);
                    set.spark(p.0, p.1, u * 0.055, 1.3, pal.teal.with_alpha(a));
                }
            }
        }
        let names = [tr("Free"), tr("Open source"), "macOS \u{00b7} Windows \u{00b7} Linux".to_string()];
        let size = (u * 0.075).clamp(12.0, 17.0);
        let widths: Vec<f32> = names.iter().map(|n| set.ui.text_width(n, size, Font::Medium) + size * 1.9).collect();
        let total = widths.iter().sum::<f32>() + 20.0;
        let line = Rect::new(cx - total * 0.5, set.stage.bottom() - size * 2.0, total, size * 2.0);
        let mut x = 0.0;
        for i in 0..3 {
            let k = phase(set.t, o0 + 1.0 + 0.3 * i as f32, 0.5, Ease::OutCubic);
            let r = set.ui.at(line, x, widths[i], line.y + (1.0 - k) * 10.0, line.h);
            set.chip(r, &names[i], size, Font::Medium, [pal.teal, pal.blue, pal.violet][i], a * k);
            x += widths[i] + 10.0;
        }
    }

    /// Where the logo stands, and the space for the button under it.
    pub fn logo_places(lay: &Layout) -> (Rect, Rect) {
        let v = View::new(Cam::new(0.0, 0.0, 3.0), lay.stage);
        let z = v.unit * forms::LOGO_SIZE;
        let r = Rect::new(v.center.0 - z * 0.5, v.center.1 - v.unit * forms::LOGO_UP - z * 0.5, z, z);
        let title = (z * 0.23).clamp(24.0, 62.0);
        let y = r.bottom() + title * 1.25 + (title * 0.42).clamp(13.0, 22.0) * 2.1;
        (r, Rect::new(lay.stage.x, y, lay.stage.w, 40.0))
    }

    fn logo(&self, set: &mut Set, alpha: f32) {
        let (l0, _) = self.beat(Shot::Logo);
        let lock = l0 + LOGO_LOCK;
        let s = set.t - lock;
        if s < -0.4 {
            return;
        }
        let pal = set.pal;
        let u = set.view.unit;
        let z = u * forms::LOGO_SIZE;
        // The shot's own camera is still arriving a moment before the lock, so place it by hand.
        let c = (set.stage.x + set.stage.w * 0.5, set.stage.y + set.stage.h * 0.5);
        let r = Rect::new(c.0 - z * 0.5, c.1 - u * forms::LOGO_UP - z * 0.5, z, z);
        let mid = (c.0, r.y + z * 0.5);
        let burst = phase(s, 0.0, 1.5, Ease::OutCubic);
        if s > 0.0 {
            set.spark(mid.0, mid.1, z * (0.6 + 0.75 * burst), 1.0, pal.teal.with_alpha((0.6 * (1.0 - burst) + 0.16) * alpha));
            for i in 0..2 {
                let k = phase(s, 0.12 * i as f32, 1.5, Ease::OutCubic);
                let g = z * (0.02 + 0.34 * k);
                let q = Rect::new(r.x + z * 0.1 - g, r.y + z * 0.1 - g, z * 0.8 + 2.0 * g, z * 0.8 + 2.0 * g);
                set.ui.canvas.stroke_round_rect(q, q.w * 0.24, 1.8, pal.teal.with_alpha(0.55 * (1.0 - k) * alpha));
            }
        }
        let icon = smooth(s, -0.3, 0.6);
        super::super::intro::draw_modeldive_logo(set.ui, r, z, 1.0, icon * alpha);
        let title = (z * 0.23).clamp(24.0, 62.0);
        let k = phase(s, 0.25, 0.8, Ease::OutCubic);
        if k > 0.01 {
            let rtl = std::mem::replace(&mut set.ui.state.rtl, false);
            let (wm, wd) = (set.ui.text_width("Model", title, Font::Bold), set.ui.text_width("Dive", title, Font::Bold));
            let x = c.0 - (wm + wd) * 0.5;
            let y = r.bottom() - z * 0.02 + (1.0 - k) * 16.0;
            set.words.line(set.ui, Rect::new(x, y, wm + 1.0, title * 1.25), "Model", title, Font::Bold, pal.ink.with_alpha(k * alpha), Stand::Left);
            set.words.line(set.ui, Rect::new(x + wm, y, wd + 1.0, title * 1.25), "Dive", title, Font::Bold, pal.teal.with_alpha(k * alpha), Stand::Left);
            set.ui.state.rtl = rtl;
        }
        let k = phase(s, 0.6, 0.8, Ease::OutCubic) * alpha;
        let sub = (title * 0.42).clamp(13.0, 22.0);
        set.text(c.0, r.bottom() + title * 1.25 + sub * 0.75, set.stage.w * 0.9, tr_s("Look inside every model"), sub, Font::Medium, pal.ink2.with_alpha(k));
    }

    /// The headline of the shot, or of the part of it that is on.
    fn heads(&self, set: &mut Set, lay: &Layout) {
        let t = set.t;
        // Every stretch with its own headline: from, to, words.
        let i = self.plan.beat_at(t);
        for j in i.saturating_sub(1)..(i + 2).min(LINES.len()) {
            let shot = LINES[j].shot;
            let b = self.plan.beats[j];
            let list: Option<(&[f32], &[(Form, &'static str); 6])> = match shot {
                Shot::Kinds => Some((&self.kinds, &KINDS)),
                Shot::Change => Some((&self.change, &CHANGE)),
                _ => None,
            };
            if let Some((starts, names)) = list {
                for (n, (_, name)) in names.iter().enumerate() {
                    let from = starts[n];
                    let to = starts.get(n + 1).copied().unwrap_or(b.end);
                    self.head(set, lay, from, to, tr_s(name), if n == 0 { 0.3 } else { 0.1 });
                }
                continue;
            }
            let Some(name) = headline(shot) else { continue };
            // A headline shared with the shot before stays where it is.
            if j > 0 && headline(LINES[j - 1].shot) == Some(name) {
                continue;
            }
            let last = (j..LINES.len()).take_while(|&n| headline(LINES[n].shot) == Some(name)).last().unwrap_or(j);
            self.head(set, lay, b.start, self.plan.beats[last].end, tr_s(name), 0.3);
        }
        // The shot before may share its headline with this one.
        let mut first = i;
        while first > 0 && headline(LINES[first].shot).is_some() && headline(LINES[first - 1].shot) == headline(LINES[first].shot) {
            first -= 1;
        }
        if first + 1 < i {
            if let Some(name) = headline(LINES[first].shot) {
                self.head(set, lay, self.plan.beats[first].start, self.plan.beats[i].end, tr_s(name), 0.3);
            }
        }
    }

    fn head(&self, set: &mut Set, lay: &Layout, from: f32, to: f32, s: &str, wait: f32) {
        let t = set.t;
        if t < from || t > to {
            return;
        }
        let out = 1.0 - phase(t, to - 0.22, 0.2, Ease::InQuad);
        set.words.headline(set.ui, lay.head, s, lay.head_size, set.pal.ink, t - from - wait, out);
    }

    /// The calmest, most telling moment of every beat, for people who asked for less motion: its
    /// second in the film, and until when that picture stays.
    pub fn stills(&self) -> Vec<(f32, f32)> {
        let mut out = Vec::new();
        for (l, b) in LINES.iter().zip(&self.plan.beats) {
            let parts = match l.shot {
                Shot::Kinds => &self.kinds,
                Shot::Change => &self.change,
                Shot::Logo => {
                    out.push((b.end - 0.6, b.end));
                    continue;
                }
                _ => {
                    out.push((lerp(b.start, b.end, 0.84), b.end));
                    continue;
                }
            };
            for (n, &from) in parts.iter().enumerate() {
                let to = parts.get(n + 1).copied().unwrap_or(b.end);
                out.push((lerp(from, to, 0.72), to));
            }
        }
        out
    }
}
