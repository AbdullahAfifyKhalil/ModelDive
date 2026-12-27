//! What to do on a page, shown on the page itself.
//!
//! The first time a page is opened, a pointer of its own glides to the page's most important
//! controls, one after the other, and acts out what they do: it presses a button, types into a
//! field, drags a piece, turns a slider, opens a list, drops a file. The rest of the page dims a
//! little and a small card says in a few words what the action is good for.
//!
//! Nothing is started and nothing is changed: everything is drawn over the page (tabs are the one
//! exception: they really switch, and switch back at the end). A press anywhere else, Escape or
//! opening another page ends it at once, and the press still reaches the page. "Show me" beside
//! "Why?" plays it again.
//!
//! Where a control is comes from the list of controls every frame keeps for screen readers, so the
//! pointer finds the real button in every language and window size. `acts` says what is shown.

use modeldive_ui::a11y::{Action, Node, Role};
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{ease, lerp, Ease};
use modeldive_ui::{ButtonKind, Cursor, Font, Key, Theme, Ui};

use crate::lang::{tr, tr_dyn, trf};
use crate::Studio;

mod acts;
pub use acts::{acts, Act, Do};

/// A page must have stood still this long before the pointer comes.
const CALM: f64 = 0.7;
/// How long the controls of a page may take to appear (a model still loading) before it is let go.
const PATIENCE: f64 = 8.0;
/// The parts of one act, in seconds: the pointer glides, presses, and the thing happens.
const GLIDE: f32 = 0.85;
const PRESS: f32 = 0.22;
const HAPPEN: f32 = 1.5;

thread_local! {
    static ASKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Play the page's guide (from a view, the header's "Show me", or the API).
pub fn request() {
    ASKED.with(|c| c.set(true));
}

/// One act with the place it happens at.
#[derive(Clone)]
struct Spot {
    act: &'static Act,
    rect: Rect,
    /// The control itself, when it is one (tabs are really pressed; sliders know their value).
    id: Option<u64>,
    role: Option<Role>,
    /// A slider's knob, 0..1.
    at: f32,
}

#[derive(Default)]
pub struct Guide {
    /// The page being shown around; none: the guide is not playing.
    page: Option<&'static str>,
    spots: Vec<Spot>,
    step: usize,
    /// Seconds into this act, and since the guide came in.
    t: f32,
    age: f32,
    /// Seconds since the act's control was last there.
    lost: f32,
    last: Option<f64>,
    /// Where the pointer and the light come from.
    from: (f32, f32),
    from_rect: Option<Rect>,
    /// The card, which takes the clicks on it.
    card: Option<Rect>,
    /// The page in front last frame, and since when.
    here: &'static str,
    since: f64,
    /// Nothing of this page could be shown on this visit.
    given_up: bool,
    /// Asked for by hand: plays although it was seen.
    asked: bool,
    /// The tab that was chosen before the guide pressed another.
    tab: Option<u64>,
    pressed: bool,
    /// To be pressed when the next frame draws (a frame forgets such requests at its end).
    queue: Option<u64>,
    /// Play off screen too (pictures and tests).
    pub offscreen: bool,
    /// Off screen: hold this act at this second.
    pub freeze: Option<(usize, f32)>,
}

impl Guide {
    pub fn playing(&self) -> bool {
        self.page.is_some()
    }
    /// How many acts are being shown, and which one it is.
    pub fn progress(&self) -> (usize, usize) {
        (self.step, self.spots.len())
    }
    /// The card, so that the page under it does not take its clicks.
    pub(crate) fn card(&self) -> Option<Rect> {
        self.page.and(self.card)
    }
    /// The frame must keep its list of controls: the guide plays, or is about to.
    fn needs_controls(&self) -> bool {
        self.playing() || self.asked || (!self.given_up && !self.here.is_empty() && self.last.is_some_and(|n| n - self.since < PATIENCE + 1.0))
    }
    fn end(&mut self) {
        self.page = None;
        self.card = None;
        self.asked = false;
        self.pressed = false;
        self.from_rect = None;
        self.spots.clear();
    }
    fn go(&mut self, step: usize) {
        if let Some(s) = self.spots.get(self.step) {
            self.from = s.target();
            self.from_rect = Some(s.rect);
        }
        self.step = step;
        self.t = 0.0;
        self.lost = 0.0;
        self.pressed = false;
    }
}

impl Spot {
    /// Where the pointer goes: a field near its start, a slider at its knob, else the middle.
    fn target(&self) -> (f32, f32) {
        let r = self.rect;
        match self.act.how {
            Do::Type(_) => (r.x + r.w * 0.3, r.y + (r.h / 2.0).min(18.0)),
            Do::Slide if r.w > 40.0 => (r.x + 8.0 + (r.w - 16.0) * self.at, r.y + r.h / 2.0),
            Do::Drag(..) | Do::Carry(..) if r.h > 120.0 => (r.x + r.w * 0.5, r.y + r.h * 0.5),
            _ => (r.x + r.w / 2.0, r.y + r.h / 2.0),
        }
    }
    /// Reading time: the pointer's way, what happens, and the words.
    fn length(&self, words: usize) -> f32 {
        (GLIDE + PRESS + HAPPEN + 0.9).max(1.6 + words as f32 * 0.36)
    }
}

/// Find an act's control among the page's: `on` lists names, first come first served; a name is a
/// label in English (shown translated) or `@slider`, `@tab2`, `@field`, `@list`, `@picture`,
/// `@button`, `@choice`, `@page`.
fn find(act: &'static Act, nodes: &[Node], area: Rect) -> Option<Spot> {
    let seen = |n: &&Node| {
        let r = n.rect;
        !n.hidden && n.enabled && r.w >= 12.0 && r.h >= 8.0 && area.contains(r.x + r.w / 2.0, r.y + r.h / 2.0)
    };
    let spot = |n: &Node| {
        let at = match (n.range, n.value.as_deref().and_then(|v| v.trim_end_matches('%').parse::<f32>().ok())) {
            (Some((a, b)), Some(v)) if b > a => ((v - a) / (b - a)).clamp(0.0, 1.0),
            _ => 0.5,
        };
        Spot { act, rect: n.rect.intersect(&area), id: Some(n.id), role: Some(n.role), at }
    };
    for name in act.on.split('|') {
        if name == "@page" {
            return Some(Spot { act, rect: Rect::new(area.x + area.w * 0.2, area.y + area.h * 0.3, area.w * 0.6, area.h * 0.45), id: None, role: None, at: 0.5 });
        }
        // `@tab=Questions`: the tab of that name, where other controls say the same word.
        if let Some(name) = name.strip_prefix("@tab=") {
            let want = tr_dyn(name).to_lowercase();
            if let Some(n) = nodes.iter().filter(seen).find(|n| n.role == Role::Tab && n.label.to_lowercase() == want) {
                return Some(spot(n));
            }
            continue;
        }
        if let Some(kind) = name.strip_prefix('@') {
            let word = kind.trim_end_matches(|c: char| c.is_ascii_digit());
            let nth = kind[word.len()..].parse::<usize>().unwrap_or(1).max(1) - 1;
            let is = |r: Role| match word {
                "slider" => r == Role::Slider,
                "tab" => r == Role::Tab,
                "field" => r.editable(),
                "list" => matches!(r, Role::List | Role::Table),
                "item" => matches!(r, Role::ListItem | Role::Row),
                "picture" => matches!(r, Role::Image | Role::Group),
                "choice" => r == Role::PopUpButton,
                "switch" => r == Role::CheckBox,
                _ => r == Role::Button,
            };
            // The header's own buttons are not the page's.
            let own = |n: &&Node| word != "button" || !["Show me", "✦ Explain this", "Hide beginner guides"].iter().any(|l| n.label.starts_with(&tr_dyn(l)));
            // Of pictures the largest is the page's own.
            let hit = if word == "picture" {
                nodes.iter().filter(seen).filter(|n| is(n.role) && n.rect.w > 160.0 && n.rect.h > 100.0).max_by(|a, b| (a.rect.w * a.rect.h).total_cmp(&(b.rect.w * b.rect.h)))
            } else {
                nodes.iter().filter(seen).filter(|n| is(n.role)).filter(own).nth(nth)
            };
            if let Some(n) = hit {
                return Some(spot(n));
            }
            continue;
        }
        let want = tr_dyn(name).to_lowercase();
        let exact = nodes.iter().filter(seen).find(|n| n.label.to_lowercase() == want);
        let near = || {
            let part = |n: &&Node| n.label.chars().count() < want.chars().count() + 24 && n.label.to_lowercase().contains(&want);
            nodes.iter().filter(seen).filter(|n| !matches!(n.role, Role::StaticText)).find(part)
        };
        if let Some(n) = exact.or_else(near) {
            return Some(spot(n));
        }
    }
    None
}

impl Studio {
    /// The page in front, by the name its acts are kept under.
    fn guide_page(&self) -> &'static str {
        if self.hub.open {
            "Hugging Face"
        } else if self.kaggle.open {
            "Kaggle"
        } else if self.is_welcome() {
            "Home"
        } else if self.ctx.model.is_none() && !self.views.get(self.section).is_some_and(|v| v.works_without_model()) {
            // Only an invitation to open a model is showing.
            ""
        } else {
            self.current()
        }
    }

    /// Something else has the screen: the guide neither starts nor goes on.
    fn guide_waits(&self) -> bool {
        // The model browsers fill the page and have acts of their own.
        let browsing = self.hub.open || self.kaggle.open;
        (self.modal_open() && !browsing) || self.film.active || self.pending_film || self.pending_first_run_tour || self.pending_first_run_onboarding || self.ctx.opening.is_some() || self.idea.is_open()
    }

    /// Before the page draws: have the frame list its controls, for this frame only.
    pub(crate) fn guide_before(&mut self, ui: &mut Ui) {
        if let Some(id) = self.guide.queue.take() {
            ui.state.a11y_actions.push((id, Action::Press));
        }
        if (!self.in_snapshot || self.guide.offscreen) && self.guide.needs_controls() {
            ui.state.a11y_skip = false;
        }
    }

    /// Play the guide of the page in front, as if it were opened for the first time.
    pub fn show_guide(&mut self) {
        self.close_overlays();
        self.guide.end();
        self.guide.asked = true;
        self.guide.given_up = false;
        self.guide.since = f64::MIN;
    }

    /// After the page has drawn: start, move and draw the guide. `main` is the page's place.
    pub(crate) fn guide_frame(&mut self, ui: &mut Ui, main: Rect, escape: bool) {
        if ASKED.with(|c| c.replace(false)) {
            self.show_guide();
            self.guide.since = ui.input.time - CALM;
            ui.state.animating = true;
        }
        if self.in_snapshot && !self.guide.offscreen {
            return;
        }
        let now = ui.input.time;
        let page = self.guide_page();
        let waits = self.guide_waits();
        if page != self.guide.here {
            let asked = self.guide.asked && !self.guide.playing();
            self.guide_stop(ui, true);
            self.guide.here = page;
            self.guide.since = now;
            self.guide.given_up = false;
            self.guide.asked = asked;
        }
        if waits {
            // The time on the page counts from when it is free.
            self.guide.since = now;
            if self.guide.playing() {
                self.guide_stop(ui, true);
            }
        }
        if !self.guide.playing() {
            self.guide.last = Some(now);
            if waits || page.is_empty() || self.guide.given_up || main.w < 420.0 || main.h < 320.0 {
                return;
            }
            if !self.guide.asked && (!self.ctx.settings.page_guides || self.ctx.settings.guides_seen.iter().any(|v| v == page)) {
                self.guide.given_up = true;
                return;
            }
            let stood = now - self.guide.since;
            if stood < CALM && self.guide.freeze.is_none() {
                ui.wake_in(CALM - stood + 0.02);
                return;
            }
            // Somebody is at work here, or an agent is: the guide stays away on this visit.
            if !self.guide.asked && self.guide.freeze.is_none() {
                let busy = ui.state.focus_is_text || !ui.input.text.is_empty() || ((ui.input.down || ui.input.pressed) && main.contains(ui.input.mouse.0, ui.input.mouse.1));
                if busy {
                    self.guide.given_up = true;
                    return;
                }
                if self.api_active() {
                    self.guide.since = now;
                    return;
                }
            }
            let all = acts(page);
            let spots: Vec<Spot> = all.iter().filter_map(|a| find(a, &ui.state.a11y, main)).collect();
            // A page still filling (an engine loading) shows more of its controls soon.
            let enough = spots.len() == all.len() || stood > PATIENCE || (self.guide.freeze.is_some() && !spots.is_empty());
            // By itself only on the page proper: inside a lesson, say, hardly any of it is there.
            let few = if self.guide.asked || self.guide.freeze.is_some() { 1 } else { 2 };
            if spots.len() < few && (all.is_empty() || stood > PATIENCE) {
                self.guide.given_up = true;
                self.guide.asked = false;
                return;
            }
            if !enough {
                ui.wake_in(0.25);
                return;
            }
            self.guide.tab = ui.state.a11y.iter().find(|n| n.role == Role::Tab && n.selected && main.contains(n.rect.x + 1.0, n.rect.y + 1.0) && spots.iter().any(|s| s.role == Some(Role::Tab) && (s.rect.y - n.rect.y).abs() < 4.0)).map(|n| n.id);
            let g = &mut self.guide;
            g.page = Some(page);
            g.spots = spots;
            g.step = 0;
            g.t = 0.0;
            g.age = 0.0;
            g.lost = 0.0;
            g.pressed = false;
            g.asked = false;
            g.from = if main.contains(ui.input.mouse.0, ui.input.mouse.1) { ui.input.mouse } else { (main.x + main.w * 0.5, main.y + main.h * 0.62) };
            g.from_rect = None;
            if !self.in_snapshot && !self.ctx.settings.guides_seen.iter().any(|v| v == page) {
                self.ctx.settings.guides_seen.push(page.to_string());
            }
        }
        self.guide_play(ui, main, escape);
    }

    /// End the guide; `back`: the tab it pressed goes back to the one chosen before.
    fn guide_stop(&mut self, ui: &mut Ui, back: bool) {
        if self.guide.playing() {
            if back {
                self.guide.queue = self.guide.tab;
            }
            // Once a visit.
            self.guide.given_up = true;
            ui.state.animating = true;
        }
        self.guide.tab = None;
        self.guide.end();
    }

    fn guide_play(&mut self, ui: &mut Ui, main: Rect, escape: bool) {
        let t = ui.theme.clone();
        let still = ui.state.reduced_motion;
        let now = ui.input.time;
        // Clocks. With the pointer on the card the guide waits: somebody is reading.
        let dt = self.guide.last.map_or(0.0, |l| (now - l) as f32).clamp(0.0, 0.05);
        self.guide.last = Some(now);
        let reading = self.guide.card.is_some_and(|c| c.contains(ui.input.mouse.0, ui.input.mouse.1));
        self.guide.age += dt;
        if let Some((step, at)) = self.guide.freeze {
            self.guide.step = step.min(self.guide.spots.len() - 1);
            self.guide.t = at;
            self.guide.age = 9.0;
        } else if still {
            self.guide.t = self.guide.t.max(GLIDE + PRESS + HAPPEN);
        } else if !(reading && self.guide.t > GLIDE + PRESS + HAPPEN) {
            self.guide.t += dt;
        }
        // The page may have moved (scrolled, resized, filled): follow the control.
        let step = self.guide.step.min(self.guide.spots.len() - 1);
        if let Some(fresh) = find(self.guide.spots[step].act, &ui.state.a11y, main) {
            self.guide.spots[step].rect = fresh.rect;
            self.guide.spots[step].id = fresh.id;
            self.guide.lost = 0.0;
        } else if self.guide.freeze.is_none() {
            // Its control is gone: nothing is shown over what stands there now.
            self.guide.lost += dt.max(0.001);
            ui.state.animating = true;
            if self.guide.lost > 0.35 {
                if step + 1 < self.guide.spots.len() {
                    self.guide.go(step + 1);
                } else {
                    self.guide_stop(ui, true);
                }
                return;
            }
        }
        let spot = self.guide.spots[step].clone();
        let at = self.guide.t;
        let say = tr(spot.act.say);
        let words = say.split_whitespace().count().max(say.chars().count() / 7);
        let long = spot.length(words);

        // A tab is really pressed, so that what it holds is seen.
        if spot.role == Some(Role::Tab) && at > GLIDE + PRESS && !self.guide.pressed && self.guide.freeze.is_none() {
            self.guide.pressed = true;
            self.guide.queue = spot.id;
            ui.state.animating = true;
        }

        let come = if still { 1.0 } else { ease(Ease::OutCubic, (self.guide.age / 0.45).min(1.0)) };
        let k = if still { 1.0 } else { ease(Ease::InOutCubic, (at / GLIDE).min(1.0)) };
        let place = spot.rect;
        let from = self.guide.from_rect.unwrap_or(main);
        let lit = Rect::new(lerp(from.x, place.x, k), lerp(from.y, place.y, k), lerp(from.w, place.w, k), lerp(from.h, place.h, k));
        let lit = lit.inset(-6.0).intersect(&main);

        // ---- the light ----
        dim(ui.canvas, main, lit, Color::rgba(6, 9, 16, 1.0).with_alpha(come * if t.dark { 0.46 } else { 0.30 }));
        let beat = if still { 0.5 } else { 0.5 + 0.5 * (self.guide.age * 2.6).sin() };
        ui.canvas.stroke_round_rect(lit.inset(-2.0 - 2.0 * beat), 12.0, 3.0, t.series.with_alpha(come * (0.14 + 0.12 * (1.0 - beat))));
        ui.canvas.stroke_round_rect(lit, 10.0, 1.8, t.series.with_alpha(come * 0.9));

        // ---- the pointer, and what it does ----
        let goal = spot.target();
        let press = ((at - GLIDE) / PRESS).clamp(0.0, 1.0);
        let done = ((at - GLIDE - PRESS) / HAPPEN).clamp(0.0, 1.0);
        let start = self.guide.from;
        // A little bow in the way: a hand does not move along a ruler.
        let bow = (k * std::f32::consts::PI).sin() * ((goal.0 - start.0).hypot(goal.1 - start.1) * 0.10).min(46.0);
        let mut hand = (lerp(start.0, goal.0, k), lerp(start.1, goal.1, k) - bow);
        ui.canvas.push_clip(main);
        act_out(ui, &t, &spot, press, done, goal, &mut hand);
        ui.canvas.pop_clip();

        // ---- the card ----
        let mut end = escape;
        let last = step + 1 == self.guide.spots.len();
        let cw = 316.0f32.min(main.w - 24.0);
        let lines = ui.text.wrap(&say, cw - 36.0, 14.0, Font::Medium, ui.canvas.scale);
        let ch = 14.0 + 20.0 + 6.0 + lines.len() as f32 * 21.0 + 12.0 + 30.0 + 12.0;
        let (card, beak) = beside(place.inset(-6.0).intersect(&main), main, cw, ch, ui.state.rtl);
        // It glides with the light, so the eye never has to look for it.
        let card = match self.guide.card {
            Some(c) if !still && self.guide.freeze.is_none() && k < 1.0 && self.guide.from_rect.is_some() => {
                let p = 1.0 - (-dt * 9.0).exp();
                Rect::new(lerp(c.x, card.x, p), lerp(c.y, card.y, p), cw, lerp(c.h, ch, p))
            }
            _ => card,
        };
        self.guide.card = Some(card);
        let blocked = ui.blocked.take();
        let paper = if t.dark { Color::hex(0x1a2130) } else { t.page };
        for (grow, down, a) in [(6.0, 8.0, 0.05), (3.0, 5.0, 0.07), (1.0, 2.0, 0.08)] {
            let r = card.inset(-grow);
            ui.canvas.fill_round_rect(Rect::new(r.x, r.y + down, r.w, r.h), 14.0 + grow, Color::rgba(0, 0, 0, 1.0).with_alpha(come * if t.dark { a * 2.4 } else { a }));
        }
        ui.canvas.fill_round_rect(card, 14.0, paper.with_alpha(come));
        ui.canvas.stroke_round_rect(card, 14.0, 1.0, if t.dark { Color::rgba(255, 255, 255, 0.14 * come) } else { t.border.with_alpha(come) });
        if k >= 1.0 {
            super::tour::draw_pointer_beak(ui.canvas, card, place, beak, paper, if t.dark { Color::rgba(255, 255, 255, 0.14) } else { t.border });
        }
        if come > 0.5 {
            let head = Rect::new(card.x + 18.0, card.y + 13.0, card.w - 36.0, 20.0);
            let title = tr("What you can do here");
            ui.label(ui.at(head, 0.0, head.w - 60.0, head.y, 20.0), &title, 11.5, Font::Bold, t.series_strong);
            let n = trf("{} of {}", &[&(step + 1), &self.guide.spots.len()]);
            let nw = ui.text_width(&n, 11.5, Font::Medium) + 2.0;
            ui.label(ui.at(head, head.w - nw, nw, head.y, 20.0), &n, 11.5, Font::Medium, t.muted);
            for (i, l) in lines.iter().enumerate() {
                ui.label(Rect::new(head.x, head.y + 26.0 + i as f32 * 21.0, head.w, 21.0), l, 14.0, Font::Medium, t.ink);
            }
            ui.a11y_node(Node::new(modeldive_ui::id("page-guide"), Role::StaticText, &say, Rect::new(head.x, head.y + 26.0, head.w, lines.len() as f32 * 21.0)));
            let foot = Rect::new(head.x, card.bottom() - 42.0, head.w, 30.0);
            let next = if last { tr("Got it") } else { tr("Next") };
            let nw = ui.button_width(&next).max(76.0);
            if ui.button(ui.at(foot, foot.w - nw, nw, foot.y, 30.0), &next, ButtonKind::Primary) || (ui.state.focus.is_none() && ui.input.key(Key::Enter)) {
                if last {
                    end = true;
                } else {
                    self.guide.go(step + 1);
                }
            }
            if quiet_link(ui, ui.at(foot, 0.0, foot.w - nw - 10.0, foot.y, 30.0), &tr("Never show these"), &tr("Pages no longer show what to do when you first open them. Settings brings it back.")) {
                self.ctx.settings.page_guides = false;
                end = true;
            }
            // How long until the next one.
            if !still && !last {
                let run = Rect::new(card.x + 14.0, card.bottom() - 4.0, card.w - 28.0, 2.0);
                let w = run.w * (at / long).clamp(0.0, 1.0);
                ui.canvas.fill_round_rect(ui.at(run, 0.0, w, run.y, 2.0), 1.0, t.series.with_alpha(0.7));
            }
        }
        // The pointer stays above the card, and inside the control when it has written there.
        if matches!(spot.act.how, Do::Type(_)) {
            hand.1 = hand.1.min(place.bottom());
        }
        if !still || press >= 1.0 {
            let squeeze = if press > 0.0 && press < 1.0 { 1.0 - 0.18 * (press * std::f32::consts::PI).sin() } else { 1.0 };
            pointer(ui.canvas, hand, 1.25 * squeeze, come);
        }
        ui.blocked = blocked;

        // ---- on it goes, or away ----
        let (mx, my) = ui.input.mouse;
        let elsewhere = ui.input.pressed && !card.contains(mx, my);
        let typing = !ui.input.text.is_empty() && self.guide.age > 0.3;
        if elsewhere || typing {
            // The person has taken over: what they work on now stays in front of them.
            self.guide_stop(ui, elsewhere && !typing && !main.contains(mx, my));
        } else if end {
            self.guide_stop(ui, true);
        } else if self.guide.freeze.is_none() && !still && at > long && !reading && self.guide.step == step {
            if last {
                // The last one stays long enough to be read twice, then goes by itself.
                if at > long + 4.0 {
                    self.guide_stop(ui, true);
                }
            } else {
                self.guide.go(step + 1);
            }
        }
        if self.guide.playing() && self.guide.freeze.is_none() && !still {
            if at < GLIDE + PRESS + HAPPEN || self.guide.age < 0.5 {
                ui.state.animating = true;
            } else {
                ui.wake_in(0.033);
            }
        }
    }
}

/// Everything but the lit place grows dark.
fn dim(c: &mut Canvas, all: Rect, lit: Rect, shade: Color) {
    let (x0, x1) = (lit.x.clamp(all.x, all.right()), lit.right().clamp(all.x, all.right()));
    let (y0, y1) = (lit.y.clamp(all.y, all.bottom()), lit.bottom().clamp(all.y, all.bottom()));
    for r in [Rect::new(all.x, all.y, all.w, y0 - all.y), Rect::new(all.x, y1, all.w, all.bottom() - y1), Rect::new(all.x, y0, x0 - all.x, y1 - y0), Rect::new(x1, y0, all.right() - x1, y1 - y0)] {
        if r.w > 0.0 && r.h > 0.0 {
            c.fill_rect(r, shade);
        }
    }
    // The light has round corners, like the line around it.
    let rad = 10.0f32.min(lit.w / 2.0).min(lit.h / 2.0);
    let mut y = 0.25;
    while y < rad {
        let cut = rad - (rad * rad - (rad - y) * (rad - y)).max(0.0).sqrt();
        for top in [y0 + y - 0.25, y1 - y - 0.25] {
            c.fill_rect(Rect::new(x0, top, cut, 0.5), shade);
            c.fill_rect(Rect::new(x1 - cut, top, cut, 0.5), shade);
        }
        y += 0.5;
    }
}

/// What the action does, drawn over the control. `done` runs 0..1 after the press.
fn act_out(ui: &mut Ui, t: &Theme, spot: &Spot, press: f32, done: f32, goal: (f32, f32), hand: &mut (f32, f32)) {
    let r = spot.rect;
    let mid = r.y + r.h / 2.0;
    // Rings run out from every press.
    if press > 0.0 && !matches!(spot.act.how, Do::Drop) {
        let k = (press * 0.4 + done * 1.6).min(1.0);
        ui.canvas.stroke_circle(goal.0, goal.1, 6.0 + 26.0 * k, 2.2, t.series.with_alpha(0.75 * (1.0 - k)));
        let k2 = (k * 1.25 - 0.25).max(0.0);
        ui.canvas.stroke_circle(goal.0, goal.1, 6.0 + 26.0 * k2, 1.6, t.series.with_alpha(0.5 * (1.0 - k2) * f32::from(k2 > 0.0)));
    }
    if done <= 0.0 && press <= 0.0 {
        return;
    }
    let go = ease(Ease::InOutCubic, (done * 1.25).min(1.0));
    let trail = |c: &mut Canvas, a: (f32, f32), b: (f32, f32)| {
        for i in 0..14 {
            let f = i as f32 / 13.0;
            c.fill_circle(lerp(a.0, b.0, f), lerp(a.1, b.1, f), 1.2 + 1.8 * f, t.series.with_alpha(0.10 + 0.45 * f));
        }
    };
    match spot.act.how {
        Do::Press => {
            // The control lights up as it is pressed, and lets go again.
            let glow = (press * (1.0 - done * 0.75)).max(0.0);
            ui.canvas.fill_round_rect(r, 8.0, t.series.with_alpha(0.22 * glow));
        }
        Do::Look => {
            ui.canvas.fill_round_rect(r, 8.0, t.series.with_alpha(0.07 * press));
            // The pointer goes slowly over it.
            let a = done * std::f32::consts::TAU;
            hand.0 += a.sin() * (r.w * 0.22).min(120.0);
            hand.1 += (1.0 - a.cos()) * 0.5 * (r.h * 0.12).min(30.0);
        }
        Do::Type(text) => {
            let text = tr(text);
            let n = text.chars().count();
            let shown: String = text.chars().take((n as f32 * (done * 1.3).min(1.0)).ceil() as usize).collect();
            let f = r.inset(1.5);
            ui.canvas.fill_round_rect(f, 6.0, t.surface);
            ui.canvas.stroke_round_rect(f, 6.0, 1.6, t.series);
            let line = Rect::new(f.x + 10.0, if r.h > 44.0 { f.y + 8.0 } else { mid - 10.0 }, f.w - 20.0, 20.0);
            ui.canvas.push_clip(f);
            ui.label(line, &shown, 13.0, Font::Regular, t.ink);
            let w = ui.text_width(&shown, 13.0, Font::Regular).min(line.w);
            let x = if ui.state.rtl { line.right() - w - 1.0 } else { line.x + w + 1.0 };
            ui.canvas.fill_rect(Rect::new(x, line.y + 2.0, 1.6, 16.0), t.series);
            ui.canvas.pop_clip();
            // The hand steps aside, so the words can be read.
            hand.1 += (r.h * 0.5 + 10.0).min(34.0) * (done * 4.0).min(1.0);
        }
        Do::Slide => {
            let to = if spot.at > 0.55 { 0.22 } else { 0.8 };
            let x = |k: f32| r.x + 8.0 + (r.w - 16.0) * k;
            let now = x(lerp(spot.at, to, go));
            let y = goal.1;
            ui.canvas.fill_round_rect(Rect::new(x(spot.at).min(now), y - 2.0, (now - x(spot.at)).abs(), 4.0), 2.0, t.series.with_alpha(0.55));
            ui.canvas.fill_circle(now, y, 11.0, t.series.with_alpha(0.20));
            ui.canvas.fill_circle(now, y, 7.5, t.series);
            hand.0 = now;
        }
        Do::Choose => {
            // A list opens under it and one line of it is taken.
            let open = ease(Ease::OutCubic, (done * 3.0).min(1.0));
            let below = r.bottom() + 4.0;
            let h = 104.0 * open;
            let m = Rect::new(r.x, below, r.w.clamp(120.0, 260.0), h);
            ui.canvas.fill_round_rect(m, 8.0, t.page.with_alpha(open));
            ui.canvas.stroke_round_rect(m, 8.0, 1.0, t.border);
            ui.canvas.push_clip(m);
            let pick = (((done - 0.3) * 4.0).max(0.0) as usize).min(1);
            for i in 0..3usize {
                let row = Rect::new(m.x + 6.0, m.y + 7.0 + i as f32 * 31.0, m.w - 12.0, 28.0);
                if done > 0.3 && i == pick {
                    ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(0.20));
                }
                let bar = Rect::new(row.x + 10.0, row.y + 10.0, row.w * [0.55, 0.72, 0.42][i], 8.0);
                ui.canvas.fill_round_rect(bar, 4.0, if done > 0.3 && i == pick { t.series.with_alpha(0.85) } else { t.muted.with_alpha(0.35) });
            }
            ui.canvas.pop_clip();
            let k = ease(Ease::InOutCubic, ((done - 0.15) * 2.4).clamp(0.0, 1.0));
            *hand = (lerp(goal.0, m.x + m.w * 0.5, k), lerp(goal.1, m.y + 52.0, k));
        }
        Do::Drag(dx, dy) => {
            let to = (goal.0 + (r.w * dx).clamp(-260.0, 260.0), goal.1 + (r.h * dy).clamp(-180.0, 180.0));
            let now = (lerp(goal.0, to.0, go), lerp(goal.1, to.1, go));
            trail(ui.canvas, goal, now);
            *hand = now;
        }
        Do::Carry(dx, dy) => {
            // A piece comes loose and travels with the hand; its old place stays marked.
            let to = (goal.0 + (r.w * dx).clamp(-280.0, 280.0), goal.1 + (r.h * dy).clamp(-200.0, 200.0));
            let now = (lerp(goal.0, to.0, go), lerp(goal.1, to.1, go));
            let (w, h) = (r.w.clamp(60.0, 130.0), r.h.clamp(24.0, 34.0));
            ui.canvas.stroke_round_rect(Rect::new(goal.0 - w / 2.0, goal.1 - h / 2.0, w, h), 7.0, 1.2, t.series.with_alpha(0.5));
            trail(ui.canvas, goal, now);
            let b = Rect::new(now.0 - w / 2.0, now.1 - h / 2.0, w, h);
            ui.canvas.fill_round_rect(Rect::new(b.x, b.y + 4.0, b.w, b.h), 7.0, Color::rgba(0, 0, 0, 0.22));
            ui.canvas.fill_round_rect(b, 7.0, t.series);
            for i in 0..3 {
                ui.canvas.fill_circle(b.x + 12.0 + i as f32 * 7.0, b.y + b.h / 2.0, 1.6, Color::rgba(255, 255, 255, 0.8));
            }
            *hand = (now.0 + 6.0, now.1 + 4.0);
        }
        Do::Drop => {
            // A file falls into the page.
            let k = ease(Ease::OutCubic, (press * 0.3 + done).min(1.0));
            let (x, y) = (goal.0 - 17.0, lerp(goal.1 - 150.0, goal.1 - 22.0, k));
            let f = Rect::new(x, y, 34.0, 44.0);
            ui.canvas.fill_round_rect(Rect::new(f.x, f.y + 4.0, f.w, f.h), 5.0, Color::rgba(0, 0, 0, 0.20));
            ui.canvas.fill_round_rect(f, 5.0, t.page);
            ui.canvas.stroke_round_rect(f, 5.0, 1.6, t.series);
            for i in 0..3 {
                ui.canvas.fill_round_rect(Rect::new(f.x + 7.0, f.y + 13.0 + i as f32 * 8.0, [20.0, 14.0, 17.0][i], 3.0), 1.5, t.series.with_alpha(0.7));
            }
            ui.canvas.stroke_round_rect(r, 10.0, 2.0, t.series.with_alpha(0.6 * k));
            *hand = (f.right() - 2.0, f.bottom() - 6.0);
        }
    }
}

/// The guide's own pointer: a white arrow with a dark edge, seen on every page.
pub(super) fn pointer(c: &mut Canvas, at: (f32, f32), size: f32, alpha: f32) {
    let shape = [(0.0, 0.0), (0.0, 16.2), (4.0, 12.6), (6.6, 18.4), (9.2, 17.2), (6.7, 11.6), (12.0, 11.2)];
    let p: Vec<(f32, f32)> = shape.iter().map(|(x, y)| (at.0 + x * size, at.1 + y * size)).collect();
    let fill = |c: &mut Canvas, d: (f32, f32), col: Color| {
        for (i, j, k) in [(0, 1, 2), (0, 2, 5), (0, 5, 6), (2, 3, 4), (2, 4, 5)] {
            c.fill_triangle([(p[i].0 + d.0, p[i].1 + d.1), (p[j].0 + d.0, p[j].1 + d.1), (p[k].0 + d.0, p[k].1 + d.1)], col);
        }
    };
    fill(c, (1.5, 3.0), Color::rgba(0, 0, 0, 0.28 * alpha));
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        c.line(a.0, a.1, b.0, b.1, 2.6, Color::rgba(17, 24, 39, alpha));
    }
    fill(c, (0.0, 0.0), Color::rgba(255, 255, 255, alpha));
}

/// Where the card goes: beside the place, and inside the page; over a large place, in its corner.
fn beside(spot: Rect, all: Rect, w: f32, h: f32, rtl: bool) -> (Rect, super::tour::Placement) {
    use super::tour::Placement;
    let (gap, edge) = (16.0, 12.0);
    let x = (spot.x + spot.w / 2.0 - w / 2.0).clamp(all.x + edge, (all.right() - w - edge).max(all.x + edge));
    let y = (spot.y + spot.h / 2.0 - h / 2.0).clamp(all.y + edge, (all.bottom() - h - edge).max(all.y + edge));
    // What happens below a control (a list opening, words typed) stays free when there is room.
    let right = (spot.right() + gap + w + edge <= all.right()).then(|| (Rect::new(spot.right() + gap, y, w, h), Placement::Right));
    let left = (spot.x - gap - w - edge >= all.x).then(|| (Rect::new(spot.x - gap - w, y, w, h), Placement::Left));
    let below = (spot.bottom() + gap + h + edge <= all.bottom()).then(|| (Rect::new(x, spot.bottom() + gap, w, h), Placement::Below));
    let above = (spot.y - gap - h - edge >= all.y).then(|| (Rect::new(x, spot.y - gap - h, w, h), Placement::Above));
    let (first, second) = if rtl { (left, right) } else { (right, left) };
    let tall = spot.h > 120.0;
    let order = if tall { [first, second, below, above] } else { [below, above, first, second] };
    order.into_iter().flatten().next().unwrap_or_else(|| {
        let cx = if rtl { all.x + 20.0 } else { all.right() - w - 20.0 };
        (Rect::new(cx.max(all.x + edge), (all.bottom() - h - 20.0).max(all.y + edge), w, h), Placement::InsideCorner)
    })
}

/// A quiet text button at the row's leading end.
fn quiet_link(ui: &mut Ui, r: Rect, label: &str, tip: &str) -> bool {
    let t = ui.theme.clone();
    let w = (ui.text_width(label, 12.0, Font::Medium) + 2.0).min(r.w);
    let b = ui.at(r, 0.0, w, r.y + 4.0, r.h - 8.0);
    let on = ui.hover(b);
    if on {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(b, tip.to_string());
    }
    ui.label(b, label, 12.0, Font::Medium, if on { t.ink } else { t.muted });
    ui.clicked(b) | ui.a11y_control(Role::Button, b, label, false)
}

/// "Show me" in a page's header row: play the page's guide. Returns the row without it.
pub fn chip(ui: &mut Ui, r: Rect, view: &str) -> Rect {
    if acts(view).is_empty() {
        return r;
    }
    let t = ui.theme.clone();
    let label = tr("Show me");
    let w = ui.text_width(&label, 12.0, Font::Medium) + 34.0;
    if r.w < w + 180.0 {
        return r;
    }
    let h = r.h.min(26.0);
    let b = ui.at(r, r.w - w, w, r.y + (r.h - h) / 2.0, h);
    let on = ui.hover(b);
    if on {
        ui.canvas.fill_round_rect(b, 6.0, t.series.with_alpha(0.14));
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(b, tr("See the most important things to do on this page, acted out"));
    }
    let col = if on { t.series_strong } else { t.muted };
    let i = ui.at(b, 10.0, 10.0, b.y + b.h / 2.0 - 5.0, 10.0);
    ui.canvas.fill_triangle([(i.x + 1.0, i.y + 0.5), (i.x + 8.5, i.y + 5.0), (i.x + 1.0, i.y + 9.5)], col);
    ui.label(ui.at(b, 24.0, b.w - 28.0, b.y, b.h), &label, 12.0, Font::Medium, col);
    if ui.clicked(b) | ui.a11y_control(Role::Button, b, &label, false) {
        request();
    }
    ui.at(r, 0.0, (r.w - w - 4.0).max(0.0), r.y, r.h)
}

#[cfg(test)]
mod tests;
