//! Arena: two models (the open one and the sessions loaded in Models) answer the same prompt
//! side by side, live; you vote without knowing which is which, and every vote updates Elo and
//! Bradley–Terry ratings with 95 % intervals (ROADMAP E20). Ratings are `pro::arena`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::View;
use crate::components::stagecraft;
use crate::lang::{mark, tr, trf};
use crate::pro::arena::{self, Answer, Vote};
use crate::util::{arr, f, s};
use crate::Ctx;

const TABS: [&str; 2] = [mark("Battle"), mark("Leaderboard")];
const TAB_IDS: [&str; 2] = ["battle", "leaderboard"];
const RESAMPLES: usize = 200;
/// The height of the row of votes at the foot of the stage.
const VOTES: f32 = 52.0;

/// Prompts to start from (the user's own are better).
const PROMPTS: [&str; 10] = [
    "Explain why the sky is blue to a ten-year-old in three sentences.",
    "Write a haiku about a lighthouse in winter.",
    "What is the difference between a list and a tuple in Python?",
    "Give three tips for writing a clear email to a busy manager.",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive?",
    "Summarise the plot of Romeo and Juliet in two sentences.",
    "Suggest a name for a bakery that only sells bread made with ancient grains.",
    "Why do we have leap years?",
    "Translate 'Where is the nearest train station?' into French and Spanish.",
    "Write a SQL query that returns the ten most recent orders with their customer names.",
];

struct Round {
    prompt: String,
    names: [String; 2],
    /// How many layers each has: drawn only after the vote, since it would give the model away.
    layers: [usize; 2],
    answers: [Arc<Mutex<Answer>>; 2],
    stop: Arc<AtomicBool>,
    voted: Option<String>,
}

pub struct Arena {
    prompt: String,
    max_tokens: f32,
    temperature: f32,
    round: Option<Round>,
    votes: Vec<Vote>,
    ratings: Json,
    tab: usize,
    loaded: bool,
    pending: bool,
    seed: u64,
    next_prompt: usize,
    table: crate::components::table::Table,
    /// A vote was just cast: the balance tips from the moment it is next drawn.
    fresh_vote: bool,
    tipped: f64,
}

/// One of the two as a body standing at (x, floor), `w` wide and `h` high: its layers as slabs
/// seen from above, one on the other. `life` (0 to 1) is how much they move: a wave runs up
/// through them while it writes. A corner without a model is an outline of points.
fn fighter(ui: &mut Ui, (x, floor, w, h): (f32, f32, f32, f32), layers: usize, colour: modeldive_ui::Color, there: bool, life: f32) {
    let t = ui.theme.clone();
    let time = ui.input.time as f32;
    let n = layers.max(1);
    let deep = w * 0.2;
    // The top slab ends a little under the letter.
    let room = h * 0.72 - deep;
    let pitch = room / n as f32;
    let thick = (pitch * 0.62).max(1.0);
    for k in 0..n {
        let wave = if ui.state.reduced_motion { 0.0 } else { (time * 3.2 - k as f32 * 5.0 / n as f32).sin() * life };
        // Broadest in the middle, like a chest over a stand.
        let u = (k as f32 + 0.5) / n as f32;
        let half = w * (0.33 + 0.17 * (u * std::f32::consts::PI).sin());
        let y = floor - deep / 2.0 - k as f32 * pitch - wave * pitch.min(6.0) * 0.4;
        let (l, r, near, far) = ((x - half, y), (x + half, y), (x, y + deep / 2.0), (x, y - deep / 2.0));
        if !there {
            for (a, b) in [(l, near), (near, r), (r, far), (far, l)] {
                for d in 0..8 {
                    let v = d as f32 / 8.0;
                    ui.canvas.fill_circle(a.0 + (b.0 - a.0) * v, a.1 + (b.1 - a.1) * v, 1.3, t.muted.with_alpha(0.55));
                }
            }
            continue;
        }
        let lit = 0.5 + 0.5 * wave.max(0.0);
        let side = colour.mix(t.ink, 0.22);
        for (a, b) in [(l, near), (near, r)] {
            let (a2, b2) = ((a.0, a.1 + thick), (b.0, b.1 + thick));
            ui.canvas.fill_triangle([a, b, b2], side);
            ui.canvas.fill_triangle([a, b2, a2], side);
        }
        let top = colour.mix(t.surface, 0.42 * (1.0 - lit) + 0.1);
        ui.canvas.fill_triangle([l, near, r], top);
        ui.canvas.fill_triangle([l, r, far], top);
    }
    if there && life > 0.0 && !ui.state.reduced_motion {
        ui.state.animating = true;
    }
}

impl Default for Arena {
    fn default() -> Self {
        Arena { prompt: String::new(), max_tokens: 192.0, temperature: 0.7, round: None, votes: Vec::new(), ratings: Json::Null, tab: 0, loaded: false, pending: false, seed: 0x5EED, next_prompt: 0, table: Default::default(), fresh_vote: false, tipped: 0.0 }
    }
}

impl Arena {
    fn load(&mut self) {
        if !self.loaded {
            self.loaded = true;
            self.votes = arena::load_votes(None);
            self.ratings = arena::ratings(&self.votes, RESAMPLES);
        }
    }

    fn battle(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let all = super::eval::contenders(ctx);
        let names: Vec<String> = all.iter().map(|(_, c)| c.name.clone()).collect();
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let (i, j) = arena::next_pair(&names, &self.votes, self.seed).ok_or_else(|| tr("The arena needs two models: load another one in Models."))?;
        if self.prompt.trim().is_empty() {
            self.prompt = PROMPTS[self.next_prompt % PROMPTS.len()].to_string();
            self.next_prompt += 1;
        }
        if let Some(r) = &self.round {
            r.stop.store(true, Ordering::SeqCst);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let answers = [Arc::new(Mutex::new(Answer::default())), Arc::new(Mutex::new(Answer::default()))];
        for (k, m) in [i, j].iter().enumerate() {
            arena::answer(all[*m].1.engine.clone(), self.prompt.clone(), self.max_tokens as usize, self.temperature, self.seed ^ k as u64, answers[k].clone(), stop.clone());
        }
        self.round = Some(Round { prompt: self.prompt.clone(), names: [names[i].clone(), names[j].clone()], layers: [i, j].map(|m| all[m].1.engine.model.layers()), answers, stop, voted: None });
        self.tab = 0;
        Ok("both models are answering".into())
    }

    fn vote(&mut self, winner: &str) -> Result<String, String> {
        let r = self.round.as_mut().ok_or("no battle to vote on")?;
        if r.voted.is_some() {
            return Err("already voted".into());
        }
        if !matches!(winner, "a" | "b" | "tie" | "bad") {
            return Err("winner must be a, b, tie or bad".into());
        }
        r.stop.store(true, Ordering::SeqCst);
        let v = Vote { a: r.names[0].clone(), b: r.names[1].clone(), winner: winner.into(), prompt: r.prompt.chars().take(500).collect(), when: crate::bench::now_string() };
        arena::add_vote(&v);
        r.voted = Some(winner.into());
        self.votes.push(v);
        self.ratings = arena::ratings(&self.votes, RESAMPLES);
        self.fresh_vote = true;
        Ok(format!("voted {winner}: A was {}, B was {}", r.names[0], r.names[1]))
    }

    /// The duel: the two hidden models face each other across the stage, each under its mark,
    /// their answers written beneath them as they come, and between them a balance that tips to
    /// the side the vote went. `there` says which of the two corners has a model at all.
    fn duel(&mut self, ui: &mut Ui, r: Rect, there: [bool; 2]) {
        let t = ui.theme.clone();
        let now = ui.input.time;
        stagecraft::ground(ui, r);
        let voted = self.round.as_ref().and_then(|x| x.voted.clone());
        if std::mem::take(&mut self.fresh_vote) {
            self.tipped = now;
        }
        let answers: Vec<Answer> = self.round.as_ref().map(|x| x.answers.iter().map(|a| a.lock().map(|a| a.clone()).unwrap_or_default()).collect()).unwrap_or_default();
        let writing = answers.iter().any(|a| !a.done && a.error.is_empty());
        let k = if now > 0.0 { ((now - self.tipped) / 0.7).clamp(0.0, 1.0) as f32 } else { 1.0 };
        if writing || (voted.is_some() && k < 1.0) {
            ui.state.animating = true;
        }
        let cols = r.columns(2, 0.0);
        // Model A stays on the reading start side in right-to-left layouts too.
        let halves = if ui.state.rtl { [cols[1], cols[0]] } else { [cols[0], cols[1]] };
        // Before a round the two are the whole picture; in one they stand over their answers.
        let idle = self.round.is_none();
        let tall = if idle { (r.h * 0.6).min(r.h - 184.0).clamp(44.0, 430.0) } else { (r.h * 0.24).clamp(44.0, 150.0) };
        let wide = (tall * 0.95).min(r.w * 0.24);
        let floor = if idle { r.y + (r.h - 100.0) * 0.5 + tall * 0.5 } else { r.y + 14.0 + tall };
        let ease = 1.0 - (1.0 - k) * (1.0 - k);
        let lean = match voted.as_deref() {
            Some("a") => -1.0,
            Some("b") => 1.0,
            _ => 0.0,
        } * if ui.state.rtl { -1.0 } else { 1.0 };
        // The balance between them, as tall as they are: it sways while they write and tips to
        // the side the vote went.
        let cx = r.x + r.w / 2.0;
        // Beam and bowl end before the bodies begin.
        let beam = ((r.w * 0.25 - wide * 0.5 - 18.0) / 1.36).min(tall * 0.8).max(20.0);
        let angle = lean * 0.3 * ease + if writing { (now as f32 * 2.2).sin() * 0.07 } else { 0.0 };
        let (dx, dy) = (angle.cos() * beam, angle.sin() * beam);
        // Tipped over, the high end still stays on the stage.
        let pivot = (floor - tall * 0.86).max(r.y + 12.0 + 0.3 * beam);
        let thick = (tall * 0.03).clamp(2.4, 8.0);
        let metal = t.ink2.mix(t.surface, 0.25);
        ui.canvas.fill_round_rect(Rect::new(cx - thick / 2.0, pivot, thick, floor - pivot), thick / 2.0, metal);
        ui.canvas.fill_round_rect(Rect::new(cx - beam * 0.38, floor - thick, beam * 0.76, thick * 1.4), thick * 0.7, metal);
        ui.canvas.line(cx - dx, pivot - dy, cx + dx, pivot + dy, thick, metal);
        ui.canvas.fill_circle(cx, pivot, thick * 1.5, t.ink2);
        for side in [-1.0f32, 1.0] {
            let c = if (side < 0.0) != ui.state.rtl { t.palette[0] } else { t.palette[2] };
            let (px, py) = (cx + side * dx, pivot + side * dy);
            let (pan, drop) = ((beam * 0.36).max(12.0), tall * 0.34);
            ui.canvas.line(px, py, px - pan, py + drop, 1.4, metal);
            ui.canvas.line(px, py, px + pan, py + drop, 1.4, metal);
            // A shallow bowl.
            let bowl: Vec<(f32, f32)> = (0..=14).map(|q| { let u = q as f32 / 14.0 * std::f32::consts::PI; (px - u.cos() * pan, py + drop + u.sin() * pan * 0.42) }).collect();
            for w in bowl.windows(2) {
                ui.canvas.fill_triangle([w[0], w[1], (px, py + drop)], c.with_alpha(0.85));
            }
            ui.canvas.line(px - pan - 2.0, py + drop, px + pan + 2.0, py + drop, thick * 0.7, c);
        }
        for (i, half) in halves.iter().enumerate() {
            let colour = if i == 0 { t.palette[0] } else { t.palette[2] };
            let a = answers.get(i);
            let inner = half.pad(18.0, 0.0, 18.0, 0.0);
            let mx = half.x + half.w / 2.0;
            let won = matches!((voted.as_deref(), i), (Some("a"), 0) | (Some("b"), 1));
            let lost = voted.is_some() && !won && lean != 0.0;
            let busy = a.is_some_and(|a| !a.done && a.error.is_empty());
            // Until the vote both have the same body; after it each has as many layers as it has.
            let layers = match (&self.round, &voted) {
                (Some(round), Some(_)) => round.layers[i].clamp(1, 48),
                _ => 8,
            };
            let lift = if won { 6.0 * ease } else { 0.0 };
            fighter(ui, (mx, floor - lift, wide, tall), layers, if lost { colour.mix(t.surface, 0.5 * ease) } else { colour }, there[i], if busy { 1.0 } else if idle && there[i] { 0.35 } else { 0.0 });
            let badge = (tall * 0.13).clamp(11.0, 30.0);
            let top = floor - lift - tall + badge;
            ui.canvas.fill_circle(mx, top, badge + 3.0, t.surface);
            ui.canvas.fill_circle(mx, top, badge, if there[i] { colour } else { t.inset });
            if won {
                ui.canvas.stroke_circle(mx, top, badge + 5.0 + 6.0 * (1.0 - ease), 2.4, t.good.with_alpha(0.4 + 0.6 * ease));
            }
            ui.label_center(Rect::new(mx - badge, top - badge, badge * 2.0, badge * 2.0), if i == 0 { "A" } else { "B" }, badge * 1.05, Font::Bold, if there[i] { t.page } else { t.muted });
            let letter = if i == 0 { tr("Model A") } else { tr("Model B") };
            let name = match (&self.round, &voted) {
                (Some(round), Some(_)) => format!("{}{}", if won { "★ " } else { "" }, round.names[i]),
                _ => letter,
            };
            let ny = floor + if idle { 22.0 } else { 6.0 };
            ui.label_center(Rect::new(inner.x, ny, inner.w, 20.0), &name, if idle { 16.0 } else { 13.0 }, Font::Bold, if won { t.good } else { t.ink });
            let Some(a) = a else { continue };
            let speed = if a.seconds > 0.0 { a.tokens as f64 / a.seconds } else { 0.0 };
            let status = if !a.error.is_empty() { a.error.clone() } else if a.done { trf("{} tokens · {} tok/s", &[&a.tokens, &format!("{speed:.1}")]) } else { trf("writing… {} tokens", &[&a.tokens]) };
            // The votes stand at the foot of the stage, under the answers.
            let foot = r.bottom() - VOTES;
            let body = Rect::new(inner.x, ny + 30.0, inner.w, (foot - ny - 30.0 - 28.0).max(18.0));
            ui.canvas.fill_round_rect(Rect::new(body.x - 8.0, body.y - 6.0, body.w + 16.0, body.h + 10.0), 10.0, t.surface.mix(colour, if t.dark { 0.12 } else { 0.06 }));
            let text = if a.text.is_empty() && !a.done { "…".to_string() } else { super::depth_parts::own(ui, &a.text) };
            ui.scroll(modeldive_ui::id2("arena-answer", i), body, |ui, area| ui.paragraph(Rect::new(area.x, area.y, area.w - 8.0, area.h), &text, 13.5, Font::Regular, t.ink));
            ui.label_center(Rect::new(inner.x, foot - 20.0, inner.w, 16.0), &status, 11.0, Font::Regular, if a.error.is_empty() { t.muted } else { t.critical });
        }
    }

    fn leaderboard(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let board = arr(&self.ratings, "board").to_vec();
        if board.is_empty() {
            // Three steps with nobody on them yet.
            stagecraft::ground(ui, r);
            let floor = r.bottom() - 116.0;
            let high = (floor - r.y - 60.0).max(60.0);
            let w = (r.w * 0.2).min(190.0);
            for (k, (place, up)) in [(2, 0.52), (1, 0.8), (3, 0.34)].into_iter().enumerate() {
                let x = r.x + r.w / 2.0 + (k as f32 - 1.5) * (w + 6.0);
                let step = Rect::new(x, floor - high * up, w, high * up);
                ui.canvas.fill_round_rect(step, 10.0, t.palette[[2, 0, 1][k]].with_alpha(0.22));
                ui.canvas.fill_round_rect(Rect::new(step.x, step.y, step.w, 8.0), 4.0, t.palette[[2, 0, 1][k]].with_alpha(0.7));
                ui.label_center(Rect::new(x, step.y + 14.0, w, 40.0), &crate::lang::digits(&place.to_string()), 26.0, Font::Bold, t.ink2);
                for d in 0..18 {
                    let an = d as f32 / 18.0 * std::f32::consts::TAU;
                    ui.canvas.fill_circle(x + w / 2.0 + an.cos() * 20.0, step.y - 28.0 + an.sin() * 20.0, 1.6, t.muted);
                }
            }
            stagecraft::caption(ui, r, &tr("No votes yet"), &tr("Vote on a few battles; each vote updates the ratings."), 60.0);
            let label = tr("Battle");
            let bw = ui.button_width(&label).max(160.0);
            if ui.button(Rect::new(r.x + (r.w - bw) / 2.0, r.bottom() - 50.0, bw, 34.0), &label, ButtonKind::Primary) {
                self.tab = 0;
            }
            return;
        }
        let (top, bottom) = r.take_top((r.h - 230.0).max(200.0));
        let top = top.pad(0.0, 0.0, 0.0, 10.0);
        stagecraft::ground(ui, top);
        // While a model has only won or only lost, its distance has no end: Elo stands in, bare.
        let settled = self.ratings.get("settled").and_then(Json::as_bool).unwrap_or(false);
        let key = if settled { "bt" } else { "elo" };
        let (low, high_end) = if settled { ("bt_lo", "bt_hi") } else { ("elo", "elo") };
        // The first three on their steps, then every rating on one line.
        let podium = if top.w >= 640.0 { ui.at(top, 0.0, (top.w * 0.4).min(440.0), top.y, top.h) } else { Rect::new(top.x, top.y, 0.0, top.h) };
        if podium.w > 0.0 {
            let floor = podium.bottom() - 36.0;
            let high = (floor - podium.y - 64.0).max(40.0);
            let w = ((podium.w - 40.0) / 3.0).min(130.0);
            let grown = super::depth_parts::grow(ui, id("arena-podium"), f(&self.ratings, "votes") as u64, 0.9);
            for (slot, k) in [(0usize, 1usize), (1, 0), (2, 2)] {
                let Some(b) = board.get(k) else { continue };
                let up = [0.8, 0.52, 0.34][k] * high * grown;
                let step = ui.at(podium, (podium.w - 3.0 * w - 12.0) / 2.0 + slot as f32 * (w + 6.0), w, floor - up, up);
                let c = t.palette[k];
                ui.canvas.fill_round_rect(step, 10.0, c.with_alpha(0.2));
                ui.canvas.fill_round_rect(Rect::new(step.x, step.y, step.w, 8.0f32.min(up)), 4.0, c);
                let mid = step.x + w / 2.0;
                ui.canvas.fill_circle(mid, step.y - 26.0, 20.0, c);
                ui.label_center(Rect::new(mid - 20.0, step.y - 46.0, 40.0, 40.0), &crate::lang::digits(&(k + 1).to_string()), 19.0, Font::Bold, t.page);
                if up > 46.0 {
                    ui.label_center(Rect::new(step.x, step.y + 14.0, w, 26.0), &format!("{:.0}", f(b, key)), 18.0, Font::Bold, t.ink);
                }
                let name = Rect::new(step.x - 2.0, floor + 8.0, w + 4.0, 18.0);
                ui.label_center(name, s(b, "model"), 12.0, Font::Medium, t.ink);
                ui.tooltip(name, s(b, "model").to_string());
            }
        }
        let inner = ui.at(top, podium.w, top.w - podium.w, top.y, top.h).inset(14.0);
        let said = if settled {
            trf("Bradley–Terry rating with 95% interval · {} votes, {} ties, {} resamples", &[&f(&self.ratings, "votes"), &f(&self.ratings, "ties"), &RESAMPLES])
        } else {
            trf("Elo for now · {} votes. Bradley–Terry needs wins and losses on every side.", &[&f(&self.ratings, "votes")])
        };
        let head = Rect::new(inner.x, inner.y, inner.w, 18.0);
        ui.label(head, &said, 12.0, Font::Bold, t.ink);
        ui.tooltip(head, said);
        let lo = board.iter().map(|b| f(b, low)).fold(f64::MAX, f64::min).min(990.0);
        let hi = board.iter().map(|b| f(b, high_end)).fold(f64::MIN, f64::max).max(1010.0);
        let lw = 6.0;
        let pw = inner.w - 40.0;
        // Few votes give very wide intervals: keep the axis near the ratings and clip the bars.
        let (bmin, bmax) = board.iter().map(|b| f(b, key)).fold((f64::MAX, f64::MIN), |(a, c), v| (a.min(v), c.max(v)));
        let (lo, hi) = (lo.max(bmin - 400.0), hi.min(bmax + 400.0));
        let x_of = |v: f64| lw + 10.0 + pw * ((v.clamp(lo, hi) - lo) / (hi - lo).max(1e-9)) as f32;
        let y0 = inner.y + 30.0;
        // The rows share the height there is, so a short board is not a thin strip.
        let pitch = ((inner.bottom() - y0 - 22.0) / board.len().max(1) as f32).clamp(44.0, 110.0);
        let rows_fit = ((inner.bottom() - y0 - 22.0) / pitch).max(1.0) as usize;
        for (k, b) in board.iter().enumerate().take(rows_fit) {
            let y = y0 + k as f32 * pitch + (pitch - 44.0) / 2.0 + 18.0;
            let rr = Rect::new(inner.x, y, inner.w, 24.0);
            ui.label(ui.at(rr, 0.0, inner.w - 196.0, y - 18.0, 18.0), &format!("{}. {}", k + 1, s(b, "model")), 12.0, Font::Medium, t.ink);
            let (a0, a1, m) = (ui.at(rr, x_of(f(b, low)), 1.0, y, 1.0).x, ui.at(rr, x_of(f(b, high_end)), 1.0, y, 1.0).x, ui.at(rr, x_of(f(b, key)), 1.0, y, 1.0).x);
if settled {
                ui.canvas.fill_round_rect(Rect::new(a0.min(a1), y + 9.0, (a1 - a0).abs().max(2.0), 6.0), 3.0, t.palette[k % 8].with_alpha(0.3));
            }
            ui.canvas.fill_circle(m, y + 12.0, if pitch > 40.0 { 8.0 } else { 5.0 }, t.palette[k % 8]);
            if k == 0 {
                ui.canvas.stroke_circle(m, y + 12.0, if pitch > 40.0 { 13.0 } else { 9.0 }, 1.8, t.palette[0].with_alpha(0.6));
            }
            ui.label_right(ui.at(rr, inner.w - 192.0, 192.0, y - 18.0, 18.0), &if settled { format!("{:.0} ({:.0}–{:.0}) · Elo {:.0}", f(b, "bt"), f(b, "bt_lo"), f(b, "bt_hi"), f(b, "elo")) } else { format!("Elo {:.0}", f(b, "elo")) }, 11.0, Font::Mono, t.ink2);
        }
        // Axis ticks.
        for v in charts::ticks(lo as f32, hi as f32, 5) {
            let x = ui.at(inner, x_of(v as f64), 1.0, inner.y, 1.0).x;
            ui.canvas.line(x, y0 - 4.0, x, y0 + rows_fit.min(board.len()) as f32 * pitch, 1.0, t.grid);
            ui.label_center(Rect::new(x - 24.0, y0 + rows_fit.min(board.len()) as f32 * pitch + 4.0, 48.0, 14.0), &format!("{v:.0}"), 10.5, Font::Mono, t.muted);
        }
        // Who beats whom, and the table.
        let (left, right) = bottom.take_left((bottom.w * 0.42).max(200.0));
        let left = left.pad(0.0, 0.0, 10.0, 0.0);
        let order: Vec<String> = arr(&self.ratings, "order").iter().filter_map(|o| o.as_str().map(String::from)).collect();
        let m = order.len();
        let vals: Vec<f32> = arr(&self.ratings, "win_rate").iter().flat_map(|row| row.as_array().unwrap_or(&[]).iter().map(|v| v.as_f64().map(|x| x as f32 * 2.0 - 1.0).unwrap_or(0.0)).collect::<Vec<_>>()).collect();
        let pane = ui.panel(left, &tr("Win rate, row against column"));
        if vals.len() == m * m && m > 0 {
            charts::heatmap(ui, pane, &vals, m, m, true, &|i, j, v| format!("{} vs {}: {:.0}%", order[i], order[j], (v + 1.0) * 50.0));
        }
        ui.card(right);
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Model"), 0.34), Column::new(mark("Rating"), 0.16), Column::new(mark("Elo"), 0.14), Column::new(mark("Games"), 0.12), Column::new(mark("Win rate"), 0.24)];
        let cell = |k: usize, c: usize| {
            let b = &board[k];
            match c {
                0 => Value::Text(s(b, "model").to_string()),
                1 => Value::Num(f(b, "bt"), if settled { format!("{:.0}", f(b, "bt")) } else { "–".into() }),
                2 => Value::Num(f(b, "elo"), format!("{:.0}", f(b, "elo"))),
                3 => Value::Num(f(b, "games"), format!("{}", f(b, "games"))),
                _ => Value::Num(f(b, "win_rate"), format!("{:.1}%", f(b, "win_rate") * 100.0)),
            }
        };
        self.table.draw(ui, ctx, "arena-board", right.inset(6.0), &cols, board.len(), 28.0, &cell, None);
    }
}

impl View for Arena {
    fn name(&self) -> &'static str {
        mark("Arena")
    }
    fn group(&self) -> &'static str {
        mark("Compare")
    }
    fn hint(&self) -> &'static str {
        mark("Two models answer the same prompt side by side; vote blind and watch Elo and Bradley–Terry ratings form")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.pending || self.round.as_ref().is_some_and(|r| r.answers.iter().any(|a| a.lock().map(|a| !a.done).unwrap_or(false)))
    }
    fn reset(&mut self) {
        if let Some(r) = self.round.take() {
            r.stop.store(true, Ordering::SeqCst);
        }
        self.pending = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let settled = self.ratings.get("settled").and_then(Json::as_bool).unwrap_or(false);
        let board: Vec<String> = arr(&self.ratings, "board")
            .iter()
            .map(|b| {
                let bt = if settled { format!("BT {:.0} [{:.0}, {:.0}]", f(b, "bt"), f(b, "bt_lo"), f(b, "bt_hi")) } else { "BT not settled (a model has only won or only lost)".into() };
                format!("{} {bt} Elo {:.0} ({} games)", s(b, "model"), f(b, "elo"), f(b, "games"))
            })
            .collect();
        let round = match &self.round {
            Some(r) if r.voted.is_some() => format!("Last battle on \"{}\": A = {}, B = {}, vote {}.", r.prompt, r.names[0], r.names[1], r.voted.clone().unwrap_or_default()),
            Some(r) => format!("A blind battle is on: \"{}\" (names hidden until the vote).", r.prompt),
            None => "No battle yet.".into(),
        };
        format!("Arena: {} votes. {} Leaderboard: {}.", self.votes.len(), round, board.join("; "))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "battle {prompt, a {text, tokens, done}, b {…}, voted, names [a, b] once voted}, votes, ratings {votes, ties, board [{model, bt, bt_lo, bt_hi, elo, elo_lo, elo_hi, games, wins, win_rate}], order, win_rate [[…]]}.");
        vec![
            A::new("battle", mark("Start a battle"), "Two of the available models (the open one and loaded sessions; the pair with the fewest votes between them) answer the prompt at once; their names stay hidden until a vote.").str("prompt", "The prompt (default: the one in the view, or a built-in one).").int("max_tokens", "Most tokens per answer (default 192).").num("temperature", "Sampling temperature (default 0.7; 0 = greedy).").long().returns("data", data.clone()),
            A::new("vote", mark("Vote"), "Vote on the current battle: a, b, tie, or bad (both bad). Reveals the names and updates the ratings.").choice("winner", "The verdict.", &["a", "b", "tie", "bad"]).req().returns("data", data.clone()),
            A::new("tab", mark("Choose a tab"), "Show the battle or the leaderboard.").choice("tab", "Which tab.", &TAB_IDS).req().returns("data", data.clone()),
            A::new("read", mark("Read the arena"), "The current battle and the ratings, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.load();
        match action {
            "battle" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.prompt = p.to_string();
                }
                if let Some(n) = args.get("max_tokens").and_then(Json::as_i64) {
                    self.max_tokens = n.clamp(1, 2048) as f32;
                }
                if let Some(x) = args.get("temperature").and_then(Json::as_f64) {
                    self.temperature = x.clamp(0.0, 2.0) as f32;
                }
                Some(self.battle(ctx).unwrap_or_else(|e| e))
            }
            "vote" => Some(self.vote(args.get("winner").and_then(Json::as_str)?).unwrap_or_else(|e| e)),
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                Some(format!("showing {}", TAB_IDS[self.tab]))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = obj! { "votes" => self.votes.len(), "ratings" => self.ratings.clone(), "tab" => TAB_IDS[self.tab] };
        if let Some(r) = &self.round {
            let side = |k: usize| {
                let a = r.answers[k].lock().map(|a| a.clone()).unwrap_or_default();
                obj! { "text" => a.text, "tokens" => a.tokens, "done" => a.done, "seconds" => a.seconds, "error" => a.error }
            };
            let mut b = obj! { "prompt" => r.prompt.clone(), "a" => side(0), "b" => side(1), "voted" => r.voted.clone().map(Json::from).unwrap_or(Json::Null) };
            if r.voted.is_some() {
                b.insert("names", vec![r.names[0].clone(), r.names[1].clone()]);
            }
            j.insert("battle", b);
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.load();
        if let Ok(tab) = std::env::var("MODELDIVE_ARENA_TAB") {
            if !self.pending && self.round.is_none() {
                self.tab = TAB_IDS.iter().position(|x| *x == tab).unwrap_or(0);
            }
        }
        if std::env::var("MODELDIVE_ARENA_PROMPT").is_ok() && self.round.is_none() && !self.pending {
            self.prompt = std::env::var("MODELDIVE_ARENA_PROMPT").unwrap_or_default();
            self.pending = true;
        }
        let r = super::header(ui, r, &tr("Arena"), &tr("Two models answer the same prompt at once. Vote for the better answer before you know which is which; every vote updates the ratings."));
        let all = super::eval::contenders(ctx);
        let loading = ctx.model.as_ref().is_some_and(|m| m.engine.as_ref().is_some_and(|j| j.result.is_none())) || ctx.sessions.list.iter().any(|s| matches!(s.status(), crate::sessions::Status::Loading | crate::sessions::Status::Queued));
        if self.pending && !loading {
            self.pending = false;
            if let Err(e) = self.battle(ctx) {
                ctx.notice = Some((e, 0.0));
            }
        }
        let (tabs_r, rest) = r.take_top(40.0);
        if let Some(k) = super::segmented(ui, ui.at(tabs_r, 0.0, 260.0, tabs_r.y, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        ui.label(ui.at(tabs_r, 280.0, tabs_r.w - 280.0, tabs_r.y + 6.0, 18.0), &trf("Models ready: {} · votes so far: {}", &[&all.len(), &self.votes.len()]), 11.5, Font::Regular, t.ink2);
        if self.tab == 1 {
            return self.leaderboard(ui, ctx, rest);
        }
        if all.len() < 2 && self.round.is_none() {
            let demo = crate::demo_model::ensure().ok().filter(|d| ctx.model.as_ref().is_none_or(|m| m.path != *d));
            let body = tr("Each battle picks the pair with the fewest votes between them and hides their names until you vote. Any two text models will do: your own model against an earlier checkpoint, or two sizes of one family.");
            // The stage is set even when a corner is empty: the picture says what is missing.
            let stage = rest;
            let foot = Rect::new(rest.x, rest.bottom() - 58.0, rest.w, 52.0);
            self.duel(ui, stage, [!all.is_empty(), false]);
            let centred = |ui: &mut Ui, label: &str| { let w = ui.button_width(label).max(180.0).min(foot.w); ui.button(Rect::new(foot.x + (foot.w - w) / 2.0, foot.y + 10.0, w, 34.0), label, ButtonKind::Primary) };
            match demo {
                Some(dir) if !all.is_empty() => {
                    let loading_two = ctx.sessions.list.iter().any(|s| s.path == dir);
                    if loading_two {
                        stagecraft::caption(ui, stage, &tr("Loading the second model"), "", 60.0);
                        ui.wake_in(0.2);
                    } else {
                        stagecraft::caption(ui, stage, &tr("The arena needs a second model"), &body, 60.0);
                        if centred(ui, &tr("Battle the small demo model")) {
                            if let Err(e) = ctx.sessions.add(&dir) {
                                ctx.notify(modeldive_ui::NoticeKind::Warning, e);
                            }
                        }
                    }
                }
                _ => {
                    stagecraft::caption(ui, stage, &tr("The arena needs two models"), &body, 60.0);
                    if centred(ui, &tr("Open Models")) {
                        ctx.open_in("Models", crate::workspace::Target::new());
                    }
                }
            }
            return;
        }
        // The prompt bar.
        let (bar, rest) = rest.take_top(46.0);
        let bw = 120.0;
        ui.text_field(id("arena-prompt"), ui.at(bar, 0.0, bar.w - 2.0 * bw - 20.0, bar.y + 4.0, 32.0), &mut self.prompt, &tr("A prompt for both models"));
        if ui.button(ui.at(bar, bar.w - 2.0 * bw - 10.0, bw, bar.y + 4.0, 32.0), &tr("Next prompt"), ButtonKind::Normal) {
            self.prompt = PROMPTS[self.next_prompt % PROMPTS.len()].to_string();
            self.next_prompt += 1;
        }
        if ui.button(ui.at(bar, bar.w - bw, bw, bar.y + 4.0, 32.0), &tr("Ask both"), ButtonKind::Primary) {
            if let Err(e) = self.battle(ctx) {
                ctx.notice = Some((e, 0.0));
            }
        }
        let sides = rest.pad(0.0, 4.0, 0.0, 0.0);
        let votes_r = Rect::new(sides.x, sides.bottom() - VOTES, sides.w, VOTES);
        self.duel(ui, sides, [true, true]);
        if self.round.is_none() {
            stagecraft::caption(ui, sides, &tr("Ask both models"), &tr("Write a prompt (or take the next built-in one) and press Ask both. The answers appear side by side as they are written."), 16.0);
            return;
        }
        let voted = self.round.as_ref().and_then(|r| r.voted.clone());
        let buttons = [("a", tr("A is better")), ("tie", tr("Tie")), ("bad", tr("Both are bad")), ("b", tr("B is better"))];
        let w = ((votes_r.w - 30.0) / 4.0).min(200.0);
        let x0 = (votes_r.w - (w * 4.0 + 30.0)) / 2.0;
        for (k, (code, label)) in buttons.iter().enumerate() {
            let kind = if voted.as_deref() == Some(*code) { ButtonKind::Primary } else { ButtonKind::Normal };
            if ui.button_enabled(ui.at(votes_r, x0 + k as f32 * (w + 10.0), w, votes_r.y + 8.0, 34.0), label, kind, voted.is_none()) {
                if let Err(e) = self.vote(code) {
                    ctx.notice = Some((e, 0.0));
                }
            }
        }
    }
}
