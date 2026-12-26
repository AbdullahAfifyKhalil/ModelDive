//! Arena: two models (the open one and the sessions loaded in Models) answer the same prompt
//! side by side, live; you vote without knowing which is which, and every vote updates Elo and
//! Bradley–Terry ratings with 95 % intervals (ROADMAP E20). Ratings are `pro::arena`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, View};
use crate::lang::{mark, tr, trf};
use crate::pro::arena::{self, Answer, Vote};
use crate::util::{arr, f, s};
use crate::Ctx;

const TABS: [&str; 2] = [mark("Battle"), mark("Leaderboard")];
const TAB_IDS: [&str; 2] = ["battle", "leaderboard"];
const RESAMPLES: usize = 200;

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
}

impl Default for Arena {
    fn default() -> Self {
        Arena { prompt: String::new(), max_tokens: 192.0, temperature: 0.7, round: None, votes: Vec::new(), ratings: Json::Null, tab: 0, loaded: false, pending: false, seed: 0x5EED, next_prompt: 0, table: Default::default() }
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
        self.round = Some(Round { prompt: self.prompt.clone(), names: [names[i].clone(), names[j].clone()], answers, stop, voted: None });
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
        Ok(format!("voted {winner}: A was {}, B was {}", r.names[0], r.names[1]))
    }

    fn side(&self, ui: &mut Ui, r: Rect, k: usize) {
        let t = ui.theme.clone();
        ui.card(r);
        let Some(round) = &self.round else { return };
        let a = round.answers[k].lock().map(|a| a.clone()).unwrap_or_default();
        let inner = r.inset(16.0);
        let letter = if k == 0 { tr("Model A") } else { tr("Model B") };
        let colour = if k == 0 { t.palette[0] } else { t.palette[2] };
        ui.canvas.fill_round_rect(ui.at(inner, 0.0, 4.0, inner.y, 22.0), 2.0, colour);
        ui.label(ui.at(inner, 12.0, 160.0, inner.y + 1.0, 20.0), &letter, 14.0, Font::Bold, t.ink);
        if let Some(w) = &round.voted {
            let name = &round.names[k];
            let won = (w == "a" && k == 0) || (w == "b" && k == 1);
            ui.label(ui.at(inner, 130.0, inner.w - 130.0, inner.y + 2.0, 18.0), &format!("{}{name}", if won { "★ " } else { "" }), 12.0, Font::Medium, if won { t.good } else { t.ink2 });
        }
        let speed = if a.seconds > 0.0 { a.tokens as f64 / a.seconds } else { 0.0 };
        let status = if !a.error.is_empty() { a.error.clone() } else if a.done { trf("{} tokens · {} tok/s", &[&a.tokens, &format!("{speed:.1}")]) } else { trf("writing… {} tokens", &[&a.tokens]) };
        let body = Rect::new(inner.x, inner.y + 32.0, inner.w, inner.h - 56.0);
        ui.paragraph(body, if a.text.is_empty() && !a.done { "…" } else { &a.text }, 13.0, Font::Regular, t.ink);
        ui.label(Rect::new(inner.x, inner.bottom() - 16.0, inner.w, 16.0), &status, 11.0, Font::Regular, if a.error.is_empty() { t.muted } else { t.critical });
    }

    fn leaderboard(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let board = arr(&self.ratings, "board").to_vec();
        if board.is_empty() {
            return empty(ui, r, &tr("No votes yet"), &tr("Vote on a few battles; each vote updates the ratings."));
        }
        let (top, bottom) = r.take_top((r.h * 0.55).max(200.0));
        let top = top.pad(0.0, 0.0, 0.0, 10.0);
        ui.card(top);
        let inner = top.inset(14.0);
        ui.label(Rect::new(inner.x, inner.y, inner.w, 18.0), &trf("Bradley–Terry rating with 95% interval · {} votes, {} ties, {} resamples", &[&f(&self.ratings, "votes"), &f(&self.ratings, "ties"), &RESAMPLES]), 12.0, Font::Bold, t.ink);
        let lo = board.iter().map(|b| f(b, "bt_lo")).fold(f64::MAX, f64::min).min(990.0);
        let hi = board.iter().map(|b| f(b, "bt_hi")).fold(f64::MIN, f64::max).max(1010.0);
        let lw = (inner.w * 0.3).min(260.0);
        let pw = inner.w - lw - 200.0;
        // Few votes give very wide intervals: keep the axis near the ratings and clip the bars.
        let (bmin, bmax) = board.iter().map(|b| f(b, "bt")).fold((f64::MAX, f64::MIN), |(a, c), v| (a.min(v), c.max(v)));
        let (lo, hi) = (lo.max(bmin - 400.0), hi.min(bmax + 400.0));
        let x_of = |v: f64| lw + 10.0 + pw * ((v.clamp(lo, hi) - lo) / (hi - lo).max(1e-9)) as f32;
        let y0 = inner.y + 30.0;
        let rows_fit = ((inner.bottom() - y0 - 22.0) / 26.0).max(1.0) as usize;
        for (k, b) in board.iter().enumerate().take(rows_fit) {
            let y = y0 + k as f32 * 26.0;
            let rr = Rect::new(inner.x, y, inner.w, 24.0);
            ui.label(ui.at(rr, 0.0, lw, y + 3.0, 18.0), &format!("{}. {}", k + 1, s(b, "model")), 12.0, Font::Medium, t.ink);
            let (a0, a1, m) = (ui.at(rr, x_of(f(b, "bt_lo")), 1.0, y, 1.0).x, ui.at(rr, x_of(f(b, "bt_hi")), 1.0, y, 1.0).x, ui.at(rr, x_of(f(b, "bt")), 1.0, y, 1.0).x);
            ui.canvas.fill_round_rect(Rect::new(a0.min(a1), y + 9.0, (a1 - a0).abs().max(2.0), 6.0), 3.0, t.palette[k % 8].with_alpha(0.3));
            ui.canvas.fill_circle(m, y + 12.0, 5.0, t.palette[k % 8]);
            ui.label(ui.at(rr, inner.w - 190.0, 190.0, y + 3.0, 18.0), &format!("{:.0} ({:.0}–{:.0}) · Elo {:.0}", f(b, "bt"), f(b, "bt_lo"), f(b, "bt_hi"), f(b, "elo")), 11.0, Font::Mono, t.ink2);
        }
        // Axis ticks.
        for v in charts::ticks(lo as f32, hi as f32, 5) {
            let x = ui.at(inner, x_of(v as f64), 1.0, inner.y, 1.0).x;
            ui.canvas.line(x, y0 - 4.0, x, y0 + rows_fit.min(board.len()) as f32 * 26.0, 1.0, t.grid);
            ui.label(Rect::new(x - 24.0, inner.bottom() - 16.0, 48.0, 14.0), &format!("{v:.0}"), 10.5, Font::Mono, t.muted);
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
                1 => Value::Num(f(b, "bt"), format!("{:.0}", f(b, "bt"))),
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
        let board: Vec<String> = arr(&self.ratings, "board").iter().map(|b| format!("{} BT {:.0} [{:.0}, {:.0}] Elo {:.0} ({} games)", s(b, "model"), f(b, "bt"), f(b, "bt_lo"), f(b, "bt_hi"), f(b, "elo"), f(b, "games"))).collect();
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
            match demo {
                Some(dir) if !all.is_empty() => {
                    let loading_two = ctx.sessions.list.iter().any(|s| s.path == dir);
                    if loading_two {
                        super::working(ui, rest, &tr("Loading the second model"), 0.5);
                        ui.wake_in(0.2);
                    } else if super::empty_button(ui, rest, &tr("The arena needs a second model"), &body, &tr("Battle the small demo model")) {
                        if let Err(e) = ctx.sessions.add(&dir) {
                            ctx.notify(modeldive_ui::NoticeKind::Warning, e);
                        }
                    }
                }
                _ => {
                    if super::empty_button(ui, rest, &tr("The arena needs two models"), &body, &tr("Open Models")) {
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
        let (votes_r, sides) = rest.take_bottom(52.0);
        if self.round.is_none() {
            return empty(ui, sides, &tr("Ask both models"), &tr("Write a prompt (or take the next built-in one) and press Ask both. The answers appear side by side as they are written."));
        }
        let cols = sides.pad(0.0, 4.0, 0.0, 8.0).columns(2, 12.0);
        // Model A stays on the reading start side in right-to-left layouts too.
        let (ra, rb) = if ui.state.rtl { (cols[1], cols[0]) } else { (cols[0], cols[1]) };
        self.side(ui, ra, 0);
        self.side(ui, rb, 1);
        let voted = self.round.as_ref().and_then(|r| r.voted.clone());
        let buttons = [("a", tr("A is better")), ("tie", tr("Tie")), ("bad", tr("Both are bad")), ("b", tr("B is better"))];
        let w = ((votes_r.w - 30.0) / 4.0).min(200.0);
        let x0 = (votes_r.w - (w * 4.0 + 30.0)) / 2.0;
        for (k, (code, label)) in buttons.iter().enumerate() {
            let kind = if voted.as_deref() == Some(*code) { ButtonKind::Primary } else { ButtonKind::Normal };
            if ui.button_enabled(ui.at(votes_r, x0 + k as f32 * (w + 10.0), w, votes_r.y + 10.0, 34.0), label, kind, voted.is_none()) {
                if let Err(e) = self.vote(code) {
                    ctx.notice = Some((e, 0.0));
                }
            }
        }
    }
}
