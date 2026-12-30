//! Deploy: take this model out of the window. Commands and files written for it, a check that its
//! server really answers and how fast, alone and under several requests at once, and where it
//! fits: the precision for each class of machine, the memory it takes there and a speed ceiling.

use crate::lang::{mark, tr, tr_dyn, trf};
use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

#[path = "deploy_try.rs"]
mod deploy_try;

use super::creative5::depth_parts as parts;
use super::{empty, View};
use crate::components::{act, segmented_strip};
use crate::jobs::Job;
use crate::pro::deploy;
use crate::util::{arr, s};
use crate::Ctx;

pub struct Deploy {
    context: usize,
    /// The machines page: the context its tanks were filled for, and when they began to fill.
    risen: Option<(usize, f64)>,
    /// Which command and which file is shown, and when it began to be typed out.
    shown: [usize; 2],
    typed: f64,
    /// The command just copied, and when.
    copied: Option<(String, f64)>,
    tab: usize,
    prompt: String,
    tokens: usize,
    checking: Option<Job<deploy_try::Checked>>,
    checked: Option<deploy_try::Checked>,
    failed: Option<String>,
    start_next: bool,
}

const TABS: [&str; 4] = [mark("Does it answer"), mark("Commands"), mark("Files and programs"), mark("Machines")];
const TAB_KEYS: [&str; 4] = ["check", "commands", "files", "machines"];
/// Requests sent together in the check.
const AT_ONCE: [usize; 3] = [2, 4, 8];

impl Default for Deploy {
    fn default() -> Self {
        let context = std::env::var("MODELDIVE_DEPLOY_CONTEXT").ok().and_then(|v| CONTEXTS.iter().position(|c| c.to_string() == v)).unwrap_or(0);
        let tab = std::env::var("MODELDIVE_DEPLOY_TAB").ok().and_then(|v| TAB_KEYS.iter().position(|k| *k == v)).unwrap_or(0);
        Deploy { context, risen: None, shown: [0, 0], typed: 0.0, copied: None, tab, prompt: "Write one sentence about the sea.".into(), tokens: 32, checking: None, checked: None, failed: None, start_next: false }
    }
}

const CONTEXTS: [usize; 4] = [4096, 16384, 32768, 131072];
const CONTEXT_LABELS: [&str; 4] = ["4K", "16K", "32K", "128K"];

fn quality_word(q: &str) -> String {
    match q {
        "lossless" => tr("Same as the original"),
        "near" => tr("Nearly the same"),
        "small" => tr("Small loss"),
        "noticeable" => tr("Noticeable loss"),
        _ => tr("Does not fit"),
    }
}

/// Lines of at most `per` characters, cut at a space when one is near the end.
fn wrap(v: &[char], per: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = v;
    while rest.len() > per {
        let cut = rest[..per].iter().rposition(|c| *c == ' ').filter(|k| *k > per / 2).map_or(per, |k| k + 1);
        out.push(rest[..cut].iter().collect());
        rest = &rest[cut..];
    }
    out.push(rest.iter().collect());
    out
}

impl Deploy {
    fn advice(&self, ctx: &Ctx) -> Option<Json> {
        let m = ctx.model.as_ref()?;
        let n = |k: &str| m.summary.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        Some(deploy::advise(n("params"), n("bytes"), m.kind, &m.source.format(), &m.source.config(), CONTEXTS[self.context] as f64))
    }
}

impl Deploy {
    fn commands(&self, ctx: &Ctx) -> Vec<deploy::Command> {
        let Some(m) = ctx.model.as_ref() else { return Vec::new() };
        let params = m.summary.get("params").and_then(Json::as_f64).unwrap_or(0.0);
        let rows = m.source.metadata().get("prep").and_then(Json::as_str).is_some_and(|p| p.contains("\"features\""));
        deploy::commands(&m.path, &m.name(), m.kind, &m.source.config(), params, rows, &super::serve::exe(), Self::port(ctx))
    }
    /// The port of a server that is on already would be taken.
    fn port(ctx: &Ctx) -> u16 {
        let port = ctx.settings.api_port;
        if ctx.server.as_ref().is_some_and(|s| s.port == port) { port.saturating_add(1) } else { port }
    }
    /// Containers and services, then programs that ask the server.
    fn files(&self, ctx: &Ctx) -> Vec<deploy::Command> {
        let Some(m) = ctx.model.as_ref() else { return Vec::new() };
        let port = Self::port(ctx);
        let mut v = deploy::files(&m.path, &m.name(), m.kind, &m.source.config(), &super::serve::exe(), port);
        if !v.is_empty() {
            v.extend(deploy::clients(&m.name(), m.kind, port));
        }
        v
    }
    /// Why the server cannot be tried with this model, if it cannot.
    fn untried(ctx: &Ctx) -> Option<String> {
        let m = ctx.model.as_ref()?;
        let p = m.path.to_string_lossy();
        if p.starts_with("hf://") || p.starts_with("kaggle://") {
            Some(tr("This model is read from the internet. Download it first, then its server can be tried here."))
        } else if m.kind != crate::ModelKind::TextGeneration {
            Some(tr("The check asks for text, so it needs a language model. The Commands tab shows how to serve this one."))
        } else {
            None
        }
    }
    fn start(&mut self, ctx: &Ctx) {
        let Some(m) = ctx.model.as_ref() else { return };
        self.failed = None;
        self.checked = None;
        let (exe, file, name, prompt, tokens) = (super::serve::exe(), m.path.to_string_lossy().into_owned(), m.name(), self.prompt.clone(), self.tokens);
        self.checking = Some(Job::spawn(move |p| deploy_try::check(&exe, &file, &name, &prompt, tokens, &AT_ONCE, p)).named(&tr("Deploy")));
    }
    fn pump(&mut self) {
        if let Some(j) = self.checking.as_mut() {
            match j.done() {
                None => return,
                Some(Ok(c)) => self.checked = Some(c.clone()),
                Some(Err(e)) => self.failed = Some(e.clone()),
            }
            self.checking = None;
        }
    }
}

impl View for Deploy {
    fn name(&self) -> &'static str {
        mark("Deploy")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("Commands to serve and call this model, and the machines it fits")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.checking.is_some()
    }
    fn reset(&mut self) {
        self.checking = None;
        self.checked = None;
        self.failed = None;
        self.start_next = false;
    }
    fn context(&self, ctx: &Ctx) -> String {
        let Some(a) = self.advice(ctx) else { return "Deploy view: no model.".into() };
        let rows: Vec<String> = arr(&a, "targets").iter().map(|r| if r.get("fits").and_then(Json::as_bool) == Some(true) { format!("{}: {} ({:.1} GB, ~{:.0} tok/s max) via {}", s(r, "name"), s(r, "precision"), r.get("memory").and_then(Json::as_f64).unwrap_or(0.0) / 1e9, r.get("tokens_per_second").and_then(Json::as_f64).unwrap_or(0.0), s(r, "runtime")) } else { format!("{}: does not fit", s(r, "name")) }).collect();
        let check = match (&self.checked, &self.failed) {
            (Some(c), _) => format!(" The server answered on this computer: ready in {:.2} s, first answer {:.2} s, again {:.2} s ({} tokens), said {:?}. {}", c.ready, c.first.seconds, c.again.seconds, c.again.written, c.again.text, c.loads.iter().map(|l| format!("{} at once: {:.1} tokens/s, longest wait {:.2} s, {} failed.", l.at_once, l.tokens_per_s, l.longest, l.failed)).collect::<Vec<_>>().join(" ")),
            (_, Some(e)) => format!(" The server check failed: {e}."),
            _ => " The server has not been tried.".into(),
        };
        format!("Deploy view, context {} tokens. {}.{check}", CONTEXTS[self.context], rows.join("; "))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "params, bytes, format, kind, context, kv_cache (bytes at 16 bits), active_share, decoder, sizes [{precision, bits, weights, total}], targets [{target, name, fits, precision, memory, headroom, tokens_per_second (upper bound), quality lossless|near|small|noticeable, runtime}], smallest_good, state (bytes a recurrent model carries), commands and files [{title, command}] ready to use for this model, check {ready, first_answer, again, written, reply, loads [{at_once, tokens_per_s, middle_wait, longest_wait, asked_again, failed}]} once the server was tried.");
        vec![
            A::new("context", mark("Choose the context length"), "The context the KV cache is sized for.").choice("tokens", "Context length in tokens.", &["4096", "16384", "32768", "131072"]).req().returns("data", data.clone()),
            A::new("read", mark("Read the deployment advice"), "For each class of machine: the best precision that fits, memory, a bandwidth speed ceiling and suggested runtimes, as data.").read_only().returns("data", data.clone()),
            A::new("check", mark("Try the server"), "Start this model's OpenAI-compatible server as its own program on a free port of this computer, ask it once, again, and with 2, 4 and 8 requests at the same time (asking again whenever it is busy), then stop it. Reports the start-up time, waits and tokens per second. Language models on this computer only.").str("prompt", "What to ask.").int("tokens", "Tokens per answer.").range(1.0, 512.0).long().returns("data", data),
            A::new("show", mark("Show the check, commands, files or machines"), "Show one page of Deploy: the check of a real server, the commands, the files, or the machines the model fits.").choice("what", "The page.", &TAB_KEYS).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        ctx.model.as_ref()?;
        match action {
            "context" => {
                let v = args.get("tokens").and_then(|j| j.as_str().map(String::from).or_else(|| j.as_i64().map(|i| i.to_string())))?;
                self.context = CONTEXTS.iter().position(|c| c.to_string() == v)?;
                Some(format!("context {v}"))
            }
            "read" => Some("read".into()),
            "check" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.prompt = p.into();
                }
                if let Some(n) = args.get("tokens").and_then(Json::as_f64) {
                    self.tokens = (n as usize).clamp(1, 512);
                }
                if let Some(why) = Self::untried(ctx) {
                    return Some(why);
                }
                if self.checking.is_none() {
                    self.start(ctx);
                }
                self.tab = 0;
                Some("starting the server and asking it".into())
            }
            "show" => {
                self.tab = args.get("what").and_then(Json::as_str).and_then(|w| TAB_KEYS.iter().position(|k| *k == w)).unwrap_or(self.tab);
                Some(format!("showing {}", TAB_KEYS[self.tab]))
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut j = self.advice(ctx).unwrap_or(Json::Null);
        if !j.is_null() {
            let list = |v: Vec<deploy::Command>| Json::Array(v.iter().map(|c| modeldive_core::obj! { "title" => c.title, "command" => c.text.as_str() }).collect());
            j.insert("commands", list(self.commands(ctx)));
            j.insert("files", list(self.files(ctx)));
            if let Some(c) = &self.checked {
                let loads = c.loads.iter().map(|l| modeldive_core::obj! { "at_once" => l.at_once, "tokens_per_s" => l.tokens_per_s, "middle_wait" => l.middle, "longest_wait" => l.longest, "asked_again" => l.away, "failed" => l.failed });
                j.insert("check", modeldive_core::obj! { "port" => u32::from(c.port), "ready" => c.ready, "first_answer" => c.first.seconds, "again" => c.again.seconds, "read" => c.again.read, "written" => c.again.written, "reply" => c.again.text.clone(), "loads" => Json::Array(loads.collect()) });
            }
            j.insert("check_error", self.failed.clone());
        }
        j
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let Some(a) = self.advice(ctx) else { return };
        let r = super::header(ui, r, &tr("Deploy"), &tr("Take this model out of the window: see its server answer on this computer, copy the commands and files that run it elsewhere, and find the machines it fits."));
        let g = |k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        if g("params") <= 0.0 {
            return empty(ui, r, &tr("No size known"), &tr("The file does not say how many parameters the model has."));
        }
        if self.checked.is_none() && self.failed.is_none() && self.checking.is_none() && self.tab == 0 && Self::untried(ctx).is_none() && std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") {
            self.start_next = true;
        }
        if std::mem::take(&mut self.start_next) && self.checking.is_none() {
            self.start(ctx);
        }
        ui.state.animating |= self.checking.is_some();
        let targets: Vec<Json> = arr(&a, "targets").to_vec();
        ui.scroll(modeldive_ui::id("deploy-scroll"), r, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let mut y = page.y;
            let best = s(&a, "smallest_good").to_string();
            let best_name = targets.iter().find(|r| s(r, "target") == best).map(|r| tr_dyn(s(r, "name"))).unwrap_or_else(|| tr("none of these"));
            let memory = if g("state") > 0.0 && g("kv_cache") <= 0.0 { (tr("State (any length)"), g("state")) } else { (tr("KV cache"), g("kv_cache") + g("state")) };
            y += parts::numbers(ui, page, &[(tr("Parameters"), crate::util::count(g("params"))), (tr("On disk"), crate::util::bytes(g("bytes"))), (memory.0, if memory.1 > 0.0 { crate::util::bytes(memory.1) } else { tr("none") }), (tr("Smallest machine at full quality"), best_name)]);
            y += 4.0;
            modeldive_ui::audit::bind("show");
            if let Some(k) = segmented_strip(ui, "deploy-tabs", Rect::new(page.x, y, page.w, 30.0), &TABS, self.tab) {
                self.tab = k;
            }
            y += 44.0;
            let left = Rect::new(page.x, y, page.w, (r.bottom() - y).max(300.0));
            if self.tab != 3 && !(self.tab == 0 && self.checked.is_some()) {
                self.risen = None;
            }
            y += match self.tab {
                0 => self.check_tab(ui, ctx, left),
                1 => {
                    let list = self.commands(ctx);
                    let intro = tr("Written for the open model: copy a command and run it in a terminal. The Serve view does the same from inside the app.");
                    self.texts(ui, ctx, left, &list, &intro)
                }
                2 => {
                    let list = self.files(ctx);
                    let intro = tr("Files that keep the model running on another machine, or whenever this one is on, and programs that ask it.");
                    self.texts(ui, ctx, left, &list, &intro)
                }
                _ => self.machines(ui, left, &a, &targets),
            };
            y + 12.0 - page.y
        });
    }
}

impl Deploy {
    fn check_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        if self.checked.is_some() && self.risen.is_none() {
            self.risen = Some((usize::MAX, ui.input.time));
        }
        if let Some(why) = Self::untried(ctx) {
            return parts::say(ui, r, &why, t.ink2);
        }
        let label = tr("Try the server");
        let bw = ui.button_width(&label);
        let w = 130.0f32.min(r.w * 0.25);
        act::text_field(ui, "check", modeldive_ui::id("deploy-prompt"), ui.at(r, 0.0, r.w - bw - w - 20.0, y, 30.0), &mut self.prompt, &tr("What to ask"));
        let sizes = [16usize, 32, 64, 128];
        let names: Vec<String> = sizes.iter().map(|n| trf("{} tokens", &[n])).collect();
        if let Some(k) = act::dropdown(ui, "check", modeldive_ui::id("deploy-tokens"), ui.at(r, r.w - bw - w - 10.0, w, y, 30.0), &names, sizes.iter().position(|s| *s >= self.tokens).unwrap_or(3)) {
            self.tokens = sizes[k];
        }
        if act::button_enabled(ui, "check", ui.at(r, r.w - bw, bw, y, 30.0), &label, ButtonKind::Primary, self.checking.is_none() && !self.prompt.trim().is_empty()) {
            self.start_next = true;
        }
        y += 42.0;
        if let Some(j) = &self.checking {
            let (k, what) = j.progress.get();
            return y - r.y + parts::working(ui, Rect::new(r.x, y, r.w, 24.0), k, &what);
        }
        if let Some(e) = &self.failed {
            super::error(ui, Rect::new(r.x, y, r.w, 84.0), e);
            return y - r.y + 94.0;
        }
        let Some(c) = &self.checked else {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("This starts the same program as the first command, on a free port that only this computer reaches. It asks once, asks again, then sends 2, 4 and 8 requests at the same time, and stops it."), t.muted);
        };
        let secs = |v: f64| trf("{} s", &[&crate::util::num(v)]);
        let failed: usize = c.loads.iter().map(|l| l.failed).sum();
        let alone = c.again.written as f64 / c.again.seconds.max(1e-9);
        let (text, good) = if c.again.written == 0 { (tr("The server answered, but the answer is empty: the model ended its turn at once. Try another question."), false) } else if failed > 0 { (trf("The server answers, but {} of the requests sent together failed.", &[&failed]), false) } else { (trf("The server works: it was ready after {} and answered every request.", &[&secs(c.ready)]), true) };
        let at = Rect::new(r.x, y, r.w, 20.0);
        y += if good { parts::say(ui, at, &text, t.good) } else { parts::warn(ui, at, &text) } + 2.0;
        y += parts::numbers(ui, Rect::new(r.x, y, r.w, 60.0), &[(tr("Ready after"), secs(c.ready)), (tr("First answer"), secs(c.first.seconds)), (tr("The same again"), secs(c.again.seconds)), (tr("Tokens per second, alone"), crate::util::num(alone))]);
        // The check as a picture: what the server said, and how it holds up as more ask at once.
        use crate::components::stagecraft::{caption, chip, chip_width, ground};
        let reply = parts::own(ui, c.again.text.trim());
        let now = ui.input.time;
        let since = self.risen.map_or(0.0, |(_, at)| at);
        let k = if now <= 0.0 { 1.0 } else { ((now - since) / 1.4).clamp(0.0, 1.0) as f32 };
        let rise = 1.0 - (1.0 - k) * (1.0 - k) * (1.0 - k);
        ui.state.animating |= k < 1.0;
        let stage = Rect::new(r.x, y, r.w, (r.bottom() - y - 44.0).max(300.0));
        ground(ui, stage);
        let title = tr("Tokens per second, together");
        let tw = chip_width(ui, &title);
        chip(ui, ui.at(stage, 12.0, tw, stage.y + 10.0, 24.0), &title, Some(t.series));
        let cap_y = if reply.is_empty() { stage.bottom() } else { caption(ui, stage, &reply, &reply, 8.0).y };
        let plot = Rect::new(stage.x + 30.0, stage.y + 64.0, stage.w - 60.0, (cap_y - stage.y - 64.0 - 64.0).max(60.0));
        // One point per number of requests sent together; the first is the request sent alone.
        let loads = &c.loads;
        let point = |i: usize| if i == 0 { (1usize, alone, c.again.seconds, c.again.seconds, c.again.away, 0usize) } else { let l = &loads[i - 1]; (l.at_once, l.tokens_per_s, l.middle, l.longest, l.away, l.failed) };
        let n = loads.len() + 1;
        let most = (0..n).map(|i| point(i).1).fold(1e-9f64, f64::max);
        let longest = (0..n).map(|i| point(i).3).fold(1e-9f64, f64::max);
        let step = plot.w / n as f32;
        let rtl = ui.state.rtl;
        let px = |i: usize| if rtl { plot.right() - step * (i as f32 + 0.5) } else { plot.x + step * (i as f32 + 0.5) };
        let py = |v: f64| plot.bottom() - (v / most) as f32 * plot.h * rise;
        ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.axis);
        let mut line: Vec<(f32, f32)> = (0..n).map(|i| (px(i), py(point(i).1))).collect();
        line.sort_by(|a, b| a.0.total_cmp(&b.0));
        if n > 1 {
            ui.canvas.fill_under(&line, plot.bottom(), t.series.with_alpha(0.16));
            ui.canvas.polyline(&line, 2.2, t.series);
        }
        for i in 0..n {
            let (at_once, speed, mid, long, away, bad) = point(i);
            let (x, top) = (px(i), py(speed));
            // The requests themselves, as dots under the line: more of them, a longer wait.
            for d in 0..at_once.min(8) {
                let dx = (d as f32 - (at_once.min(8) as f32 - 1.0) / 2.0) * 9.0;
                ui.canvas.fill_circle(x + dx, plot.bottom() + 12.0, 3.2, if bad > d { t.critical } else { t.series.with_alpha(0.75) });
            }
            ui.canvas.fill_circle(x, top, 6.0, if bad > 0 { t.critical } else { t.series_strong });
            let figure = crate::lang::quantity(&crate::util::num(speed * f64::from(rise)));
            let fw = ui.text_width(&figure, 13.0, Font::Bold) + 16.0;
            let tag = Rect::new(x - fw / 2.0, (top - 30.0).max(stage.y + 38.0), fw, 22.0);
            ui.canvas.fill_round_rect(tag, 11.0, t.series_strong);
            ui.label_center(tag, &figure, 13.0, Font::Bold, t.page);
            // How long the slowest of them waited: a clock hand that goes further round.
            let (cx, cy, rad) = (x, plot.bottom() + 40.0, 9.0);
            ui.canvas.stroke_circle(cx, cy, rad, 1.4, t.ink2.with_alpha(0.5));
            let ang = (long / longest) as f32 * rise * std::f32::consts::TAU * 0.92 - std::f32::consts::FRAC_PI_2;
            ui.canvas.line(cx, cy, cx + ang.cos() * (rad - 2.0), cy + ang.sin() * (rad - 2.0), 1.8, t.ink);
            let wait = secs(long);
            let ww = ui.text_width(&wait, 11.0, Font::Mono) + 4.0;
            ui.label(Rect::new(cx + rad + 5.0, cy - 8.0, ww, 16.0), &wait, 11.0, Font::Mono, t.ink2);
            let col = Rect::new(x - step / 2.0, plot.y - 30.0, step, plot.h + 86.0);
            if ui.hover(col) {
                let d = |v: usize| crate::lang::digits(&v.to_string());
                ui.tip_here(format!("{}: {}\n{}: {}\n{}: {}\n{}: {}\n{}: {}\n{}: {}", tr("Requests at once"), d(at_once), tr("Tokens per second, together"), crate::util::num(speed), tr("Middle wait"), secs(mid), tr("Longest wait"), secs(long), tr("Asked again"), d(away), tr("Failed"), d(bad)));
            }
        }
        y += stage.h + 8.0;
        if let Some(l) = loads.last() {
            let k = l.tokens_per_s / alone.max(1e-9);
            let text = if k > 1.3 { trf("Together, {} requests get {} times the tokens of one alone: the server gains from company.", &[&l.at_once, &format!("{k:.1}")]) } else { trf("The server writes one answer at a time, in the order the requests came. Of {} requests sent together the last had its answer after {}. For many users at once, use vLLM or llama.cpp.", &[&l.at_once, &secs(l.longest)]) };
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, t.ink);
        }
        y - r.y
    }

    /// Commands or files, each with a copy button.
    fn texts(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, list: &[deploy::Command], intro: &str) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        if list.is_empty() {
            return parts::say(ui, r, &tr("This model is read from the internet: download it first (or open a file on this computer), and the commands for it appear here."), t.ink2);
        }
        use crate::components::stagecraft::{card, card_width, caption, ground, one_sentence, Sign};
        let which = usize::from(self.tab == 2);
        let lbl = tr("Open Serve");
        let bw = ui.button_width(&lbl);
        // One sentence of what this page is; the rest on hover.
        let line = ui.at(r, 0.0, (r.w - bw - 16.0).max(60.0), y + 6.0, 20.0);
        ui.label(line, &one_sentence(intro), 12.5, Font::Regular, t.ink2);
        ui.tooltip(line, intro.to_string());
        if ui.button(ui.at(r, r.w - bw, bw, y, 30.0), &lbl, ButtonKind::Normal) {
            ctx.open_in("Serve", crate::workspace::Target::new());
        }
        y += 40.0;
        // A card for each; the chosen one is typed out on the stage below.
        const SIGNS: [Sign; 6] = [Sign::Orbit, Sign::Letters, Sign::Curve, Sign::Table, Sign::Reads, Sign::Tube];
        let now = ui.input.time;
        let chosen = self.shown[which].min(list.len() - 1);
        let (mut x, mut pick) = (0.0, None);
        for (i, c) in list.iter().enumerate() {
            let name = tr_dyn(c.title);
            let w = card_width(ui, &name).min(r.w);
            if x + w > r.w && x > 0.0 {
                x = 0.0;
                y += 44.0;
            }
            if card(ui, ui.at(r, x, w, y, 36.0), &name, SIGNS[i % 6], t.palette[i % 8], i == chosen, &tr_dyn(c.note)) {
                pick = Some(i);
            }
            x += w + 8.0;
        }
        y += 46.0;
        if let Some(i) = pick {
            self.shown[which] = i;
            self.typed = now;
        }
        let c = &list[chosen];
        let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(64.0);
        // Long lines wrap at any character: a path must be readable to its end.
        let per = ((r.w - 56.0) / ui.text_width("0", 12.5, Font::Mono).max(1.0)).floor().max(8.0) as usize;
        let lines: Vec<String> = c.text.lines().flat_map(|l| { let v: Vec<char> = l.chars().collect(); if v.is_empty() { vec![String::new()] } else { wrap(&v, per) } }).collect();
        let stage = Rect::new(r.x, y, r.w, (lines.len() as f32 * 19.0 + 124.0).max(200.0));
        ground(ui, stage);
        // A window with three lights, as a terminal has.
        for (k, col) in [t.critical, t.warning, t.good].into_iter().enumerate() {
            ui.canvas.fill_circle(stage.x + 20.0 + k as f32 * 16.0, stage.y + 20.0, 5.0, col.with_alpha(0.8));
        }
        ui.label_center(Rect::new(stage.x + 80.0, stage.y + 10.0, stage.w - 160.0 - cw, 20.0), &tr_dyn(c.title), 12.5, Font::Bold, t.ink2);
        let copied = self.copied.as_ref().is_some_and(|(k, at)| k == c.title && now - at < 1.5);
        if ui.button(ui.at(stage, stage.w - cw - 12.0, cw, stage.y + 8.0, 28.0), &if copied { tr("Copied") } else { tr("Copy") }, ButtonKind::Normal) {
            ui.state.clipboard_out = Some(c.text.clone());
            self.copied = Some((c.title.into(), now));
        }
        ui.canvas.fill_rect(Rect::new(stage.x + 1.0, stage.y + 42.0, stage.w - 2.0, 1.0), t.border.with_alpha(0.6));
        // The text is typed out when it is chosen; where no clock runs it is whole.
        let total: usize = lines.iter().map(|l| l.chars().count() + 1).sum();
        let done = if now <= 0.0 || self.typed <= 0.0 { total } else { (((now - self.typed) * 420.0) as usize).min(total) };
        ui.state.animating |= done < total;
        let rtl = std::mem::replace(&mut ui.state.rtl, false);
        let mut left = done;
        for (k, l) in lines.iter().enumerate() {
            let at = Rect::new(stage.x + 20.0, stage.y + 54.0 + k as f32 * 19.0, stage.w - 36.0, 19.0);
            let n = l.chars().count();
            let part: String = l.chars().take(left.min(n)).collect();
            ui.label(at, &part, 12.5, Font::Mono, t.ink);
            if left <= n && done < total {
                let cx = at.x + ui.text_width(&part, 12.5, Font::Mono) + 1.0;
                ui.canvas.fill_rect(Rect::new(cx, at.y + 2.0, 7.0, 14.0), t.series);
                break;
            }
            left -= n.min(left);
            left = left.saturating_sub(1);
        }
        ui.state.rtl = rtl;
        let note = tr_dyn(c.note);
        if !note.is_empty() {
            caption(ui, stage, &note, &note, 8.0);
        }
        y += stage.h + 8.0;
        y - r.y
    }

    fn machines(&mut self, ui: &mut Ui, r: Rect, a: &Json, targets: &[Json]) -> f32 {
        let t = ui.theme.clone();
        let g = |k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let decoder = a.get("decoder").and_then(Json::as_bool) == Some(true);
        let mut y = r.y;
        let fits = targets.iter().filter(|x| x.get("fits").and_then(Json::as_bool) == Some(true)).count();
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &crate::components::stagecraft::one_sentence(&trf("It fits {} of these {} kinds of machine. The table gives the best precision each can hold.", &[&fits, &targets.len()])), t.ink);
        if decoder && g("kv_cache") > 0.0 {
            let row = Rect::new(r.x, y, r.w, 30.0);
            let x = parts::name(ui, row, 0.0, &tr("Context length"));
            modeldive_ui::audit::bind("context");
            if let Some(k) = super::segmented(ui, ui.at(row, x, 300.0_f32.min(r.w - x).max(0.0), y, 30.0), &CONTEXT_LABELS, self.context) {
                self.context = k;
            }
            y += 40.0;
        }
        // Each machine is a card: its memory as a tank the model fills, and what it gets there.
        let now = ui.input.time;
        if self.risen.is_none_or(|(c, _)| c != self.context) {
            self.risen = Some((self.context, now));
        }
        let since = self.risen.map_or(0.0, |(_, at)| at);
        let rise = if now <= 0.0 { 1.0 } else { let k = ((now - since) / 1.0).clamp(0.0, 1.0) as f32; 1.0 - (1.0 - k) * (1.0 - k) * (1.0 - k) };
        ui.state.animating |= rise < 1.0;
        let per = if r.w >= 900.0 { 3 } else if r.w >= 520.0 { 2 } else { 1 };
        let (cw, ch) = ((r.w - 12.0 * (per - 1) as f32) / per as f32, 126.0);
        for (i, x) in targets.iter().enumerate() {
            let card = ui.at(r, (i % per) as f32 * (cw + 12.0), cw, y + (i / per) as f32 * (ch + 12.0), ch);
            let fits = x.get("fits").and_then(Json::as_bool) == Some(true);
            let n = |k: &str| x.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            let quality = s(x, "quality");
            let tint = match quality {
                "lossless" | "near" => t.good,
                "small" | "noticeable" => t.warning,
                _ => t.critical,
            };
            ui.canvas.fill_round_rect(card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(card, 10.0, 1.0, if fits { t.border.with_alpha(0.6) } else { t.critical.with_alpha(0.35) });
            // The tank: as full as the model fills the machine's memory.
            let tank = ui.at(card, 14.0, 34.0, card.y + 14.0, ch - 28.0);
            let budget = (n("memory") + n("headroom")).max(1.0);
            let full = (n("memory") / budget).clamp(0.0, 1.0) as f32;
            ui.canvas.fill_round_rect(tank, 8.0, t.inset);
            let level = (tank.h - 4.0) * full * rise;
            let wave = if ui.hover(card) && fits { ui.state.animating = true; (now as f32 * 3.0).sin() * 1.5 } else { 0.0 };
            if level > 1.0 {
                ui.canvas.fill_round_rect(Rect::new(tank.x + 2.0, tank.bottom() - 2.0 - level + wave, tank.w - 4.0, level - wave), 6.0, tint.with_alpha(if fits { 0.75 } else { 0.35 }));
            }
            ui.canvas.stroke_round_rect(tank, 8.0, 1.4, tint.with_alpha(0.7));
            if !fits {
                // It runs over: a mark above the brim.
                ui.canvas.line(tank.x + 9.0, tank.y + 10.0, tank.right() - 9.0, tank.bottom() - 10.0, 2.0, t.critical);
                ui.canvas.line(tank.right() - 9.0, tank.y + 10.0, tank.x + 9.0, tank.bottom() - 10.0, 2.0, t.critical);
            }
            let text = |ui: &Ui, row: f32, h: f32| ui.at(card, 60.0, cw - 72.0, card.y + 12.0 + row, h);
            let name = tr_dyn(s(x, "name"));
            ui.label(text(ui, 0.0, 20.0), &name, 13.5, Font::Bold, if fits { t.ink } else { t.ink2 });
            let memory = crate::util::bytes(n("memory"));
            let speed = if fits && decoder { trf("{} tok/s", &[&format!("~{}", crate::util::count(n("tokens_per_second").round() as _))]) } else { String::new() };
            if fits {
                let line = [s(x, "precision").to_string(), memory.clone(), trf("{} free", &[&crate::util::bytes(n("headroom").max(0.0))])].join(" · ");
                ui.label(text(ui, 22.0, 18.0), &line, 11.5, Font::Mono, t.ink2);
                ui.label(text(ui, 42.0, 18.0), &quality_word(quality), 12.0, Font::Medium, tint);
                if !speed.is_empty() {
                    ui.label(text(ui, 62.0, 18.0), &speed, 12.0, Font::Bold, t.ink);
                }
                ui.label(text(ui, 82.0, 18.0), s(x, "runtime"), 11.0, Font::Regular, t.muted);
            } else {
                ui.label(text(ui, 22.0, 18.0), &memory, 11.5, Font::Mono, t.ink2);
                ui.label(text(ui, 42.0, 18.0), &quality_word(quality), 12.0, Font::Medium, tint);
            }
            if ui.hover(card) {
                let mut tip = format!("{}: {name}\n{}: {memory}\n{}: {}", tr("Machine"), tr("Memory"), tr("Quality"), quality_word(quality));
                if fits {
                    tip.push_str(&format!("\n{}: {}", tr("Precision"), s(x, "precision")));
                    if !speed.is_empty() {
                        tip.push_str(&format!("\n{}: {speed}", tr("Tokens/s at most")));
                    }
                    tip.push_str(&format!("\n{}: {}", tr("Run it with"), s(x, "runtime")));
                }
                ui.tooltip(card, tip);
            }
        }
        y += targets.len().div_ceil(per) as f32 * (ch + 12.0);
            y += ui.paragraph(Rect::new(r.x, y, r.w, 40.0), &trf("Memory is the weights at that precision, the KV cache or state at 16 bits, and 10% on top. Speed is the most the memory bandwidth allows ({}% of the weights read per token); real runs reach half to 80% of it. These are estimates.", &[&format!("{:.0}", g("active_share") * 100.0)]), 11.5, Font::Regular, t.muted);
        y - r.y
    }
}
