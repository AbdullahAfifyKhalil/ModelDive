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
    table: crate::components::table::Table,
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
        Deploy { context, table: Default::default(), copied: None, tab, prompt: "Write one sentence about the sea.".into(), tokens: 32, checking: None, checked: None, failed: None, start_next: false }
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
                _ => self.machines(ui, ctx, left, &a, &targets),
            };
            y + 12.0 - page.y
        });
    }
}

impl Deploy {
    fn check_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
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
        let reply = parts::own(ui, c.again.text.trim());
        if !reply.is_empty() {
            let h = ui.paragraph_height(r.w - 24.0, &reply, 12.5, Font::Regular) + 18.0;
            ui.canvas.fill_round_rect(Rect::new(r.x, y, r.w, h), 7.0, t.wash);
            ui.paragraph(Rect::new(r.x + 12.0, y + 9.0, r.w - 24.0, h), &reply, 12.5, Font::Regular, t.ink);
            y += h + 14.0;
        }
        use crate::components::table::{Column, Table, Value};
        let cols = [Column::new(mark("Requests at once"), 0.2), Column::new(mark("Tokens per second, together"), 0.26), Column::new(mark("Middle wait"), 0.16), Column::new(mark("Longest wait"), 0.16), Column::new(mark("Asked again"), 0.12), Column::new(mark("Failed"), 0.1)];
        let loads = &c.loads;
        let cell = |k: usize, col: usize| {
            // The first row is the request sent alone.
            let (n, speed, mid, long, away, bad) = if k == 0 { (1, alone, c.again.seconds, c.again.seconds, c.again.away, 0) } else { let l = &loads[k - 1]; (l.at_once, l.tokens_per_s, l.middle, l.longest, l.away, l.failed) };
            match col {
                0 => Value::Num(n as f64, crate::lang::digits(&n.to_string())),
                1 => Value::Num(speed, crate::util::num(speed)),
                2 => Value::Num(mid, secs(mid)),
                3 => Value::Num(long, secs(long)),
                4 => Value::Num(away as f64, crate::lang::digits(&away.to_string())),
                _ => Value::Num(bad as f64, crate::lang::digits(&bad.to_string())),
            }
        };
        let h = (loads.len() + 1) as f32 * 28.0 + 44.0;
        let card = Rect::new(r.x, y, r.w, h);
        ui.card(card);
        Table::default().draw(ui, ctx, "deploy-loads", card.inset(6.0), &cols, loads.len() + 1, 28.0, &cell, None);
        y += h + 8.0;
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
        let lbl = tr("Open Serve");
        let bw = ui.button_width(&lbl);
        let h = ui.paragraph(ui.at(r, 0.0, (r.w - bw - 16.0).min(860.0), y, 40.0), intro, 12.5, Font::Regular, t.ink2);
        if ui.button(ui.at(r, r.w - bw, bw, y, 30.0), &lbl, ButtonKind::Normal) {
            ctx.open_in("Serve", crate::workspace::Target::new());
        }
        y += h.max(30.0) + 14.0;
        for c in list {
            ui.label(ui.at(r, 0.0, r.w, y, 18.0), &tr_dyn(c.title), 13.0, Font::Bold, t.ink);
            y += 20.0;
            y += ui.paragraph(Rect::new(r.x, y, r.w, 18.0), &tr_dyn(c.note), 11.5, Font::Regular, t.muted) + 4.0;
            let copied = self.copied.as_ref().is_some_and(|(k, at)| k == c.title && ui.input.time - at < 1.5);
            let cl = if copied { tr("Copied") } else { tr("Copy") };
            let cw = ui.button_width(&tr("Copied")).max(ui.button_width(&tr("Copy"))).max(64.0);
            let code = ui.at(r, 0.0, r.w - cw - 10.0, y, 0.0);
            // Long lines wrap at any character: a path must be readable to its end.
            let per = ((code.w - 24.0) / ui.text_width("0", 11.5, Font::Mono).max(1.0)).floor().max(8.0) as usize;
            let lines: Vec<String> = c.text.lines().flat_map(|l| { let v: Vec<char> = l.chars().collect(); if v.is_empty() { vec![String::new()] } else { wrap(&v, per) } }).collect();
            let h = lines.len() as f32 * 17.0 + 16.0;
            let code = Rect::new(code.x, y, code.w, h);
            ui.canvas.fill_round_rect(code, 7.0, t.wash);
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            for (k, l) in lines.iter().enumerate() {
                ui.label(Rect::new(code.x + 12.0, y + 8.0 + k as f32 * 17.0, code.w - 16.0, 17.0), l, 11.5, Font::Mono, t.ink);
            }
            ui.state.rtl = rtl;
            if ui.button(ui.at(r, r.w - cw, cw, y, 30.0), &cl, ButtonKind::Normal) {
                ui.state.clipboard_out = Some(c.text.clone());
                self.copied = Some((c.title.into(), ui.input.time));
            }
            y += h.max(30.0) + 16.0;
        }
        y - r.y
    }

    fn machines(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, a: &Json, targets: &[Json]) -> f32 {
        let t = ui.theme.clone();
        let g = |k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let decoder = a.get("decoder").and_then(Json::as_bool) == Some(true);
        let mut y = r.y;
        let fits = targets.iter().filter(|x| x.get("fits").and_then(Json::as_bool) == Some(true)).count();
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("It fits {} of these {} kinds of machine. The table gives the best precision each can hold.", &[&fits, &targets.len()]), t.ink);
        if decoder && g("kv_cache") > 0.0 {
            let row = Rect::new(r.x, y, r.w, 30.0);
            let x = parts::name(ui, row, 0.0, &tr("Context length"));
            modeldive_ui::audit::bind("context");
            if let Some(k) = super::segmented(ui, ui.at(row, x, 300.0_f32.min(r.w - x).max(0.0), y, 30.0), &CONTEXT_LABELS, self.context) {
                self.context = k;
            }
            y += 40.0;
        }
            use crate::components::table::{Column, Value};
            let cols = [Column::new(mark("Machine"), 0.22), Column::new(mark("Precision"), 0.1).mono(), Column::new(mark("Memory"), 0.09), Column::new(mark("Quality"), 0.14), Column::new(mark("Tokens/s at most"), 0.14), Column::new(mark("Run it with"), 0.31)];
            let cell = |r: usize, c: usize| {
                let x = &targets[r];
                let fits = x.get("fits").and_then(Json::as_bool) == Some(true);
                let n = |k: &str| x.get(k).and_then(Json::as_f64).unwrap_or(0.0);
                match c {
                    0 => Value::Text(tr_dyn(s(x, "name"))),
                    1 => Value::Text(if fits { s(x, "precision").to_string() } else { "·".into() }),
                    2 => Value::Num(n("memory"), crate::util::bytes(n("memory"))),
                    3 => Value::Num(if fits { 1.0 } else { 0.0 }, quality_word(s(x, "quality"))),
                    4 => Value::Num(n("tokens_per_second"), if fits && decoder { format!("~{}", crate::util::count(n("tokens_per_second").round() as _)) } else { "·".into() }),
                    _ => Value::Text(s(x, "runtime").to_string()),
                }
            };
            let body = Rect::new(r.x, y, r.w, targets.len() as f32 * 30.0 + 48.0);
            ui.card(body);
            self.table.draw(ui, ctx, "deploy-targets", body.inset(6.0), &cols, targets.len(), 30.0, &cell, None);
            y = body.bottom() + 8.0;
            y += ui.paragraph(Rect::new(r.x, y, r.w, 40.0), &trf("Memory is the weights at that precision, the KV cache or state at 16 bits, and 10% on top. Speed is the most the memory bandwidth allows ({}% of the weights read per token); real runs reach half to 80% of it. These are estimates.", &[&format!("{:.0}", g("active_share") * 100.0)]), 11.5, Font::Regular, t.muted);
        y - r.y
    }
}
