//! Running the other kinds of model, live: Translate (encoder-decoder), Listen (speech to text)
//! and See (vision encoders). Each shows the inside of the model as it works, the way Live does
//! for text generation.

use modeldive_core::Json;
use crate::lang::{mark, tr, tr_dyn, trf};
use std::sync::Arc;

use modeldive_engine::inspect::Flow;
use modeldive_engine::seq2seq::{Event, Seq2Seq};
use modeldive_engine::vision::{Encoding, Focus, Layer, Vision};
use modeldive_engine::whisper::{self, Whisper};
use modeldive_ui::canvas::{pixel, Color, Rect};
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{error, working, View};
use crate::jobs::Stream;
use crate::{Ctx, ModelKind, Runner};

// A night palette shared with Live, so the live screens feel like one family.
pub(crate) const BG: u32 = 0x07080b;
pub(crate) const PANEL: u32 = 0x0d0f13;
pub(crate) const INK: u32 = 0xe9e7e0;
pub(crate) const MUTED: u32 = 0x7b7a74;
pub(crate) const ORANGE: u32 = 0xf08a4b;
pub(crate) const TEAL: u32 = 0x2fd0b0;
pub(crate) const BLUE: u32 = 0x5aa0ff;
pub(crate) const PINK: u32 = 0xe0558a;
pub(crate) const GOLD: u32 = 0xf2d14b;

pub(crate) fn c(v: u32) -> Color {
    modeldive_ui::scene::hex(v)
}

pub(crate) fn white(a: f32) -> Color {
    modeldive_ui::scene::glow(a)
}

/// The name of a fact on a strip: small capitals in English, the language's own word elsewhere
/// (capitals are not a habit of every script, and of few languages).
pub(crate) fn fact(name: &str) -> String {
    if crate::lang::code() == "en" { name.to_uppercase() } else { tr_dyn(name) }
}

/// The facts of a strip, side by side from its left edge up to `end`: each a name and its value,
/// read from the right in a right-to-left language.
pub(crate) fn facts(ui: &mut Ui, strip: Rect, end: f32, items: &[(String, String)]) {
    let mut x = strip.x + 12.0;
    let mut shown = Vec::new();
    for (k, v) in items {
        let kw = ui.text_width(k, 9.5, Font::Mono);
        let vw = ui.text_width(v, 10.5, Font::Mono);
        // The last one may be cut short, not to nothing.
        let fits = vw.min(end - x - kw - 10.0);
        if fits < vw.min(24.0) {
            break;
        }
        shown.push((k, v, kw, fits));
        x += kw + fits + 22.0;
    }
    let rtl = crate::lang::rtl();
    // Read from the right, they start at the right edge; the status stands at the left one.
    let mut x = strip.x + 12.0;
    if rtl {
        let all: f32 = shown.iter().map(|(_, _, kw, vw)| kw + vw + 22.0).sum();
        x = strip.right() - 12.0 - all + 22.0;
        shown.reverse();
    }
    for (k, v, kw, vw) in shown {
        let (kx, vx) = if rtl { (x + vw + 6.0, x) } else { (x, x + kw + 6.0) };
        ui.label(Rect::new(kx, strip.y + 4.0, kw + 4.0, strip.h - 4.0), k, 9.5, Font::Mono, c(MUTED));
        ui.label(Rect::new(vx, strip.y + 4.0, vw + 4.0, strip.h - 4.0), v, 10.5, Font::Mono, c(INK));
        x += kw + vw + 22.0;
    }
}

/// The dark stage with a title strip; returns the area inside.
pub(crate) fn stage(ui: &mut Ui, r: Rect, items: &[(&str, String)], status: &str, live: bool) -> Rect {
    ui.canvas.fill_round_rect(r, 10.0, c(BG));
    let (strip, rest) = r.take_top(26.0);
    // The facts stop where the status begins.
    let end = strip.right() - 24.0 - ui.text_width(status, 10.5, Font::Mono);
    let items: Vec<(String, String)> = items.iter().map(|(k, v)| (fact(k), v.clone())).collect();
    facts(ui, strip, end, &items);
    ui.label_right(Rect::new(strip.x, strip.y + 4.0, strip.w - 12.0, strip.h - 4.0), status, 10.5, Font::Mono, c(if live { ORANGE } else { MUTED }));
    ui.canvas.fill_rect(Rect::new(strip.x + 8.0, strip.bottom(), strip.w - 16.0, 1.0), white(0.06));
    rest.inset(10.0)
}

pub(crate) fn panel(ui: &mut Ui, r: Rect, title: &str) -> Rect {
    ui.canvas.fill_round_rect(r, 4.0, c(PANEL));
    ui.canvas.stroke_round_rect(r, 4.0, 1.0, white(0.07));
    ui.label(Rect::new(r.x + 8.0, r.y + 4.0, r.w - 16.0, 16.0), title, 9.5, Font::Bold, c(INK));
    r.pad(8.0, 24.0, 8.0, 8.0)
}

/// The value at the 98th percentile, so one huge outlier (an attention sink) cannot wash out
/// everything else.
pub(crate) fn ceiling(values: &[f32]) -> f32 {
    let mut v: Vec<f32> = values.iter().cloned().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 1e-9;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f32 * 0.98) as usize].max(1e-9)
}

/// A heat image on the night palette: 0 → nothing, 1 → the colour.
pub(crate) fn heat(values: &[f32], color: Color, gamma: f32) -> Vec<u32> {
    let top = ceiling(values);
    values.iter().map(|&v| pixel(c(PANEL).mix(color, (v / top).clamp(0.0, 1.0).powf(gamma)))).collect()
}

pub(crate) fn loading<T>(ui: &mut Ui, r: Rect, runner: Runner<T>, what: &str) -> Option<Arc<T>> {
    match runner {
        Runner::Ready(v) => Some(v),
        Runner::Loading(k, m) => {
            working(ui, r, &format!("{what}: {m}"), k);
            ui.state.animating = true;
            None
        }
        Runner::Failed(e) => {
            error(ui, r, &e);
            None
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Translate

struct TTok {
    text: String,
    p: f32,
    alternatives: Vec<(String, f32)>,
    /// Per decoder layer: attention over the source, averaged over heads.
    cross: Vec<Vec<f32>>,
    lens: Vec<(String, f32)>,
    seconds: f64,
}

enum TEvent {
    Encoded { source: Vec<String>, attention: Vec<Vec<f32>>, norms: Vec<Vec<f32>>, seconds: f64 },
    Token(Box<TTok>),
    Beams(Vec<(String, f32)>, Vec<(String, f32)>),
    /// The chosen beam replayed token by token (replaces the per-step chips).
    Final(Vec<TTok>),
    Done(String),
    Failed(String),
}

pub struct Translate {
    input: String,
    stream: Option<Stream<TEvent>>,
    source: Vec<String>,
    encoder_attention: Vec<Vec<f32>>,
    encoder_norms: Vec<Vec<f32>>,
    encoder_seconds: f64,
    tokens: Vec<TTok>,
    hover_target: Option<usize>,
    sync: crate::workspace::PromptSync,
    /// Start as soon as the model is ready (a hand-off asked to run).
    run_next: bool,
    settings: super::t2t_controls::Settings,
    /// The final text (a beam search's best finished hypothesis).
    result: Option<String>,
}

impl Default for Translate {
    fn default() -> Self {
        Translate { input: "The lighthouse keeper wrote the weather in a thick ledger every morning.".into(), stream: None, source: Vec::new(), encoder_attention: Vec::new(), encoder_norms: Vec::new(), encoder_seconds: 0.0, tokens: Vec::new(), hover_target: None, sync: Default::default(), run_next: false, settings: Default::default(), result: None }
    }
}

impl Translate {
    fn start(&mut self, model: Arc<Seq2Seq>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.tokens.clear();
        self.source.clear();
        self.result = None;
        self.settings.running.clear();
        self.settings.finished.clear();
        let (g, text, src) = self.settings.prepare(&model, &self.input);
        self.stream = Some(
            Stream::spawn_model(move |send, p| {
                p.set(0.0, tr("Encoding the sentence"));
                let r = model.generate_live(&text, src.as_deref(), &g, |e| {
                    let ok = match e {
                        Event::Encoded(enc) => {
                            let mean: Vec<Vec<f32>> = enc.attention.iter().map(|a| mean_heads(a, enc.pieces.len())).collect();
                            send(TEvent::Encoded { source: enc.pieces.clone(), attention: mean, norms: enc.norms.clone(), seconds: enc.seconds })
                        }
                        Event::Step(info) => {
                            p.set(0.5, trf("Writing token {}", &[&info.position]));
                            let tok = ttok(&model, info.step, &info.probe.cloned().unwrap_or_default(), info.seconds);
                            let beams = |b: &[modeldive_engine::seq2seq::Beam]| b.iter().map(|b| (model.detokenize(&b.ids), b.score)).collect::<Vec<_>>();
                            send(TEvent::Token(Box::new(tok))) && (g.num_beams <= 1 || send(TEvent::Beams(beams(info.running), beams(info.finished))))
                        }
                    };
                    if ok {
                        Flow::Continue
                    } else {
                        Flow::Stop
                    }
                });
                match r {
                    Ok((_, out)) => {
                        // Beam search: the chips so far followed the leading beam at each step;
                        // replay the chosen beam so they show the final sequence.
                        if g.num_beams > 1 && !out.ids.is_empty() {
                            let (_, ids) = model.tokenize_lang(&text, src.as_deref());
                            if let Ok(steps) = model.replay(&ids, g.decoder_start, &out.ids) {
                                let toks = steps.iter().map(|(st, pr)| ttok(&model, st, pr, 0.0)).collect();
                                send(TEvent::Final(toks));
                            }
                        }
                        send(TEvent::Done(model.detokenize(&out.ids)));
                    }
                    Err(e) => {
                        send(TEvent::Failed(e.to_string()));
                    }
                }
            }, TEvent::Failed)
            .named(&tr("Text to text")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                TEvent::Encoded { source, attention, norms, seconds } => {
                    self.source = source;
                    self.encoder_attention = attention;
                    self.encoder_norms = norms;
                    self.encoder_seconds = seconds;
                }
                TEvent::Token(t) => self.tokens.push(*t),
                TEvent::Beams(running, finished) => {
                    self.settings.running = running;
                    self.settings.finished = finished;
                }
                TEvent::Final(toks) => {
                    // Keep each step's timing; the replay only knows the tokens.
                    let secs: Vec<f64> = self.tokens.iter().map(|t| t.seconds).collect();
                    self.tokens = toks;
                    for (t, s) in self.tokens.iter_mut().zip(secs) {
                        t.seconds = s;
                    }
                }
                TEvent::Done(text) => self.result = Some(text),
                TEvent::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn output(&self) -> String {
        if let Some(r) = &self.result {
            return r.clone();
        }
        if let Some((best, _)) = self.settings.running.first() {
            return best.clone();
        }
        let s: String = self.tokens.iter().map(|t| t.text.as_str()).filter(|t| *t != "</s>").collect::<Vec<_>>().join("");
        s.replace('▁', " ").trim().to_string()
    }
}

/// One target-token chip from a decoder step and its probe.
fn ttok(model: &Seq2Seq, step: &modeldive_engine::inspect::Step, probe: &modeldive_engine::seq2seq::Probe, seconds: f64) -> TTok {
    let src = probe.cross_attention.first().map_or(0, |a| a.len() / model.heads.max(1));
    TTok {
        text: model.token(step.token).to_string(),
        p: step.probability,
        alternatives: step.alternatives.iter().map(|(t, p)| (model.token(*t).to_string(), *p)).collect(),
        cross: probe.cross_attention.iter().map(|a| mean_rows(a, src)).collect(),
        lens: model.lens(probe).iter().map(|(t, p)| (model.token(*t).to_string(), *p)).collect(),
        seconds,
    }
}

/// Average `heads × n × n` (or `heads × n`) attention over heads.
fn mean_heads(a: &[f32], n: usize) -> Vec<f32> {
    let per = n * n;
    if per == 0 || a.len() < per {
        return Vec::new();
    }
    let heads = a.len() / per;
    let mut out = vec![0f32; per];
    for h in 0..heads {
        for (o, v) in out.iter_mut().zip(&a[h * per..(h + 1) * per]) {
            *o += v / heads as f32;
        }
    }
    out
}

fn mean_rows(a: &[f32], n: usize) -> Vec<f32> {
    if n == 0 || a.len() < n {
        return Vec::new();
    }
    let heads = a.len() / n;
    let mut out = vec![0f32; n];
    for h in 0..heads {
        for (o, v) in out.iter_mut().zip(&a[h * n..(h + 1) * n]) {
            *o += v / heads as f32;
        }
    }
    out
}

impl View for Translate {
    fn name(&self) -> &'static str {
        mark("Text to text")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Translate, summarise or prompt an encoder-decoder model and watch the decoder read the source: beams, cross-attention, layer guesses and confidence")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::Translation
    }
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        if self.tokens.is_empty() {
            return Json::Null;
        }
        let toks = self.tokens.iter().enumerate().map(|(i, t)| {
            // The source word this token read most, in the last layer.
            let read = t.cross.last().and_then(|c| (0..c.len().min(self.source.len())).max_by(|a, b| c[*a].total_cmp(&c[*b])).map(|k| (self.source[k].clone(), c[k])));
            obj! { "index" => i, "token" => t.text.clone(), "chance" => f64::from(t.p), "seconds" => t.seconds, "reads_most" => read.as_ref().map(|r| r.0.clone()), "share_of_reading" => read.map(|r| f64::from(r.1)) }
        });
        obj! { "input" => self.input.clone(), "output" => self.output(), "source" => Json::Array(self.source.iter().map(|s| Json::from(s.clone())).collect()), "tokens" => Json::Array(toks.collect()) }
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn reset(&mut self) {
        *self = Translate::default();
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, _ctx: &Ctx) -> String {
        if self.tokens.is_empty() {
            return "Translate view: nothing translated yet.".into();
        }
        let mut s = format!("Translate view. Source: \"{}\" ({} pieces). Output: \"{}\". ", self.input, self.source.len(), self.output());
        let unsure: Vec<String> = self.tokens.iter().filter(|t| t.p < 0.5).take(8).map(|t| format!("“{}” {:.0}%", t.text, t.p * 100.0)).collect();
        if !unsure.is_empty() {
            s.push_str(&format!("Unsure tokens: {}. ", unsure.join(", ")));
        }
        for (i, t) in self.tokens.iter().enumerate().take(12) {
            if let Some(cross) = t.cross.last() {
                let mut order: Vec<usize> = (0..cross.len().min(self.source.len())).collect();
                order.sort_by(|a, b| cross[*b].total_cmp(&cross[*a]));
                let top: Vec<String> = order.iter().take(3).map(|&k| format!("{} {:.0}%", self.source[k], cross[k] * 100.0)).collect();
                s.push_str(&format!("token {i} “{}” reads {}; ", t.text, top.join(", ")));
            }
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Run the text-to-text model"), "Encoder-decoder models (Marian, T5, BART, NLLB…): translate, summarise or answer a text; the context then holds the output.").str("prompt", "The input text.").req().int("beams", "Beam search width.").range(1.0, 8.0).choice("task", "What to do with the text.", &["translate", "summarise", "summarize", "prompt"]).long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action == "run" {
            // {"prompt": text, "beams": n, "task": "translate"|"summarise"|"prompt"}
            self.input = args.get("prompt").and_then(modeldive_core::Json::as_str).unwrap_or("").to_string();
            if let Some(b) = args.get("beams").and_then(modeldive_core::Json::as_f64) {
                self.settings.beams = b.clamp(1.0, 8.0) as f32;
            }
            use super::t2t_controls::Task;
            self.settings.task = match args.get("task").and_then(modeldive_core::Json::as_str) {
                Some("translate") => Some(Task::Translate),
                Some("summarise" | "summarize") => Some(Task::Summarize),
                Some("prompt") => Some(Task::Prompt),
                _ => self.settings.task,
            };
            self.run_next = true;
            return Some("ready".into());
        }
        None
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(p) = &target.prompt {
            self.input = p.clone();
        }
        self.run_next |= target.run;
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.pump(ctx);
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.translator();
        let Some(model) = loading(ui, r, runner, &tr("Loading the translator")) else { return };
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let (row, rest) = rest.take_top(34.0);
        self.settings.draw(ui, &model, row.pad(0.0, 4.0, 0.0, 0.0));
        let go_label = if self.settings.task(&model) == super::t2t_controls::Task::Translate { tr("Translate") } else { tr("Run") };
        let go_w = ui.button_width(&go_label).max(ui.button_width(&tr("Stop"))).max(110.0);
        let (go, field) = bar.take_right(go_w);
        self.sync.pull(&ctx.ws, &mut self.input);
        let entered = ui.text_field(id("tr-input"), field.pad(0.0, 3.0, 10.0, 3.0), &mut self.input, &tr("Text for the model (a sentence to translate, an article to summarise, a question)"));
        self.sync.push(&mut ctx.ws, &self.input);
        let entered = entered || std::mem::take(&mut self.run_next);
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &go_label, ButtonKind::Primary) || entered || (self.tokens.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some()) {
            self.start(model.clone());
        }
        let r = rest.pad(0.0, 8.0, 0.0, 0.0);
        // The stage keeps its own geometry in right-to-left languages.
        ui.state.rtl = false;
        let last = self.tokens.last();
        let items = [
            (mark("Encoder"), trf("{} layers", &[&model.encoder_layers()])),
            (mark("Decoder"), trf("{} layers", &[&model.decoder_layers()])),
            (mark("Source"), trf("{} pieces", &[&self.source.len()])),
            (mark("Written"), self.tokens.len().to_string()),
            (mark("Beams"), (self.settings.beams.max(1.0) as usize).to_string()),
            (mark("Took"), format!("{:.0} ms", self.encoder_seconds * 1000.0)),
            (mark("Step"), last.map(|t| format!("{:.0} ms", t.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let inner = stage(ui, r, &items, &if self.stream.is_some() { tr("● writing") } else if self.tokens.is_empty() { tr("ready") } else { tr("done") }, self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        let (top, bottom) = inner.take_top(inner.h * 0.58);
        // Right of the output: the beams (when there is room).
        let (beams, top) = if top.w > 700.0 { top.take_right(top.w * 0.34) } else { (Rect::new(top.right(), top.y, 0.0, 0.0), top) };
        if beams.w > 0.0 {
            super::t2t_controls::beams_panel(ui, &self.settings, beams.pad(8.0, 0.0, 0.0, 0.0));
        }
        // Output.
        let out = self.output();
        ui.canvas.fill_rect(Rect::new(top.x, top.y, 3.0, 40.0), c(ORANGE));
        ui.label(Rect::new(top.x + 12.0, top.y, top.w - 12.0, 20.0), &if self.tokens.is_empty() { tr("READY") } else { tr("OUTPUT") }, 14.0, Font::Mono, c(INK));
        // A long output keeps to its three lines (the whole of it is what pointing at it says).
        let out_r = Rect::new(top.x + 12.0, top.y + 26.0, top.w - 12.0, 72.0);
        ui.canvas.push_clip(out_r);
        let out_h = ui.paragraph(out_r, &out, 16.0, Font::Regular, c(INK));
        ui.canvas.pop_clip();
        if out_h > out_r.h {
            ui.tooltip(out_r, out.clone());
        }
        // Source pieces with heat from the hovered (or newest) target token.
        // Hover shows a token for a moment; a click (or the shared token) keeps it.
        let focus = self.hover_target.filter(|&i| i < self.tokens.len()).or(ctx.ws.token.filter(|&i| i < self.tokens.len())).or(self.tokens.len().checked_sub(1));
        let layers = model.decoder_layers();
        let layer = ctx.ws.layer_in(layers).unwrap_or(layers.saturating_sub(1));
        if !self.tokens.is_empty() {
            let mut target = crate::workspace::Target::new().layer(layer).prompt(&self.input);
            target.token = focus;
            let mut choices = media_hand_offs(&target, "attention");
            // The source text goes on to the views that read one; the output to the encoders and chat.
            let source = crate::workspace::Target::new().prompt(&self.input);
            let output = crate::workspace::Target::new().prompt(&self.output());
            choices.extend([(mark("Tokenizer"), source.clone()), (mark("Live"), source.clone()), (mark("Hardware"), source), (mark("Benchmark"), target.clone()), (mark("Encode"), output.clone()), (mark("Chat"), output)]);
            let ow = crate::components::open_in_width(ui);
            crate::components::open_in_menu(ui, ctx, Rect::new(top.right() - ow, top.y, ow, 22.0), None, id("tr-open-in"), &choices);
        }
        let cross: Vec<f32> = focus.and_then(|i| self.tokens[i].cross.get(layer).cloned()).unwrap_or_default();
        let mut y = top.y + 100.0;
        ui.label(Rect::new(top.x, y, top.w, 16.0), &tr("SOURCE · heat shows what the chosen target token reads"), 9.5, Font::Bold, c(MUTED));
        y += 22.0;
        let mut x = top.x;
        for (k, piece) in self.source.iter().enumerate() {
            let w = ui.text_width(piece, 12.0, Font::Mono) + 12.0;
            if x + w > top.right() {
                x = top.x;
                y += 26.0;
            }
            let chip = Rect::new(x, y, w, 22.0);
            let a = cross.get(k).copied().unwrap_or(0.0);
            ui.canvas.fill_round_rect(chip, 4.0, c(PANEL).mix(c(ORANGE), (a * 2.0).min(1.0)));
            ui.label_center(chip, piece, 12.0, Font::Mono, c(INK));
            if a > 0.0 {
                ui.tooltip(chip, trf("{}: {}% of the attention", &[&piece, &format!("{:.1}", a * 100.0)]));
            }
            x += w + 4.0;
        }
        y += 34.0;
        // Target tokens, coloured by confidence; hover picks one.
        ui.label(Rect::new(top.x, y, top.w, 16.0), &tr("TARGET · hover a token"), 9.5, Font::Bold, c(MUTED));
        y += 22.0;
        let mut x = top.x;
        let mut hover = None;
        for (i, tk) in self.tokens.iter().enumerate() {
            let w = ui.text_width(&tk.text, 12.0, Font::Mono) + 12.0;
            if x + w > top.right() {
                x = top.x;
                y += 26.0;
            }
            if y + 22.0 > top.bottom() {
                break;
            }
            let chip = Rect::new(x, y, w, 22.0);
            let col = if tk.p < 0.5 { c(PINK) } else { c(TEAL) };
            let on = focus == Some(i);
            ui.canvas.fill_round_rect(chip, 4.0, col.with_alpha(if on { 0.5 } else { 0.18 }));
            if on {
                ui.canvas.stroke_round_rect(chip, 4.0, 1.0, col);
            }
            ui.label_center(chip, &tk.text, 12.0, Font::Mono, c(INK));
            if ui.clicked(chip) {
                ctx.ws.token = Some(i);
            }
            if ui.hover(chip) {
                hover = Some(i);
                let alts: Vec<String> = tk.alternatives.iter().skip(1).take(4).map(|(s, p)| format!("{s} {:.0}%", p * 100.0)).collect();
                ui.tip_here(trf("“{}” {}% sure\nalso weighed: {}", &[&tk.text, &format!("{:.0}", tk.p * 100.0), &alts.join(", ")]));
            }
            x += w + 4.0;
        }
        self.hover_target = hover;

        // Bottom panels: cross-attention map, layer guesses, encoder self-attention, confidence.
        let cols = bottom.pad(0.0, 8.0, 0.0, 0.0).columns(4, 6.0);
        let a = panel(ui, cols[0], &tr("CROSS-ATTENTION · target rows × source columns"));
        if !self.tokens.is_empty() && !self.source.is_empty() {
            let rows = self.tokens.len();
            let colsn = self.source.len();
            let mut values = vec![0f32; rows * colsn];
            for (i, tk) in self.tokens.iter().enumerate() {
                if let Some(cr) = tk.cross.get(layer) {
                    for (k, v) in cr.iter().take(colsn).enumerate() {
                        values[i * colsn + k] = *v;
                    }
                }
            }
            let (ctl, map) = a.take_top(22.0);
            ui.label(Rect::new(ctl.x, ctl.y, 50.0, 20.0), &tr("layer"), 10.0, Font::Mono, c(MUTED));
            let mut lv = layer as f32;
            if ui.slider(id("tr-layer"), Rect::new(ctl.x + 44.0, ctl.y, (ctl.w - 90.0).max(40.0), 20.0), &mut lv, 0.0, layers.saturating_sub(1) as f32) {
                ctx.ws.layer = Some((lv.round() as usize).min(layers.saturating_sub(1)));
            }
            ui.label_right(Rect::new(ctl.x, ctl.y, ctl.w, 20.0), &format!("L{layer}"), 10.0, Font::Mono, c(INK));
            ui.canvas.draw_image(&heat(&values, c(ORANGE), 0.7), colsn, rows, map, false);
            if ui.hover(map) {
                let col = (((ui.input.mouse.0 - map.x) / map.w) * colsn as f32) as usize;
                let row = (((ui.input.mouse.1 - map.y) / map.h) * rows as f32) as usize;
                if row < rows && col < colsn {
                    ui.tip_here(trf("“{}” reads “{}”: {}%", &[&self.tokens[row].text, &self.source[col], &format!("{:.1}", values[row * colsn + col] * 100.0)]));
                    self.hover_target = Some(row);
                }
            }
        }
        let a = panel(ui, cols[1], &tr("LAYER GUESSES · newest token"));
        if let Some(tk) = focus.map(|i| &self.tokens[i]) {
            let rh = (a.h / tk.lens.len().max(1) as f32).min(26.0);
            for (k, (g, p)) in tk.lens.iter().enumerate() {
                let y = a.y + k as f32 * rh;
                ui.label(Rect::new(a.x, y, 36.0, 13.0), &format!("L{k}"), 9.0, Font::Mono, c(MUTED));
                ui.label(Rect::new(a.x + 36.0, y, a.w - 76.0, 13.0), g, 9.5, Font::Mono, if g == &tk.text { c(TEAL) } else { c(INK) });
                ui.label_right(Rect::new(a.x, y, a.w, 13.0), &format!("{:.0}%", p * 100.0), 9.0, Font::Mono, c(MUTED));
                ui.canvas.fill_rect(Rect::new(a.x, y + 14.0, a.w * p, 3.0), c(BLUE));
            }
        }
        let a = panel(ui, cols[2], &tr("ENCODER · self-attention, last layer"));
        if let Some(att) = self.encoder_attention.last() {
            let n = self.source.len();
            if att.len() >= n * n && n > 0 {
                ui.canvas.draw_image(&heat(att, c(BLUE), 0.6), n, n, a, false);
                if ui.hover(a) {
                    let col = (((ui.input.mouse.0 - a.x) / a.w) * n as f32) as usize;
                    let row = (((ui.input.mouse.1 - a.y) / a.h) * n as f32) as usize;
                    if row < n && col < n {
                        ui.tip_here(trf("“{}” looks at “{}”: {}%", &[&self.source[row], &self.source[col], &format!("{:.1}", att[row * n + col] * 100.0)]));
                    }
                }
            }
        }
        let a = panel(ui, cols[3], &tr("CONFIDENCE"));
        if !self.tokens.is_empty() {
            let pts: Vec<(f32, f32)> = self.tokens.iter().enumerate().map(|(i, tk)| (a.x + i as f32 / (self.tokens.len().max(2) - 1) as f32 * a.w, a.y + (1.0 - tk.p) * (a.h - 16.0))).collect();
            ui.canvas.fill_under(&pts, a.bottom() - 16.0, c(GOLD).with_alpha(0.15));
            ui.canvas.polyline(&pts, 1.4, c(GOLD));
            let mean = self.tokens.iter().map(|t| t.p).sum::<f32>() / self.tokens.len() as f32;
            ui.label(Rect::new(a.x, a.bottom() - 14.0, a.w, 14.0), &trf("mean {}% · unsure {}", &[&format!("{:.0}", mean * 100.0), &self.tokens.iter().filter(|t| t.p < 0.5).count()]), 9.0, Font::Mono, c(MUTED));
        }
        let _ = t;
    }
}

// ---------------------------------------------------------------------------------------------
// Listen (speech to text)

struct LTok {
    piece: String,
    p: f32,
    /// Best guess of when it was said, in seconds from the start of the window.
    at: f32,
    /// Alignment-head attention over the 1500 frames.
    alignment: Vec<f32>,
    window: usize,
    seconds: f64,
}

enum LEvent {
    Loaded(Arc<Vec<f32>>),
    Mel { window: usize, mel: Vec<f32>, bins: usize, frames: usize, audio_frames: usize },
    Encoder { layer: usize, layers: usize, norm: f32 },
    Language(String, f32, Vec<(String, f32)>),
    Token(Box<LTok>),
    Done(Box<whisper::Transcript>),
    Failed(String),
}

pub struct Listen {
    path: String,
    choosing: bool,
    samples: Option<Arc<Vec<f32>>>,
    stream: Option<Stream<LEvent>>,
    mel: Option<(usize, Vec<u32>, usize, usize, usize)>,
    encoder: Vec<f32>,
    encoder_layers: usize,
    language: Option<(String, f32, Vec<(String, f32)>)>,
    tokens: Vec<LTok>,
    text: String,
    translate: bool,
    hover: Option<usize>,
    files: crate::workspace::FileSync,
    run_next: bool,
    offered: bool,
    /// Whisper: write timestamp tokens (segments).
    timestamps: bool,
    segments: Vec<(f32, f32, String)>,
    words: Vec<modeldive_engine::speech::Word>,
    /// Audio encoders (wav2vec 2.0 family, AST): their own stage.
    enc: super::listen_enc::ListenEnc,
    /// CLAP: zero-shot labels and audio–text similarity.
    pub(crate) clap: super::listen_clap::ListenClap,
    /// EnCodec on its own: encode → tokens → decode.
    pub(crate) codec: super::listen_codec::ListenCodec,
}

impl Default for Listen {
    fn default() -> Self {
        Listen {
            path: std::env::var("MODELDIVE_FILE").unwrap_or_default(),
            choosing: false,
            samples: None,
            stream: None,
            mel: None,
            encoder: Vec::new(),
            encoder_layers: 0,
            language: None,
            tokens: Vec::new(),
            text: String::new(),
            translate: false,
            hover: None,
            files: Default::default(),
            run_next: false,
            offered: false,
            timestamps: std::env::var_os("MODELDIVE_TIMESTAMPS").is_some(),
            segments: Vec::new(),
            words: Vec::new(),
            enc: Default::default(),
            clap: Default::default(),
            codec: Default::default(),
        }
    }
}

impl Listen {
    fn start(&mut self, model: Arc<Whisper>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.tokens.clear();
        self.text.clear();
        self.mel = None;
        self.encoder.clear();
        self.language = None;
        self.segments.clear();
        self.words.clear();
        let path = std::path::PathBuf::from(&self.path);
        let translate = self.translate;
        let timestamps = self.timestamps;
        self.stream = Some(
            Stream::spawn_model(move |send, p| {
                p.set(0.05, tr("Decoding the audio"));
                let samples = match modeldive_engine::audio::load(&path) {
                    Ok(s) => Arc::new(s),
                    Err(e) => {
                        send(LEvent::Failed(e.to_string()));
                        return;
                    }
                };
                send(LEvent::Loaded(samples.clone()));
                let options = whisper::Options { task: if translate { whisper::Task::Translate } else { whisper::Task::Transcribe }, timestamps, ..Default::default() };
                let r = model.transcribe_live(&samples, &options, |ev| {
                    let ok = match ev {
                        whisper::Event::Mel { window, mel, bins, frames, audio_frames } => {
                            p.set(0.1, tr("Listening: spectrogram"));
                            send(LEvent::Mel { window: *window, mel: mel.to_vec(), bins: *bins, frames: *frames, audio_frames: *audio_frames })
                        }
                        whisper::Event::EncoderLayer { layer, layers, norms, .. } => {
                            p.set(0.1 + 0.4 * (*layer + 1) as f32 / *layers as f32, trf("Encoder layer {} of {}", &[&(layer + 1), &layers]));
                            send(LEvent::Encoder { layer: *layer, layers: *layers, norm: norms.iter().sum::<f32>() / norms.len().max(1) as f32 })
                        }
                        whisper::Event::Language { code, probability, top } => send(LEvent::Language(code.to_string(), *probability, top.to_vec())),
                        whisper::Event::Probe { .. } => true,
                        whisper::Event::Token { step, live } => {
                            p.set(0.5 + 0.5 * (live.position as f32 / 224.0).min(1.0), trf("Writing: {}", &[&live.text.chars().rev().take(40).collect::<String>().chars().rev().collect::<String>()]));
                            let at = peak(&live.alignment) as f32 * 0.02;
                            send(LEvent::Token(Box::new(LTok { piece: live.piece.clone(), p: step.probability, at, alignment: live.alignment.clone(), window: live.window, seconds: live.seconds })))
                        }
                    };
                    if ok {
                        Flow::Continue
                    } else {
                        Flow::Stop
                    }
                });
                match r {
                    Ok(t) => {
                        send(LEvent::Done(Box::new(t)));
                    }
                    Err(e) => {
                        send(LEvent::Failed(e.to_string()));
                    }
                }
            }, LEvent::Failed)
            .named(&tr("Listen")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                LEvent::Loaded(s) => self.samples = Some(s),
                LEvent::Mel { window, mel, bins, frames, audio_frames } => {
                    // Rows are mel bands, low at the bottom: flip for the picture.
                    let lo = mel.iter().cloned().fold(f32::MAX, f32::min);
                    let hi = mel.iter().cloned().fold(f32::MIN, f32::max);
                    let mut img = vec![0u32; bins * frames];
                    for b in 0..bins {
                        for f in 0..frames {
                            let v = ((mel[b * frames + f] - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                            img[(bins - 1 - b) * frames + f] = pixel(c(0x0a0c12).mix(c(BLUE), v * 0.8).mix(c(GOLD), v.powi(3)));
                        }
                    }
                    self.mel = Some((window, img, bins, frames, audio_frames));
                    self.encoder.clear();
                }
                LEvent::Encoder { layer, layers, norm } => {
                    self.encoder_layers = layers;
                    if self.encoder.len() <= layer {
                        self.encoder.resize(layer + 1, 0.0);
                    }
                    self.encoder[layer] = norm;
                }
                LEvent::Language(code, p, top) => self.language = Some((code, p, top)),
                // Timestamp tokens (empty pieces) are segment marks, not words.
                LEvent::Token(t) if t.piece.is_empty() => {}
                LEvent::Token(t) => {
                    self.text.push_str(&t.piece);
                    self.tokens.push(*t);
                }
                LEvent::Done(t) => {
                    self.text = t.text;
                    self.segments = t.segments;
                    self.words = t.words;
                }
                LEvent::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }
}

impl Listen {
    /// The page for audio encoders (wav2vec 2.0 / HuBERT / WavLM, AST).
    fn draw_enc(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<modeldive_engine::audio_model::AudioModel>) {
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Listen")).max(ui.button_width(&tr("Stop"))).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::AUDIO);
        if self.path.is_empty() && !std::mem::replace(&mut self.offered, true) {
            self.path = crate::practice_data::example("sound").unwrap_or_default();
            self.run_next = !self.path.is_empty();
        }
        ui.text_field(id("ls-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("An audio file (wav, mp3, m4a, aiff…) — or drop one here"));
        self.files.push(&mut ctx.ws, &self.path);
        let run_next = std::mem::take(&mut self.run_next);
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        use modeldive_engine::audio_model::AudioModel;
        let busy = self.enc.busy() || self.clap.busy() || self.codec.busy();
        let heard = match model.as_ref() {
            AudioModel::Clap(_) => self.clap.scored.is_some(),
            AudioModel::Encodec(_) => self.codec.coded.is_some(),
            _ => self.enc.heard.is_some(),
        };
        if busy {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                self.enc.stop();
                self.clap.stop();
                self.codec.stop();
            }
        } else if (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Listen"), ButtonKind::Primary, !self.path.is_empty()) || run_next || (!heard && !self.path.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) && !self.path.is_empty() {
            match model.as_ref() {
                AudioModel::Clap(m) => self.clap.start(m.clone(), &self.path),
                AudioModel::Encodec(m) => self.codec.start(m.clone(), &self.path),
                _ => self.enc.start(model.clone(), &self.path),
            }
        }
        ui.state.rtl = false;
        let body = rest.pad(0.0, 8.0, 0.0, 0.0);
        match model.as_ref() {
            AudioModel::Clap(m) => {
                let path = self.path.clone();
                self.clap.draw(ui, ctx, body, m, &path);
                return;
            }
            AudioModel::Encodec(m) => {
                self.codec.draw(ui, ctx, body, m);
                return;
            }
            _ => self.enc.draw(ui, ctx, body, &model),
        }
        self.text = self.enc.heard.as_ref().map(|h| h.text.clone()).unwrap_or_default();
    }
}

fn peak(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |acc, (i, &x)| if x > acc.1 { (i, x) } else { acc }).0
}

impl View for Listen {
    fn name(&self) -> &'static str {
        mark("Listen")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Transcribe a recording and watch the model hear it: the spectrogram, the encoder, and where each word was found")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::SpeechToText
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.enc.busy()
    }
    fn reset(&mut self) {
        *self = Listen::default();
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("wav" | "mp3" | "m4a" | "aiff" | "aif" | "flac" | "ogg" | "opus" | "aac"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.path = path.to_string();
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(f) = &target.file {
            self.path = f.clone();
        }
        self.run_next |= target.run;
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "file, translate, running, seconds (audio length), language {code, probability, top}, text, tokens [{piece, probability, time (s)}], encoder_norms.");
        vec![
            A::new("transcribe", mark("Transcribe a recording"), "Transcribe (or translate into English) an audio file and watch the model hear it; the result has the text, the language and each token's time and confidence.").path("file", "The audio file (wav, mp3, m4a, aiff…; default: the one in the view).").bool("translate", "Translate into English instead of transcribing.").long().returns("data", data.clone()),
            A::new("file", mark("Choose the recording"), "Put an audio file in the Listen view without starting.").path("file", "The audio file.").req().returns("data", data.clone()),
            A::new("translate", mark("Translate into English"), "Switch between transcribing and translating into English.").bool("on", "Translate.").req().returns("data", data.clone()),
            A::new("timestamps", mark("Write timestamps"), "Whisper: write timestamp tokens, so the transcript comes in timed segments.").bool("on", "Timestamps.").req().returns("data", data.clone()),
            A::new("frame", mark("Follow a frame"), "wav2vec 2.0 / HuBERT / WavLM: show the attention from the frame nearest this time.").num("seconds", "Time in the recording, in seconds.").req().returns("data", data.clone()),
            A::new("labels", mark("Set the zero-shot labels"), "CLAP: the labels to classify the recording into (and the template each is read through), scored now if a recording was heard.").str("labels", "Labels, one per line (or separated by |).").str("template", "The sentence each label goes into, {} standing for the label (default \"This is a sound of {}.\").").long().returns("data", data.clone()),
            A::new("similarity", mark("Compare a text with the recording"), "CLAP: the cosine between the recording's embedding and any text's.").str("text", "The text.").req().long().returns("data", data.clone()),
            A::new("stop", mark("Stop listening"), "Stop the transcription running in the view.").returns("data", data.clone()),
            A::new("read", mark("Read the transcript"), "The transcript, language and timed tokens, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "transcribe" => {
                if let Some(f) = args.get("file").and_then(Json::as_str) {
                    self.path = f.to_string();
                }
                if let Some(t) = args.get("translate").and_then(Json::as_bool) {
                    self.translate = t;
                }
                if self.path.is_empty() {
                    return None;
                }
                self.run_next = true;
                Some(format!("listening to {}", self.path))
            }
            "file" => {
                self.path = args.get("file").and_then(Json::as_str)?.to_string();
                Some(format!("file {}", self.path))
            }
            "timestamps" => {
                self.timestamps = args.get("on").and_then(Json::as_bool)?;
                Some(if self.timestamps { "timestamps on".into() } else { "timestamps off".into() })
            }
            "frame" => {
                let s = args.get("seconds").and_then(Json::as_f64)? as f32;
                self.enc.follow(s);
                Some(format!("following {s:.2} s"))
            }
            "translate" => {
                self.translate = args.get("on").and_then(Json::as_bool)?;
                Some(if self.translate { "translating into English".into() } else { "transcribing".into() })
            }
            "labels" | "similarity" => {
                self.clap.set(args);
                if !self.path.is_empty() {
                    self.run_next = true;
                }
                Some(if action == "labels" { format!("{} labels", super::listen_clap::label_list(&self.clap.labels).len()) } else { format!("comparing with \"{}\"", self.clap.query) })
            }
            "stop" => {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
                self.enc.stop();
                self.clap.stop();
                self.codec.stop();
                Some("stopped".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let toks: Vec<Json> = self.tokens.iter().filter(|t| !t.piece.starts_with("<|")).take(4096).map(|t| obj! { "piece" => t.piece.clone(), "probability" => t.p as f64, "time" => (t.at + t.window as f32 * 30.0) as f64 }).collect();
        obj! {
            "file" => self.path.clone(), "translate" => self.translate, "running" => self.stream.is_some(),
            "seconds" => self.samples.as_ref().map(|s| s.len() as f64 / 16000.0),
            "language" => self.language.as_ref().map(|(c, p, top)| obj! { "code" => c.clone(), "probability" => *p as f64, "top" => Json::Array(top.iter().take(5).map(|(c, p)| obj! { "code" => c.clone(), "probability" => *p as f64 }).collect()) }),
            "text" => self.text.trim().to_string(), "tokens" => Json::Array(toks),
            "encoder_norms" => Json::Array(self.encoder.iter().map(|v| Json::from(*v as f64)).collect()),
            "timestamps" => self.timestamps,
            "segments" => Json::Array(self.segments.iter().map(|(a, b, t)| obj! { "start" => *a as f64, "end" => *b as f64, "text" => t.clone() }).collect()),
            "words" => Json::Array(self.words.iter().map(|w| obj! { "text" => w.text.clone(), "start" => w.start as f64, "end" => w.end as f64, "confidence" => w.confidence as f64 }).collect()),
            "encoder_model" => self.enc.data(),
            "clap" => self.clap.data(),
            "codec" => self.codec.data(),
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Listen view. File: {}. ", if self.path.is_empty() { "none" } else { &self.path });
        if let Some((code, p, _)) = &self.language {
            s.push_str(&format!("Language {code} ({:.0}%). ", p * 100.0));
        }
        if !self.text.is_empty() {
            s.push_str(&format!("Transcript: \"{}\". ", self.text.trim()));
        }
        let timed: Vec<String> = self.tokens.iter().filter(|t| !t.piece.starts_with("<|")).take(40).map(|t| format!("{}@{:.2}s {:.0}%", t.piece.trim(), t.at + t.window as f32 * 30.0, t.p * 100.0)).collect();
        if !timed.is_empty() {
            s.push_str(&format!("Tokens with time and confidence: {}.", timed.join(" ")));
        }
        if !self.segments.is_empty() {
            let segs: Vec<String> = self.segments.iter().take(20).map(|(a, b, t)| format!("[{a:.2}–{b:.2}] {t}")).collect();
            s.push_str(&format!(" Segments: {}.", segs.join(" ")));
        }
        s.push_str(&self.enc.context());
        s.push_str(&self.clap.context());
        s.push_str(&self.codec.context());
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        if m.audio_runner_kind().is_some() {
            let runner = m.audio();
            let Some(model) = loading(ui, r, runner, &tr("Loading the audio model")) else { return };
            self.draw_enc(ui, ctx, r, model);
            return;
        }
        let runner = m.listener();
        let Some(model) = loading(ui, r, runner, &tr("Loading the speech model")) else { return };
        let t = ui.theme.clone();
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Listen")).max(ui.button_width(&tr("Stop"))).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let option = tr("translate into English");
        let option_w = ui.text_width(&option, 13.0, Font::Regular) + 40.0;
        let (opts, field) = field.take_right(option_w);
        let ts_label = tr("timestamps");
        let ts_w = ui.text_width(&ts_label, 13.0, Font::Regular) + 40.0;
        let (ts_r, field) = field.take_right(ts_w);
        ui.checkbox(Rect::new(ts_r.x, ts_r.y + 8.0, ts_w - 10.0, 24.0), &ts_label, &mut self.timestamps);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::AUDIO);
        if self.path.is_empty() && !std::mem::replace(&mut self.offered, true) {
            self.path = crate::practice_data::example("sound").unwrap_or_default();
            self.run_next = !self.path.is_empty();
        }
        ui.text_field(id("ls-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("An audio file (wav, mp3, m4a, aiff…) — or drop one here"));
        self.files.push(&mut ctx.ws, &self.path);
        let run_next = std::mem::take(&mut self.run_next);
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        ui.checkbox(Rect::new(opts.x, opts.y + 8.0, option_w - 10.0, 24.0), &option, &mut self.translate);
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Listen"), ButtonKind::Primary, !self.path.is_empty()) || run_next || (self.tokens.is_empty() && !self.path.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) && !self.path.is_empty() {
            self.start(model.clone());
        }
        let r = rest.pad(0.0, 8.0, 0.0, 0.0);
        // The stage keeps its own geometry in right-to-left languages.
        ui.state.rtl = false;
        let secs = self.samples.as_ref().map(|s| s.len() as f32 / 16000.0).unwrap_or(0.0);
        let items = [
            (mark("Encoder"), trf("{} layers", &[&model.encoder_layers()])),
            (mark("Decoder"), trf("{} layers", &[&model.decoder_layers()])),
            (mark("Audio"), if secs > 0.0 { format!("{secs:.1} s") } else { "—".into() }),
            (mark("Language"), self.language.as_ref().map(|(c, p, _)| format!("{c} {:.0}%", p * 100.0)).unwrap_or("—".into())),
            (mark("Tokens"), self.tokens.len().to_string()),
            (mark("Step"), self.tokens.last().map(|t| format!("{:.0} ms", t.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() {
            if self.tokens.is_empty() {
                mark("● listening")
            } else {
                mark("● writing")
            }
        } else if self.text.is_empty() {
            mark("ready")
        } else {
            mark("done")
        };
        let inner = stage(ui, r, &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        // Spectrogram with the alignment of the hovered or newest token under it.
        let (spec_r, rest) = inner.take_top((inner.h * 0.34).max(120.0));
        ui.label(Rect::new(spec_r.x, spec_r.y, spec_r.w, 16.0), &tr("WHAT IT HEARS · log-mel spectrogram, 30 s window"), 9.5, Font::Bold, c(MUTED));
        let img_r = Rect::new(spec_r.x, spec_r.y + 20.0, spec_r.w, spec_r.h - 44.0);
        let focus = self.hover.or_else(|| self.tokens.iter().rposition(|t| !t.piece.starts_with("<|")));
        if let Some((window, img, bins, frames, audio_frames)) = &self.mel {
            let shown = (*audio_frames).max(1).min(*frames);
            let shown_w = img_r.w * shown as f32 / *frames as f32;
            // Only the part with sound in it.
            let crop: Vec<u32> = (0..*bins).flat_map(|b| img[b * frames..b * frames + shown].iter().copied()).collect();
            ui.canvas.draw_image(&crop, shown, *bins, Rect::new(img_r.x, img_r.y, shown_w, img_r.h), true);
            // Word positions.
            for (i, tk) in self.tokens.iter().enumerate().filter(|(_, t)| t.window == *window && !t.piece.starts_with("<|")) {
                let x = img_r.x + tk.at / 30.0 * img_r.w;
                let on = focus == Some(i);
                ui.canvas.fill_rect(Rect::new(x, img_r.y, 1.0, img_r.h), (if on { c(ORANGE) } else { c(INK) }).with_alpha(if on { 0.9 } else { 0.25 }));
            }
            if let Some(tk) = focus.map(|i| &self.tokens[i]).filter(|t| t.window == *window) {
                let line_r = Rect::new(img_r.x, img_r.bottom() + 2.0, img_r.w, 20.0);
                let n = tk.alignment.len().max(1);
                let top = tk.alignment.iter().cloned().fold(1e-6, f32::max);
                let pts: Vec<(f32, f32)> = tk.alignment.iter().enumerate().map(|(k, &v)| (line_r.x + k as f32 / n as f32 * line_r.w, line_r.bottom() - v / top * line_r.h)).collect();
                ui.canvas.fill_under(&pts, line_r.bottom(), c(ORANGE).with_alpha(0.25));
                ui.canvas.polyline(&pts, 1.0, c(ORANGE));
                ui.label_right(line_r, &trf("“{}” at {} s", &[&tk.piece.trim(), &format!("{:.2}", tk.at)]), 9.5, Font::Mono, c(ORANGE));
            }
        } else if let Some(s) = &self.samples {
            // Waveform while the spectrogram is being made.
            let n = s.len();
            let cols = img_r.w as usize;
            for x in 0..cols {
                let (a, b) = (x * n / cols, ((x + 1) * n / cols).min(n));
                let amp = s[a..b].iter().fold(0f32, |m, v| m.max(v.abs()));
                let h = amp * img_r.h;
                ui.canvas.fill_rect(Rect::new(img_r.x + x as f32, img_r.y + (img_r.h - h) / 2.0, 1.0, h.max(1.0)), c(BLUE).with_alpha(0.7));
            }
        } else {
            ui.label_center(img_r, &tr("choose a recording and press Listen"), 12.0, Font::Mono, c(MUTED));
        }
        // Transcript tokens: hover for confidence and time.
        let (text_r, panels) = rest.pad(0.0, 8.0, 0.0, 0.0).take_top((rest.h * 0.45).max(80.0));
        ui.canvas.fill_rect(Rect::new(text_r.x, text_r.y, 3.0, 40.0), c(ORANGE));
        ui.label(Rect::new(text_r.x + 12.0, text_r.y, text_r.w - 12.0, 20.0), &if self.tokens.is_empty() { tr("READY") } else { tr("TRANSCRIPT") }, 14.0, Font::Mono, c(INK));
        if !self.text.is_empty() {
            // The transcript can be read by a language model, the file stays shared.
            let target = crate::workspace::Target::new().prompt(self.text.trim());
            let mut choices = media_hand_offs(&crate::workspace::Target::new(), "encoder");
            choices.push((mark("Text to text"), target.clone()));
            let ow = crate::components::open_in_width(ui);
            crate::components::open_in_menu(ui, ctx, Rect::new(text_r.right() - ow, text_r.y, ow, 22.0), None, id("ls-open-in"), &choices);
        }
        let mut x = text_r.x + 12.0;
        let mut y = text_r.y + 28.0;
        let mut hover = None;
        // Right-to-left scripts: byte-level pieces cannot be laid out one by one; show the text whole.
        let rtl_text = self.text.chars().any(|ch| ('\u{0590}'..='\u{08FF}').contains(&ch) || ('\u{FB1D}'..='\u{FEFF}').contains(&ch));
        if rtl_text {
            ui.paragraph(Rect::new(text_r.x + 12.0, y, text_r.w - 24.0, 60.0), self.text.trim(), 15.0, Font::Regular, c(INK));
        }
        for (i, tk) in self.tokens.iter().enumerate() {
            if tk.piece.starts_with("<|") || rtl_text {
                continue;
            }
            let w = ui.text_width(&tk.piece, 14.0, Font::Regular).max(4.0);
            if x + w > text_r.right() {
                x = text_r.x + 12.0;
                y += 24.0;
            }
            let b = Rect::new(x, y, w, 22.0);
            let col = if tk.p < 0.5 { c(PINK) } else { c(INK).mix(c(TEAL), (1.0 - tk.p) * 0.8) };
            if focus == Some(i) {
                ui.canvas.fill_round_rect(b.pad(-2.0, 0.0, -2.0, 0.0), 3.0, c(ORANGE).with_alpha(0.25));
            }
            ui.label(b, &tk.piece, 14.0, Font::Regular, col);
            if ui.hover(b) {
                hover = Some(i);
                ui.tip_here(trf("“{}” · {}% sure · heard at {} s", &[&tk.piece.trim(), &format!("{:.0}", tk.p * 100.0), &format!("{:.2}", tk.at + tk.window as f32 * 30.0)]));
            }
            x += w;
        }
        self.hover = hover;
        if !self.segments.is_empty() && self.stream.is_none() {
            let mut sy = y + 30.0;
            for (a, b, text) in &self.segments {
                if sy + 18.0 > text_r.bottom() {
                    break;
                }
                ui.label(Rect::new(text_r.x + 12.0, sy, 120.0, 18.0), &format!("{a:>6.2}–{b:<6.2}"), 10.5, Font::Mono, c(GOLD));
                ui.label(Rect::new(text_r.x + 130.0, sy, text_r.w - 130.0, 18.0), text, 12.0, Font::Regular, c(INK).with_alpha(0.85));
                sy += 18.0;
            }
        }
        // Panels: encoder progress, language, confidence.
        let cols = panels.columns(3, 6.0);
        let a = panel(ui, cols[0], &tr("ENCODER · mean frame size after each layer"));
        if !self.encoder.is_empty() {
            let top = self.encoder.iter().cloned().fold(1e-6, f32::max);
            let bw = a.w / self.encoder_layers.max(1) as f32;
            for (i, &v) in self.encoder.iter().enumerate() {
                let h = v / top * (a.h - 4.0);
                ui.canvas.fill_rect(Rect::new(a.x + i as f32 * bw, a.bottom() - h, (bw - 1.0).max(1.0), h), c(BLUE).with_alpha(0.8));
            }
        }
        let a = panel(ui, cols[1], &tr("LANGUAGE"));
        if let Some((_, _, top)) = &self.language {
            for (k, (code, p)) in top.iter().take(6).enumerate() {
                let y = a.y + k as f32 * 20.0;
                ui.label(Rect::new(a.x, y, 40.0, 16.0), code, 11.0, Font::Mono, c(INK));
                ui.canvas.fill_rect(Rect::new(a.x + 40.0, y + 4.0, (a.w - 90.0).max(10.0) * p, 8.0), c(GOLD));
                ui.label_right(Rect::new(a.x, y, a.w, 16.0), &format!("{:.1}%", p * 100.0), 10.0, Font::Mono, c(MUTED));
            }
        }
        let a = panel(ui, cols[2], &tr("CONFIDENCE"));
        let words: Vec<&LTok> = self.tokens.iter().filter(|t| !t.piece.starts_with("<|")).collect();
        if !words.is_empty() {
            let pts: Vec<(f32, f32)> = words.iter().enumerate().map(|(i, tk)| (a.x + i as f32 / (words.len().max(2) - 1) as f32 * a.w, a.y + (1.0 - tk.p) * (a.h - 16.0))).collect();
            ui.canvas.fill_under(&pts, a.bottom() - 16.0, c(GOLD).with_alpha(0.15));
            ui.canvas.polyline(&pts, 1.4, c(GOLD));
            let mean = words.iter().map(|t| t.p).sum::<f32>() / words.len() as f32;
            ui.label(Rect::new(a.x, a.bottom() - 14.0, a.w, 14.0), &trf("mean {}% · unsure {}", &[&format!("{:.0}", mean * 100.0), &words.iter().filter(|t| t.p < 0.5).count()]), 9.0, Font::Mono, c(MUTED));
        }
        let _ = t;
    }
}

// ---------------------------------------------------------------------------------------------
// See (vision encoders)

enum VEvent {
    Picture { width: usize, height: usize, pixels: Vec<u32>, grid_h: usize, grid_w: usize },
    Layer(Layer),
    Done(Encoding),
    Failed(String),
}

pub struct See {
    path: String,
    choosing: bool,
    stream: Option<Stream<VEvent>>,
    picture: Option<(usize, usize, Vec<u32>)>,
    grid: (usize, usize),
    layers: Vec<Layer>,
    encoding: Option<Encoding>,
    focus: Option<(usize, usize)>,
    files: crate::workspace::FileSync,
    run_next: bool,
    offered: bool,
    show_norms: bool,
    /// Image classifiers and encoders (ViT family) get their own page.
    vit: super::see_vit::SeeVit,
    /// Two-tower image–text models (CLIP, SigLIP).
    clip: super::see_clip::SeeClip,
    /// Vision-language models (SmolVLM, LLaVA, Qwen2-VL, PaliGemma): ask about a picture.
    look: super::look::Look,
}

impl Default for See {
    fn default() -> Self {
        See { path: std::env::var("MODELDIVE_FILE").unwrap_or_default(), choosing: false, stream: None, picture: None, grid: (0, 0), layers: Vec::new(), encoding: None, focus: None, show_norms: false, files: Default::default(), run_next: false, offered: false, vit: super::see_vit::SeeVit::new(), clip: Default::default(), look: super::look::Look::new() }
    }
}

impl See {
    fn start(&mut self, model: Arc<Vision>) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.layers.clear();
        self.encoding = None;
        let path = std::path::PathBuf::from(&self.path);
        let focus = self.focus.map(|(r, c)| Focus::Patch(r, c)).unwrap_or(Focus::Average);
        self.stream = Some(
            Stream::spawn_model(move |send, p| {
                p.set(0.05, tr("Decoding the picture"));
                let image = match modeldive_engine::image::open(&path) {
                    Ok(i) => i,
                    Err(e) => {
                        send(VEvent::Failed(e.to_string()));
                        return;
                    }
                };
                let prepared = match model.prepare(&image, &Default::default()) {
                    Ok(p) => p,
                    Err(e) => {
                        send(VEvent::Failed(e.to_string()));
                        return;
                    }
                };
                // The resized picture, as the model sees it.
                let shown = image.resize(prepared.width, prepared.height);
                let pixels: Vec<u32> = shown.rgb.chunks(3).map(|px| 0xFF00_0000 | ((px[0].clamp(0.0, 255.0) as u32) << 16) | ((px[1].clamp(0.0, 255.0) as u32) << 8) | px[2].clamp(0.0, 255.0) as u32).collect();
                send(VEvent::Picture { width: prepared.width, height: prepared.height, pixels, grid_h: prepared.grid_h, grid_w: prepared.grid_w });
                let r = model.encode_prepared(&prepared, focus, |layer| {
                    p.set(0.1 + 0.9 * (layer.layer + 1) as f32 / layer.layers as f32, trf("Layer {} of {}", &[&(layer.layer + 1), &layer.layers]));
                    send(VEvent::Layer(layer.clone()));
                });
                match r {
                    Ok(e) => {
                        send(VEvent::Done(e));
                    }
                    Err(e) => {
                        send(VEvent::Failed(e.to_string()));
                    }
                }
            }, VEvent::Failed)
            .named(&tr("See")),
        );
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let open = s.open;
        for ev in std::mem::take(&mut s.items) {
            match ev {
                VEvent::Picture { width, height, pixels, grid_h, grid_w } => {
                    self.picture = Some((width, height, pixels));
                    self.grid = (grid_h, grid_w);
                }
                VEvent::Layer(l) => self.layers.push(l),
                VEvent::Done(e) => self.encoding = Some(e),
                VEvent::Failed(e) => ctx.notice = Some((e, 0.0)),
            }
        }
        if !open {
            self.stream = None;
        }
    }
}

impl View for See {
    fn name(&self) -> &'static str {
        mark("See")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Show the model a picture and watch each layer: which patches it attends to, and how its features grow")
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn scene(&self, ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        use crate::xr::families::{map_stack, stats, MapLayer};
        let name = ctx.model.as_ref()?.name();
        let labels = ctx.model.as_ref().and_then(|m| m.vit.as_ref()).and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|v| v.labels.clone()).unwrap_or_default();
        if let Some(s) = self.vit.xr_scene(&name, ctx.ws.layer, &labels) {
            return Some(s);
        }
        if self.layers.is_empty() {
            return None;
        }
        let (gh, gw) = self.grid;
        let stack: Vec<MapLayer> = self.layers.iter().map(|l| MapLayer { label: format!("L{}", l.layer), rows: gh, cols: gw, values: if self.show_norms { l.norms.clone() } else { l.attention.clone() }, heads: Vec::new(), info: format!("{} {} · norms {}", tr("attention"), stats(&l.attention), stats(&l.norms)), pick: crate::xr::scene::Pick { layer: Some(l.layer), ..Default::default() } }).collect();
        Some(map_stack("See", "vision", &name, &stack, ctx.ws.layer, None))
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::VisionEncoder
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.vit.busy() || self.clip.busy() || self.look.busy()
    }
    fn reset(&mut self) {
        *self = See::default();
    }
    fn wants_path(&self) -> bool {
        self.choosing || self.vit.choosing || self.clip.choosing || self.clip.vit.choosing || self.look.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
        self.vit.choosing = false;
        self.clip.choosing = false;
        self.clip.vit.choosing = false;
        self.look.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("png" | "jpg" | "jpeg" | "bmp" | "webp" | "gif" | "tif" | "tiff" | "heic" | "heif"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.vit.choosing = false;
        self.path = path.to_string();
        self.vit.path = path.to_string();
        self.clip.choosing = false;
        self.clip.vit.choosing = false;
        self.clip.path = path.to_string();
        self.clip.vit.path = path.to_string();
        self.look.choosing = false;
        self.look.path = path.to_string();
        self.look.attach(path);
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            if let Some(f) = args.get("file").and_then(modeldive_core::Json::as_str) {
                self.look.path = f.to_string();
                self.look.attach(f);
            }
            return match action {
                "ask" => {
                    self.look.ask(args.get("question").and_then(modeldive_core::Json::as_str).unwrap_or("Describe this picture."));
                    Some("asking".into())
                }
                "picture" => Some("attached".into()),
                "inside" => self.look.act_inside(args),
                _ => None,
            };
        }
        if ctx.model.as_ref().is_some_and(|m| m.contrastive) {
            if let Some(f) = args.get("file").and_then(modeldive_core::Json::as_str) {
                ctx.ws.file = Some(f.to_string());
            }
            return self.clip.act(action, args);
        }
        if action == "look" && ctx.model.as_ref().is_some_and(|m| m.image_classifier) {
            return Some(self.vit.look(args));
        }
        None
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("zeroshot", mark("Zero-shot labels"), "CLIP/SigLIP models: the probability of each label for a picture.").list("labels", "Candidate labels.").str("template", "Prompt template, e.g. \"a photo of a {}.\"").path("file", "The picture.").long().kinds(&["vision"]),
            A::new("similarity", mark("Picture–text similarity"), "CLIP/SigLIP models: cosine similarity between pictures and texts.").list("pictures", "Picture paths.").list("texts", "Texts.").long().kinds(&["vision"]),
            A::new("heatmap", mark("Heat map"), "CLIP/SigLIP models: where in a picture a text matches (patch–text similarity, approximate).").str("query", "The text.").str("prompt", "Same as query.").path("file", "The picture.").long().kinds(&["vision"]),
            A::new("attention", mark("Picture attention"), "CLIP/SigLIP models: the image tower's patch attention for a picture.").path("file", "The picture.").long().kinds(&["vision"]),
            A::new("ask", mark("Ask about the picture"), "Vision-language models: ask a question about a picture; the answer streams into the view's context.").str("question", "The question.").path("file", "The picture.").long().kinds(&["vision"]),
            A::new("inside", mark("Look inside the answer"), "Vision-language models: look inside the last answer — attention from the answer to the picture, the logit lens on image tokens, occlusion attribution (a background job) or the connector's nearest words. Only the fields given change.").str("mode", "attention, lens, occlusion or connector.").int("layer", "Layer (-1 = all layers for attention; 0 = input rows for the lens).").int("head", "Head (-1 = all heads).").int("token", "Answer token (-1 = all).").int("grid", "Occlusion grid, 2 to 16.").bool("global", "Show the global image's tokens (SmolVLM tiles, LLaVA-NeXT).").bool("run", "Occlusion: start the run (default true).").kinds(&["vision"]),
            A::new("look", mark("Ask a patch or the class token"), "Image transformers (ViT, DeiT, DINOv2…): choose whose attention is shown — a patch (row, col) or the class token — and one head or all of them, then look at the picture again.").int("row", "Patch row.").int("col", "Patch column.").bool("class", "Ask the class token instead of a patch.").int("head", "One head (−1 = all heads averaged).").path("file", "The picture.").kinds(&["vision"]),
            A::new("picture", mark("Attach a picture"), "Vision-language models: attach a picture to the next question.").path("file", "The picture.").kinds(&["vision"]),
        ]
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(f) = &target.file {
            self.path = f.clone();
            self.vit.path = f.clone();
            self.clip.path = f.clone();
            self.look.path = f.clone();
        }
        self.run_next |= target.run;
        self.vit.run_next |= target.run;
        self.clip.run_next |= target.run;
    }
    fn context(&self, ctx: &Ctx) -> String {
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            return self.look.context();
        }
        if let Some(m) = ctx.model.as_ref().filter(|m| m.contrastive) {
            let model = m.clip.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
            return self.clip.context(model.as_deref());
        }
        if let Some(m) = ctx.model.as_ref().filter(|m| m.image_classifier) {
            let model = m.vit.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
            return self.vit.context(model.as_deref());
        }
        let mut s = format!("See view. Picture: {}. ", if self.path.is_empty() { "none" } else { &self.path });
        if let Some(e) = &self.encoding {
            s.push_str(&format!("Encoded {}×{} px as a {}×{} patch grid → {} tokens of {} values for a language model. ", e.width, e.height, e.grid_h, e.grid_w, e.grid_h * e.grid_w / 4, e.out_hidden));
        }
        if let Some(l) = self.layers.last() {
            let (gh, gw) = self.grid;
            let mut order: Vec<usize> = (0..l.attention.len()).collect();
            order.sort_by(|a, b| l.attention[*b].total_cmp(&l.attention[*a]));
            let top: Vec<String> = order.iter().take(5).map(|&i| format!("row {} col {} ({:.1}%)", i / gw.max(1), i % gw.max(1), l.attention[i] * 100.0)).collect();
            s.push_str(&format!("{} layers done; in the last, attention concentrates on patches {} (of {gh}×{gw}). ", self.layers.len(), top.join(", ")));
        }
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            // One tab for now: Look (picture + question → answer).
            let (tabs, rest) = r.take_top(34.0);
            let tabs = crate::components::header::ask_chip(ui, tabs);
            let look = tr("Look");
            let tw = ui.text_width(&look, 13.0, Font::Regular) + 40.0;
            ui.segmented(Rect::new(tabs.x, tabs.y + 2.0, tw, 28.0), &[look.as_str()], 0);
            self.look.draw(ui, ctx, rest);
            return;
        }
        if ctx.model.as_ref().is_some_and(|m| m.contrastive) {
            self.clip.draw(ui, ctx, r);
            return;
        }
        if ctx.model.as_ref().is_some_and(|m| m.image_classifier) {
            self.vit.draw(ui, ctx, r);
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.vision();
        let Some(model) = loading(ui, r, runner, &tr("Loading the vision encoder")) else { return };
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let go_w = ui.button_width(&tr("Look")).max(ui.button_width(&tr("Stop"))).max(110.0);
        let (go, field) = bar.take_right(go_w);
        let option = tr("feature size");
        let option_w = ui.text_width(&option, 13.0, Font::Regular) + 40.0;
        let (opts, field) = field.take_right(option_w);
        let choose_w = ui.button_width(&tr("Choose…")).max(88.0) + 8.0;
        let (choose, field) = field.take_right(choose_w);
        self.files.pull(&ctx.ws, &mut self.path, crate::workspace::PICTURE);
        if self.path.is_empty() && !std::mem::replace(&mut self.offered, true) {
            self.path = crate::practice_data::example("picture").unwrap_or_default();
            self.run_next = !self.path.is_empty();
        }
        ui.text_field(id("see-path"), field.pad(0.0, 3.0, 8.0, 3.0), &mut self.path, &tr("A picture (png, jpg, heic…) — or drop one here"));
        self.files.push(&mut ctx.ws, &self.path);
        let run_next = std::mem::take(&mut self.run_next);
        if ui.button(choose.pad(0.0, 3.0, 8.0, 3.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        ui.checkbox(Rect::new(opts.x, opts.y + 8.0, option_w - 10.0, 24.0), &option, &mut self.show_norms);
        if self.stream.is_some() {
            if ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Stop"), ButtonKind::Normal) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if (ui.button_enabled(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Look"), ButtonKind::Primary, !self.path.is_empty()) || run_next || (self.layers.is_empty() && !self.path.is_empty() && std::env::var_os("MODELDIVE_AUTOSTART").is_some())) && !self.path.is_empty() {
            self.start(model.clone());
        }
        let r = rest.pad(0.0, 8.0, 0.0, 0.0);
        // The stage keeps its own geometry in right-to-left languages.
        ui.state.rtl = false;
        let (gh, gw) = self.grid;
        let items = [
            (mark("Layers"), model.layers().to_string()),
            (mark("Heads"), model.heads.to_string()),
            (mark("Patch size"), format!("{} px", model.patch)),
            (mark("Grid"), if gh > 0 { format!("{gh} × {gw}") } else { "—".into() }),
            (mark("Tokens out"), self.encoding.as_ref().map(|e| (e.grid_h * e.grid_w / (model.merge * model.merge).max(1)).to_string()).unwrap_or("—".into())),
            (mark("Step"), self.layers.last().map(|l| format!("{:.0} ms", l.seconds * 1000.0)).unwrap_or("—".into())),
        ];
        let status = if self.stream.is_some() { mark("● looking") } else if self.layers.is_empty() { mark("ready") } else { mark("done") };
        let inner = stage(ui, r, &items, &tr(status), self.stream.is_some());
        if self.stream.is_some() {
            ui.state.animating = true;
        }
        let (pic_r, side) = inner.take_left(inner.w * 0.62);
        // The picture with the chosen layer's attention over it.
        let layer_i = ctx.ws.layer_in(self.layers.len()).unwrap_or(self.layers.len().saturating_sub(1));
        let (ctl, pic_r) = pic_r.take_top(26.0);
        if !self.layers.is_empty() {
            ui.label(Rect::new(ctl.x, ctl.y, 40.0, 22.0), &tr("layer"), 10.0, Font::Mono, c(MUTED));
            let mut lv = layer_i as f32;
            let ow = crate::components::open_in_width(ui);
            let sw = (ctl.w - 210.0 - ow).max(40.0);
            let target = crate::workspace::Target::new().layer(layer_i);
            crate::components::open_in_menu(ui, ctx, Rect::new(ctl.x + 52.0 + sw, ctl.y, ow, 22.0), None, id("see-open-in"), &media_hand_offs(&target, "attention"));
            if ui.slider(id("see-layer"), Rect::new(ctl.x + 44.0, ctl.y, sw, 22.0), &mut lv, 0.0, self.layers.len().saturating_sub(1) as f32) {
                ctx.ws.layer = Some((lv.round() as usize).min(self.layers.len().saturating_sub(1)));
            }
            let l = &self.layers[layer_i];
            ui.label_right(Rect::new(ctl.x, ctl.y, ctl.w, 22.0), &format!("L{} · {}", l.layer, if l.full_attention { tr("sees the whole picture") } else { tr("attends within windows") }), 10.0, Font::Mono, c(INK));
        }
        if let Some((w, h, px)) = &self.picture {
            let aspect = *w as f32 / *h as f32;
            let (mut dw, mut dh) = (pic_r.w, pic_r.w / aspect);
            if dh > pic_r.h {
                dh = pic_r.h;
                dw = dh * aspect;
            }
            let img_r = Rect::new(pic_r.x + (pic_r.w - dw) / 2.0, pic_r.y + (pic_r.h - dh) / 2.0, dw, dh);
            ui.canvas.draw_image(px, *w, *h, img_r, true);
            if let Some(l) = self.layers.get(layer_i) {
                let values = if self.show_norms { &l.norms } else { &l.attention };
                if values.len() == gh * gw && gh > 0 {
                    // Translucent heat over the picture.
                    let top = ceiling(values);
                    let col = if self.show_norms { c(BLUE) } else { c(ORANGE) };
                    let overlay: Vec<u32> = values.iter().map(|&v| pixel(col.with_alpha((v / top).clamp(0.0, 1.0).powf(0.7) * 0.75))).collect();
                    ui.canvas.draw_image(&overlay, gw, gh, img_r, true);
                }
            }
            // Click a patch to make it the query.
            if ui.hover(img_r) {
                ui.set_cursor(Cursor::Hand);
                let col = (((ui.input.mouse.0 - img_r.x) / img_r.w) * gw as f32) as usize;
                let row = (((ui.input.mouse.1 - img_r.y) / img_r.h) * gh as f32) as usize;
                if gh > 0 {
                    let cell = Rect::new(img_r.x + col as f32 * img_r.w / gw as f32, img_r.y + row as f32 * img_r.h / gh as f32, img_r.w / gw as f32, img_r.h / gh as f32);
                    ui.canvas.stroke_round_rect(cell, 1.0, 1.0, c(INK));
                    if let Some(v) = self.layers.get(layer_i).and_then(|l| l.attention.get(row * gw + col)) {
                        ui.tip_here(trf("patch row {}, column {}\n{}% of the attention · click to ask what this patch looks at", &[&row, &col, &format!("{:.2}", v * 100.0)]));
                    }
                    if ui.input.pressed && self.stream.is_none() {
                        self.focus = Some((row, col));
                        self.start(model.clone());
                    }
                }
            }
            if let Some((fr, fc)) = self.focus {
                if gh > 0 {
                    let cell = Rect::new(img_r.x + fc as f32 * img_r.w / gw as f32, img_r.y + fr as f32 * img_r.h / gh as f32, img_r.w / gw as f32, img_r.h / gh as f32);
                    ui.canvas.stroke_round_rect(cell, 1.0, 2.0, c(TEAL));
                }
            }
        } else {
            ui.label_center(pic_r, &tr("choose a picture and press Look"), 12.0, Font::Mono, c(MUTED));
        }
        // Side: what the heat means, layer-by-layer progress, output.
        let side = side.pad(10.0, 0.0, 0.0, 0.0);
        let rows = side.rows(3, 6.0);
        let a = panel(ui, rows[0], &tr("HEAT"));
        let what = match (self.focus, self.show_norms) {
            (_, true) => tr("Feature size: how large each patch's vector has grown after this layer. Big values mark patches the model found a lot to say about."),
            (Some((r, c)), false) => trf("Where the patch at row {}, column {} looks in this layer (averaged over heads). Click another patch to change it; click again on the same spot to go back to the average.", &[&r, &c]),
            (None, false) => tr("How much attention each patch receives from all the others in this layer, averaged. Bright patches are what the model is 'looking at'."),
        };
        ui.paragraph(a, &what, 11.5, Font::Regular, c(INK).with_alpha(0.85));
        if self.focus.is_some() && ui.button(Rect::new(a.x, a.bottom() - 26.0, a.w.min(200.0), 24.0), &tr("Back to average"), ButtonKind::Ghost) {
            self.focus = None;
            if self.stream.is_none() {
                self.start(model.clone());
            }
        }
        let a = panel(ui, rows[1], &tr("LAYERS · mean feature size"));
        if !self.layers.is_empty() {
            let means: Vec<f32> = self.layers.iter().map(|l| l.norms.iter().sum::<f32>() / l.norms.len().max(1) as f32).collect();
            let top = means.iter().cloned().fold(1e-6, f32::max);
            let bw = a.w / model.layers().max(1) as f32;
            for (i, &v) in means.iter().enumerate() {
                let h = v / top * (a.h - 4.0);
                let full = self.layers[i].full_attention;
                ui.canvas.fill_rect(Rect::new(a.x + i as f32 * bw, a.bottom() - h, (bw - 1.0).max(1.0), h), (if full { c(PINK) } else { c(BLUE) }).with_alpha(if i == layer_i { 1.0 } else { 0.6 }));
            }
            ui.tooltip(a, tr("Pink layers attend over the whole picture; blue ones within windows"));
        }
        let a = panel(ui, rows[2], &tr("OUTPUT · what a language model would read"));
        if let Some(e) = &self.encoding {
            let n = e.grid_h * e.grid_w / (model.merge * model.merge).max(1);
            let (mh, mw) = (e.grid_h / model.merge.max(1), e.grid_w / model.merge.max(1));
            // Token sizes over the merged grid.
            let norms: Vec<f32> = (0..n).map(|i| e.merged[i * e.out_hidden..(i + 1) * e.out_hidden].iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
            let img = heat(&norms, c(TEAL), 1.0);
            let (lbl, map) = a.take_top(16.0);
            ui.label(lbl, &trf("{} tokens × {} values · {} × {} grid", &[&n, &e.out_hidden, &mh, &mw]), 9.5, Font::Mono, c(MUTED));
            ui.canvas.draw_image(&img, mw, mh, map, false);
        }
        let _ = charts::fmt;
    }
}

/// Where a media view's selection can go: the layer in Architecture and Tensors, and the lesson
/// behind it in the Tutorial's glossary.
fn media_hand_offs(target: &crate::workspace::Target, term: &str) -> Vec<crate::components::OpenIn> {
    vec![(mark("Architecture"), target.clone()), (mark("Tensors"), target.clone()), (mark("Tutorial"), target.clone().term(term))]
}
