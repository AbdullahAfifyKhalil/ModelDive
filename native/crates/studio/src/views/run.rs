//! Running the model: chat with full control of sampling and a view of its confidence in every
//! token, and perplexity on any text.

use modeldive_core::Json;
use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect::{Flow, Sampling, Session, Step};
use modeldive_engine::template::{self, Message};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, id2, ButtonKind, Font, Key, Ui};

use super::{error, header, need_engine, stat, working, View};
use crate::jobs::{Job, Stream};
use crate::util;
use crate::{Ctx, Engine};

/// Markers that end a turn in common chat formats.
const TURN_ENDS: [&str; 9] = ["<|im_end|>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|end|>", "<|return|>", "<|call|>", "<|endoftext|>", "</s>"];

pub fn stop_tokens(e: &Engine) -> Vec<u32> {
    let mut stop = e.tokenizer.eos.clone();
    for m in TURN_ENDS {
        let ids = e.tokenizer.encode(m);
        if ids.len() == 1 {
            stop.push(ids[0]);
        }
    }
    stop.sort_unstable();
    stop.dedup();
    stop
}

/// The prompt for a conversation: the model's own chat template, or a plain transcript.
pub fn prompt(e: &Engine, messages: &[Message], thinking: bool) -> Vec<u32> {
    let bos = e.tokenizer.start_token.map(|b| e.tokenizer.decode(&[b], false)).unwrap_or_default();
    let eos = e.tokenizer.eos.first().map(|&x| e.tokenizer.decode(&[x], false)).unwrap_or_default();
    if let (Some(t), true) = (&e.template, e.parts) {
        // Vision-language templates take content as parts.
        let msgs: Vec<modeldive_core::Json> = messages
            .iter()
            .map(|m| modeldive_core::obj! { "role" => m.role.clone(), "content" => modeldive_core::Json::Array(vec![modeldive_core::obj! { "type" => "text", "text" => m.content.clone() }]) })
            .collect();
        let vars = [("messages", template::Value::from_json(&modeldive_core::Json::Array(msgs))), ("add_generation_prompt", template::Value::Bool(true)), ("bos_token", template::Value::str(&bos)), ("eos_token", template::Value::str(&eos))];
        if let Ok(text) = template::Template::parse(t).and_then(|t| t.render(&vars)) {
            return e.tokenizer.encode(&text);
        }
    }
    if let Some(t) = &e.template {
        let extra = [("enable_thinking", template::Value::Bool(thinking))];
        if let Ok(text) = template::chat(t, messages, true, &bos, &eos, &extra) {
            // The template writes the start token itself when the model wants one.
            return e.tokenizer.encode(&text);
        }
    }
    let mut text = String::new();
    for m in messages {
        text.push_str(&format!("{}: {}\n", if m.role == "user" { "User" } else if m.role == "system" { "System" } else { "Assistant" }, m.content));
    }
    text.push_str("Assistant:");
    e.tokenizer.with_start(e.tokenizer.encode(&text))
}

enum Event {
    Step(Step),
    Done(f64),
    Failed(String),
}

struct Turn {
    role: String,
    text: String,
    steps: Vec<Step>,
    seconds: f64,
    prompt_tokens: usize,
}

pub struct Chat {
    turns: Vec<Turn>,
    input: String,
    system: String,
    sampling: Sampling,
    max_tokens: f32,
    stream: Option<Stream<Event>>,
    confidence: bool,
    thinking: bool,
    follow: bool,
    sync: crate::workspace::PromptSync,
    /// Send the input as soon as the engine is ready (a hand-off asked for it).
    send_now: bool,
    /// The same conversation through Hugging Face hosted inference (remote models only).
    hosted: super::hosted::HostedChat,
    /// Vision-language models: the conversation takes pictures.
    look: super::look::Look,
    /// Last `(temperature, max_tokens)` synced from global `Settings`, so Settings edits propagate without overriding local tweaks.
    synced_settings: Option<(f32, usize)>,
}

impl Default for Chat {
    fn default() -> Self {
        Chat { turns: Vec::new(), input: String::new(), system: String::new(), sampling: Sampling::default(), max_tokens: 512.0, stream: None, confidence: true, thinking: false, follow: true, sync: Default::default(), send_now: false, hosted: Default::default(), look: super::look::Look::new(), synced_settings: None }
    }
}

impl Chat {
    fn send(&mut self, engine: Arc<Engine>) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.turns.push(Turn { role: "user".into(), text, steps: Vec::new(), seconds: 0.0, prompt_tokens: 0 });
        let mut messages = Vec::new();
        if !self.system.trim().is_empty() {
            messages.push(Message { role: "system".into(), content: self.system.trim().into() });
        }
        for t in &self.turns {
            messages.push(Message { role: t.role.clone(), content: t.text.clone() });
        }
        let ids = prompt(&engine, &messages, self.thinking);
        self.turns.push(Turn { role: "assistant".into(), text: String::new(), steps: Vec::new(), seconds: 0.0, prompt_tokens: ids.len() });
        let sampling = self.sampling.clone();
        let max = self.max_tokens as usize;
        let stop = stop_tokens(&engine);
        self.follow = true;
        self.stream = Some(Stream::spawn_model(move |send, p| {
            let started = std::time::Instant::now();
            let mut gen = crate::jobs::GenProgress::new(p, ids.len(), max);
            let mut session = Session::new(&engine.model);
            let r = session.generate(&ids, &sampling, max, &stop, |s| {
                gen.step();
                if send(Event::Step(s.clone())) {
                    Flow::Continue
                } else {
                    Flow::Stop
                }
            });
            match r {
                Ok(_) => {
                    send(Event::Done(started.elapsed().as_secs_f64()));
                }
                Err(e) => {
                    send(Event::Failed(e.to_string()));
                }
            }
        }, Event::Failed).named(&tr("Chat")));
    }

    fn pump(&mut self, engine: &Engine) {
        let Some(stream) = self.stream.as_mut() else { return };
        stream.pump();
        let events: Vec<Event> = std::mem::take(&mut stream.items);
        let open = stream.open;
        if !events.is_empty() {
            let stop = stop_tokens(engine);
            let mut stepped = false;
            for ev in events {
                let Some(turn) = self.turns.last_mut() else { continue };
                match ev {
                    Event::Step(s) => {
                        if !stop.contains(&s.token) {
                            turn.steps.push(s);
                            stepped = true;
                        }
                    }
                    Event::Done(secs) => turn.seconds = secs,
                    Event::Failed(e) => turn.text = format!("⚠ {e}"),
                }
            }
            if stepped {
                if let Some(turn) = self.turns.last_mut() {
                    let ids: Vec<u32> = turn.steps.iter().map(|s| s.token).collect();
                    turn.text = engine.tokenizer.decode(&ids, true);
                }
            }
        }
        if !open {
            self.stream = None;
        }
    }
}

impl View for Chat {
    fn name(&self) -> &'static str {
        mark("Chat")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Talk to the model, with every sampling control, and see how sure it was of each token")
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.turns.clear();
        self.stream = None;
        self.look.reset();
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.send_now || self.look.busy()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.look.choosing
    }
    fn cancel_path(&mut self) {
        self.look.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("png" | "jpg" | "jpeg" | "bmp" | "webp" | "gif" | "tif" | "tiff" | "heic" | "heif"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.look.choosing = false;
        self.look.path = path.to_string();
        self.look.attach(path);
    }
    fn context(&self, ctx: &Ctx) -> String {
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            return format!("Chat with pictures. {}", self.look.context());
        }
        let mut s = format!("Chat: {} turns.", self.turns.len());
        if let Some(last) = self.turns.last() {
            s.push_str(&format!(" Last message: \"{}\".", last.text.chars().take(1500).collect::<String>()));
        }
        if !self.input.is_empty() {
            s.push_str(&format!(" Draft: \"{}\".", self.input));
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("send", mark("Send the message"), "Send a chat message to the open model and wait for its reply (the context then holds the conversation).").str("text", "The message (default: what is typed in the box).").long(),
            A::new("clear", mark("Clear the conversation"), "Clear the chat conversation."),
            A::new("picture", mark("Attach a picture"), "Vision-language models: attach a picture to the next message.").path("file", "The picture.").req().kinds(&["vision"]),
            A::new("inside", mark("Look inside the answer"), "Vision-language models: look inside the last answer — attention from the answer to the picture, the logit lens on image tokens, occlusion attribution (a background job) or the connector's nearest words. Only the fields given change.").str("mode", "attention, lens, occlusion or connector.").int("layer", "Layer (-1 = all layers for attention; 0 = input rows for the lens).").int("head", "Head (-1 = all heads).").int("token", "Answer token (-1 = all).").int("grid", "Occlusion grid, 2 to 16.").bool("global", "Show the global image's tokens (SmolVLM tiles, LLaVA-NeXT).").bool("run", "Occlusion: start the run (default true).").kinds(&["vision"]),
            A::new("settings", mark("Set the sampling"), "Change Chat's side panel: sampling (temperature, top-k, top-p, min-p, repetition penalty, seed), the longest answer, colouring by confidence, thinking first and the system message. Only the fields given change.")
                .num("temperature", "0 to 2.").int("top_k", "0 (off) to 200.").num("top_p", "0.05 to 1.").num("min_p", "0 to 0.5.").num("repetition_penalty", "1 to 2.").int("max_tokens", "16 to 4096.").int("seed", "1 to 65535.").bool("confidence", "Colour tokens by confidence.").bool("thinking", "Let the model think first (templates that support it).").str("system", "The system message."),
            A::new("stop", mark("Stop the answer"), "Stop the answer being written."),
            A::new("read", mark("Read the conversation"), "The conversation so far as text (what Copy puts on the clipboard for one answer).").read_only(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        match action {
            "send" => {
                if let Some(t) = args.get("text").and_then(modeldive_core::Json::as_str) {
                    self.input = t.to_string();
                }
                self.send_now = !self.input.trim().is_empty();
                Some(if self.send_now { "sending".into() } else { "nothing to send".into() })
            }
            "clear" => {
                self.reset();
                Some("cleared".into())
            }
            "picture" => {
                let f = args.get("file").and_then(modeldive_core::Json::as_str)?;
                self.look.path = f.to_string();
                self.look.attach(f);
                Some("attached".into())
            }
            "settings" => {
                use modeldive_core::Json as J;
                let n = |k: &str| args.get(k).and_then(J::as_f64);
                let s = &mut self.sampling;
                if let Some(v) = n("temperature") { s.temperature = v.clamp(0.0, 2.0) as f32; }
                if let Some(v) = n("top_k") { s.top_k = v.clamp(0.0, 200.0) as usize; }
                if let Some(v) = n("top_p") { s.top_p = v.clamp(0.05, 1.0) as f32; }
                if let Some(v) = n("min_p") { s.min_p = v.clamp(0.0, 0.5) as f32; }
                if let Some(v) = n("repetition_penalty") { s.repetition_penalty = v.clamp(1.0, 2.0) as f32; }
                if let Some(v) = n("seed") { s.seed = v.clamp(1.0, 65535.0) as u64; }
                if let Some(v) = n("max_tokens") { self.max_tokens = v.clamp(16.0, 4096.0) as f32; }
                if let Some(v) = args.get("confidence").and_then(J::as_bool) { self.confidence = v; }
                if let Some(v) = args.get("thinking").and_then(J::as_bool) { self.thinking = v; }
                if let Some(v) = args.get("system").and_then(J::as_str) { self.system = v.to_string(); }
                Some(format!("temperature {:.2}, top-k {}, top-p {:.2}, min-p {:.2}, repetition penalty {:.2}, longest answer {}, seed {}", s.temperature, s.top_k, s.top_p, s.min_p, s.repetition_penalty, self.max_tokens as usize, s.seed))
            }
            "inside" => self.look.act_inside(args),
            "read" => Some(self.turns.iter().map(|t| format!("{}: {}", t.role, t.text)).collect::<Vec<_>>().join("\n\n")),
            "stop" => {
                if let Some(st) = self.stream.as_ref() {
                    st.progress.cancel();
                }
                Some("stopped".into())
            }
            _ => None,
        }
    }
    fn apply(&mut self, ctx: &mut Ctx, target: &crate::workspace::Target) {
        if target.prompt.is_some() {
            self.sync.pull(&ctx.ws, &mut self.input);
        }
        self.send_now = target.run && !self.input.trim().is_empty();
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        // Sync default sampling from Settings when opened or updated in Settings (preserving per-session tweaks).
        let cur_set = (ctx.settings.temperature, ctx.settings.max_tokens);
        if self.synced_settings != Some(cur_set) {
            self.sampling.temperature = cur_set.0.clamp(0.0, 2.0);
            self.max_tokens = (cur_set.1 as f32).clamp(16.0, 4096.0);
            self.synced_settings = Some(cur_set);
        }
        // A prompt chosen in another view becomes the draft here.
        self.sync.pull(&ctx.ws, &mut self.input);
        if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
            if self.send_now {
                self.send_now = false;
                let q = std::mem::take(&mut self.input);
                self.look.ask(&q);
            }
            let (side, main) = ui.trail(r, 268.0);
            let main = if ui.state.rtl { main.pad(16.0, 0.0, 0.0, 0.0) } else { main.pad(0.0, 0.0, 16.0, 0.0) };
            if vlm_sampling(ui, side, &mut self.sampling, &mut self.max_tokens, ctx.settings.is_advanced()) {
                ctx.settings.advanced_controls = true;
            }
            self.look.sampling = Some(self.sampling.clone());
            self.look.max_tokens = (self.max_tokens as usize).min(1024);
            self.look.draw(ui, ctx, main);
            return;
        }
        if ctx.model.as_ref().and_then(|m| m.remote.as_ref()).is_some_and(|r| r.mode == crate::remote::RunMode::Hosted) {
            self.hosted.draw(ui, ctx, r);
            return;
        }
        let Some(engine) = need_engine(ui, ctx, r) else { return };
        // Snapshots and the API: hot-swap a PEFT adapter folder into the engine on arrival.
        if let Some(dir) = std::env::var_os("MODELDIVE_FT_ADAPTER").map(std::path::PathBuf::from) {
            let mut active = crate::finetune_job::ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if active.is_none() {
                if let Some(path) = ctx.model.as_ref().map(|m| m.path.clone()) {
                    if crate::finetune_job::hot_swap(&engine.model, &path, Some(&dir)).is_ok() {
                        *active = Some(dir);
                    }
                }
            }
        }
        self.pump(&engine);
        let side_w = (r.w * 0.38).clamp(210.0, 268.0);
        let (side, main) = ui.trail(r, side_w);
        let main = if ui.state.rtl { main.pad(16.0, 0.0, 0.0, 0.0) } else { main.pad(0.0, 0.0, 16.0, 0.0) };

        // Settings (scrollable so compact 680x500 windows never overlap controls with the footer button).
        ui.card(side);
        let (foot, body) = side.take_bottom(52.0);
        let has_thinking = engine.template.as_deref().is_some_and(|t| t.contains("enable_thinking"));
        let advanced = ctx.settings.is_advanced();
        let mut switch_to_adv = false;
        ui.scroll(id("chat-settings-scroll"), body.pad(12.0, 10.0, 12.0, 6.0), |ui, area| {
            let mut y = area.y;
            let sx = area.x;
            let sw = area.w;
            ui.label(Rect::new(sx, y, sw, 20.0), &if advanced { tr("Sampling") } else { tr("Response style") }, 13.5, Font::Bold, t.ink);
            y += 30.0;
            let row = |ui: &mut Ui, y: &mut f32, label: &str, wid: &str, v: &mut f32, lo: f32, hi: f32, fmt: &dyn Fn(f32) -> String| {
                ui.label(Rect::new(sx, *y, sw, 18.0), label, 12.0, Font::Regular, t.ink2);
                ui.label_right(Rect::new(sx, *y, sw, 18.0), &fmt(*v), 12.0, Font::Mono, t.ink);
                modeldive_ui::audit::bind("settings");
                ui.slider(id(wid), Rect::new(sx, *y + 18.0, sw, 20.0), v, lo, hi);
                *y += 46.0;
            };
            let s = &mut self.sampling;
            if advanced {
                row(ui, &mut y, &tr("Temperature"), "temp", &mut s.temperature, 0.0, 2.0, &|v| format!("{v:.2}"));
                let mut tk = s.top_k as f32;
                row(ui, &mut y, &tr("Top-k"), "topk", &mut tk, 0.0, 200.0, &|v| if v < 1.0 { tr("off") } else { format!("{}", v as usize) });
                s.top_k = tk as usize;
                row(ui, &mut y, &tr("Top-p"), "topp", &mut s.top_p, 0.05, 1.0, &|v| format!("{v:.2}"));
                row(ui, &mut y, &tr("Min-p"), "minp", &mut s.min_p, 0.0, 0.5, &|v| format!("{v:.2}"));
                row(ui, &mut y, &tr("Repetition penalty"), "rep", &mut s.repetition_penalty, 1.0, 2.0, &|v| format!("{v:.2}"));
                row(ui, &mut y, &tr("Longest answer"), "max", &mut self.max_tokens, 16.0, 4096.0, &|v| trf("{} tokens", &[&(v as usize)]));
                let mut seed = s.seed as f32;
                row(ui, &mut y, &tr("Seed"), "seed", &mut seed, 1.0, 65535.0, &|v| format!("{}", v as u64));
                s.seed = seed as u64;
            } else {
                row(ui, &mut y, &tr("Creativity"), "temp", &mut s.temperature, 0.0, 1.5, &|v| {
                    if v < 0.35 {
                        tr("Focused")
                    } else if v < 0.95 {
                        tr("Balanced")
                    } else {
                        tr("Creative")
                    }
                });
                row(ui, &mut y, &tr("Longest answer"), "max", &mut self.max_tokens, 16.0, 2048.0, &|v| trf("{} tokens", &[&(v as usize)]));
            }
            modeldive_ui::audit::bind("settings");
            ui.checkbox(Rect::new(sx, y, sw, 24.0), &tr("Colour tokens by confidence"), &mut self.confidence);
            y += 30.0;
            if has_thinking {
                modeldive_ui::audit::bind("settings");
                ui.checkbox(Rect::new(sx, y, sw, 24.0), &tr("Let it think first"), &mut self.thinking);
                y += 30.0;
            }
            if advanced {
                y += 6.0;
                ui.label(Rect::new(sx, y, sw, 18.0), &tr("System message"), 12.0, Font::Regular, t.ink2);
                y += 22.0;
                modeldive_ui::audit::bind("settings");
                let sys_h = (body.bottom() - y - 10.0).clamp(64.0, 140.0);
                ui.text_area(id("chat-system"), Rect::new(sx, y, sw, sys_h), &mut self.system, &tr("Optional instructions for the model"));
                y += sys_h + 8.0;
            } else {
                y += 6.0;
                modeldive_ui::audit::bind("settings");
                let more_l = tr("More sampling controls (Advanced)");
                if ui.button(Rect::new(sx, y, sw, 26.0), &more_l, ButtonKind::Link) {
                    switch_to_adv = true;
                }
                y += 30.0;
            }
            y - area.y
        });
        if switch_to_adv {
            ctx.settings.advanced_controls = true;
        }
        modeldive_ui::audit::bind("clear");
        if ui.button(Rect::new(foot.x + 12.0, foot.y + 8.0, (foot.w - 24.0).max(40.0), 32.0), &tr("New conversation"), ButtonKind::Normal) {
            if let Some(s) = &self.stream {
                s.progress.cancel();
            }
            self.stream = None;
            self.turns.clear();
        }

        // The conversation.
        let (compose, log) = main.take_bottom(96.0);
        let compose = compose.pad(0.0, 12.0, 0.0, 0.0);
        let log = if self.turns.is_empty() {
            let model_name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let mut sub = if engine.template.is_some() { trf("{} runs on this computer with ModelDive's own engine, using its own chat template.", &[&model_name]) } else { trf("{} runs on this computer with ModelDive's own engine.", &[&model_name]) };
            if let Some(a) = crate::finetune_job::ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                let name = a.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                sub = format!("{sub} {}", trf("A LoRA adapter is hot-swapped in: {}.", &[&name]));
            }
            let h = header(ui, log, &tr("Chat"), &sub);
            let ideas = [mark("Explain how attention works in one paragraph."), mark("Write a haiku about matrices."), "ما هي عاصمة مصر؟", mark("List three uses of a transformer model.")];
            for (i, idea) in ideas.iter().enumerate() {
                let b = ui.at(h, 0.0, h.w.min(520.0), h.y + i as f32 * 42.0, 34.0);
                let idea = tr(idea);
                modeldive_ui::audit::bind("send");
                if ui.button(b, &idea, ButtonKind::Normal) {
                    self.input = idea;
                    self.send(engine.clone());
                }
            }
            log
        } else {
            let (bar, rest_log) = log.take_top(30.0);
            let title_r = crate::components::header::ask_chip(ui, Rect::new(bar.x, bar.y, bar.w, 26.0));
            ui.label(title_r, &tr("Chat"), 15.0, Font::Bold, t.ink);
            ui.divider_h(bar.x, bar.right(), bar.bottom() - 1.0);
            rest_log
        };
        let wid = id("chat-log");
        let follow = self.follow && self.stream.is_some();
        if follow {
            ui.scroll_to_bottom(wid);
        }
        if ui.hover(log) && ui.input.scroll.1 > 0.0 {
            self.follow = false;
        }
        let confidence = self.confidence;
        let turns = &self.turns;
        let streaming = self.stream.is_some();
        let tok = &engine.tokenizer;
        let recurrent = ctx.model.as_ref().is_some_and(|m| modeldive_engine::family::recurrent(m.family.family.id));
        let mut clicked_tok: Option<(usize, String)> = None;
        ui.scroll(wid, log, |ui, area| {
            let mut y = area.y + 4.0;
            let w = area.w.min(820.0);
            for (ti, turn) in turns.iter().enumerate() {
                let user = turn.role == "user";
                if user {
                    let lines = ui.paragraph_height(w * 0.7 - 28.0, &turn.text, 13.5, Font::Regular);
                    let tw = ui.text.wrap(&turn.text, w * 0.7 - 28.0, 13.5, Font::Regular, ui.canvas.scale).iter().map(|l| ui.text.width(l, 13.5, Font::Regular, ui.canvas.scale)).fold(0.0, f32::max);
                    let bw = tw + 28.0;
                    let b = Rect::new(area.x + w - bw, y, bw, lines + 18.0);
                    ui.canvas.fill_round_rect(b, 12.0, t.series.with_alpha(if t.dark { 0.28 } else { 0.14 }));
                    ui.paragraph(b.pad(14.0, 9.0, 14.0, 0.0), &turn.text, 13.5, Font::Regular, t.ink);
                    y += b.h + 14.0;
                } else {
                    // Tokens laid out like text; each can show how sure the model was, and clicking jumps inside.
                    let prev_user = turns[..ti].iter().rev().find(|t| t.role == "user").map(|t| t.text.as_str()).unwrap_or("");
                    let x0 = area.x;
                    let (mut x, mut ly) = (x0, y);
                    let lh = 22.0;
                    for (si, st) in turn.steps.iter().enumerate() {
                        let piece = tok.decode(&[st.token], false);
                        let mut parts = piece.split('\n').peekable();
                        while let Some(part) = parts.next() {
                            if !part.is_empty() {
                                let pw = ui.text_width(part, 13.5, Font::Regular);
                                if x + pw > x0 + w && x > x0 {
                                    x = x0;
                                    ly += lh;
                                }
                                let cell = Rect::new(x, ly, pw, lh - 2.0);
                                let hot = ui.hover(cell);
                                if hot {
                                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                                    ui.canvas.fill_round_rect(cell, 3.0, t.series.with_alpha(0.22));
                                } else if confidence && st.probability < 0.9 {
                                    let k = (1.0 - st.probability).powf(0.7);
                                    let c = if st.probability < 0.3 { t.warning } else { t.series };
                                    ui.canvas.fill_round_rect(cell, 3.0, c.with_alpha(0.08 + 0.25 * k));
                                }
                                ui.text.draw(ui.canvas, part, x, ly + 15.0, 13.5, Font::Regular, t.ink);
                                if hot {
                                    let alts: Vec<String> = st.alternatives.iter().map(|(id, p)| format!("{:>5.1}%  {}", p * 100.0, util::visible(&tok.decode(&[*id], false)))).collect();
                                    ui.tip_here(trf("token {} · {}% sure · {} bits of doubt\n{}", &[&(si + 1), &format!("{:.1}", st.probability * 100.0), &format!("{:.2}", st.entropy), &alts.join("\n")]));
                                }
                                if ui.clicked(cell) {
                                    let prefix = if prev_user.is_empty() {
                                        turn.text.clone()
                                    } else {
                                        format!("{prev_user} {}", turn.text)
                                    };
                                    clicked_tok = Some((si, prefix));
                                }
                                x += pw;
                            }
                            if parts.peek().is_some() {
                                x = x0;
                                ly += lh;
                            }
                        }
                    }
                    if turn.steps.is_empty() && !turn.text.is_empty() {
                        ly += ui.paragraph(Rect::new(x0, ly, w, 40.0), &turn.text, 13.5, Font::Regular, t.critical) - lh;
                    }
                    if streaming && ti + 1 == turns.len() {
                        ui.spinner(x + 12.0, ly + 10.0, 6.0);
                    }
                    ly += lh + 4.0;
                    // A line of facts under each answer.
                    if !turn.steps.is_empty() {
                        let n = turn.steps.len();
                        let mean_p = turn.steps.iter().map(|s| s.probability).sum::<f32>() / n as f32;
                        let low = turn.steps.iter().filter(|s| s.probability < 0.3).count();
                        let speed = if turn.seconds > 0.0 { format!(" · {}", trf("{} tokens/s", &[&format!("{:.1}", n as f64 / turn.seconds)])) } else { String::new() };
                        let facts = trf("{} tokens · prompt {} tokens · {}% average confidence · {} unsure tokens", &[&n, &turn.prompt_tokens, &format!("{:.0}", mean_p * 100.0), &low]) + &speed;
                        let pw = crate::components::ask::width(ui);
                        ui.label(Rect::new(x0, ly, w - 66.0 - pw, 18.0), &facts, 11.5, Font::Regular, t.muted);
                        modeldive_ui::audit::bind("read");
                        if ui.button(Rect::new(x0 + w - 50.0, ly - 2.0, 50.0, 22.0), &tr("Copy"), ButtonKind::Link) {
                            ui.state.clipboard_out = Some(turn.text.clone());
                        }
                        let unsure: Vec<String> = turn.steps.iter().filter(|s| s.probability < 0.3).take(20).map(|s| format!("token id {} ({:.0}%)", s.token, s.probability * 100.0)).collect();
                        let data = format!("an answer the open model wrote in Chat\nanswer: {}\nfacts: {facts}\nunsure tokens: {}", turn.text.chars().take(4000).collect::<String>(), unsure.join(", "));
                        crate::components::ask::pill(ui, Rect::new(x0 + w - 56.0 - pw, ly - 1.0, pw, 20.0), &tr("Is this answer right, and where was the model unsure?"), &tr("model answer"), &data);
                        ly += 22.0;
                    }
                    y = ly + 14.0;
                }
                let _ = id2("turn", ti);
            }
            y - area.y
        });
        if let Some((si, prompt_text)) = clicked_tok {
            let target_view = if recurrent { "Logit lens" } else { "Attention" };
            let trimmed: String = prompt_text.chars().take(500).collect();
            ctx.open_in(target_view, crate::workspace::Target::new().prompt(&trimmed).token(si));
        }

        // Compose.
        let send_w = ui.button_width(&tr("Send")).max(ui.button_width(&tr("Stop"))).max(96.0);
        let (button, field) = ui.trail(compose, send_w);
        let field = if ui.state.rtl { field.pad(10.0, 0.0, 0.0, 0.0) } else { field.pad(0.0, 0.0, 10.0, 0.0) };
        modeldive_ui::audit::bind("send");
        let sent = ui.chat_input(id("chat-input"), field, &mut self.input, &tr("Message the model… (Enter sends, Shift-Enter for a new line)"));
        let busy = self.stream.is_some();
        if busy {
            modeldive_ui::audit::bind("stop");
            if ui.button(Rect::new(button.x, button.y, button.w, 40.0), &tr("Stop"), ButtonKind::Normal) || ui.input.key(Key::Escape) {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
            }
        } else if crate::components::act::button_enabled(ui, "send", Rect::new(button.x, button.y, button.w, 40.0), &tr("Send"), ButtonKind::Primary, !self.input.trim().is_empty()) || sent || self.send_now {
            self.send_now = false;
            // What is sent is the prompt for every other view too.
            self.sync.push(&mut ctx.ws, self.input.trim());
            self.send(engine.clone());
        }
        let _ = Color::WHITE;
    }
}

// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct Perplexity {
    text: String,
    job: Option<Job<(f64, Vec<f32>, Vec<u32>)>>,
    /// `act measure`: start on the next frame with an engine.
    measure_next: bool,
    /// The scored tokens' text pieces (filled when the job ends).
    pieces: Vec<String>,
    no_engine: bool,
    /// True once the initial example text was populated (so clearing the input box stays empty).
    seeded: bool,
}

impl View for Perplexity {
    fn name(&self) -> &'static str {
        mark("Perplexity")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("How surprised the model is by a text, token by token (lower is better)")
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok((ppl, _, ids))) => format!("Perplexity {ppl:.2} over {} tokens of the text.", ids.len()),
            _ => format!("Perplexity view; text of {} characters, not scored yet.", self.text.len()),
        }
    }
    fn reset(&mut self) {
        self.job = None;
        self.pieces.clear();
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || (self.measure_next && !self.no_engine)
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "text, perplexity, tokens, bits_per_token, per_token [{id, piece, surprise (nats), probability}].");
        vec![
            A::new("measure", mark("Measure perplexity"), "Score a text: the model's perplexity over it and each token's surprise (the result goes to the results history).").str("text", "The text to score (default: the text in the view).").long().returns("data", data.clone()),
            A::new("text", mark("Set the text"), "Put a text in the Perplexity view without scoring it.").str("text", "The text.").req().returns("data", data.clone()),
            A::new("read", mark("Read the score"), "The last score and each token's surprise, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "measure" => {
                if let Some(t) = args.get("text").and_then(Json::as_str) {
                    self.text = t.to_string();
                    self.seeded = true;
                }
                if self.text.trim().is_empty() {
                    return None;
                }
                self.measure_next = true;
                Some(format!("scoring {} characters", self.text.chars().count()))
            }
            "text" => {
                self.text = args.get("text").and_then(Json::as_str)?.to_string();
                self.seeded = true;
                Some("text set".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let mut j = obj! { "text" => self.text.clone() };
        if let Some(Ok((ppl, losses, ids))) = self.job.as_ref().and_then(|j| j.result.as_ref()) {
            j.insert("perplexity", *ppl);
            j.insert("tokens", ids.len() as i64);
            j.insert("bits_per_token", (losses.iter().sum::<f32>() / losses.len().max(1) as f32 / std::f32::consts::LN_2) as f64);
            let per: Vec<Json> = ids.iter().skip(1).zip(losses).enumerate().take(4096).map(|(i, (id, l))| obj! { "id" => *id as i64, "piece" => self.pieces.get(i).cloned().unwrap_or_default(), "surprise" => *l as f64, "probability" => (-*l as f64).exp() }).collect();
            j.insert("per_token", Json::Array(per));
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.no_engine = ctx.model.as_ref().is_some_and(|m| !matches!(m.kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown));
        let body = header(ui, r, &tr("Perplexity"), &tr("Paste text the model should know. Perplexity is how many tokens it hesitates between, on average; each token is coloured by its surprise."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        if !self.seeded && self.text.is_empty() && self.job.is_none() {
            self.text = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.".into();
            self.seeded = true;
        }
        let input = Rect::new(body.x, body.y, body.w, 120.0);
        crate::components::act::text_area(ui, "text", id("ppl-text"), input, &mut self.text, &tr("Text to score"));
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let asked = std::mem::take(&mut self.measure_next) && !running;
        if crate::components::act::button_enabled(ui, "measure", Rect::new(body.x, input.bottom() + 10.0, 120.0, 32.0), &tr("Measure"), ButtonKind::Primary, !running && !self.text.trim().is_empty()) || asked {
            self.pieces.clear();
            let e = engine.clone();
            let text = self.text.clone();
            self.job = Some(Job::spawn_model(move |_| {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                let r = modeldive_engine::inspect::perplexity(&e.model, &ids, 1024).map_err(|x| x.to_string())?;
                // Every measurement goes to the results history.
                let title: String = text.chars().take(48).collect();
                crate::results::append(&crate::results::Record::new("perplexity", &e.model.model_type, &title, vec![("perplexity".into(), r.perplexity as f64), ("tokens".into(), ids.len() as f64)]));
                Ok((r.perplexity, r.losses, ids))
            }));
        }
        let area = body.pad(0.0, 170.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        match job.done() {
            None => working(ui, area, &tr("Scoring every token"), 0.0),
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok((ppl, losses, ids))) => {
                let (ppl, losses, ids) = (*ppl, losses.clone(), ids.clone());
                if self.pieces.is_empty() {
                    self.pieces = ids.iter().skip(1).map(|&i| engine.tokenizer.decode(&[i], false)).collect();
                }
                let cards = Rect::new(area.x, area.y, area.w.min(700.0), 64.0).columns(3, 10.0);
                stat(ui, cards[0], &tr("Perplexity"), &format!("{ppl:.2}"));
                stat(ui, cards[1], &tr("Tokens scored"), &losses.len().to_string());
                let bits = losses.iter().sum::<f32>() / losses.len().max(1) as f32 / std::f32::consts::LN_2;
                stat(ui, cards[2], &tr("Bits per token"), &format!("{bits:.2}"));
                let chart = Rect::new(area.x, area.y + 78.0, area.w, 200.0);
                let inner = ui.panel(chart, &tr("Surprise of each token (nats)"));
                let labels: Vec<String> = ids.iter().skip(1).map(|&i| util::visible(&engine.tokenizer.decode(&[i], false))).collect();
                charts::line_chart(ui, inner, &[Series { name: &tr("surprise"), values: &losses, color: t.series }], &|i| labels.get(i).cloned().unwrap_or_default());
                // The text, coloured (scrollable so long texts never truncate).
                let text_r = Rect::new(area.x, chart.bottom() + 12.0, area.w, (area.bottom() - chart.bottom() - 12.0).max(80.0));
                ui.card(text_r);
                let max_loss = losses.iter().cloned().fold(1e-3, f32::max);
                let tok = &engine.tokenizer;
                ui.scroll(id("ppl-tokens"), text_r.inset(10.0), |ui, inner| {
                    let (mut x, mut y) = (inner.x, inner.y);
                    for (i, &tid) in ids.iter().enumerate().skip(1) {
                        let piece = util::visible(&tok.decode(&[tid], false));
                        let w = ui.text_width(&piece, 13.5, Font::Regular);
                        if x + w > inner.right() && x > inner.x {
                            x = inner.x;
                            y += 24.0;
                        }
                        let loss = losses.get(i - 1).copied().unwrap_or(0.0);
                        let cell = Rect::new(x, y, w, 22.0);
                        if y + 22.0 >= text_r.y && y <= text_r.bottom() {
                            ui.canvas.fill_round_rect(cell, 3.0, t.warning.with_alpha(0.05 + 0.5 * (loss / max_loss)));
                            ui.text.draw(ui.canvas, &piece, x, y + 15.5, 13.5, Font::Regular, t.ink);
                            ui.tooltip(cell, trf("surprise {} nats · probability {}%", &[&format!("{:.2}", loss), &format!("{:.1}", (-loss).exp() * 100.0)]));
                        }
                        x += w;
                    }
                    (y - inner.y) + 28.0
                });
            }
        }
    }
}

/// Chat's sampling sliders for vision-language answers (respects global Simple/Advanced mode).
fn vlm_sampling(ui: &mut Ui, side: Rect, s: &mut Sampling, max_tokens: &mut f32, advanced: bool) -> bool {
    let t = ui.theme.clone();
    ui.card(side);
    let mut switch_to_adv = false;
    ui.scroll(id("vlm-sampling-scroll"), side.pad(12.0, 10.0, 12.0, 10.0), |ui, area| {
        let mut y = area.y;
        let sx = area.x;
        let sw = area.w;
        ui.label(Rect::new(sx, y, sw, 20.0), &if advanced { tr("Sampling") } else { tr("Response style") }, 13.5, Font::Bold, t.ink);
        y += 30.0;
        let row = |ui: &mut Ui, y: &mut f32, label: &str, wid: &str, v: &mut f32, lo: f32, hi: f32, fmt: &dyn Fn(f32) -> String| {
            ui.label(Rect::new(sx, *y, sw, 18.0), label, 12.0, Font::Regular, t.ink2);
            ui.label_right(Rect::new(sx, *y, sw, 18.0), &fmt(*v), 12.0, Font::Mono, t.ink);
            modeldive_ui::audit::bind("settings");
            ui.slider(id(wid), Rect::new(sx, *y + 18.0, sw, 20.0), v, lo, hi);
            *y += 46.0;
        };
        if advanced {
            row(ui, &mut y, &tr("Temperature"), "vtemp", &mut s.temperature, 0.0, 2.0, &|v| format!("{v:.2}"));
            let mut tk = s.top_k as f32;
            row(ui, &mut y, &tr("Top-k"), "vtopk", &mut tk, 0.0, 200.0, &|v| if v < 1.0 { tr("off") } else { format!("{}", v as usize) });
            s.top_k = tk as usize;
            row(ui, &mut y, &tr("Top-p"), "vtopp", &mut s.top_p, 0.05, 1.0, &|v| format!("{v:.2}"));
            row(ui, &mut y, &tr("Min-p"), "vminp", &mut s.min_p, 0.0, 0.5, &|v| format!("{v:.2}"));
            row(ui, &mut y, &tr("Repetition penalty"), "vrep", &mut s.repetition_penalty, 1.0, 2.0, &|v| format!("{v:.2}"));
            row(ui, &mut y, &tr("Longest answer"), "vmax", max_tokens, 16.0, 1024.0, &|v| trf("{} tokens", &[&(v as usize)]));
            let mut seed = s.seed as f32;
            row(ui, &mut y, &tr("Seed"), "vseed", &mut seed, 1.0, 65535.0, &|v| format!("{}", v as u64));
            s.seed = seed as u64;
        } else {
            row(ui, &mut y, &tr("Creativity"), "vtemp", &mut s.temperature, 0.0, 1.5, &|v| {
                if v < 0.35 {
                    tr("Focused")
                } else if v < 0.95 {
                    tr("Balanced")
                } else {
                    tr("Creative")
                }
            });
            row(ui, &mut y, &tr("Longest answer"), "vmax", max_tokens, 16.0, 1024.0, &|v| trf("{} tokens", &[&(v as usize)]));
            y += 6.0;
            modeldive_ui::audit::bind("settings");
            if ui.button(Rect::new(sx, y, sw, 26.0), &tr("More sampling controls (Advanced)"), ButtonKind::Link) {
                switch_to_adv = true;
            }
            y += 30.0;
        }
        y - area.y
    });
    switch_to_adv
}
