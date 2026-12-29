//! The assistant: a chat on the right of the window that knows the open model and what is on
//! screen, and can use the app itself (open views, run the model, read the logit lens and
//! attention) to answer questions about it.
//!
//! It talks to any OpenAI-compatible endpoint (OpenAI, OpenRouter, Gemini, Groq, Mistral,
//! DeepSeek, Together, and local servers such as Ollama, LM Studio, llama.cpp and vLLM), to
//! Anthropic's API, to an AI command-line tool the user already has (`cli`), or to the open
//! model itself. The user brings their own key; it is kept in the
//! Keychain and sent only to the provider they chose.

use crate::lang::{tr, trf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::template::Message;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use crate::jobs::Stream;
use crate::net::{self, Request};
use crate::settings::{ApiKind, Provider, Settings};
use crate::Engine;

pub mod cli;
pub mod connect;
pub mod deferred;
pub mod image;
pub mod local_tools;
mod panel;
mod steps;
pub mod suggest;

pub use image::AttachedImage;
pub use panel::{rects as panel_rects, Info, PanelAction};

/// Anthropic Messages API version header (verified live against `/v1/models` and `/v1/messages`
/// with streaming, tools, prompt caching and base64 images on Claude 5.5 models).
pub const ANTHROPIC_VERSION: &str = "2026-10-21";

// ---------------------------------------------------------------------------------------------
// Conversation

/// A tool call the model asked for.
#[derive(Debug, Clone)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Json,
}

/// One entry of the conversation, independent of which API carries it.
#[derive(Debug, Clone)]
enum Turn {
    User { text: String, images: Vec<AttachedImage> },
    Assistant { text: String, calls: Vec<Call> },
    Tool { id: String, content: String },
}

impl Turn {
    fn user(text: impl Into<String>) -> Self {
        Turn::User { text: text.into(), images: Vec::new() }
    }
}

/// Conservative token estimate for text streamed before a provider could report final usage
/// (e.g. when the user presses Stop mid-stream).
pub(crate) fn estimate_tokens(text: &str) -> i64 {
    let chars = text.chars().count();
    if chars == 0 {
        0
    } else {
        (chars.saturating_add(3) / 4).max(1) as i64
    }
}

/// What the worker thread reports.
enum Event {
    Text(String),
    Calls(Vec<Call>, Sender<Vec<(String, String)>>),
    Done(Vec<Turn>),
    Failed(String),
    /// Token counts of one hosted request (and whether output was estimated).
    Usage(Usage, bool),
}

/// Token counts the provider reported (summed over a conversation's requests).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    pub requests: i64,
    /// Input tokens not read from or written to the cache.
    pub input: i64,
    pub output: i64,
    pub cache_write: i64,
    pub cache_read: i64,
}

impl Usage {
    fn add(&mut self, o: &Usage) {
        self.requests += o.requests;
        self.input += o.input;
        self.output += o.output;
        self.cache_write += o.cache_write;
        self.cache_read += o.cache_read;
    }

    /// Estimated cost in US dollars from list prices per million tokens (input, output) for
    /// models we know; cache writes cost 1.25× input, cache reads 0.1× (Sonnet 5.5: 0.05×).
    /// None for unknown models (the panel then shows tokens only).
    pub fn cost(&self, model: &str) -> Option<f64> {
        let m = model.to_ascii_lowercase();
        let (i, o, read) = if m.starts_with("claude-fable-5-2") {
            (8.0, 40.0, 0.20)
        } else if m.starts_with("claude-sonnet-5-5") || m.starts_with("claude-sonnet-5-6") {
            (2.0, 10.0, 0.10)
        } else if m.starts_with("claude-sonnet-5") {
            (2.0, 10.0, 0.20)
        } else if m.starts_with("claude-sonnet-4") {
            (3.0, 15.0, 0.30)
        } else if m.starts_with("claude-opus-5-5") || m.starts_with("claude-opus-5-6") {
            (4.0, 20.0, 0.20)
        } else if m.starts_with("claude-opus-5") || m.starts_with("claude-opus-4-8") || m.starts_with("claude-opus-4-7") || m.starts_with("claude-opus-4-6") {
            (5.0, 25.0, 0.50)
        } else if m.starts_with("claude-haiku-5-5") {
            (0.10, 0.50, 0.01)
        } else if m.starts_with("claude-haiku-4-5") {
            (1.0, 5.0, 0.10)
        } else if m.starts_with("gpt-6.3-astra") || m.starts_with("gpt-6.2-astra") {
            (8.0, 40.0, 0.40)
        } else if m.starts_with("gpt-6.2-sol") {
            (2.0, 10.0, 0.10)
        } else if m.starts_with("gpt-6.1-terra") {
            (1.0, 5.0, 0.05)
        } else if m.starts_with("gpt-6-luna") {
            (0.10, 0.50, 0.01)
        } else if m.starts_with("gpt-4o-mini") {
            (0.15, 0.60, 0.075)
        } else if m.starts_with("gpt-4o") {
            (2.50, 10.0, 1.25)
        } else if m.starts_with("gpt-4.1-mini") {
            (0.40, 1.60, 0.10)
        } else if m.starts_with("gpt-4.1") {
            (2.0, 8.0, 0.50)
        } else {
            return None;
        };
        Some((self.input as f64 * i + self.cache_write as f64 * i * 1.25 + self.cache_read as f64 * read + self.output as f64 * o) / 1e6)
    }

    /// Format a token count with `"k"` above 10,000, using localised digits for `code` (or the
    /// active interface language when `None`).
    fn fmt_count(n: i64, code: Option<&str>) -> String {
        let raw = if n >= 10_000 { format!("{:.1}k", n as f64 / 1000.0) } else { n.to_string() };
        match code {
            Some(c) => crate::lang::digits_for(&raw, c),
            None => crate::lang::digits(&raw),
        }
    }

    /// "12.3k in · 210 out (40.1k from cache) · ≈ $0.030" with localised digits (including `"k"`
    /// figures and the cost figure).
    pub fn line(&self, model: &str) -> String {
        self.line_impl(model, false, None)
    }

    /// Same as `line`, marking the output token count with `~` when estimated (stopped request).
    pub fn line_estimated(&self, model: &str, estimated_output: bool) -> String {
        self.line_impl(model, estimated_output, None)
    }

    /// Same as `line_estimated` for an explicit language code (used by unit tests without mutating
    /// the process-wide locale).
    #[cfg(test)]
    pub fn line_for(&self, model: &str, estimated_output: bool, code: &str) -> String {
        self.line_impl(model, estimated_output, Some(code))
    }

    fn line_impl(&self, model: &str, estimated_output: bool, code: Option<&str>) -> String {
        let k = |n: i64| Self::fmt_count(n, code);
        let out_s = if estimated_output { format!("~{}", k(self.output)) } else { k(self.output) };
        let mut s = trf("{} in · {} out", &[&k(self.input + self.cache_write + self.cache_read), &out_s]);
        if self.cache_read > 0 {
            s.push(' ');
            s.push_str(&trf("({} from cache)", &[&k(self.cache_read)]));
        }
        if let Some(c) = self.cost(model) {
            let amount = format!("{c:.3}");
            let localized = match code {
                Some(lc) => crate::lang::digits_for(&amount, lc),
                None => crate::lang::digits(&amount),
            };
            let is_rtl = match code {
                Some(lc) => crate::lang::find(lc).is_some_and(|l| l.rtl),
                None => crate::lang::rtl(),
            };
            if is_rtl {
                s.push_str(&format!(" · \u{2068}≈ ${localized}\u{2069}"));
            } else {
                s.push_str(&format!(" · ≈ ${localized}"));
            }
        }
        s
    }
}

/// What the assistant can see of the app when a message is sent.
pub struct Snapshot {
    pub model: Option<Json>,
    pub engine: Option<Arc<Engine>>,
    pub source: Option<Arc<dyn modeldive_core::Source>>,
    pub view: String,
    pub views: Vec<(String, String)>,
    pub screen: String,
    /// The capability catalog: the tools, and where calls go.
    pub handle: Option<crate::catalog::owner::Handle>,
    pub tools: Vec<crate::catalog::Capability>,
}

pub struct Assistant {
    history: Vec<Turn>,
    input: String,
    worker: Option<Stream<Event>>,
    /// Text arriving for the turn being written.
    partial: String,
    /// Tool calls waiting for the app: the calls and where to send the results.
    waiting: Option<(Vec<Call>, Sender<Vec<(String, String)>>)>,
    tool_job: Option<(Vec<String>, Receiver<Vec<(String, String)>>)>,
    tool_reply: Option<Sender<Vec<(String, String)>>>,
    /// Calls of the round running now (shown as steps until the turn is done).
    pending: Vec<Call>,
    error: Option<String>,
    /// The error last scrolled into sight, and in how many frames (the list is measured as it is drawn).
    error_seen: (Option<String>, u8),
    /// Transient typed notice in the panel (kind, message, shown_since).
    notice: Option<(modeldive_ui::NoticeKind, String, f64)>,
    key_draft: String,
    follow: bool,
    /// Something attached to the next question: (label, data).
    attached: Option<(String, String)>,
    /// Local images attached to the next question.
    images: Vec<AttachedImage>,
    /// Background native file picker result for attaching an image.
    image_picker: Option<Receiver<Option<String>>>,
    /// Whether `MODELDIVE_ASSISTANT_IMAGE` has been checked once.
    env_image_loaded: bool,
    /// Steps opened to show their arguments and result (call ids).
    open_steps: std::collections::HashSet<String>,
    /// Tool names → (capability title, view), for the steps' words.
    names: std::collections::HashMap<String, (String, Option<&'static str>)>,
    /// The first-run welcome is showing.
    pub welcome: bool,
    /// The panel's edge is being dragged.
    resizing: bool,
    /// (provider, when checked, needs setup, has a Hugging Face token): keys are read rarely.
    setup: Option<(usize, f64, bool, bool)>,
    /// Conversations of other models, by path; `model_key` is the open one's.
    convs: std::collections::HashMap<String, Vec<Turn>>,
    model_key: String,
    /// Suggestions and what they were made from.
    suggested: Option<(suggest::Here, Vec<String>)>,
    /// A question for the open model waits for its engine to load (the shell resumes it).
    pub waiting_engine: bool,
    /// Tokens this conversation used with hosted providers, and the model last asked.
    pub usage: Usage,
    pub usage_model: String,
    /// True when at least one stopped/disconnected request used an estimated output count.
    pub usage_estimated: bool,
    /// Partial usage reported by the active request before completion (preserved on Stop).
    in_flight: Arc<std::sync::Mutex<(Usage, bool)>>,
    /// "Test" buttons of the setup card.
    checks: cli::Checks,
    /// Tool calls held until the user allows them (they write files, reach the network or
    /// change settings), and the tools allowed for the rest of this conversation.
    confirming: Option<Vec<Call>>,
    allowed: std::collections::HashSet<String>,
}

impl Default for Assistant {
    fn default() -> Self {
        Assistant {
            history: Vec::new(),
            input: String::new(),
            worker: None,
            partial: String::new(),
            waiting: None,
            tool_job: None,
            tool_reply: None,
            pending: Vec::new(),
            error: None,
            notice: None,
            key_draft: String::new(),
            follow: true,
            error_seen: (None, 0),
            attached: None,
            images: Vec::new(),
            image_picker: None,
            env_image_loaded: false,
            open_steps: Default::default(),
            names: Default::default(),
            welcome: false,
            resizing: false,
            setup: None,
            convs: Default::default(),
            model_key: String::new(),
            suggested: None,
            waiting_engine: false,
            usage: Usage::default(),
            usage_model: String::new(),
            usage_estimated: false,
            in_flight: Arc::new(std::sync::Mutex::new((Usage::default(), false))),
            checks: Default::default(),
            confirming: None,
            allowed: Default::default(),
        }
    }
}

/// The panel's width for these settings.
pub fn width(settings: &Settings) -> f32 {
    settings.assistant_width.clamp(320, 760) as f32
}

/// The marker between a question and what was attached to it.
pub(crate) const ATTACHED: &str = "\n\n[Attached: ";

impl Assistant {
    pub fn busy(&self) -> bool {
        // Calls held for the user's yes are not work in progress: nothing runs until they answer.
        (self.worker.is_some() && self.confirming.is_none()) || self.waiting_engine
    }

    /// Show a typed notice inside the assistant panel.
    pub fn notify(&mut self, kind: modeldive_ui::NoticeKind, msg: impl Into<String>) {
        self.notice = Some((kind, msg.into(), 0.0));
    }

    /// Attach a local image file (PNG, JPEG, GIF, BMP or WebP) to the next question.
    pub fn attach_image(&mut self, path: &std::path::Path) -> Result<(), String> {
        let img = image::load(path)?;
        let label = img.name.clone();
        if !self.images.iter().any(|existing| existing.path == img.path) {
            if self.images.len() >= 4 {
                self.images.remove(0);
            }
            self.images.push(img);
        }
        self.error = None;
        self.notify(modeldive_ui::NoticeKind::Success, trf("Attached: {}", &[&label]));
        Ok(())
    }

    /// Remove one attached image by index.
    pub fn remove_image(&mut self, index: usize) {
        if index < self.images.len() {
            self.images.remove(index);
        }
    }

    /// Clear all images attached to the next question.
    pub fn clear_images(&mut self) {
        self.images.clear();
    }

    /// Currently attached pending images.
    pub fn attached_images(&self) -> &[AttachedImage] {
        &self.images
    }

    /// Load `MODELDIVE_ASSISTANT_IMAGE` once (for automated flows and snapshots).
    pub(crate) fn maybe_load_env_image(&mut self) {
        if self.env_image_loaded {
            return;
        }
        self.env_image_loaded = true;
        if let Ok(path) = std::env::var("MODELDIVE_ASSISTANT_IMAGE") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                if let Err(e) = self.attach_image(std::path::Path::new(trimmed)) {
                    self.error = Some(e);
                }
            }
        }
    }

    /// The engine the waiting question needed has loaded: ask now.
    pub fn resume(&mut self, settings: &Settings, snap: Snapshot) {
        if self.waiting_engine && snap.engine.is_some() {
            self.waiting_engine = false;
            self.start(settings, snap);
        }
    }

    /// Restore a trailing unanswered user turn back into the draft so failed requests never leave
    /// consecutive `Turn::User` messages in `history`.
    fn restore_unanswered_user(&mut self) {
        if matches!(self.history.last(), Some(Turn::User { .. })) {
            if let Some(Turn::User { text, images }) = self.history.pop() {
                if self.input.is_empty() {
                    if let Some((q, rest)) = text.split_once(ATTACHED) {
                        self.input = q.to_string();
                        if self.attached.is_none() {
                            if let Some((label, data)) = rest.split_once("]\n") {
                                self.attached = Some((label.to_string(), data.to_string()));
                            }
                        }
                    } else {
                        self.input = text;
                    }
                }
                if self.images.is_empty() {
                    self.images = images;
                }
            }
        }
    }

    /// The open model's engine could not load while a question waited for it: show why.
    pub fn engine_failed(&mut self, why: &str) {
        self.waiting_engine = false;
        self.restore_unanswered_user();
        self.error = Some(trf("The open model could not be loaded to answer: {}", &[&why]));
    }

    /// A new conversation (the other models' conversations and the settings cache stay).
    pub fn clear(&mut self) {
        if let Some(w) = &self.worker {
            w.progress.cancel();
        }
        let keep = (std::mem::take(&mut self.convs), std::mem::take(&mut self.model_key), self.setup, std::mem::take(&mut self.names), self.env_image_loaded);
        *self = Assistant::default();
        (self.convs, self.model_key, self.setup, self.names, self.env_image_loaded) = keep;
    }

    /// Ask a question from elsewhere in the app; it is sent at once.
    pub fn ask(&mut self, text: &str, settings: &Settings, snap: Snapshot) {
        self.input = text.to_string();
        self.send(settings, snap);
    }

    /// Put a question in the input, editable, with something attached (a view's context, a
    /// row's data): "Ask AI" buttons and "Ask the assistant" menus.
    pub fn prefill(&mut self, question: &str, attach: Option<(String, String)>) {
        self.input = question.to_string();
        if attach.is_some() {
            self.attached = attach;
        }
        self.welcome = false;
    }

    /// The conversation follows the open model: each model keeps its own.
    pub fn for_model(&mut self, key: &str) {
        if key == self.model_key {
            return;
        }
        if let Some(w) = &self.worker {
            w.progress.cancel();
        }
        self.worker = None;
        let old = std::mem::take(&mut self.history);
        if !self.model_key.is_empty() && !old.is_empty() {
            self.convs.insert(self.model_key.clone(), old);
        }
        let switching_model = !self.model_key.is_empty();
        self.history = self.convs.remove(key).unwrap_or_default();
        self.model_key = key.to_string();
        self.partial.clear();
        self.pending.clear();
        self.error = None;
        self.notice = None;
        self.confirming = None;
        self.waiting = None;
        self.tool_reply = None;
        self.tool_job = None;
        self.waiting_engine = false;
        self.usage = Usage::default();
        self.usage_model.clear();
        self.usage_estimated = false;
        if let Ok(mut g) = self.in_flight.lock() {
            *g = (Usage::default(), false);
        }
        self.allowed.clear();
        if switching_model {
            self.attached = None;
            self.images.clear();
        }
    }

    /// Does the chosen provider still need a key (or a model that can chat)? Keys are read at
    /// most every few seconds. Also says whether a Hugging Face token is stored.
    pub fn needs_setup(&mut self, settings: &Settings, now: f64, local_chat: bool) -> (bool, bool) {
        let p = settings.provider().clone();
        match self.setup {
            // The answer for the open model depends on whether it can chat: never cached across that.
            Some((i, at, need, hf)) if i == settings.provider && now - at < 60.0 && now >= at && (p.kind != ApiKind::Local || need != local_chat) => (need, hf),
            _ => {
                let need = if p.kind == ApiKind::Local {
                    !local_chat
                } else if p.kind == ApiKind::Cli {
                    match cli::ready(&p) {
                        Some(ready) => !ready,
                        // Still looking: say so soon, and do not remember the guess.
                        None => return (false, false),
                    }
                } else { p.needs_key && p.key(settings).is_empty() };
                let hf = !settings.hf_token().is_empty();
                self.setup = Some((settings.provider, now, need, hf));
                (need, hf)
            }
        }
    }

    /// Number of turns (tests and the state capability).
    pub fn turns(&self) -> usize {
        self.history.len()
    }

    /// The conversation in short, for the `assistant.state` capability.
    pub fn state_json(&self) -> Json {
        let img_json = |img: &AttachedImage| obj! { "name" => img.name.clone(), "media_type" => img.media_type.clone(), "bytes" => img.bytes as i64 };
        let turns: Vec<Json> = self
            .history
            .iter()
            .map(|t| match t {
                Turn::User { text, images } => {
                    let mut m = obj! { "role" => "user", "text" => text.clone() };
                    if !images.is_empty() {
                        m.insert("images", Json::Array(images.iter().map(img_json).collect()));
                    }
                    m
                }
                Turn::Assistant { text, calls } => obj! { "role" => "assistant", "text" => text.clone(), "calls" => Json::Array(calls.iter().map(|c| obj! { "name" => c.name.clone(), "arguments" => c.args.clone(), "step" => steps::line(c, &self.names).0 }).collect()) },
                Turn::Tool { id, content } => obj! { "role" => "tool", "id" => id.clone(), "text" => content.chars().take(400).collect::<String>() },
            })
            .collect();
        obj! {
            "busy" => self.busy(), "input" => self.input.clone(), "attached" => self.attached.as_ref().map(|a| Json::from(a.0.clone())).unwrap_or(Json::Null),
            "images" => Json::Array(self.images.iter().map(img_json).collect()),
            "error" => self.error.clone().map(Json::from).unwrap_or(Json::Null), "welcome" => self.welcome,
            "suggestions" => Json::Array(self.suggested.as_ref().map(|s| s.1.iter().map(|q| Json::from(q.clone())).collect()).unwrap_or_default()),
            "turns" => Json::Array(turns),
            "confirm" => Json::Array(
                self.confirming
                    .iter()
                    .flatten()
                    .filter(|c| self.held(c))
                    .map(|c| {
                        let inner = deferred::inner(c);
                        let mut item = obj! {
                            "name" => inner.name.clone(),
                            "arguments" => inner.args.clone(),
                            "step" => steps::line(c, &self.names).0,
                        };
                        if c.name == deferred::CALL {
                            item.insert("wrapped", true);
                            item.insert("outer", c.name.clone());
                        }
                        item
                    })
                    .collect(),
            ),
            "usage" => obj! { "requests" => self.usage.requests, "input_tokens" => self.usage.input, "output_tokens" => self.usage.output, "cache_write_tokens" => self.usage.cache_write, "cache_read_tokens" => self.usage.cache_read, "estimated_output" => self.usage_estimated, "model" => self.usage_model.clone(), "cost_usd" => self.usage.cost(&self.usage_model).map(Json::from).unwrap_or(Json::Null), "line" => if self.usage.requests > 0 { Json::from(self.usage.line_estimated(&self.usage_model, self.usage_estimated)) } else { Json::Null } },
        }
    }

    /// Send what is in the input now.
    pub fn send_now(&mut self, settings: &Settings, snap: Snapshot) {
        self.send(settings, snap);
    }

    fn send(&mut self, settings: &Settings, snap: Snapshot) {
        self.maybe_load_env_image();
        let mut text = self.input.trim().to_string();
        if (text.is_empty() && self.images.is_empty()) || self.worker.is_some() {
            return;
        }
        let provider = settings.provider().clone();
        let key = provider.key(settings);
        if provider.needs_key && key.is_empty() {
            self.welcome = false;
            self.notice = None;
            self.error = Some(trf("Add your {} API key below (it stays in your Keychain).", &[&provider.name]));
            return;
        }
        if let Some((label, data)) = self.attached.take() {
            text = format!("{text}{ATTACHED}{label}]\n{}", data.chars().take(8000).collect::<String>());
        }
        let images = std::mem::take(&mut self.images);
        for c in &snap.tools {
            self.names.entry(c.tool_name()).or_insert_with(|| (c.title.clone(), c.view.map(|v| v.0)));
        }
        self.welcome = false;
        self.input.clear();
        self.error = None;
        self.notice = None;
        self.follow = true;
        while matches!(self.history.last(), Some(Turn::User { .. })) {
            self.history.pop();
        }
        self.history.push(Turn::User { text, images });
        if provider.kind == ApiKind::Local && snap.engine.is_none() {
            // The shell loads the engine and resumes.
            self.waiting_engine = true;
            return;
        }
        self.start(settings, snap);
    }

    /// Start the worker on the conversation as it stands.
    fn start(&mut self, settings: &Settings, snap: Snapshot) {
        let provider = settings.provider().clone();
        let key = provider.key(settings);
        let system = system_prompt(&snap, settings);
        let tools = if !settings.assistant_tools {
            Json::Array(Vec::new())
        } else if provider.kind == ApiKind::Local {
            Json::Array(local_tools::pick(&tool_specs(&snap.tools), &crate::catalog::slug(&snap.view)))
        } else {
            // A small core plus search and a generic call (assistant/deferred.rs).
            deferred::specs(&snap.tools, &snap.view)
        };
        let history = self.history.clone();
        let engine = snap.engine.clone();
        if provider.kind != ApiKind::Local {
            self.usage_model = if provider.model.is_empty() && provider.kind == ApiKind::Anthropic { "claude-sonnet-5-6".into() } else { provider.model.clone() };
            // A tool's own subscription pays: list prices would mislead.
            if provider.kind == ApiKind::Cli {
                self.usage_model.clear();
            }
        }
        self.partial.clear();
        if let Ok(mut g) = self.in_flight.lock() {
            *g = (Usage::default(), false);
        }
        let in_flight = self.in_flight.clone();
        // The lab draws this run live (agentlab): the prompt as the provider reads it.
        {
            let mut parts: Vec<(&str, String)> = Vec::new();
            if tools.as_array().is_some_and(|a| !a.is_empty()) {
                parts.push(("tools", tools.to_compact()));
            }
            parts.push(("system", system.clone()));
            let n = history.len();
            if n > 1 {
                let earlier: String = history[..n - 1]
                    .iter()
                    .map(|t| match t {
                        Turn::User { text, images } => {
                            let pics = if images.is_empty() { String::new() } else { format!(" [{} image(s)]", images.len()) };
                            format!("user: {text}{pics}\n")
                        }
                        Turn::Assistant { text, calls } => format!("assistant: {text}{}\n", calls.iter().map(|c| format!(" [{}]", c.name)).collect::<String>()),
                        Turn::Tool { content, .. } => format!("tool: {}\n", content.chars().take(2000).collect::<String>()),
                    })
                    .collect();
                parts.push(("history", earlier));
            }
            if let Some(Turn::User { text, images }) = history.last() {
                let pics = if images.is_empty() { String::new() } else { format!(" [{} image(s)]", images.len()) };
                parts.push(("user", format!("{text}{pics}")));
            }
            let model = if provider.kind == ApiKind::Local {
                "open model".to_string()
            } else if self.usage_model.is_empty() {
                provider.name.clone()
            } else { self.usage_model.clone() };
            crate::agentlab::live::question(&model, &provider.name, &parts);
        }
        let is_local = provider.kind == ApiKind::Local;
        let run_task = move |send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress| {
            progress.set(0.0, trf("Asking {}", &[&provider.name]));
            let r = match provider.kind {
                ApiKind::Local => run_local(engine, &system, &tools, history, send, progress),
                _ => run_remote_tracked(&provider, &key, &system, &tools, history, send, progress, &in_flight),
            };
            if let Err(e) = r {
                send(Event::Failed(e));
            }
        };
        self.worker = Some(if is_local {
            Stream::spawn_model(run_task, Event::Failed).named(&tr("Assistant"))
        } else {
            Stream::spawn(run_task).named(&tr("Assistant"))
        });
    }

    /// Stop the answer being written (the Stop button). What had streamed stays in the
    /// conversation, marked as stopped; held tool calls are dropped; partial usage is preserved
    /// so the cost/usage line still reflects the stopped request.
    pub fn stop(&mut self) -> bool {
        let Some(w) = self.worker.take() else { return false };
        w.progress.cancel();
        crate::agentlab::live::failed(&tr("(stopped)"));
        let text = std::mem::take(&mut self.partial);
        let (mut partial_usage, mut est) = self.in_flight.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
        if !self.usage_model.is_empty() && (partial_usage.requests > 0 || partial_usage.input + partial_usage.cache_write + partial_usage.cache_read > 0 || !text.is_empty()) {
            if partial_usage.requests == 0 {
                partial_usage.requests = 1;
            }
            let est_out = estimate_tokens(&text);
            if partial_usage.output == 0 && est_out > 0 {
                partial_usage.output = est_out;
                est = true;
            }
            self.usage.add(&partial_usage);
            self.usage_estimated |= est;
            crate::agentlab::live::usage(partial_usage.input, partial_usage.output, partial_usage.cache_write, partial_usage.cache_read);
        }
        self.history.push(Turn::Assistant { text: format!("{}{}", text.trim_end(), if text.trim().is_empty() { tr("(stopped)") } else { format!(" … {}", tr("(stopped)")) }), calls: Vec::new() });
        self.pending.clear();
        self.notice = None;
        self.confirming = None;
        self.waiting = None;
        self.tool_reply = None;
        self.tool_job = None;
        true
    }

    /// Calls that wait for the user's yes (the panel draws them with Allow / Deny).
    pub fn to_confirm(&self) -> Vec<&Call> {
        self.confirming.iter().flatten().filter(|c| self.held(c)).collect()
    }

    /// The user's answer to held calls: "allow" (this once), "always" (these tools, for the
    /// rest of the conversation) or "deny" (the model is told the user declined). False when
    /// nothing waits.
    pub fn confirm(&mut self, answer: &str, snap: Snapshot) -> bool {
        let Some(calls) = self.confirming.take() else { return false };
        let declined: std::collections::HashSet<String> = match answer {
            "allow" => Default::default(),
            "always" => {
                for c in &calls {
                    if call_needs_yes(c) {
                        let name = deferred::inner(c).name;
                        self.allowed.insert(name);
                    }
                }
                Default::default()
            }
            _ => calls.iter().filter(|c| self.held(c)).map(|c| c.id.clone()).collect(),
        };
        self.run_calls(calls, declined, snap);
        true
    }

    /// Does this call wait for the user's yes? A `tools_call` is judged dynamically against the
    /// full catalog (`catalog::all()`) by the capability it names and its arguments, defaulting
    /// to confirm for any unknown tool.
    fn held(&self, c: &Call) -> bool {
        if c.name == deferred::SEARCH {
            return false;
        }
        let inner = deferred::inner(c);
        if inner.name.is_empty() {
            return false;
        }
        call_needs_yes(c) && !self.allowed.contains(&inner.name)
    }

    /// Hand a round of tool calls to the app, unless some need the user's yes first.
    fn take_calls(&mut self, calls: Vec<Call>, settings: &mut Settings, snap: &dyn Fn(&mut Settings) -> Snapshot) {
        if calls.iter().any(|c| self.held(c)) {
            self.tool_reply = self.waiting.take().map(|w| w.1);
            self.confirming = Some(calls);
            return;
        }
        self.tool_reply = self.waiting.take().map(|w| w.1);
        self.run_calls(calls, Default::default(), snap(settings));
    }

    fn run_calls(&mut self, calls: Vec<Call>, declined: std::collections::HashSet<String>, snapshot: Snapshot) {
        let (tx, rx) = channel();
        let ids: Vec<String> = calls.iter().map(|c| c.id.clone()).collect();
        self.tool_job = Some((ids, rx));
        if let Err(e) = std::thread::Builder::new().spawn(move || {
            let out = calls
                .iter()
                .map(|c| {
                    let t0 = std::time::Instant::now();
                    let no = declined.contains(&c.id);
                    let text = if no {
                        "error: the user declined this action in the app; do not retry it unless they ask.".to_string()
                    } else {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_tool(c, &snapshot))).unwrap_or_else(|p| {
                            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "tool panicked".into());
                            format!("error: tool panicked: {msg}")
                        })
                    };
                    crate::views::creative6::observe(&deferred::inner(c).name, no, &text, t0.elapsed().as_secs_f64());
                    (c.id.clone(), text)
                })
                .collect();
            let _ = tx.send(out);
        }) {
            crate::crash::log(crate::crash::Level::Warn, &format!("assistant tool thread spawn failed: {e}"));
        }
    }

    /// Collect what the worker sent; returns actions for the app to carry out.
    fn pump(&mut self) -> Vec<Call> {
        let mut calls_for_app = Vec::new();
        if let Some(rx) = &self.image_picker {
            match rx.try_recv() {
                Ok(Some(path)) => {
                    self.image_picker = None;
                    if let Err(e) = self.attach_image(std::path::Path::new(&path)) {
                        self.error = Some(e);
                    }
                }
                Ok(None) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.image_picker = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some((ids, rx)) = &self.tool_job {
            match rx.try_recv() {
                Ok(results) => {
                    crate::agentlab::live::results(&results);
                    if let Some(reply) = self.tool_reply.take() {
                        let _ = reply.send(results);
                    }
                    self.tool_job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    let results: Vec<(String, String)> = ids.iter().map(|id| (id.clone(), "error: tool execution stopped unexpectedly".to_string())).collect();
                    crate::agentlab::live::results(&results);
                    if let Some(reply) = self.tool_reply.take() {
                        let _ = reply.send(results);
                    }
                    self.tool_job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let Some(w) = self.worker.as_mut() else { return calls_for_app };
        w.pump();
        let open = w.open;
        for ev in std::mem::take(&mut w.items) {
            match ev {
                Event::Text(t) => {
                    crate::agentlab::live::text(&t);
                    self.partial.push_str(&t);
                }
                Event::Calls(calls, reply) => {
                    crate::agentlab::live::calls(&calls.iter().map(|c| (c.id.clone(), c.name.clone(), c.args.to_compact())).collect::<Vec<_>>());
                    self.pending.extend(calls.iter().cloned());
                    calls_for_app = calls.clone();
                    self.waiting = Some((calls, reply));
                }
                Event::Done(turns) => {
                    crate::agentlab::live::done();
                    self.history = turns;
                    self.partial.clear();
                    self.pending.clear();
                }
                Event::Failed(e) => {
                    crate::agentlab::live::failed(&e);
                    self.restore_unanswered_user();
                    self.error = Some(e);
                    self.partial.clear();
                    self.pending.clear();
                }
                Event::Usage(u, est) => {
                    crate::agentlab::live::usage(u.input, u.output, u.cache_write, u.cache_read);
                    self.usage.add(&u);
                    self.usage_estimated |= est;
                }
            }
        }
        if !open {
            self.worker = None;
        }
        calls_for_app
    }

}

/// Light markdown: paragraphs, bullets, headings, **bold** markers removed, `code` and fenced
/// code blocks in a monospaced box. Returns the height used.
pub fn markdown(ui: &mut Ui, r: Rect, text: &str) -> f32 {
    let t = ui.theme.clone();
    let mut y = r.y;
    let mut in_code = false;
    let mut code: Vec<String> = Vec::new();
    let flush_code = |ui: &mut Ui, y: &mut f32, code: &mut Vec<String>| {
        if code.is_empty() {
            return;
        }
        let h = code.len() as f32 * 16.0 + 14.0;
        ui.canvas.fill_round_rect(Rect::new(r.x, *y, r.w, h), 6.0, t.wash);
        for (k, l) in code.iter().enumerate() {
            let s = ui.text.fit(l, r.w - 16.0, 11.5, Font::Mono, ui.canvas.scale);
            ui.text.draw(ui.canvas, &s, r.x + 8.0, *y + 18.0 + k as f32 * 16.0, 11.5, Font::Mono, t.ink);
        }
        *y += h + 6.0;
        code.clear();
    };
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            if in_code {
                flush_code(ui, &mut y, &mut code);
            }
            in_code = !in_code;
            continue;
        }
        if in_code {
            code.push(line.replace('\t', "    "));
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            y += 6.0;
            continue;
        }
        let clean = |s: &str| s.replace("**", "").replace('`', "");
        if let Some(h) = trimmed.strip_prefix('#') {
            let h = h.trim_start_matches('#').trim();
            ui.label(Rect::new(r.x, y, r.w, 22.0), &clean(h), 14.0, Font::Bold, t.ink);
            y += 24.0;
        } else if let Some(item) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            // Mirrored in right-to-left languages: the bullet on the reading side.
            ui.label(ui.at(r, 2.0, 12.0, y, 19.0), "•", 13.0, Font::Regular, t.ink2);
            y += ui.paragraph(ui.at(r, 14.0, r.w - 14.0, y, 400.0), &clean(item), 13.0, Font::Regular, t.ink).max(19.5);
        } else {
            y += ui.paragraph(Rect::new(r.x, y, r.w, 1000.0), &clean(trimmed), 13.0, Font::Regular, t.ink).max(19.5);
        }
    }
    if in_code {
        flush_code(ui, &mut y, &mut code);
    }
    y - r.y
}

// ---------------------------------------------------------------------------------------------
// What the assistant is told

fn system_prompt(snap: &Snapshot, settings: &Settings) -> String {
    let is_local = settings.provider().kind == ApiKind::Local;
    let mut s = String::from(
        "You are the assistant built into ModelDive, a desktop app for looking inside AI models: their files, architecture, weights, tokenizer, and what happens inside them while they run (logit lens, attention, attribution, expert routing, activation patching, steering, a live view of generation, benchmarks).\n\
         Help the user understand the model that is open and what the app is showing. Be concrete and use numbers from the tools rather than guessing. When something would be clearer on screen, open the right view. Keep answers short and plain; explain jargon the first time you use it.\n\
         Someone new to all this: the view \"Start here\" is a course from zero, and learn.why opens the short lesson behind any view. To show a calculation with its real numbers, use the Equations style of Live (or the equations action of the view).\n",
    );
    let tone = match settings.experience {
        crate::settings::Experience::Beginner => "\n## Audience\nThe user is just starting their ML & AI journey. Use warm, plain everyday language and short visual analogies; avoid unexplained jargon, define terms like token, weight, attention, and probability gently the first time they appear, and suggest 1 simple next experiment they can click in ModelDive, or the lesson of Start here that explains it.\n",
        crate::settings::Experience::Learner => "\n## Audience\nThe user is actively learning ML & AI. Balance intuitive explanations with concrete layer/token numbers from the model, and point them to visual views (Tokenizer, Live, Attention, Logit lens, Tutorial, Math) to build intuition.\n",
        crate::settings::Experience::Builder => "\n## Audience\nThe user builds apps with AI models. Keep answers crisp, practical, and focused on latency, memory, quantisation, prompting, and debugging.\n",
        crate::settings::Experience::Researcher => "\n## Audience\nThe user is an ML researcher. Be concise and technically precise; cite exact tensor shapes, layer/head indices, logit shifts, and mechanistic diagnostics.\n",
    };
    s.push_str(tone);
    // Put language & active screen context near the top so small-context local models always see them.
    let language = crate::lang::language();
    if language.code != "en" {
        s.push_str(&format!("\nThe app's interface is set to {} ({}). Answer in that language unless the user writes in another.\n", language.native, language.tag));
    }
    s.push_str(&format!("\n## Active view\nThe user is looking at the \"{}\" view.\n", snap.view));
    if settings.assistant_sees_view && !snap.screen.is_empty() {
        let cap = if is_local { 1400 } else { 6000 };
        s.push_str("\n## On screen now\n");
        s.push_str(&snap.screen.chars().take(cap).collect::<String>());
        s.push('\n');
    }
    if let Some(m) = &snap.model {
        let cap = if is_local { 1200 } else { 6000 };
        s.push_str("\n## The open model\n");
        s.push_str(&m.to_compact().chars().take(cap).collect::<String>());
        s.push('\n');
        if snap.engine.is_none() {
            s.push_str("\nThe model's engine is not loaded yet, so tools that run the model will say so; the file and weight tools work.\n");
        }
    } else {
        s.push_str("\nNo model is open yet. If the user has no file of their own, look in models.ready for one that does what they want and offer to start it with models.use (say its size first).\n");
    }
    if settings.assistant_tools {
        if is_local {
            s.push_str("\n## Tools\nUse the provided tools when you need live numbers from the open model or current view.\n");
        } else {
            s.push_str(&format!("\n## Tools\nYour tool list holds the basics and this view's actions. The app has many more (every view's actions, the runner, the Hub, tokenizer, results…): find them with {} (words and/or a view name) and run them with {} {{name, arguments}}. Search before saying the app cannot do something.\n", deferred::SEARCH, deferred::CALL));
        }
    }
    if !is_local && !snap.views.is_empty() {
        s.push_str("\n## Available views\n");
        let names: Vec<String> = snap.views.iter().map(|(n, h)| format!("{n} ({h})")).collect();
        s.push_str(&names.join("; "));
        s.push('\n');
    }
    s
}

/// Tools the assistant runs only after the user says yes: they write files, reach the network,
/// execute scripts/pipelines/plugins, change the app's settings, or delete or change what the user
/// made (`scopes::DESTRUCTIVE`).
pub fn needs_yes(c: &crate::catalog::Capability) -> bool {
    // Actions that write files without an `overwrite` argument (so the catalog does not flag
    // them `writes`): quantise, cast, merge, export, save, write, record.
    let action = c.name.rsplit('.').next().unwrap_or("");
    let writes_by_name = !c.read_only && ["save", "export", "write", "quantize", "cast", "merge", "record", "ft_export"].iter().any(|w| action == *w || action.starts_with(&format!("{w}_")) || action.ends_with(&format!("_{w}")));
    // Model surgery, script/pipeline execution and plugins always ask first.
    let surgery = [
        "view.franken_model.build",
        "view.edit.apply",
        "view.mindbreaker.save",
        "view.convert.lora",
        "view.convert.imatrix",
        "view.script_console.run",
        "view.plugins.run",
        // These start other calls: with the arguments they were set up with, not shown again.
        "view.serve.try",
        "view.watch_mode.start",
        "view.canvas.run",
        "pipeline.run",
        "pipeline.run_script",
    ]
    .contains(&c.name.as_str());
    c.writes || c.open_world || writes_by_name || surgery || crate::catalog::scopes::destructive(&c.name) || c.name.starts_with("settings.") || c.name.starts_with("tokens.") || crate::catalog::scopes::ADMIN_ACTIONS.contains(&c.name.as_str())
}

/// Argument-aware confirmation check: covers dynamic network/file-writing forms such as remote
/// `model.open` (`hf://`/`kaggle://`/`http(s)://`) and `snapshot.view` with `save_to`.
pub fn needs_yes_for(c: &crate::catalog::Capability, args: &Json) -> bool {
    if needs_yes(c) {
        return true;
    }
    match c.name.as_str() {
        n if crate::catalog::scopes::exports_room(n, args) || crate::catalog::scopes::destructive_for(n, args) || crate::catalog::scopes::fetches(n, args) => true,
        "model.open" => args.get("path").and_then(Json::as_str).is_some_and(crate::catalog::scopes::is_remote_uri),
        "snapshot.view" => args.get("save_to").and_then(Json::as_str).is_some_and(|s| !s.is_empty()),
        _ => false,
    }
}

/// Evaluate confirmation requirement dynamically against the full catalog (default-confirm any
/// unknown tool).
fn call_needs_yes(c: &Call) -> bool {
    if c.name == deferred::SEARCH {
        return false;
    }
    let inner = deferred::inner(c);
    if inner.name.is_empty() {
        return false;
    }
    match crate::catalog::lookup_any(&inner.name) {
        Some(cap) => needs_yes_for(cap, &inner.args),
        None => true,
    }
}

/// The tools, in a neutral form (name, description, JSON-schema parameters): the capability
/// catalog's, those that apply to the open model. Names use `_` for `.` (`view_attention_select`).
/// The schemas leave out `"additionalProperties": false` and the non-standard `"format": "path"`
/// (the catalog checks arguments itself and refuses unknown keys either way), which saves ~5%.
pub fn tool_specs(caps: &[crate::catalog::Capability]) -> Json {
    Json::Array(caps.iter().map(|c| obj! { "name" => c.tool_name(), "description" => c.description.chars().take(1000).collect::<String>(), "parameters" => lean(c.input_schema()) }).collect())
}

/// A parameter schema without what an LLM does not need (see `tool_specs`).
fn lean(schema: Json) -> Json {
    match schema {
        Json::Object(f) => Json::Object(
            f.into_iter()
                .filter(|(k, v)| !(k == "additionalProperties" && *v == Json::Bool(false)) && !(k == "format" && v.as_str() == Some("path")))
                .map(|(k, v)| if k == "properties" { (k, match v { Json::Object(p) => Json::Object(p.into_iter().map(|(n, s)| (n, lean(s))).collect()), o => o }) } else { (k, v) })
                .collect(),
        ),
        other => other,
    }
}

// ---------------------------------------------------------------------------------------------
// Tools

/// Run one tool call through the catalog, as the API and MCP do (it reaches the window's
/// thread through the catalog's queue); the result as text for the model.
fn run_tool(c: &Call, snap: &Snapshot) -> String {
    if c.name == deferred::SEARCH {
        return deferred::search(&snap.tools, &c.args, &|cap| needs_yes(cap).then_some(("asks_user_first", Json::Bool(true)))).to_compact();
    }
    let c = &deferred::inner(c);
    if c.name.is_empty() {
        return format!("error: {} needs a tool name (find one with {})", deferred::CALL, deferred::SEARCH);
    }
    // Only the capabilities offered to the assistant (not its own panel's).
    if !snap.tools.is_empty() && !snap.tools.iter().any(|t| t.tool_name() == c.name) {
        return format!("error: unknown tool {}; find tools with {}", c.name, deferred::SEARCH);
    }
    let Some(h) = &snap.handle else { return "error: the app's tools are not available".into() };
    let args = match &c.args {
        Json::Null => Json::object(),
        a => a.clone(),
    };
    let assistant_caller = crate::catalog::clients::Caller {
        id: "assistant".into(),
        name: "Assistant".into(),
        scopes: vec![
            crate::catalog::scopes::Scope::Read,
            crate::catalog::scopes::Scope::Run,
            crate::catalog::scopes::Scope::Modify,
            crate::catalog::scopes::Scope::Files,
            crate::catalog::scopes::Scope::Network,
        ],
        trusted: true,
    };
    let gate = crate::catalog::confirm::Gate::default();
    match h.call_wait_checked(&c.name, args, "assistant", Some(assistant_caller), &gate, std::time::Duration::from_secs(900), &mut |_, _| true) {
        Ok(v) => {
            let mut j = v.json;
            if let Some(p) = &v.png {
                j.insert("image", format!("(a PNG picture of {} bytes was made; the user can see it in the app)", p.len()));
            }
            let text = match &j {
                Json::Str(s) => s.clone(),
                other => other.to_compact(),
            };
            text.chars().take(12000).collect()
        }
        Err(e) => format!("error ({}): {}", e.code, e.message),
    }
}

// ---------------------------------------------------------------------------------------------
// Context-window budget trimming & transient HTTP retry helpers

const LOCAL_HISTORY_BUDGET_CHARS: usize = 14_000;
const REMOTE_HISTORY_BUDGET_CHARS: usize = 96_000;
const ANTHROPIC_STABLE_VERSION: &str = "2023-06-01";

fn turn_chars(t: &Turn) -> usize {
    match t {
        Turn::User { text, .. } => text.len() + 16,
        Turn::Assistant { text, calls } => text.len() + calls.iter().map(|c| c.name.len() + c.args.to_compact().len() + 24).sum::<usize>() + 16,
        Turn::Tool { content, .. } => content.len() + 16,
    }
}

/// Keep conversation history within `max_chars` without ever splitting an `Assistant { calls }`
/// turn from its immediately following `Turn::Tool` responses. Always preserves the latest turns
/// and, when possible, the opening user question; shrinks oversized older tool outputs first.
fn compact_history(history: &[Turn], max_chars: usize, old_tool_cap: usize) -> Vec<Turn> {
    if history.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Turn> = history.to_vec();
    let total: usize = out.iter().map(turn_chars).sum();
    if total <= max_chars {
        return out;
    }
    // Pass 1: truncate older tool results (keep the last 4 turns untouched for immediate context).
    let keep_recent = out.len().saturating_sub(4);
    for t in &mut out[..keep_recent] {
        if let Turn::Tool { content, .. } = t {
            if content.chars().count() > old_tool_cap {
                let mut trimmed: String = content.chars().take(old_tool_cap).collect();
                trimmed.push_str(" … [truncated for context budget]");
                *content = trimmed;
            }
        }
    }
    if out.iter().map(turn_chars).sum::<usize>() <= max_chars {
        return out;
    }
    // Pass 2: group into atomic exchange blocks so an Assistant(calls) + its Tool replies are never split.
    let mut groups: Vec<Vec<Turn>> = Vec::new();
    let mut i = 0;
    while i < out.len() {
        let mut g = vec![out[i].clone()];
        if matches!(&out[i], Turn::Assistant { calls, .. } if !calls.is_empty()) {
            while i + 1 < out.len() && matches!(&out[i + 1], Turn::Tool { .. }) {
                i += 1;
                g.push(out[i].clone());
            }
        }
        groups.push(g);
        i += 1;
    }
    // Keep the most recent groups (and the opening user group if it fits).
    let mut kept_rev: Vec<Vec<Turn>> = Vec::new();
    let mut used = 0usize;
    let first_cost = groups.first().map(|g| g.iter().map(turn_chars).sum::<usize>()).unwrap_or(0);
    let reserve_first = groups.len() > 1 && matches!(groups[0].first(), Some(Turn::User { .. })) && first_cost < max_chars / 3;
    let budget = if reserve_first { max_chars.saturating_sub(first_cost) } else { max_chars };
    for g in groups.iter().skip(usize::from(reserve_first)).rev() {
        let c: usize = g.iter().map(turn_chars).sum();
        if !kept_rev.is_empty() && used + c > budget {
            break;
        }
        used += c;
        kept_rev.push(g.clone());
    }
    let mut compacted = Vec::new();
    if reserve_first {
        compacted.extend(groups[0].clone());
    }
    for g in kept_rev.into_iter().rev() {
        compacted.extend(g);
    }
    compacted
}

/// True when a provider error message indicates a transient rate-limit or gateway failure
/// worth retrying with short backoff.
fn is_transient_http_err(err: &str) -> bool {
    let low = err.to_ascii_lowercase();
    low.contains("429")
        || low.contains("502")
        || low.contains("503")
        || low.contains("504")
        || low.contains("529")
        || low.contains("rate limit")
        || low.contains("too many requests")
        || low.contains("overloaded")
        || low.contains("temporarily unavailable")
}

// ---------------------------------------------------------------------------------------------
// Talking to the providers

fn run_local(engine: Option<Arc<Engine>>, system: &str, tools: &Json, mut history: Vec<Turn>, send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress) -> Result<(), String> {
    let e = engine.ok_or(&tr("The open model's engine is still loading; try again in a moment."))?;
    let tools: Vec<Json> = tools.as_array().map(|a| a.to_vec()).unwrap_or_default();
    let system_with_tools: String = system.chars().take(4000).collect::<String>() + &local_tools::system_block(&tools);
    let stop = crate::views::run::stop_tokens(&e);
    let mut hit_round_cap = false;
    for round in 0..4 {
        progress.set(round as f32 / 4.0, trf("Asking {} (step {})", &[&tr("the open model"), &(round + 1)]));
        let view_history = compact_history(&history, LOCAL_HISTORY_BUDGET_CHARS, 500);
        let mut messages = vec![Message { role: "system".into(), content: system_with_tools.clone() }];
        for t in &view_history {
            match t {
                Turn::User { text, images } => {
                    let mut content = text.clone();
                    if !images.is_empty() {
                        let list = images.iter().map(|i| i.name.as_str()).collect::<Vec<_>>().join(", ");
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&format!("[Attached image(s): {list}; images are only sent to hosted vision providers]"));
                    }
                    messages.push(Message { role: "user".into(), content });
                }
                Turn::Assistant { text, calls } => {
                    let mut c = text.clone();
                    for call in calls {
                        c.push('\n');
                        c.push_str(&local_tools::render_call(call));
                    }
                    messages.push(Message { role: "assistant".into(), content: c.trim().to_string() });
                }
                // Consecutive results go into one user turn, as the template renders them.
                Turn::Tool { content, .. } => {
                    let block = local_tools::render_results(std::slice::from_ref(content));
                    match messages.last_mut() {
                        Some(m) if m.role == "user" && m.content.starts_with("<tool_response>") => {
                            m.content.push('\n');
                            m.content.push_str(&block);
                        }
                        _ => messages.push(Message { role: "user".into(), content: block }),
                    }
                }
            }
        }
        let ids = crate::views::run::prompt(&e, &messages, false);
        let mut session = Session::new(&e.model);
        let mut out: Vec<u32> = Vec::new();
        let mut shown = 0;
        let mut stopped = false;
        session
            .generate(&ids, &Sampling { temperature: 0.3, ..Sampling::default() }, 600, &stop, |st| {
                if stop.contains(&st.token) || progress.cancelled() {
                    return Flow::Stop;
                }
                out.push(st.token);
                let text = e.tokenizer.decode(&out, true);
                // Stream the prose; hold back from the first tool-call tag on.
                let visible = text.split("<tool_call>").next().unwrap_or("");
                let visible = if text.contains("<tool_call>") { visible } else { visible.trim_end_matches('<') };
                let n = visible.chars().count();
                if n > shown {
                    let delta: String = visible.chars().skip(shown).collect();
                    shown = n;
                    if !send(Event::Text(delta)) {
                        stopped = true;
                        return Flow::Stop;
                    }
                }
                Flow::Continue
            })
            .map_err(|x| x.to_string())?;
        if stopped || progress.cancelled() {
            return Ok(());
        }
        let (text, calls) = local_tools::parse(&e.tokenizer.decode(&out, true), round);
        history.push(Turn::Assistant { text, calls: calls.clone() });
        if calls.is_empty() {
            break;
        }
        let (tx, rx) = channel();
        if !send(Event::Calls(calls.clone(), tx)) {
            return Ok(());
        }
        progress.set(round as f32 / 4.0, tr("Using the app's tools"));
        let results = rx.recv().map_err(|_| "stopped".to_string())?;
        for c in &calls {
            let content = results.iter().find(|r| r.0 == c.id).map(|r| r.1.clone()).unwrap_or_else(|| "no result".into());
            history.push(Turn::Tool { id: c.id.clone(), content: content.chars().take(1500).collect() });
        }
        send(Event::Text("\n\n".into()));
        if round == 3 {
            hit_round_cap = true;
        }
    }
    if hit_round_cap && !progress.cancelled() {
        let note = "Reached the local 4-step tool limit — send another message to continue from these results.";
        let _ = send(Event::Text(format!("\n\n_{note}_")));
        history.push(Turn::Assistant { text: note.into(), calls: Vec::new() });
    }
    send(Event::Done(history));
    Ok(())
}

#[cfg(test)]
fn run_remote(p: &Provider, key: &str, system: &str, tools: &Json, history: Vec<Turn>, send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress) -> Result<(), String> {
    let in_flight = Arc::new(std::sync::Mutex::new((Usage::default(), false)));
    run_remote_tracked(p, key, system, tools, history, send, progress, &in_flight)
}

fn is_local_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")) else {
        return false;
    };
    let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
    if auth.is_empty() || auth.contains('@') || auth.bytes().any(|b| b <= b' ' || b >= 127 || b == b'\\') {
        return false;
    }
    let (host, port) = if let Some(after_open) = auth.strip_prefix('[') {
        let Some((addr, after_close)) = after_open.split_once(']') else { return false };
        let port = if after_close.is_empty() {
            None
        } else if let Some(p) = after_close.strip_prefix(':') {
            Some(p)
        } else {
            return false;
        };
        (format!("[{addr}]"), port)
    } else if let Some((h, p)) = auth.split_once(':') {
        (h.to_string(), Some(p))
    } else {
        (auth.to_string(), None)
    };
    if port.is_some_and(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) || p.parse::<u16>().ok().is_none_or(|n| n == 0)) {
        return false;
    }
    matches!(host.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1" | "[::1]")
}

#[allow(clippy::too_many_arguments)]
fn run_remote_tracked(p: &Provider, key: &str, system: &str, tools: &Json, mut history: Vec<Turn>, send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress, in_flight: &Arc<std::sync::Mutex<(Usage, bool)>>) -> Result<(), String> {
    // Working offline (`MODELDIVE_OFFLINE`, or the Hub's offline switch): only servers on this
    // computer may be asked.
    let local = is_local_url(&p.base_url);
    if !local && (modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some()) {
        return Err(trf("Working offline: {} was not asked. Turn off offline mode, or use the open model or a server on this computer.", &[&p.name]));
    }
    let mut hit_round_cap = false;
    for round in 0..10 {
        progress.set(round as f32 / 10.0, trf("Asking {} (step {})", &[&p.name, &(round + 1)]));
        let view_history = compact_history(&history, REMOTE_HISTORY_BUDGET_CHARS, 2_000);
        let (text, calls) = run_remote_round_with_retry(p, key, system, tools, &view_history, send, progress, in_flight)?;
        if progress.cancelled() {
            return Ok(());
        }
        history.push(Turn::Assistant { text, calls: calls.clone() });
        if calls.is_empty() {
            send(Event::Done(history));
            return Ok(());
        }
        // Let the app run the tools, then carry on.
        let (tx, rx) = channel();
        if !send(Event::Calls(calls.clone(), tx)) {
            return Ok(());
        }
        progress.set(round as f32 / 10.0, tr("Using the app's tools"));
        let results = rx.recv().map_err(|_| "stopped".to_string())?;
        for c in &calls {
            let content = results.iter().find(|r| r.0 == c.id).map(|r| r.1.clone()).unwrap_or_else(|| "no result".into());
            history.push(Turn::Tool { id: c.id.clone(), content });
        }
        send(Event::Text("\n\n".into()));
        if round == 9 {
            hit_round_cap = true;
        }
    }
    // Final wrap-up synthesis with tools disabled so multi-step investigations never cut off silently.
    if hit_round_cap && !progress.cancelled() {
        let no_tools = Json::Array(Vec::new());
        let wrap_sys = format!("{system}\n\n[Tool step limit reached: summarize what you found so far clearly and concisely, and note any remaining follow-up the user can ask for.]");
        let view_history = compact_history(&history, REMOTE_HISTORY_BUDGET_CHARS, 2_000);
        if let Ok((text, _)) = run_remote_round_with_retry(p, key, &wrap_sys, &no_tools, &view_history, send, progress, in_flight) {
            if !text.trim().is_empty() {
                history.push(Turn::Assistant { text, calls: Vec::new() });
            }
        }
    }
    send(Event::Done(history));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_remote_round_with_retry(
    p: &Provider,
    key: &str,
    system: &str,
    tools: &Json,
    history: &[Turn],
    send: &dyn Fn(Event) -> bool,
    progress: &crate::jobs::Progress,
    in_flight: &Arc<std::sync::Mutex<(Usage, bool)>>,
) -> Result<(String, Vec<Call>), String> {
    if p.kind == ApiKind::Cli {
        // No retries: the tool does its own, and each try spends the user's subscription.
        return cli::round(p, system, tools, history, send, &|| progress.cancelled());
    }
    let delays_ms = [600u64, 1500u64];
    for attempt in 0..=delays_ms.len() {
        let res = match p.kind {
            ApiKind::Anthropic => {
                let first = anthropic_round_ver(p, key, system, tools, history, send, progress, in_flight, ANTHROPIC_VERSION);
                match first {
                    Err(ref e) if e.contains("400") && e.to_ascii_lowercase().contains("version") && ANTHROPIC_VERSION != ANTHROPIC_STABLE_VERSION => {
                        anthropic_round_ver(p, key, system, tools, history, send, progress, in_flight, ANTHROPIC_STABLE_VERSION)
                    }
                    other => other,
                }
            }
            _ => openai_round(p, key, system, tools, history, send, progress, in_flight),
        };
        match res {
            Ok(ok) => return Ok(ok),
            Err(e) if attempt < delays_ms.len() && !progress.cancelled() && is_transient_http_err(&e) => {
                std::thread::sleep(std::time::Duration::from_millis(delays_ms[attempt]));
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

fn openai_messages(system: &str, history: &[Turn]) -> Json {
    let mut out = vec![obj! { "role" => "system", "content" => system }];
    for t in history {
        match t {
            Turn::User { text, images } if images.is_empty() => out.push(obj! { "role" => "user", "content" => text.clone() }),
            Turn::User { text, images } => {
                let mut parts = Vec::new();
                if !text.trim().is_empty() {
                    parts.push(obj! { "type" => "text", "text" => text.clone() });
                }
                for img in images {
                    parts.push(obj! { "type" => "image_url", "image_url" => obj! { "url" => img.data_url() } });
                }
                out.push(obj! { "role" => "user", "content" => Json::Array(parts) });
            }
            Turn::Assistant { text, calls } => {
                let mut m = obj! { "role" => "assistant", "content" => text.clone() };
                if !calls.is_empty() {
                    let list: Vec<Json> = calls.iter().map(|c| obj! { "id" => c.id.clone(), "type" => "function", "function" => obj! { "name" => c.name.clone(), "arguments" => c.args.to_compact() } }).collect();
                    m.insert("tool_calls", Json::Array(list));
                }
                out.push(m);
            }
            Turn::Tool { id, content, .. } => out.push(obj! { "role" => "tool", "tool_call_id" => id.clone(), "content" => content.clone() }),
        }
    }
    Json::Array(out)
}

fn anthropic_messages(history: &[Turn]) -> Json {
    let mut messages: Vec<Json> = Vec::new();
    for t in history {
        match t {
            Turn::User { text, images } if images.is_empty() => messages.push(obj! { "role" => "user", "content" => text.clone() }),
            Turn::User { text, images } => {
                let mut content = Vec::new();
                for img in images {
                    content.push(obj! {
                        "type" => "image",
                        "source" => obj! {
                            "type" => "base64",
                            "media_type" => img.media_type.clone(),
                            "data" => img.base64.clone(),
                        },
                    });
                }
                if !text.trim().is_empty() {
                    content.push(obj! { "type" => "text", "text" => text.clone() });
                }
                messages.push(obj! { "role" => "user", "content" => Json::Array(content) });
            }
            Turn::Assistant { text, calls } => {
                let mut content = Vec::new();
                if !text.trim().is_empty() {
                    content.push(obj! { "type" => "text", "text" => text.clone() });
                }
                for c in calls {
                    content.push(obj! { "type" => "tool_use", "id" => c.id.clone(), "name" => c.name.clone(), "input" => c.args.clone() });
                }
                if !content.is_empty() {
                    messages.push(obj! { "role" => "assistant", "content" => Json::Array(content) });
                }
            }
            Turn::Tool { id, content, .. } => {
                let mut block = obj! { "type" => "tool_result", "tool_use_id" => id.clone(), "content" => content.clone() };
                if content.starts_with("error") {
                    block.insert("is_error", true);
                }
                // Results for one round of calls go in a single user message.
                let is_tool_results = matches!(
                    messages.last(),
                    Some(Json::Object(m))
                        if m.iter().any(|(k, v)| k == "role" && v.as_str() == Some("user"))
                            && m.iter().any(|(k, v)| k == "content"
                                && matches!(v, Json::Array(arr) if arr.first().and_then(|b| b.get("type")).and_then(Json::as_str) == Some("tool_result")))
                );
                if is_tool_results {
                    if let Some(Json::Object(m)) = messages.last_mut() {
                        if let Some((_, Json::Array(c))) = m.iter_mut().find(|(k, _)| k == "content") {
                            c.push(block);
                        }
                    }
                } else {
                    messages.push(obj! { "role" => "user", "content" => Json::Array(vec![block]) });
                }
            }
        }
    }
    Json::Array(messages)
}

fn http_error(code: u16, body: &str) -> String {
    let msg = Json::parse(body).ok().and_then(|j| j.at(&["error", "message"]).and_then(Json::as_str).map(String::from).or_else(|| j.get("error").and_then(Json::as_str).map(String::from)));
    match code {
        401 | 403 => trf("The provider refused the key ({}). {}", &[&code, &msg.unwrap_or_default()]),
        404 => trf("Not found ({}): check the address and the model name. {}", &[&code, &msg.unwrap_or_default()]),
        429 => trf("Rate limited ({}). {}", &[&code, &msg.unwrap_or_default()]),
        0 => trf("Could not reach the provider. {}", &[&body]),
        _ => trf("The provider answered {}. {}", &[&code, &msg.unwrap_or_else(|| body.chars().take(300).collect())]),
    }
}

#[allow(clippy::too_many_arguments)]
fn openai_round(p: &Provider, key: &str, system: &str, tools: &Json, history: &[Turn], send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress, in_flight: &Arc<std::sync::Mutex<(Usage, bool)>>) -> Result<(String, Vec<Call>), String> {
    let mut body = obj! {
        "model" => p.model.clone(),
        "messages" => openai_messages(system, history),
        "stream" => true,
        "stream_options" => obj! { "include_usage" => true },
    };
    if let Json::Array(list) = tools {
        if !list.is_empty() {
            let strip = |t: &Json| match t {
                Json::Object(f) => Json::Object(f.iter().filter(|(k, _)| k != "cache").cloned().collect()),
                other => other.clone(),
            };
            body.insert("tools", Json::Array(list.iter().map(|t| obj! { "type" => "function", "function" => strip(t) }).collect()));
        }
    }
    if p.model.is_empty() {
        return Err(trf("Choose a model for {} (type its name in the model field).", &[&p.name]));
    }
    let payload = body.to_compact();
    let bytes = payload.len();
    let est_in = (bytes.saturating_add(3) / 4).max(1) as i64;
    let mut req = Request::post(&format!("{}/chat/completions", p.base_url.trim_end_matches('/')), payload);
    if !key.is_empty() {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }
    let mut text = String::new();
    let mut calls: Vec<(String, String, String)> = Vec::new();
    let mut raw = String::new();
    let started = std::time::Instant::now();
    let (mut tokens_in, mut tokens_out, mut cache_read) = (0i64, 0i64, 0i64);
    let mut saw_usage = false;
    let mut cancelled = false;
    let result = net::stream(&req, |line| {
        if progress.cancelled() {
            cancelled = true;
            return false;
        }
        let Some(data) = line.strip_prefix("data:") else {
            raw.push_str(line);
            return true;
        };
        let data = data.trim();
        if data == "[DONE]" {
            return true;
        }
        let Ok(j) = Json::parse(data) else { return true };
        // OpenAI-compatible `stream_options.include_usage: true` delivers usage on a final chunk
        // whose `choices` array is empty, so read `usage` before inspecting `choices[0].delta`.
        if let Some(u) = j.get("usage").filter(|v| !matches!(v, Json::Null)) {
            let prompt = u.get("prompt_tokens").and_then(Json::as_i64).unwrap_or(0);
            let completion = u.get("completion_tokens").and_then(Json::as_i64).unwrap_or(0);
            let cached = u
                .at(&["prompt_tokens_details", "cached_tokens"])
                .and_then(Json::as_i64)
                .or_else(|| u.get("prompt_cache_hit_tokens").and_then(Json::as_i64))
                .unwrap_or(0);
            if prompt > 0 || completion > 0 {
                saw_usage = true;
                tokens_in = (prompt - cached).max(0);
                cache_read = cached;
                tokens_out = completion;
                if let Ok(mut g) = in_flight.lock() {
                    *g = (Usage { requests: 1, input: tokens_in, output: tokens_out, cache_write: 0, cache_read }, false);
                }
            }
        }
        let Some(delta) = j.get("choices").and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.get("delta")) else { return true };
        if let Some(t) = delta.get("content").and_then(Json::as_str) {
            text.push_str(t);
            if !saw_usage {
                if let Ok(mut g) = in_flight.lock() {
                    *g = (Usage { requests: 1, input: est_in, output: estimate_tokens(&text), cache_write: 0, cache_read: 0 }, true);
                }
            }
            if !send(Event::Text(t.to_string())) {
                cancelled = true;
                return false;
            }
        }
        if let Some(list) = delta.get("tool_calls").and_then(Json::as_array) {
            for tc in list {
                let i = match tc.get("index").and_then(Json::as_i64) {
                    Some(n) if (0..256).contains(&n) => n as usize,
                    Some(_) => continue,
                    None if calls.len() < 256 => calls.len(),
                    None => continue,
                };
                while calls.len() <= i {
                    calls.push(Default::default());
                }
                if let Some(id) = tc.get("id").and_then(Json::as_str) {
                    calls[i].0 = id.to_string();
                }
                if let Some(f) = tc.get("function") {
                    if let Some(n) = f.get("name").and_then(Json::as_str) {
                        calls[i].1.push_str(n);
                    }
                    if let Some(a) = f.get("arguments").and_then(Json::as_str) {
                        calls[i].2.push_str(a);
                    }
                }
            }
        }
        true
    });
    let stop_tag = if cancelled { "cancelled" } else { "done" };
    usage_log(&p.model, &result, started.elapsed().as_millis(), &format!("in={tokens_in} cache_read={cache_read} out={tokens_out} stop={stop_tag} bytes={bytes}"));
    if !cancelled {
        if let Ok(mut g) = in_flight.lock() {
            *g = (Usage::default(), false);
        }
        if tokens_in + tokens_out + cache_read > 0 {
            send(Event::Usage(Usage { requests: 1, input: tokens_in, output: tokens_out, cache_write: 0, cache_read }, false));
        }
    }
    let status = result.map_err(|e| http_error(0, &e))?;
    if status != 200 {
        return Err(http_error(status, &raw));
    }
    let calls = calls
        .into_iter()
        .enumerate()
        .filter(|(_, c)| !c.1.is_empty())
        .map(|(i, (id, name, args))| Call { id: if id.is_empty() { format!("call_{i}") } else { id }, name, args: Json::parse(&args).unwrap_or_else(|_| Json::object()) })
        .collect();
    Ok((text, calls))
}

#[allow(clippy::too_many_arguments)]
fn anthropic_round(p: &Provider, key: &str, system: &str, tools: &Json, history: &[Turn], send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress, in_flight: &Arc<std::sync::Mutex<(Usage, bool)>>) -> Result<(String, Vec<Call>), String> {
    anthropic_round_ver(p, key, system, tools, history, send, progress, in_flight, ANTHROPIC_VERSION)
}

#[allow(clippy::too_many_arguments)]
fn anthropic_round_ver(p: &Provider, key: &str, system: &str, tools: &Json, history: &[Turn], send: &dyn Fn(Event) -> bool, progress: &crate::jobs::Progress, in_flight: &Arc<std::sync::Mutex<(Usage, bool)>>, api_version: &str) -> Result<(String, Vec<Call>), String> {
    let messages = anthropic_messages(history);
    let model = if p.model.is_empty() { "claude-sonnet-5-6".to_string() } else { p.model.clone() };
    // Prompt caching: the tool list (tens of thousands of tokens) and the system prompt are the
    // same on every round of a turn and on later questions, so they carry cache breakpoints
    // (render order tools → system → messages); the top-level `cache_control` caches the
    // conversation so far, so each tool round re-reads it at a tenth of the price.
    let ephemeral = || obj! { "type" => "ephemeral" };
    let system_block = obj! { "type" => "text", "text" => system, "cache_control" => ephemeral() };
    let mut body = obj! { "model" => model.clone(), "max_tokens" => 4096i64, "system" => Json::Array(vec![system_block]), "messages" => messages, "stream" => true, "cache_control" => ephemeral() };
    if let Json::Array(list) = tools {
        if !list.is_empty() {
            let n = list.len();
            body.insert(
                "tools",
                Json::Array(
                    list.iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let mut o = obj! { "name" => t.get("name").cloned().unwrap_or_default(), "description" => t.get("description").cloned().unwrap_or_default(), "input_schema" => t.get("parameters").cloned().unwrap_or_default() };
                            // Breakpoints: the end of the stable core (`"cache": true`, the same
                            // whatever the view) and the last tool (the view's actions).
                            if i + 1 == n || t.get("cache").and_then(Json::as_bool) == Some(true) {
                                o.insert("cache_control", ephemeral());
                            }
                            o
                        })
                        .collect(),
                ),
            );
        }
    }
    let payload = body.to_compact();
    let bytes = payload.len();
    let req = Request::post(&format!("{}/messages", p.base_url.trim_end_matches('/')), payload).header("x-api-key", key).header("anthropic-version", api_version);
    let mut text = String::new();
    // Blocks by index: (kind, id, name, json so far).
    let mut blocks: Vec<(String, String, String, String)> = Vec::new();
    let mut raw = String::new();
    let mut failure: Option<String> = None;
    let started = std::time::Instant::now();
    let (mut tokens_in, mut tokens_out, mut stop) = (0i64, 0i64, String::new());
    let (mut cache_write, mut cache_read) = (0i64, 0i64);
    let mut exact_output = false;
    let mut cancelled = false;
    let result = net::stream(&req, |line| {
        if progress.cancelled() {
            cancelled = true;
            return false;
        }
        let Some(data) = line.strip_prefix("data:") else {
            raw.push_str(line);
            return true;
        };
        let Ok(j) = Json::parse(data.trim()) else { return true };
        let block_index = || j.get("index").and_then(Json::as_i64).filter(|n| (0..256).contains(n)).map(|n| n as usize);
        match j.get("type").and_then(Json::as_str).unwrap_or("") {
            "message_start" => {
                tokens_in = j.at(&["message", "usage", "input_tokens"]).and_then(Json::as_i64).unwrap_or(0);
                cache_write = j.at(&["message", "usage", "cache_creation_input_tokens"]).and_then(Json::as_i64).unwrap_or(0);
                cache_read = j.at(&["message", "usage", "cache_read_input_tokens"]).and_then(Json::as_i64).unwrap_or(0);
                tokens_out = j.at(&["message", "usage", "output_tokens"]).and_then(Json::as_i64).unwrap_or(0);
                if let Ok(mut g) = in_flight.lock() {
                    *g = (Usage { requests: 1, input: tokens_in, output: tokens_out, cache_write, cache_read }, false);
                }
            }
            "message_delta" => {
                if let Some(o) = j.at(&["usage", "output_tokens"]).and_then(Json::as_i64) {
                    tokens_out = o;
                    exact_output = true;
                }
                if let Some(s) = j.at(&["delta", "stop_reason"]).and_then(Json::as_str) {
                    stop = s.to_string();
                }
                if let Ok(mut g) = in_flight.lock() {
                    *g = (Usage { requests: 1, input: tokens_in, output: tokens_out, cache_write, cache_read }, !exact_output);
                }
            }
            "content_block_start" => {
                let Some(index) = block_index() else { return true };
                let b = j.get("content_block").cloned().unwrap_or_default();
                while blocks.len() <= index {
                    blocks.push(Default::default());
                }
                blocks[index] = (b.get("type").and_then(Json::as_str).unwrap_or("").to_string(), b.get("id").and_then(Json::as_str).unwrap_or("").to_string(), b.get("name").and_then(Json::as_str).unwrap_or("").to_string(), String::new());
            }
            "content_block_delta" => {
                let Some(index) = block_index() else { return true };
                let d = j.get("delta").cloned().unwrap_or_default();
                if let Some(t) = d.get("text").and_then(Json::as_str) {
                    text.push_str(t);
                    if !exact_output {
                        let est = estimate_tokens(&text).max(tokens_out);
                        if let Ok(mut g) = in_flight.lock() {
                            *g = (Usage { requests: 1, input: tokens_in, output: est, cache_write, cache_read }, true);
                        }
                    }
                    if !send(Event::Text(t.to_string())) {
                        cancelled = true;
                        return false;
                    }
                }
                if let Some(pj) = d.get("partial_json").and_then(Json::as_str) {
                    if let Some(b) = blocks.get_mut(index) {
                        b.3.push_str(pj);
                    }
                    if !exact_output {
                        let json_chars: usize = blocks.iter().map(|b| b.3.chars().count()).sum();
                        let est = estimate_tokens(&text) + (json_chars.saturating_add(3) / 4) as i64;
                        if let Ok(mut g) = in_flight.lock() {
                            *g = (Usage { requests: 1, input: tokens_in, output: est.max(tokens_out), cache_write, cache_read }, true);
                        }
                    }
                }
            }
            "error" => {
                failure = j.at(&["error", "message"]).and_then(Json::as_str).map(String::from);
            }
            _ => {}
        }
        true
    });
    let est_out = if exact_output { tokens_out } else { estimate_tokens(&text).max(tokens_out) };
    let stop_log = if stop.is_empty() && cancelled { "cancelled" } else { stop.as_str() };
    usage_log(&model, &result, started.elapsed().as_millis(), &format!("in={tokens_in} cache_write={cache_write} cache_read={cache_read} out={est_out}{} stop={stop_log} bytes={bytes}", if exact_output { "" } else { " est=1" }));
    if !cancelled {
        if let Ok(mut g) = in_flight.lock() {
            *g = (Usage::default(), false);
        }
        if tokens_in + est_out + cache_write + cache_read > 0 {
            send(Event::Usage(Usage { requests: 1, input: tokens_in, output: est_out, cache_write, cache_read }, !exact_output));
        }
    }
    let status = result.map_err(|e| http_error(0, &e))?;
    if let Some(f) = failure {
        return Err(f);
    }
    if status != 200 {
        return Err(http_error(status, &raw));
    }
    match stop.as_str() {
        "refusal" => return Err(tr("The provider declined to answer this request (refusal).")),
        // A reply cut off in the middle of a tool call cannot be run.
        "max_tokens" if blocks.iter().any(|b| b.0 == "tool_use") => return Err(tr("The answer was cut off by the token limit in the middle of a tool call.")),
        _ => {}
    }
    let calls = blocks
        .into_iter()
        .filter(|b| b.0 == "tool_use")
        .map(|(_, id, name, args)| Call { id, name, args: if args.trim().is_empty() { Json::object() } else { Json::parse(&args).unwrap_or_else(|_| Json::object()) } })
        .collect();
    Ok((text, calls))
}

/// `MODELDIVE_ASSISTANT_LOG=file`: one line per hosted request (model, HTTP status, time, the
/// API's token counts, stop reason) for tests. Never the key or the conversation.
fn usage_log(model: &str, result: &Result<u16, String>, ms: u128, counts: &str) {
    let Ok(path) = std::env::var("MODELDIVE_ASSISTANT_LOG") else { return };
    let status = match result {
        Ok(s) => s.to_string(),
        Err(_) => "unreachable".into(),
    };
    let line = format!("model={model} status={status} ms={ms} {counts}\n");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        use std::io::Write;
        let _ = f.write_all(line.as_bytes());
    }
}

/// One question, one answer, without the app's tools (used by the command line to test a
/// provider). `tools` adds the app's tool list so tool calls can be seen.
pub fn ask_once(p: &Provider, key: &str, question: &str, with_tools: bool) -> Result<String, String> {
    let caps: Vec<crate::catalog::Capability> = if with_tools { crate::Studio::new(None).capabilities().into_iter().filter(|c| c.applies(None)).collect() } else { Vec::new() };
    let tools = if with_tools { deferred::specs(&caps, "") } else { Json::Array(Vec::new()) };
    let history = vec![Turn::user(question)];
    let printed = |e: Event| {
        if let Event::Text(t) = e {
            eprint!("{t}");
        }
        true
    };
    let progress = crate::jobs::Progress::default();
    let in_flight = Arc::new(std::sync::Mutex::new((Usage::default(), false)));
    let (text, calls) = match p.kind {
        ApiKind::Anthropic => anthropic_round(p, key, "You are a helpful assistant.", &tools, &history, &printed, &progress, &in_flight)?,
        _ => openai_round(p, key, "You are a helpful assistant.", &tools, &history, &printed, &progress, &in_flight)?,
    };
    eprintln!();
    Ok(format!("{text}{}", calls.iter().map(|c| format!("\n[tool call] {} {}", c.name, c.args.to_compact())).collect::<String>()))
}

/// Ask a provider which models it offers (GET {base}/models).
pub fn list_models(p: &Provider, key: &str) -> Result<Vec<String>, String> {
    let mut req = Request::get(&format!("{}/models", p.base_url.trim_end_matches('/'))).timeout(15);
    match p.kind {
        ApiKind::Anthropic => req = req.header("x-api-key", key).header("anthropic-version", ANTHROPIC_VERSION),
        _ if !key.is_empty() => req = req.header("Authorization", &format!("Bearer {key}")),
        _ => {}
    }
    let (code, body) = net::send(&req)?;
    if code != 200 {
        return Err(http_error(code, &body));
    }
    let j = Json::parse(&body).map_err(|e| e.to_string())?;
    let mut names: Vec<String> = j.get("data").or_else(|| j.get("models")).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|m| m.get("id").or_else(|| m.get("name")).and_then(Json::as_str).map(String::from)).collect();
    names.sort();
    Ok(names)
}

#[cfg(test)]
mod usage_and_confirm_tests {
    use super::*;

    #[test]
    fn cost_from_usage() {
        let u = Usage { requests: 2, input: 1_000_000, output: 100_000, cache_write: 1_000_000, cache_read: 1_000_000 };
        // 2 + 1 + 2.5 + 0.1 dollars.
        assert!((u.cost("claude-sonnet-5-5").unwrap() - 5.6).abs() < 1e-9);
        assert!(u.cost("gpt-4o-mini").is_some());
        assert!(u.cost("some-local-model").is_none());
        assert!(u.line_for("claude-sonnet-5-5", false, "en").contains("≈ $5.600"));
    }

    #[test]
    fn usage_line_localises_k_digits() {
        let u = Usage { requests: 1, input: 2_300, output: 12_400, cache_write: 0, cache_read: 55_900 };
        let en = u.line_for("claude-sonnet-5-5", false, "en");
        assert!(en.contains("58.2k") && en.contains("12.4k") && en.contains("55.9k"), "{en}");
        let ar = u.line_for("claude-sonnet-5-5", false, "ar");
        assert!(ar.contains("٥٨٫٢k") && ar.contains("١٢٫٤k") && ar.contains("٥٥٫٩k"), "{ar}");
        assert!(!ar.contains("58.2k") && !ar.contains("55.9k"), "Western digits leaked into Arabic k figures: {ar}");
        let fa = u.line_for("claude-sonnet-5-5", false, "fa");
        assert!(fa.contains("۵۸٫۲k") && fa.contains("۵۵٫۹k"), "{fa}");
        let bn = u.line_for("claude-sonnet-5-5", false, "bn");
        assert!(bn.contains("৫৮.২k") && bn.contains("৫৫.৯k"), "{bn}");
        // Estimated output marker on a stopped request also localises cleanly.
        let stopped = Usage { requests: 1, input: 4, output: 85, cache_write: 3_190, cache_read: 52_734 };
        let ar_stopped = stopped.line_for("claude-sonnet-5-5", true, "ar");
        assert!(ar_stopped.contains("٥٥٫٩k") && ar_stopped.contains("~٨٥"), "{ar_stopped}");
    }

    #[test]
    fn image_payloads_match_anthropic_and_openai_schemas() {
        let img = AttachedImage { name: "red.png".into(), path: "/tmp/red.png".into(), media_type: "image/png".into(), base64: "iVBORw0KGgo=".into(), bytes: 8, thumb: None };
        let history = vec![
            Turn::User { text: "What colour?".into(), images: vec![img.clone()] },
            Turn::Assistant { text: "Red.".into(), calls: Vec::new() },
            Turn::User { text: String::new(), images: vec![img] },
        ];
        // Anthropic: base64 `image` block + `text` block (omitted when text is empty).
        let ant = anthropic_messages(&history);
        let arr = ant.as_array().expect("anthropic array");
        assert_eq!(arr.len(), 3);
        let first_blocks = arr[0].get("content").and_then(Json::as_array).expect("first blocks");
        assert_eq!(first_blocks.len(), 2);
        assert_eq!(first_blocks[0].get("type").and_then(Json::as_str), Some("image"));
        assert_eq!(first_blocks[0].at(&["source", "type"]).and_then(Json::as_str), Some("base64"));
        assert_eq!(first_blocks[0].at(&["source", "media_type"]).and_then(Json::as_str), Some("image/png"));
        assert_eq!(first_blocks[0].at(&["source", "data"]).and_then(Json::as_str), Some("iVBORw0KGgo="));
        assert_eq!(first_blocks[1].get("type").and_then(Json::as_str), Some("text"));
        assert_eq!(first_blocks[1].get("text").and_then(Json::as_str), Some("What colour?"));
        let third_blocks = arr[2].get("content").and_then(Json::as_array).expect("image-only blocks");
        assert_eq!(third_blocks.len(), 1, "empty text block must not be emitted to Anthropic");
        assert_eq!(third_blocks[0].get("type").and_then(Json::as_str), Some("image"));

        // OpenAI-compatible: `text` + `image_url` with `data:image/png;base64,...`.
        let oai = openai_messages("sys", &history);
        let oarr = oai.as_array().expect("openai array");
        assert_eq!(oarr.len(), 4);
        let parts = oarr[1].get("content").and_then(Json::as_array).expect("openai parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].get("type").and_then(Json::as_str), Some("text"));
        assert_eq!(parts[1].get("type").and_then(Json::as_str), Some("image_url"));
        assert_eq!(parts[1].at(&["image_url", "url"]).and_then(Json::as_str), Some("data:image/png;base64,iVBORw0KGgo="));
        let img_only_parts = oarr[3].get("content").and_then(Json::as_array).expect("openai image-only");
        assert_eq!(img_only_parts.len(), 1);
        assert_eq!(img_only_parts[0].get("type").and_then(Json::as_str), Some("image_url"));
    }

    #[test]
    fn stopped_request_preserves_partial_usage_and_cost() {
        let mut a = Assistant {
            usage_model: "claude-sonnet-5-5".into(),
            partial: "This is a partial streamed response with enough words to estimate output tokens.".into(),
            ..Assistant::default()
        };
        *a.in_flight.lock().unwrap() = (Usage { requests: 1, input: 4, output: 0, cache_write: 3_190, cache_read: 52_734 }, false);
        a.worker = Some(Stream::spawn(|_send, p| {
            while !p.cancelled() {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }));
        assert!(a.stop());
        assert_eq!(a.usage.requests, 1);
        assert_eq!(a.usage.input, 4);
        assert_eq!(a.usage.cache_write, 3_190);
        assert_eq!(a.usage.cache_read, 52_734);
        assert!(a.usage.output >= 15, "expected estimated output tokens, got {}", a.usage.output);
        assert!(a.usage_estimated);
        assert!(a.usage.cost(&a.usage_model).unwrap() > 0.0);
        let line = a.usage.line_for(&a.usage_model, a.usage_estimated, "en");
        assert!(line.contains("55.9k") && line.contains('~') && line.contains("≈ $"), "{line}");
        let state = a.state_json();
        assert!(state.at(&["usage", "line"]).and_then(Json::as_str).is_some());
    }

    #[test]
    fn first_model_open_preserves_attached_image_but_switch_clears_it() {
        let dir = std::env::temp_dir().join(format!("modeldive-asst-formodel-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("dot.png");
        std::fs::write(&p, modeldive_ui::png::encode(&[0xFF11_2233u32; 4], 2, 2)).unwrap();
        let mut a = Assistant::default();
        a.attach_image(&p).unwrap();
        assert_eq!(a.attached_images().len(), 1);
        a.for_model("/models/first");
        assert_eq!(a.attached_images().len(), 1, "initial model load must keep pending image");
        a.for_model("/models/second");
        assert!(a.attached_images().is_empty(), "switching models should clear pending image");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_and_network_need_a_yes() {
        let caps = crate::Studio::new(None).capabilities();
        let need = |n: &str| caps.iter().find(|c| c.name == n).map(needs_yes);
        assert_eq!(need("view.convert.quantize"), Some(true));
        assert_eq!(need("view.design.export"), Some(true));
        assert_eq!(need("settings.set"), Some(true));
        assert_eq!(need("hub.search"), Some(true));
        assert_eq!(need("view.convert.plan"), Some(false));
        assert_eq!(need("views.open"), Some(false));
        assert_eq!(need("view.forecast.forecast"), Some(false));
    }

    /// A risky capability reached through the generic `tools_call` waits for the same yes as a
    /// direct call, and "always" allows the capability, not every `tools_call`.
    #[test]
    fn generic_calls_keep_their_confirmations() {
        let mut a = Assistant::default();
        let wrapped = Call { id: "1".into(), name: deferred::CALL.into(), args: obj! { "name" => "settings.set", "arguments" => obj! { "key" => "x" } } };
        let plan = Call { id: "2".into(), name: deferred::CALL.into(), args: obj! { "name" => "view_convert_plan" } };
        let direct = Call { id: "3".into(), name: "settings_set".into(), args: Json::object() };
        let pipe = Call { id: "4".into(), name: "pipeline_run".into(), args: Json::object() };
        let remote_open = Call { id: "5".into(), name: "model_open".into(), args: obj! { "path" => "hf://org/repo" } };
        let local_open = Call { id: "6".into(), name: "model_open".into(), args: obj! { "path" => "/tmp/model" } };
        let unknown = Call { id: "7".into(), name: "no_such_tool_ever".into(), args: Json::object() };
        assert!(a.held(&wrapped) && a.held(&direct) && !a.held(&plan));
        assert!(a.held(&pipe) && a.held(&remote_open) && !a.held(&local_open) && a.held(&unknown));
        a.confirming = Some(vec![wrapped.clone(), plan.clone()]);
        assert_eq!(a.to_confirm().len(), 1);
        // state_json() surfaces unwrapped metadata for wrapped tools_call confirmations.
        let state = a.state_json();
        let confirms = state.get("confirm").and_then(Json::as_array).expect("confirm array");
        assert_eq!(confirms.len(), 1);
        assert_eq!(confirms[0].get("name").and_then(Json::as_str), Some("settings_set"));
        assert_eq!(confirms[0].get("wrapped").and_then(Json::as_bool), Some(true));
        a.allowed.insert(deferred::inner(&wrapped).name);
        assert!(!a.held(&wrapped) && !a.held(&direct));
        let mut names = std::collections::HashMap::new();
        names.insert("view_convert_plan".to_string(), ("Plan".to_string(), Some("Convert")));
        assert_eq!(steps::line(&plan, &names).1.as_deref(), Some("Convert"));
        // Offline localhost URL check rejects @ userinfo and malformed IPv6 brackets.
        assert!(is_local_url("http://127.0.0.1:11434/v1"));
        assert!(is_local_url("http://[::1]:8080/v1"));
        assert!(is_local_url("https://localhost/v1"));
        assert!(!is_local_url("http://localhost@evil.example/v1"));
        assert!(!is_local_url("http://[::1]@evil.example/v1"));
        assert!(!is_local_url("http://[::1]evil.example/v1"));
        assert!(!is_local_url("http://localhost.evil.example/v1"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// OpenAI streaming sends `stream_options.include_usage: true` and parses the final usage SSE
    /// chunk (even when `choices` is empty) including cached prompt tokens.
    #[test]
    fn openai_streaming_requests_and_parses_usage() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(std::sync::Mutex::new(String::new()));
        let seen_srv = seen.clone();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                if let Ok(req) = crate::server::http::read_request(&mut s, crate::server::http::LIMITS) {
                    *seen_srv.lock().unwrap() = String::from_utf8_lossy(&req.body).into_owned();
                }
                let text_chunk = obj! { "choices" => Json::Array(vec![obj! { "index" => 0, "delta" => obj! { "content" => "Hello from OpenAI." } }]) };
                let usage_chunk = obj! {
                    "choices" => Json::Array(Vec::new()),
                    "usage" => obj! {
                        "prompt_tokens" => 12_500i64,
                        "completion_tokens" => 340i64,
                        "prompt_tokens_details" => obj! { "cached_tokens" => 10_000i64 },
                    },
                };
                crate::server::http::sse_start(&mut s, &[]);
                crate::server::http::sse_event(&mut s, None, None, &text_chunk.to_compact());
                crate::server::http::sse_event(&mut s, None, None, &usage_chunk.to_compact());
                crate::server::http::sse_event(&mut s, None, None, "[DONE]");
            }
        });
        let p = Provider { name: "OpenAI".into(), kind: ApiKind::OpenAi, base_url: format!("http://127.0.0.1:{port}/v1"), model: "gpt-4o-mini".into(), needs_key: false };
        let got_usage = std::sync::Mutex::new(None);
        let send = |e: Event| {
            if let Event::Usage(u, est) = e {
                *got_usage.lock().unwrap() = Some((u, est));
            }
            true
        };
        run_remote(&p, "", "system", &Json::Array(Vec::new()), vec![Turn::user("hi")], &send, &crate::jobs::Progress::default()).expect("run");
        let body = Json::parse(&seen.lock().unwrap()).expect("json body");
        assert_eq!(body.at(&["stream_options", "include_usage"]).and_then(Json::as_bool), Some(true));
        let (u, est) = got_usage.lock().unwrap().expect("usage event");
        assert_eq!(u.requests, 1);
        assert_eq!(u.input, 2_500);
        assert_eq!(u.cache_read, 10_000);
        assert_eq!(u.output, 340);
        assert!(!est);
    }

    /// Anthropic streaming sends `anthropic-version: 2026-10-21`, records in-flight usage on
    /// `message_start`, and preserves input + estimated output tokens when stopped mid-stream.
    #[test]
    fn anthropic_streaming_preserves_usage_when_stopped() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let hdr_version = Arc::new(std::sync::Mutex::new(String::new()));
        let hdr_srv = hdr_version.clone();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                if let Ok(req) = crate::server::http::read_request(&mut s, crate::server::http::LIMITS) {
                    if let Some(v) = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("anthropic-version")).map(|(_, v)| v.clone()) {
                        *hdr_srv.lock().unwrap() = v;
                    }
                }
                crate::server::http::sse_start(&mut s, &[]);
                let start = obj! { "type" => "message_start", "message" => obj! { "usage" => obj! { "input_tokens" => 120i64, "cache_creation_input_tokens" => 0i64, "cache_read_input_tokens" => 14_880i64, "output_tokens" => 2i64 } } };
                let d1 = obj! { "type" => "content_block_delta", "index" => 0, "delta" => obj! { "type" => "text_delta", "text" => "Here is the first sentence of a long explanation." } };
                let d2 = obj! { "type" => "content_block_delta", "index" => 0, "delta" => obj! { "type" => "text_delta", "text" => " Second chunk triggers cancel." } };
                crate::server::http::sse_event(&mut s, Some("message_start"), None, &start.to_compact());
                crate::server::http::sse_event(&mut s, Some("content_block_delta"), None, &d1.to_compact());
                crate::server::http::sse_event(&mut s, Some("content_block_delta"), None, &d2.to_compact());
            }
        });
        let p = Provider { name: "Anthropic".into(), kind: ApiKind::Anthropic, base_url: format!("http://127.0.0.1:{port}/v1"), model: "claude-sonnet-5-5".into(), needs_key: false };
        let in_flight = Arc::new(std::sync::Mutex::new((Usage::default(), false)));
        let progress = crate::jobs::Progress::default();
        let chunks = std::sync::atomic::AtomicUsize::new(0);
        let send = |e: Event| {
            if let Event::Text(_) = e {
                if chunks.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= 1 {
                    return false;
                }
            }
            true
        };
        let _ = run_remote_tracked(&p, "k", "sys", &Json::Array(Vec::new()), vec![Turn::user("explain")], &send, &progress, &in_flight);
        assert_eq!(hdr_version.lock().unwrap().as_str(), ANTHROPIC_VERSION);
        let (u, est) = *in_flight.lock().unwrap();
        assert_eq!(u.input, 120);
        assert_eq!(u.cache_read, 14_880);
        assert!(u.output >= 15, "expected estimated output tokens, got {}", u.output);
        assert!(est);
    }

    /// A stand-in OpenAI-compatible provider: the first answer asks for two of the app's tools
    /// (by their catalog names), the second writes the reply. The tools run through the catalog
    /// against a headless app with a tiny language model.
    #[test]
    fn tool_calls_go_through_the_catalog() {
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", std::time::Duration::from_secs(60), &mut |_, _| true).expect("open");
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let bodies = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen = bodies.clone();
        std::thread::spawn(move || {
            for (round, conn) in listener.incoming().take(2).enumerate() {
                let Ok(mut s) = conn else { continue };
                let Ok(req) = crate::server::http::read_request(&mut s, crate::server::http::LIMITS) else { continue };
                seen.lock().unwrap().push(String::from_utf8_lossy(&req.body).into_owned());
                let delta = if round == 0 {
                    obj! { "tool_calls" => Json::Array(vec![
                        obj! { "index" => 0, "id" => "c1", "type" => "function", "function" => obj! { "name" => "model_current", "arguments" => "{}" } },
                        obj! { "index" => 1, "id" => "c2", "type" => "function", "function" => obj! { "name" => "view_tensors_select", "arguments" => "{\"name\":\"backbone.embeddings.weight\"}" } },
                    ]) }
                } else {
                    obj! { "content" => "It is a tiny Mamba." }
                };
                let chunk = obj! { "choices" => Json::Array(vec![obj! { "index" => 0, "delta" => delta }]) };
                crate::server::http::sse_start(&mut s, &[]);
                crate::server::http::sse_event(&mut s, None, None, &chunk.to_compact());
                crate::server::http::sse_event(&mut s, None, None, "[DONE]");
            }
        });
        let meta = h.handle.meta();
        let caps: Vec<crate::catalog::Capability> = meta.caps.iter().filter(|c| c.applies(meta.kind)).cloned().collect();
        let snap = Snapshot { model: None, engine: None, source: None, view: "Overview".into(), views: Vec::new(), screen: String::new(), handle: Some(h.handle.clone()), tools: caps.clone() };
        let p = Provider { name: "stand-in".into(), kind: ApiKind::OpenAi, base_url: format!("http://127.0.0.1:{port}/v1"), model: "fake".into(), needs_key: false };
        let done = std::sync::Mutex::new(None);
        let send = |e: Event| {
            match e {
                Event::Calls(calls, reply) => {
                    let results = calls.iter().map(|c| (c.id.clone(), run_tool(c, &snap))).collect();
                    let _ = reply.send(results);
                }
                Event::Done(turns) => *done.lock().unwrap() = Some(turns),
                _ => {}
            }
            true
        };
        run_remote(&p, "", "system", &tool_specs(&caps), vec![Turn::user("what is this?")], &send, &crate::jobs::Progress::default()).expect("run");
        let turns = done.lock().unwrap().take().expect("finished");
        let tool_text: Vec<String> = turns.iter().filter_map(|t| if let Turn::Tool { content, .. } = t { Some(content.clone()) } else { None }).collect();
        assert_eq!(tool_text.len(), 2, "{tool_text:?}");
        assert!(tool_text[0].contains("text-generation"), "{}", tool_text[0]);
        assert!(tool_text[1].contains("selected backbone.embeddings.weight"), "{}", tool_text[1]);
        let ws = h.handle.call_wait("workspace.get", Json::object(), "test", std::time::Duration::from_secs(10), &mut |_, _| true).unwrap();
        assert_eq!(ws.json.get("tensor").and_then(Json::as_str), Some("backbone.embeddings.weight"));
        // The provider was offered the catalog's tools, view actions included.
        let first = bodies.lock().unwrap()[0].clone();
        assert!(first.contains("\"view_attention_select\"") && first.contains("\"runner_generate\""));
        assert!(matches!(turns.last(), Some(Turn::Assistant { text, .. }) if text.contains("tiny Mamba")));
    }

    /// Deferred loading end to end: the provider gets the small core (no Attention actions on
    /// the Tensors view), searches, then runs a capability outside the core with `tools_call`.
    #[test]
    fn tools_outside_the_core_are_found_and_called() {
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", std::time::Duration::from_secs(60), &mut |_, _| true).expect("open");
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let bodies = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen = bodies.clone();
        std::thread::spawn(move || {
            for (round, conn) in listener.incoming().take(3).enumerate() {
                let Ok(mut s) = conn else { continue };
                let Ok(req) = crate::server::http::read_request(&mut s, crate::server::http::LIMITS) else { continue };
                seen.lock().unwrap().push(String::from_utf8_lossy(&req.body).into_owned());
                let call = |name: &str, args: &str| obj! { "tool_calls" => Json::Array(vec![obj! { "index" => 0, "id" => format!("c{round}"), "type" => "function", "function" => obj! { "name" => name, "arguments" => args } }]) };
                let delta = match round {
                    0 => call("tools_search", "{\"query\":\"attention select head\"}"),
                    1 => call("tools_call", "{\"name\":\"view_tensors_select\",\"arguments\":{\"name\":\"backbone.embeddings.weight\"}}"),
                    _ => obj! { "content" => "Selected." },
                };
                let chunk = obj! { "choices" => Json::Array(vec![obj! { "index" => 0, "delta" => delta }]) };
                crate::server::http::sse_start(&mut s, &[]);
                crate::server::http::sse_event(&mut s, None, None, &chunk.to_compact());
                crate::server::http::sse_event(&mut s, None, None, "[DONE]");
            }
        });
        let meta = h.handle.meta();
        let caps: Vec<crate::catalog::Capability> = meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect();
        let snap = Snapshot { model: None, engine: None, source: None, view: "Overview".into(), views: Vec::new(), screen: String::new(), handle: Some(h.handle.clone()), tools: caps.clone() };
        let p = Provider { name: "stand-in".into(), kind: ApiKind::OpenAi, base_url: format!("http://127.0.0.1:{port}/v1"), model: "fake".into(), needs_key: false };
        let done = std::sync::Mutex::new(None);
        let send = |e: Event| {
            match e {
                Event::Calls(calls, reply) => {
                    let _ = reply.send(calls.iter().map(|c| (c.id.clone(), run_tool(c, &snap))).collect());
                }
                Event::Done(turns) => *done.lock().unwrap() = Some(turns),
                _ => {}
            }
            true
        };
        run_remote(&p, "", "system", &deferred::specs(&caps, "Tensors"), vec![Turn::user("select the embeddings")], &send, &crate::jobs::Progress::default()).expect("run");
        let turns = done.lock().unwrap().take().expect("finished");
        let results: Vec<String> = turns.iter().filter_map(|t| if let Turn::Tool { content, .. } = t { Some(content.clone()) } else { None }).collect();
        assert_eq!(results.len(), 2, "{results:?}");
        assert!(results[0].contains("view_attention_select") && results[0].contains("input_schema"), "{}", results[0]);
        assert!(results[1].contains("selected backbone.embeddings.weight"), "{}", results[1]);
        let first = bodies.lock().unwrap()[0].clone();
        assert!(first.contains("\"tools_search\"") && first.contains("\"tools_call\"") && first.contains("\"view_tensors_select\""));
        assert!(!first.contains("\"view_attention_select\"") && !first.contains("\"cache\""));
        // Every round sends the same tools (a stable prefix).
        let tools = |b: &str| Json::parse(b).ok().and_then(|j| j.get("tools").cloned()).map(|t| t.to_compact());
        let b = bodies.lock().unwrap().clone();
        assert!(b.len() == 3 && tools(&b[0]) == tools(&b[1]) && tools(&b[1]) == tools(&b[2]));
    }

    #[test]
    fn compact_history_keeps_tool_pairs_and_enforces_budget() {
        let mut hist = vec![Turn::user("open question")];
        for i in 0..8 {
            hist.push(Turn::Assistant {
                text: format!("step {i}"),
                calls: vec![Call { id: format!("c{i}"), name: "view_overview".into(), args: Json::object() }],
            });
            hist.push(Turn::Tool { id: format!("c{i}"), content: "x".repeat(800) });
        }
        hist.push(Turn::user("latest follow-up"));
        let out = compact_history(&hist, 2_500, 120);
        // Opening user question and latest follow-up are preserved.
        assert!(matches!(out.first(), Some(Turn::User { text, .. }) if text == "open question"));
        assert!(matches!(out.last(), Some(Turn::User { text, .. }) if text == "latest follow-up"));
        // Every remaining Turn::Tool is preceded by an Assistant call or another Tool (no orphaned Tool turns).
        for w in out.windows(2) {
            if matches!(&w[1], Turn::Tool { .. }) {
                assert!(matches!(&w[0], Turn::Assistant { calls, .. } if !calls.is_empty()) || matches!(&w[0], Turn::Tool { .. }));
            }
        }
        let total: usize = out.iter().map(turn_chars).sum();
        assert!(total <= 2_600, "compacted history still too large: {total}");
    }

    #[test]
    fn transient_http_err_classifier() {
        assert!(is_transient_http_err("HTTP 429: Too Many Requests"));
        assert!(is_transient_http_err("HTTP 503: service temporarily unavailable"));
        assert!(is_transient_http_err("529 overloaded"));
        assert!(!is_transient_http_err("HTTP 401: invalid API key"));
        assert!(!is_transient_http_err("HTTP 400: invalid model"));
    }
}
