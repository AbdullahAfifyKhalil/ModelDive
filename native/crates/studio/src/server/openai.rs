//! The OpenAI-compatible routes, so other tools (evaluation harnesses, chat apps, scripts) can
//! use the open model through ModelDive's engine: GET /v1/models, POST /v1/chat/completions and
//! /v1/completions (streamed as server-sent events or whole, with logprobs), POST /tokenize and
//! /detokenize. One generation runs at a time.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use std::time::Duration;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::template::Message;

use crate::Engine;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id(prefix: &str) -> String {
    format!("{prefix}-{}-{}", now(), NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

/// One request as the log shows it.
#[derive(Debug, Clone)]
pub struct LogLine {
    pub when: String,
    pub route: String,
    pub status: u16,
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub seconds: f64,
}

enum ApiErr {
    BadRequest { message: String, param: Option<&'static str>, code: Option<&'static str> },
    ServerError(String),
}

impl ApiErr {
    fn bad(message: impl Into<String>) -> Self {
        ApiErr::BadRequest { message: message.into(), param: None, code: None }
    }
    fn bad_param(message: impl Into<String>, param: &'static str, code: Option<&'static str>) -> Self {
        ApiErr::BadRequest { message: message.into(), param: Some(param), code }
    }
    fn server(message: impl Into<String>) -> Self {
        ApiErr::ServerError(message.into())
    }
}

fn respond(stream: &mut TcpStream, status: u16, body: &str, cors: &[(&str, String)]) {
    super::http::respond(stream, status, "application/json", cors, body.as_bytes());
}

fn error_typed(stream: &mut TcpStream, status: u16, message: &str, ty: &str, param: Option<&str>, code: Option<&str>, cors: &[(&str, String)]) {
    let err = obj! {
        "message" => message,
        "type" => ty,
        "param" => param.map(Json::from).unwrap_or(Json::Null),
        "code" => code.map(Json::from).unwrap_or(Json::Null),
    };
    respond(stream, status, &obj! { "error" => err }.to_compact(), cors);
}

fn error(stream: &mut TcpStream, status: u16, message: &str, cors: &[(&str, String)]) {
    error_typed(stream, status, message, if status >= 500 { "server_error" } else { "invalid_request_error" }, None, None, cors);
}

fn sse_error(stream: &mut TcpStream, message: &str) {
    let body = obj! {
        "error" => obj! {
            "message" => message,
            "type" => "server_error",
            "param" => Json::Null,
            "code" => "server_error",
        }
    }
    .to_compact();
    let _ = write!(stream, "data: {body}\n\ndata: [DONE]\n\n").and_then(|_| stream.flush());
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn model_id_param(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("/v1/models/").or_else(|| path.strip_prefix("/models/"))?;
    if rest.is_empty() || rest == "current" || rest.contains('/') {
        None
    } else {
        Some(rest)
    }
}

/// Is this one of the OpenAI-compatible routes?
pub fn is_route(method: &str, path: &str) -> bool {
    matches!(
        (method, path),
        ("GET", "/v1/models" | "/models")
            | ("POST", "/tokenize" | "/detokenize" | "/v1/embeddings" | "/embeddings" | "/v1/chat/completions" | "/v1/completions" | "/chat/completions" | "/completions")
    ) || (method == "GET" && model_id_param(path).is_some())
}

fn model_card(name: &str) -> Json {
    obj! { "id" => name, "object" => "model", "created" => now() as i64, "owned_by" => "modeldive" }
}

fn serve_model_by_id(stream: &mut TcpStream, requested: &str, loaded: &str, cors: &[(&str, String)]) -> u16 {
    if requested == loaded {
        respond(stream, 200, &model_card(loaded).to_compact(), cors);
        200
    } else {
        error_typed(stream, 404, &format!("The model '{requested}' does not exist"), "invalid_request_error", Some("model"), Some("model_not_found"), cors);
        404
    }
}

/// Validate `tools` / `functions` parameters: OpenAI `tools` (array of function specs) is supported
/// via prompt-level schema injection and `<tool_call>` / JSON extraction; legacy `functions` is rejected.
fn check_supported_params(j: &Json) -> Result<(), ApiErr> {
    if let Some(tools) = j.get("tools") {
        if !matches!(tools, Json::Null | Json::Array(_)) {
            return Err(ApiErr::bad_param("'tools' must be an array of tool definitions", "tools", Some("invalid_type")));
        }
    }
    match j.get("tool_choice") {
        None | Some(Json::Null) => {}
        Some(v) if matches!(v.as_str(), Some("none" | "auto" | "required")) => {}
        Some(v) => {
            let named = v.at(&["function", "name"]).and_then(Json::as_str);
            let known = j.get("tools").and_then(Json::as_array).is_some_and(|a| a.iter().any(|t| t.at(&["function", "name"]).and_then(Json::as_str) == named));
            if named.is_none() || !known {
                return Err(ApiErr::bad_param("'tool_choice' must be \"none\", \"auto\", \"required\" or one of the tools given", "tool_choice", None));
            }
        }
    }
    if j.get("functions").is_some_and(|v| !matches!(v, Json::Null) && !matches!(v, Json::Array(a) if a.is_empty())) {
        return Err(ApiErr::bad_param("legacy 'functions' is not supported; pass OpenAI 'tools' instead", "functions", Some("unsupported_parameter")));
    }
    Ok(())
}

/// The tools offered to the model for this request, and whether it must call one of them:
/// `tool_choice` "none" offers nothing, a named function offers only that one.
fn offered_tools(j: &Json) -> (Vec<Json>, bool) {
    let all = j.get("tools").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
    match j.get("tool_choice") {
        Some(v) if v.as_str() == Some("none") => (Vec::new(), false),
        Some(v) if v.as_str() == Some("required") => (all, true),
        Some(v) => match v.at(&["function", "name"]).and_then(Json::as_str) {
            Some(name) => (all.into_iter().filter(|t| t.at(&["function", "name"]).and_then(Json::as_str) == Some(name)).collect(), true),
            None => (all, false),
        },
        None => (all, false),
    }
}

/// Format OpenAI `tools` definitions into a concise system prompt block instructing the model to
/// emit `<tool_call>{"name":"...","arguments":{...}}</tool_call>` when calling a tool.
fn format_tools_prompt(tools: &[Json]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let mut s = String::from("You may call tools by replying with <tool_call>{\"name\":\"<tool>\",\"arguments\":{...}}</tool_call>. Their results come back inside <tool_response></tool_response>.\nAvailable tools:\n");
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(Json::as_str) else { continue };
        let desc = f.get("description").and_then(Json::as_str).unwrap_or("");
        let params = f.get("parameters").map(Json::to_compact).unwrap_or_else(|| "{}".into());
        s.push_str(&format!("- {name}: {desc} | parameters: {params}\n"));
    }
    Some(s)
}

/// Format OpenAI `response_format` (`json_object` / `json_schema`) into a strict system instruction.
fn format_response_format_prompt(j: &Json) -> Option<(String, bool)> {
    let rf = j.get("response_format")?;
    match rf.get("type").and_then(Json::as_str) {
        Some("json_object") => Some(("Respond ONLY with a single valid JSON object. Do not include markdown fences or any prose outside the JSON.".into(), true)),
        Some("json_schema") => {
            let schema = rf.get("json_schema").map(Json::to_compact).unwrap_or_else(|| "{}".into());
            Some((format!("Respond ONLY with a single valid JSON value matching this JSON Schema (no markdown fences, no prose): {schema}"), true))
        }
        _ => None,
    }
}

/// Strip optional ```json ... ``` markdown fences when JSON output mode is requested.
fn clean_json_mode_text(text: &str) -> String {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("```json").or_else(|| t.strip_prefix("```JSON")).or_else(|| t.strip_prefix("```")) {
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim().to_string();
        }
    }
    t.to_string()
}

/// Extract `<tool_call>{...}</tool_call>` blocks into OpenAI `tool_calls` JSON entries.
fn extract_tool_calls(text: &str) -> Vec<Json> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else { break };
        let inner = after[..end].trim();
        if let Ok(parsed) = Json::parse(inner) {
            if let Some(name) = parsed.get("name").and_then(Json::as_str) {
                let args = match parsed.get("arguments") {
                    Some(Json::Str(s)) => s.clone(),
                    Some(other) => other.to_compact(),
                    None => "{}".into(),
                };
                calls.push(obj! {
                    "id" => next_id("call"),
                    "type" => "function",
                    "function" => obj! { "name" => name, "arguments" => args },
                });
            }
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    calls
}

/// Compute L2-normalized mean-pooled final-layer hidden-state embeddings for `POST /v1/embeddings`.
fn serve_embeddings(stream: &mut TcpStream, engine: &Engine, name: &str, body: &str, busy: &super::turns::Turns, stop: &AtomicBool, cors: &[(&str, String)]) -> (u16, usize) {
    let Ok(j) = Json::parse(body) else {
        error(stream, 400, "The body is not valid JSON.", cors);
        return (400, 0);
    };
    let inputs: Vec<String> = match j.get("input") {
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Array(arr)) => arr.iter().filter_map(Json::as_str).map(String::from).collect(),
        _ => {
            error_typed(stream, 400, "'input' must be a string or array of strings", "invalid_request_error", Some("input"), None, cors);
            return (400, 0);
        }
    };
    if inputs.is_empty() || inputs.len() > 64 {
        error_typed(stream, 400, "'input' must contain between 1 and 64 strings", "invalid_request_error", Some("input"), None, cors);
        return (400, 0);
    }
    let Some(_guard) = busy.wait(stop) else {
        let mut h = cors.to_vec();
        h.push(("Retry-After", "2".into()));
        error_typed(stream, 429, "Too many requests are waiting; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
        return (429, 0);
    };
    let mut data = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    let d = engine.model.hidden;
    for (idx, text) in inputs.iter().enumerate() {
        let mut ids = engine.tokenizer.with_start(engine.tokenizer.encode(text));
        if ids.is_empty() {
            ids.push(0);
        }
        total_tokens += ids.len();
        let mut cache = engine.model.new_cache();
        let rec = modeldive_engine::model::Record { states: true, ..Default::default() };
        let ctrl = modeldive_engine::model::Controls::default();
        let mut trace = modeldive_engine::model::Trace::default();
        let window = engine.model.max_positions;
        if window > 0 && ids.len() > window {
            error_typed(stream, 400, &format!("the input is {} tokens and the model's context window holds {window}", ids.len()), "invalid_request_error", Some("input"), Some("context_length_exceeded"), cors);
            return (400, total_tokens);
        }
        if let Err(e) = engine.model.forward_last(&ids, &mut cache, &ctrl, rec, &mut trace) {
            error_typed(stream, 500, &e.to_string(), "server_error", None, None, cors);
            return (500, total_tokens);
        }
        let mut pooled = vec![0f32; d];
        if let Some(last_layer) = trace.states.last() {
            let n_tok = (last_layer.len() / d.max(1)).max(1);
            for t in 0..n_tok {
                for (p, &v) in pooled.iter_mut().zip(&last_layer[t * d..(t + 1) * d]) {
                    *p += v;
                }
            }
            let inv = 1.0 / n_tok as f32;
            pooled.iter_mut().for_each(|v| *v *= inv);
            let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                pooled.iter_mut().for_each(|v| *v /= norm);
            }
        }
        data.push(obj! {
            "object" => "embedding",
            "index" => idx as i64,
            "embedding" => Json::Array(pooled.into_iter().map(|v| Json::from(v as f64)).collect()),
        });
    }
    let resp = obj! {
        "object" => "list",
        "data" => Json::Array(data),
        "model" => name,
        "usage" => obj! { "prompt_tokens" => total_tokens as i64, "total_tokens" => total_tokens as i64 },
    };
    respond(stream, 200, &resp.to_compact(), cors);
    (200, total_tokens)
}

/// Parse an optional finite numeric parameter in `[lo, hi]`.
fn opt_finite(j: &Json, key: &'static str, lo: f64, hi: f64) -> Result<Option<f64>, ApiErr> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let Some(x) = v.as_f64() else {
                return Err(ApiErr::bad_param(format!("{key} must be a number"), key, Some("invalid_type")));
            };
            if !x.is_finite() || x < lo || x > hi {
                return Err(ApiErr::bad_param(format!("{key} must be a finite number between {lo} and {hi}"), key, Some("invalid_value")));
            }
            Ok(Some(x))
        }
    }
}

/// Answer an OpenAI-compatible request with the open model's engine.
pub fn handle(stream: &mut TcpStream, req: &super::http::Request, engine: &Engine, name: &str, busy: &super::turns::Turns, stop: &AtomicBool, cors: &[(&str, String)]) -> LogLine {
    let started = std::time::Instant::now();
    let route = format!("{} {}", req.method, req.path);
    let mut line = LogLine { when: crate::bench::now_string(), route: route.clone(), status: 200, prompt_tokens: 0, tokens: 0, seconds: 0.0 };
    let path = req.path.trim_end_matches('/').to_string();
    let body = String::from_utf8_lossy(&req.body).into_owned();
    match (req.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => respond(stream, 200, &obj! { "object" => "list", "data" => Json::Array(vec![model_card(name)]) }.to_compact(), cors),
        ("GET", p) if model_id_param(p).is_some() => {
            line.status = serve_model_by_id(stream, model_id_param(p).unwrap_or(""), name, cors);
        }
        ("POST", "/tokenize") => match Json::parse(&body) {
            Ok(j) => {
                let text = j.get("content").or_else(|| j.get("text")).and_then(Json::as_str).unwrap_or("");
                let ids = engine.tokenizer.encode(text);
                respond(stream, 200, &obj! { "tokens" => Json::Array(ids.iter().map(|&i| Json::from(i as i64)).collect()) }.to_compact(), cors);
            }
            Err(_) => {
                error(stream, 400, "The body is not valid JSON.", cors);
                line.status = 400;
            }
        },
        ("POST", "/detokenize") => match Json::parse(&body) {
            Ok(j) => {
                let ids: Vec<u32> = j.get("tokens").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).filter(|v| *v >= 0 && (*v as usize) < engine.model.vocab).map(|v| v as u32).collect();
                respond(stream, 200, &obj! { "content" => engine.tokenizer.decode(&ids, false) }.to_compact(), cors);
            }
            Err(_) => {
                error(stream, 400, "The body is not valid JSON.", cors);
                line.status = 400;
            }
        },
        ("POST", "/v1/embeddings") | ("POST", "/embeddings") => {
            let (st, pt) = serve_embeddings(stream, engine, name, &body, busy, stop, cors);
            line.status = st;
            line.prompt_tokens = pt;
        }
        _ => {
            let chat = path.ends_with("chat/completions");
            let Ok(j) = Json::parse(&body) else {
                error(stream, 400, "The body is not valid JSON.", cors);
                line.status = 400;
                line.seconds = started.elapsed().as_secs_f64();
                return line;
            };
            let Some(_guard) = busy.wait(stop) else {
                let mut h = cors.to_vec();
                h.push(("Retry-After", "2".into()));
                error_typed(stream, 429, "Too many requests are waiting; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
                line.status = 429;
                line.seconds = started.elapsed().as_secs_f64();
                return line;
            };
            let mut sse_started = false;
            let r = complete(stream, engine, name, &j, chat, &mut line, stop, cors, &mut sse_started);
            if let Err(e) = r {
                match e {
                    ApiErr::ServerError(msg) => {
                        if sse_started {
                            sse_error(stream, &msg);
                        } else {
                            error_typed(stream, 500, &msg, "server_error", None, Some("server_error"), cors);
                        }
                        line.status = 500;
                    }
                    ApiErr::BadRequest { message, param, code } => {
                        if sse_started {
                            sse_error(stream, &message);
                            line.status = 500;
                        } else {
                            error_typed(stream, 400, &message, "invalid_request_error", param, code, cors);
                            line.status = 400;
                        }
                    }
                }
            }
        }
    }
    line.seconds = started.elapsed().as_secs_f64();
    line
}

/// One prompt to go on from: its tokens, and its text (what `echo` gives back).
struct Prompt {
    ids: Vec<u32>,
    text: String,
}

/// The `prompt` of /v1/completions: a string, a list of strings, a list of token ids, or a list of
/// such lists; one choice (or `n`) each. Anything else is refused, never read as something near it.
fn prompts_of(tok: &modeldive_engine::tokenizer::Tokenizer, vocab: usize, j: &Json) -> Result<Vec<Prompt>, ApiErr> {
    let bad = |m: String| ApiErr::bad_param(m, "prompt", Some("invalid_value"));
    let of_text = |s: &str| Prompt { ids: tok.with_start(tok.encode(s)), text: s.to_string() };
    let of_ids = |a: &[Json]| -> Result<Prompt, ApiErr> {
        let ids = a
            .iter()
            .map(|v| match v.as_i64() {
                Some(i) if i >= 0 && (i as u64) < vocab as u64 => Ok(i as u32),
                _ => Err(bad(format!("prompt holds {}, which is not a token id below {vocab}", v.to_compact()))),
            })
            .collect::<Result<Vec<u32>, _>>()?;
        let text = tok.decode(&ids, false);
        Ok(Prompt { ids, text })
    };
    let out = match j.get("prompt") {
        None | Some(Json::Null) => return Err(ApiErr::bad_param("prompt is missing", "prompt", None)),
        Some(Json::Str(s)) => vec![of_text(s)],
        Some(Json::Array(a)) if a.len() > MAX_PROMPTS && !matches!(a[0], Json::Int(_) | Json::Float(_)) => return Err(bad(format!("prompt may hold at most {MAX_PROMPTS} prompts"))),
        Some(Json::Array(a)) => match a.first() {
            None => return Err(bad("prompt is an empty list".into())),
            Some(Json::Str(_)) => a.iter().map(|p| p.as_str().map(of_text).ok_or_else(|| bad("prompt mixes strings with other values".into()))).collect::<Result<_, _>>()?,
            Some(Json::Array(_)) => a.iter().map(|p| p.as_array().ok_or_else(|| bad("prompt mixes lists of token ids with other values".into())).and_then(of_ids)).collect::<Result<_, _>>()?,
            Some(_) => vec![of_ids(a)?],
        },
        Some(_) => return Err(bad("prompt must be a string, a list of strings, a list of token ids or a list of such lists".into())),
    };
    if out.iter().any(|p| p.ids.is_empty()) {
        return Err(bad("a prompt is empty".into()));
    }
    Ok(out)
}

const MAX_PROMPTS: usize = 256;
const MAX_N: f64 = 16.0;

/// A whole number in `[lo, hi]`.
fn opt_whole(j: &Json, key: &'static str, lo: f64, hi: f64) -> Result<Option<usize>, ApiErr> {
    match opt_finite(j, key, lo, hi)? {
        Some(v) if v.fract() != 0.0 => Err(ApiErr::bad_param(format!("{key} must be a whole number"), key, Some("invalid_type"))),
        v => Ok(v.map(|v| v as usize)),
    }
}

/// `stop`: one text or a list of texts; anything else is refused rather than ignored.
fn stop_of(j: &Json) -> Result<Vec<String>, ApiErr> {
    let bad = || ApiErr::bad_param("stop must be a string or a list of strings".to_string(), "stop", Some("invalid_type"));
    let mut out = match j.get("stop") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().map(|v| v.as_str().map(String::from).ok_or_else(bad)).collect::<Result<_, _>>()?,
        Some(_) => return Err(bad()),
    };
    out.retain(|s| !s.is_empty());
    Ok(out)
}

/// The conversation as the prompt template takes it: an assistant's earlier `tool_calls` written
/// the way the tools prompt asks for them, and tool results as a user turn (templates know only
/// system, user and assistant for certain). `system` texts join the first system message, as many
/// templates refuse a second one.
fn turns_of(messages: &[Json], system: Vec<String>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::new();
    let mut after_tool = false;
    for m in messages {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        let mut content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            // Content parts: keep the text ones.
            Some(Json::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join("\n"),
            _ => String::new(),
        };
        if matches!(role, "tool" | "function") {
            let said = format!("<tool_response>\n{content}\n</tool_response>");
            match out.last_mut() {
                Some(last) if after_tool => last.content.push_str(&format!("\n{said}")),
                _ => out.push(Message { role: "user".into(), content: said }),
            }
            after_tool = true;
            continue;
        }
        after_tool = false;
        for c in m.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]) {
            let f = c.get("function").unwrap_or(c);
            let Some(name) = f.get("name").and_then(Json::as_str) else { continue };
            // The arguments come as JSON in a string; the prompt shows them as an object.
            let args = match f.get("arguments") {
                Some(Json::Str(s)) => Json::parse(s).unwrap_or_else(|_| Json::from(s.clone())),
                Some(other) => other.clone(),
                None => Json::object(),
            };
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&format!("{CALL_OPEN}{}{CALL_CLOSE}", obj! { "name" => name, "arguments" => args }.to_compact()));
        }
        out.push(Message { role: role.to_string(), content });
    }
    if !system.is_empty() {
        let mut text = system.join("\n\n");
        match out.first_mut() {
            Some(first) if first.role == "system" => {
                text.push_str(&format!("\n\n{}", first.content));
                first.content = text;
            }
            _ => out.insert(0, Message { role: "system".into(), content: text }),
        }
    }
    out
}

const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

/// Takes the answer piece by piece and parts it into text and tool calls. What may still become a
/// `<tool_call>` is held back; a block that is not a call after all comes out as the text it is.
#[derive(Default)]
struct ToolScan {
    on: bool,
    held: String,
    calls: usize,
}

impl ToolScan {
    fn push(&mut self, piece: &str) -> (String, Vec<Json>) {
        if !self.on {
            return (piece.to_string(), Vec::new());
        }
        self.held.push_str(piece);
        let (mut text, mut calls) = (String::new(), Vec::new());
        loop {
            let Some(start) = self.held.find(CALL_OPEN) else {
                // Keep an end that may be the beginning of the tag.
                let keep = (1..CALL_OPEN.len()).rev().find(|&n| self.held.ends_with(&CALL_OPEN[..n])).unwrap_or(0);
                let rest = self.held.split_off(self.held.len() - keep);
                text.push_str(&std::mem::replace(&mut self.held, rest));
                break;
            };
            text.push_str(&self.held[..start]);
            self.held.drain(..start);
            let Some(end) = self.held.find(CALL_CLOSE).map(|e| e + CALL_CLOSE.len()) else { break };
            let block: String = self.held.drain(..end).collect();
            let found = extract_tool_calls(&block);
            if found.is_empty() {
                text.push_str(&block);
            }
            self.calls += found.len();
            calls.extend(found);
        }
        (text, calls)
    }
    /// The answer is over: what was held back is a whole call without its closing tag (small
    /// models often stop there), or was text.
    fn rest(&mut self) -> (String, Vec<Json>) {
        let held = std::mem::take(&mut self.held);
        if held.starts_with(CALL_OPEN) {
            let calls = extract_tool_calls(&format!("{held}{CALL_CLOSE}"));
            if !calls.is_empty() {
                self.calls += calls.len();
                return (String::new(), calls);
            }
        }
        (held, Vec::new())
    }
}

/// What one token of an answer (or of an echoed prompt) says under `logprobs`.
struct TokenLp {
    token: String,
    /// None for a text's first token, which nothing comes before.
    logprob: Option<f64>,
    top: Vec<(String, f64)>,
    /// Characters of the returned text before it.
    offset: usize,
}

fn logprobs_json(chat: bool, list: &[TokenLp]) -> Json {
    if chat {
        let one = |t: &TokenLp| {
            obj! {
                "token" => t.token.clone(),
                "logprob" => t.logprob.map(Json::from).unwrap_or(Json::Null),
                "top_logprobs" => Json::Array(t.top.iter().map(|(s, p)| obj! { "token" => s.clone(), "logprob" => *p }).collect()),
            }
        };
        return obj! { "content" => Json::Array(list.iter().map(one).collect()) };
    }
    let top = |t: &TokenLp| {
        let Some(own) = t.logprob else { return Json::Null };
        let mut m = Json::object();
        // Two tokens may read the same (halves of a character): the likelier one, first, stays.
        for (s, p) in &t.top {
            if m.get(s).is_none() {
                m.insert(s.clone(), *p);
            }
        }
        if m.get(&t.token).is_none() {
            m.insert(t.token.clone(), own);
        }
        m
    };
    obj! {
        "tokens" => Json::Array(list.iter().map(|t| Json::from(t.token.clone())).collect()),
        "token_logprobs" => Json::Array(list.iter().map(|t| t.logprob.map(Json::from).unwrap_or(Json::Null)).collect()),
        "top_logprobs" => Json::Array(list.iter().map(top).collect()),
        "text_offset" => Json::Array(list.iter().map(|t| Json::from(t.offset as i64)).collect()),
    }
}

/// A token as it reads after the one before it (alone, many decoders drop its leading space).
fn token_text(tok: &modeldive_engine::tokenizer::Tokenizer, prev: Option<u32>, id: u32) -> String {
    if let Some(p) = prev {
        if let Some(rest) = tok.decode(&[p, id], false).strip_prefix(tok.decode(&[p], false).as_str()).filter(|r| !r.is_empty()) {
            return rest.to_string();
        }
    }
    tok.decode(&[id], false)
}

/// The prompt's own tokens with how likely each was.
fn prompt_logprobs(engine: &Engine, p: &Prompt, top: usize) -> Result<Vec<TokenLp>, ApiErr> {
    let tok = &engine.tokenizer;
    let scores = modeldive_engine::inspect::score_text(&engine.model, &p.ids, top).map_err(|e| ApiErr::server(e.to_string()))?;
    let mut at = 0; // bytes of the text the tokens so far cover
    let mut chars = 0;
    let mut run: Vec<u32> = Vec::new(); // tokens that are not whole characters yet
    let mut out = Vec::with_capacity(p.ids.len());
    for (i, &id) in p.ids.iter().enumerate() {
        let prev = i.checked_sub(1).map(|k| p.ids[k]);
        let score = i.checked_sub(1).and_then(|k| scores.get(k));
        let top = score.map(|(_, t)| t.iter().map(|&(t, l)| (token_text(tok, prev, t), l)).collect()).unwrap_or_default();
        out.push(TokenLp { token: token_text(tok, prev, id), logprob: score.map(|s| s.0), top, offset: chars });
        run.push(id);
        let before = (i + 1).checked_sub(run.len() + 1).map(|k| p.ids[k]);
        let whole = match before {
            Some(b) => {
                let both: Vec<u32> = std::iter::once(b).chain(run.iter().copied()).collect();
                let (all, first) = (tok.decode(&both, false), tok.decode(&[b], false));
                all.strip_prefix(first.as_str()).map(str::to_string).unwrap_or(all)
            }
            None => tok.decode(&run, false),
        };
        // A token the text does not show (the start token) moves nothing.
        if p.text[at..].starts_with(&whole) {
            at += whole.len();
            chars += whole.chars().count();
            run.clear();
        } else if !whole.ends_with('\u{fffd}') || run.len() > 8 {
            run.clear();
        }
    }
    Ok(out)
}

/// What a request asks of every choice.
struct Want {
    chat: bool,
    max: usize,
    sampling: Sampling,
    stop_texts: Vec<String>,
    stop_ids: Vec<u32>,
    logprobs: bool,
    top: usize,
    echo: bool,
    tools: bool,
}

/// A piece of one choice: streamed as it comes, or gathered into the whole answer.
#[derive(Default)]
struct Piece {
    text: String,
    calls: Vec<Json>,
    logprobs: Vec<TokenLp>,
    finish: Option<&'static str>,
}

/// Write one choice, giving its pieces to `emit` (false: nobody reads any more). Returns the number
/// of tokens written.
fn run_choice(engine: &Engine, p: &Prompt, w: &Want, seed: u64, stop: &AtomicBool, emit: &mut dyn FnMut(Piece) -> bool) -> Result<usize, ApiErr> {
    let tok = &engine.tokenizer;
    let floor = |s: &str, i: usize| (0..=i.min(s.len())).rev().find(|&i| s.is_char_boundary(i)).unwrap_or(0);
    let mut echoed = 0;
    if w.echo {
        let logprobs = if w.logprobs { prompt_logprobs(engine, p, w.top)? } else { Vec::new() };
        echoed = p.text.chars().count();
        if !emit(Piece { text: p.text.clone(), logprobs, ..Default::default() }) {
            return Ok(0);
        }
    }
    // A completion goes on from the prompt's last token, so its first word keeps its space.
    let last = p.ids.last().copied().filter(|_| !w.chat);
    let decode = |out: &[u32]| -> String {
        if let Some(l) = last {
            let both: Vec<u32> = std::iter::once(l).chain(out.iter().copied()).collect();
            if let Some(rest) = tok.decode(&both, true).strip_prefix(tok.decode(&[l], true).as_str()) {
                return rest.to_string();
            }
        }
        tok.decode(out, true)
    };
    let hold = w.stop_texts.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
    let mut scan = ToolScan { on: w.tools, ..Default::default() };
    let mut out: Vec<u32> = Vec::new();
    let mut text = String::new();
    let mut sent = 0;
    let mut cut: Option<usize> = None;
    let mut finish = "length";
    let mut alive = true;
    // Tokens whose text is still held back, with where it starts.
    let mut waiting: Vec<(usize, TokenLp)> = Vec::new();
    if w.max > 0 {
        let sampling = Sampling { seed, ..w.sampling.clone() };
        let mut session = Session::new(&engine.model);
        session.listed = session.listed.max(w.top);
        session
            .generate(&p.ids, &sampling, w.max, &w.stop_ids, |st| {
                if w.stop_ids.binary_search(&st.token).is_ok() {
                    finish = "stop";
                    return Flow::Stop;
                }
                if w.logprobs {
                    let start = text.trim_end_matches('\u{fffd}').len();
                    let prev = out.last().or(p.ids.last()).copied();
                    let ln = |p: f32| (p.max(1e-30) as f64).ln();
                    waiting.push((
                        start,
                        TokenLp {
                            token: token_text(tok, prev, st.token),
                            logprob: Some(ln(st.probability)),
                            top: st.alternatives.iter().take(w.top).map(|&(t, p)| (token_text(tok, prev, t), ln(p))).collect(),
                            offset: echoed + text[..start].chars().count(),
                        },
                    ));
                }
                out.push(st.token);
                text = decode(&out);
                // Stop strings: end before them.
                cut = w.stop_texts.iter().filter_map(|s| text.find(s.as_str())).min();
                // Only whole characters, and nothing that may still become a stop string.
                let to = cut.unwrap_or_else(|| floor(&text, text.trim_end_matches('\u{fffd}').len().min(text.len().saturating_sub(hold))));
                let from = floor(&text, sent);
                if to > from {
                    let (plain, calls) = scan.push(&text[from..to]);
                    sent = to;
                    if !plain.is_empty() || !calls.is_empty() {
                        let ready = waiting.iter().take_while(|(start, _)| *start < to).count();
                        alive = emit(Piece { text: plain, calls, logprobs: waiting.drain(..ready).map(|x| x.1).collect(), finish: None });
                    }
                }
                if cut.is_some() {
                    finish = "stop";
                    return Flow::Stop;
                }
                if !alive || stop.load(Ordering::Relaxed) {
                    return Flow::Stop;
                }
                Flow::Continue
            })
            .map_err(|e| ApiErr::server(e.to_string()))?;
    }
    if !alive {
        return Ok(out.len());
    }
    let end = cut.unwrap_or(text.len());
    let (mut plain, mut calls) = scan.push(&text[floor(&text, sent).min(end)..end]);
    let (rest, last_calls) = scan.rest();
    plain.push_str(&rest);
    calls.extend(last_calls);
    // Tokens of the stop string itself are no part of the answer.
    let logprobs: Vec<TokenLp> = waiting.into_iter().filter(|(start, _)| cut.is_none_or(|c| *start < c)).map(|x| x.1).collect();
    if !plain.is_empty() || !calls.is_empty() || !logprobs.is_empty() {
        alive = emit(Piece { text: plain, calls, logprobs, finish: None });
    }
    if alive {
        emit(Piece { finish: Some(if scan.calls > 0 { "tool_calls" } else { finish }), ..Default::default() });
    }
    Ok(out.len())
}

#[allow(clippy::too_many_arguments)]
fn complete(stream: &mut TcpStream, engine: &Engine, name: &str, j: &Json, chat: bool, line: &mut LogLine, stop: &AtomicBool, cors: &[(&str, String)], sse_started: &mut bool) -> Result<(), ApiErr> {
    check_supported_params(j)?;
    let (offered, must) = offered_tools(j);
    let tools = chat && !offered.is_empty();
    let mut json_mode = false;
    // A picture for a model that cannot see is refused, not dropped.
    let pictures = |m: &Json| m.get("content").and_then(Json::as_array).is_some_and(|parts| parts.iter().any(|p| p.get("image_url").is_some() || p.get("image").is_some()));
    if chat && j.get("messages").and_then(Json::as_array).is_some_and(|m| m.iter().any(pictures)) {
        return Err(ApiErr::bad_param("this model reads text only; open a vision-language model to send pictures", "messages", Some("unsupported_content")));
    }
    let prompts = if chat {
        let messages = j.get("messages").and_then(Json::as_array).ok_or_else(|| ApiErr::bad_param("messages is missing", "messages", None))?;
        let mut system: Vec<String> = format_tools_prompt(&offered).into_iter().collect();
        if must && tools {
            system.push("You must answer with a tool call.".into());
        }
        if let Some((text, on)) = format_response_format_prompt(j) {
            system.push(text);
            json_mode = on;
        }
        vec![Prompt { ids: crate::views::run::prompt(engine, &turns_of(messages, system), false), text: String::new() }]
    } else {
        for key in ["suffix", "logit_bias"] {
            if j.get(key).is_some_and(|v| !matches!(v, Json::Null) && v.as_str() != Some("") && !v.as_object().is_some_and(|o| o.is_empty())) {
                return Err(ApiErr::bad_param(format!("'{key}' is not supported"), key, Some("unsupported_parameter")));
            }
        }
        prompts_of(&engine.tokenizer, engine.model.vocab, j)?
    };
    let window = engine.model.max_positions;
    if let Some(p) = prompts.iter().find(|p| window > 0 && p.ids.len() > window) {
        return Err(ApiErr::bad_param(format!("the prompt is {} tokens and the model's context window holds {window}", p.ids.len()), if chat { "messages" } else { "prompt" }, Some("context_length_exceeded")));
    }
    // 0 only scores a prompt (`echo` with `logprobs`); a chat always answers.
    let least = if chat { 1.0 } else { 0.0 };
    let max = match opt_finite(j, "max_tokens", least, 32768.0)? {
        Some(v) => Some(v),
        None => opt_finite(j, "max_completion_tokens", least, 32768.0)?,
    };
    let n = opt_whole(j, "n", 1.0, MAX_N)?.unwrap_or(1);
    if !chat && opt_whole(j, "best_of", 1.0, f64::MAX)?.is_some_and(|b| b != n) {
        return Err(ApiErr::bad_param("'best_of' other than n is not supported", "best_of", Some("unsupported_parameter")));
    }
    if prompts.len() * n > MAX_PROMPTS {
        return Err(ApiErr::bad_param(format!("at most {MAX_PROMPTS} choices per request (prompts times n)"), "n", Some("invalid_value")));
    }
    // Chat: true or false, with `top_logprobs`. Completions: how many, where 0 is the token's own alone.
    let on = j.get("logprobs").and_then(Json::as_bool);
    let count = if on.is_some() { None } else { opt_whole(j, "logprobs", 0.0, 20.0)? };
    let mut stop_ids = crate::views::run::stop_tokens(engine);
    stop_ids.sort_unstable();
    let want = Want {
        chat,
        max: max.unwrap_or(512.0) as usize,
        sampling: sampling_of(j)?,
        stop_texts: stop_of(j)?,
        stop_ids,
        logprobs: on.unwrap_or(false) || count.is_some_and(|c| c > 0 || !chat),
        top: opt_whole(j, "top_logprobs", 0.0, 20.0)?.or(count).unwrap_or(0),
        echo: !chat && j.get("echo").and_then(Json::as_bool).unwrap_or(false),
        tools,
    };
    let stream_out = j.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = j.at(&["stream_options", "include_usage"]).and_then(Json::as_bool).unwrap_or(false);
    line.prompt_tokens = prompts.iter().map(|p| p.ids.len()).sum();
    let id = next_id(if chat { "chatcmpl" } else { "cmpl" });
    let object = if chat && stream_out { "chat.completion.chunk" } else if chat { "chat.completion" } else { "text_completion" };
    let head = |choices: Vec<Json>| obj! { "id" => id.clone(), "object" => object, "created" => now() as i64, "model" => name, "choices" => Json::Array(choices) };
    let usage = |line: &LogLine| obj! { "prompt_tokens" => line.prompt_tokens as i64, "completion_tokens" => line.tokens as i64, "total_tokens" => (line.prompt_tokens + line.tokens) as i64 };
    // Choice i belongs to prompt i / n, and each has its own seed.
    let jobs = prompts.iter().flat_map(|p| std::iter::repeat_n(p, n)).enumerate().map(|(i, p)| (i, p, want.sampling.seed.wrapping_add(i as u64)));
    if !stream_out {
        let mut choices = Vec::new();
        for (i, p, seed) in jobs {
            let mut all = Piece::default();
            line.tokens += run_choice(engine, p, &want, seed, stop, &mut |x| {
                all.text.push_str(&x.text);
                all.calls.extend(x.calls);
                all.logprobs.extend(x.logprobs);
                all.finish = x.finish.or(all.finish);
                true
            })?;
            let text = if json_mode { clean_json_mode_text(&all.text) } else { all.text };
            let mut choice = obj! { "index" => i as i64 };
            if chat {
                let empty = !all.calls.is_empty() && text.trim().is_empty();
                let mut msg = obj! { "role" => "assistant", "content" => if empty { Json::Null } else { Json::from(text) } };
                if !all.calls.is_empty() {
                    msg.insert("tool_calls", Json::Array(all.calls));
                }
                choice.insert("message", msg);
            } else {
                choice.insert("text", text);
            }
            if want.logprobs {
                choice.insert("logprobs", logprobs_json(chat, &all.logprobs));
            }
            choice.insert("finish_reason", all.finish.unwrap_or("length"));
            choices.push(choice);
        }
        let mut body = head(choices);
        body.insert("usage", usage(line));
        respond(stream, 200, &body.to_compact(), cors);
        return Ok(());
    }
    // Short per-chunk write timeout so slow/stalled readers cannot hold up the line.
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    *sse_started = true;
    if !super::http::sse_start(stream, cors) {
        return Ok(());
    }
    let send = |stream: &mut TcpStream, body: Json| write!(stream, "data: {}\n\n", body.to_compact()).and_then(|_| stream.flush()).is_ok();
    for (i, p, seed) in jobs {
        let index = i as i64;
        if chat && !send(stream, head(vec![obj! { "index" => index, "delta" => obj! { "role" => "assistant", "content" => "" }, "finish_reason" => Json::Null }])) {
            return Ok(());
        }
        let mut alive = true;
        let mut called = 0i64;
        line.tokens += run_choice(engine, p, &want, seed, stop, &mut |x| {
            let mut choice = obj! { "index" => index };
            if chat {
                let mut delta = Json::object();
                if !x.text.is_empty() {
                    delta.insert("content", x.text);
                }
                if !x.calls.is_empty() {
                    let numbered = x.calls.into_iter().map(|mut c| {
                        c.insert("index", called);
                        called += 1;
                        c
                    });
                    delta.insert("tool_calls", Json::Array(numbered.collect()));
                }
                choice.insert("delta", delta);
            } else {
                choice.insert("text", x.text);
            }
            if !x.logprobs.is_empty() {
                choice.insert("logprobs", logprobs_json(chat, &x.logprobs));
            }
            choice.insert("finish_reason", x.finish.map(Json::from).unwrap_or(Json::Null));
            alive = send(stream, head(vec![choice]));
            alive
        })?;
        if !alive {
            return Ok(());
        }
    }
    if include_usage {
        let mut body = head(Vec::new());
        body.insert("usage", usage(line));
        send(stream, body);
    }
    let _ = write!(stream, "data: [DONE]\n\n").and_then(|_| stream.flush());
    Ok(())
}

/// The request's sampling fields (OpenAI's defaults: temperature 1, top-p 1), validated for finiteness and range.
fn sampling_of(j: &Json) -> Result<Sampling, ApiErr> {
    let temperature = opt_finite(j, "temperature", 0.0, 5.0)?.unwrap_or(1.0) as f32;
    let top_p = opt_finite(j, "top_p", 1e-6, 1.0)?.unwrap_or(1.0) as f32;
    let top_k = opt_finite(j, "top_k", 0.0, 1_000_000.0)?.unwrap_or(0.0) as usize;
    let min_p = opt_finite(j, "min_p", 0.0, 1.0)?.unwrap_or(0.0) as f32;
    let seed = opt_finite(j, "seed", 0.0, 9.0e15)?.map(|s| s as u64).unwrap_or_else(now);
    let frequency_penalty = opt_finite(j, "frequency_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32;
    let presence_penalty = opt_finite(j, "presence_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32;
    let repetition_penalty = opt_finite(j, "repetition_penalty", 0.01, 10.0)?.unwrap_or(1.0) as f32;
    Ok(Sampling { temperature, top_p, top_k, min_p, seed, frequency_penalty, presence_penalty, repetition_penalty, ..Sampling::default() })
}

/// One picture from an `image_url` part: a `data:` URL (base64), or — with the files scope —
/// a local path (`file://` or absolute) that the catalog's path rules allow. Web URLs are refused.
fn picture(url: &str, files: bool) -> Result<modeldive_engine::image::Image, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or("the data URL has no comma")?;
        if !head.ends_with(";base64") {
            return Err("only base64 data URLs are taken".into());
        }
        let bytes = crate::catalog::util::base64_decode(data.trim()).ok_or("the data URL is not valid base64")?;
        if bytes.len() > 40 << 20 {
            return Err("the picture is larger than 40 MB".into());
        }
        let ext = head.trim_end_matches(";base64").rsplit('/').next().unwrap_or("png").chars().filter(char::is_ascii_alphanumeric).collect::<String>();
        let ext = if ext.is_empty() { "png" } else { ext.as_str() };
        let dir = crate::settings::dir().join("tmp");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
        let f = dir.join(format!("vlm-{}-{}.{ext}", std::process::id(), crate::catalog::util::random_hex(16)));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&f)
            .and_then(|mut file| file.write_all(&bytes))
            .map_err(|e| {
                let _ = std::fs::remove_file(&f);
                e.to_string()
            })?;
        let r = modeldive_engine::image::open(&f).map_err(|e| format!("the picture could not be read: {e}"));
        let _ = std::fs::remove_file(&f);
        return r;
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err("web URLs are not fetched; send the picture as a data URL".into());
    }
    let path = url.strip_prefix("file://").unwrap_or(url);
    if !files {
        return Err("local picture paths need a client token with the files scope; send a data URL instead".into());
    }
    if !std::path::Path::new(path).is_absolute() {
        return Err("give an absolute path".into());
    }
    let p = crate::catalog::util::readable(path).map_err(|e| e.message)?;
    modeldive_engine::image::open(&p).map_err(|e| format!("the picture could not be read: {e}"))
}

/// A vision-language model behind the OpenAI routes: GET /v1/models and POST
/// /v1/chat/completions with `image_url` content parts, streamed or whole, with sampling.
pub fn handle_vlm(stream: &mut TcpStream, req: &super::http::Request, vlm: &modeldive_engine::vlm::Vlm, name: &str, busy: &super::turns::Turns, stop: &AtomicBool, files: bool, cors: &[(&str, String)]) -> LogLine {
    let started = std::time::Instant::now();
    let mut line = LogLine { when: crate::bench::now_string(), route: format!("{} {}", req.method, req.path), status: 200, prompt_tokens: 0, tokens: 0, seconds: 0.0 };
    let path = req.path.trim_end_matches('/').to_string();
    let fail = |stream: &mut TcpStream, line: &mut LogLine, status: u16, m: &str| {
        error(stream, status, m, cors);
        line.status = status;
    };
    match (req.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => respond(stream, 200, &obj! { "object" => "list", "data" => Json::Array(vec![model_card(name)]) }.to_compact(), cors),
        ("GET", p) if model_id_param(p).is_some() => {
            line.status = serve_model_by_id(stream, model_id_param(p).unwrap_or(""), name, cors);
        }
        ("POST", p) if p.ends_with("chat/completions") => {
            let body = String::from_utf8_lossy(&req.body).into_owned();
            match Json::parse(&body) {
                Err(_) => fail(stream, &mut line, 400, "The body is not valid JSON."),
                Ok(j) => {
                    let Some(_guard) = busy.wait(stop) else {
                let mut h = cors.to_vec();
                h.push(("Retry-After", "2".into()));
                error_typed(stream, 429, "Too many requests are waiting; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
                line.status = 429;
                line.seconds = started.elapsed().as_secs_f64();
                return line;
            };
                    let mut sse_started = false;
                    if let Err(e) = complete_vlm(stream, vlm, name, &j, &mut line, stop, files, cors, &mut sse_started) {
                        match e {
                            ApiErr::ServerError(msg) => {
                                if sse_started {
                                    sse_error(stream, &msg);
                                } else {
                                    error_typed(stream, 500, &msg, "server_error", None, Some("server_error"), cors);
                                }
                                line.status = 500;
                            }
                            ApiErr::BadRequest { message, param, code } => {
                                if sse_started {
                                    sse_error(stream, &message);
                                    line.status = 500;
                                } else {
                                    error_typed(stream, 400, &message, "invalid_request_error", param, code, cors);
                                    line.status = 400;
                                }
                            }
                        }
                    }
                }
            }
        }
        _ => fail(stream, &mut line, 400, "A vision-language model answers POST /v1/chat/completions (text and image_url parts) and GET /v1/models."),
    }
    line.seconds = started.elapsed().as_secs_f64();
    line
}

#[allow(clippy::too_many_arguments)]
fn complete_vlm(stream: &mut TcpStream, vlm: &modeldive_engine::vlm::Vlm, name: &str, j: &Json, line: &mut LogLine, stop: &AtomicBool, files: bool, cors: &[(&str, String)], sse_started: &mut bool) -> Result<(), ApiErr> {
    check_supported_params(j)?;
    let wants_tools = j.get("tools").and_then(Json::as_array).is_some_and(|t| !t.is_empty()) && j.get("tool_choice").and_then(Json::as_str) != Some("none");
    if wants_tools {
        return Err(ApiErr::bad_param("This model reads pictures and does not call tools: leave 'tools' out", "tools", Some("unsupported_parameter")));
    }
    let mut turns: Vec<(String, usize, String)> = Vec::new();
    let mut images = Vec::new();
    for m in j.get("messages").and_then(Json::as_array).ok_or_else(|| ApiErr::bad_param("messages is missing", "messages", None))? {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user").to_string();
        let mut text = Vec::new();
        let mut n = 0;
        match m.get("content") {
            Some(Json::Str(s)) => text.push(s.clone()),
            Some(Json::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(Json::as_str).unwrap_or("text") {
                        "image_url" | "image" => {
                            if images.len() >= 8 {
                                return Err(ApiErr::bad("at most 8 pictures per request"));
                            }
                            let url = p.get("image_url").and_then(|u| u.get("url").and_then(Json::as_str).or_else(|| u.as_str())).or_else(|| p.get("image").and_then(Json::as_str)).ok_or_else(|| ApiErr::bad("an image_url part has no url"))?;
                            images.push(picture(url, files).map_err(ApiErr::bad)?);
                            n += 1;
                        }
                        _ => {
                            if let Some(t) = p.get("text").and_then(Json::as_str) {
                                text.push(t.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        turns.push((role, n, text.join("\n")));
    }
    if images.len() > 8 {
        return Err(ApiErr::bad("at most 8 pictures per request"));
    }
    let max_val = match opt_finite(j, "max_tokens", 1.0, 4096.0)? {
        Some(v) => Some(v),
        None => opt_finite(j, "max_completion_tokens", 1.0, 4096.0)?,
    };
    let max = max_val.unwrap_or(256.0) as usize;
    let sampling = sampling_of(j)?;
    let stream_out = j.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = j.at(&["stream_options", "include_usage"]).and_then(Json::as_bool).unwrap_or(false);
    let stop_texts: Vec<String> = stop_of(j)?;
    let hold = stop_texts.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
    let text = vlm.chat_text(&turns).map_err(|e| ApiErr::server(e.to_string()))?;
    let prompt = vlm.prepare(&text, &images).map_err(|e| ApiErr::server(e.to_string()))?;
    line.prompt_tokens = prompt.ids.len();
    let id = next_id("chatcmpl");
    if stream_out {
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        *sse_started = true;
        if !super::http::sse_start(stream, cors) {
            return Ok(());
        }
        let role_chunk = obj! {
            "id" => id.clone(),
            "object" => "chat.completion.chunk",
            "created" => now() as i64,
            "model" => name,
            "choices" => Json::Array(vec![obj! {
                "index" => 0i64,
                "delta" => obj! { "role" => "assistant", "content" => "" },
                "finish_reason" => Json::Null,
            }]),
        };
        if write!(stream, "data: {}\n\n", role_chunk.to_compact()).and_then(|_| stream.flush()).is_err() {
            return Ok(());
        }
    }
    let chunk = |stream: &mut TcpStream, delta: &str, finish: Option<&str>| -> bool {
        let mut choice = obj! { "index" => 0i64, "delta" => if delta.is_empty() { Json::object() } else { obj! { "content" => delta } } };
        choice.insert("finish_reason", finish.map(Json::from).unwrap_or(Json::Null));
        let c = obj! { "id" => id.clone(), "object" => "chat.completion.chunk", "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]) };
        write!(stream, "data: {}\n\n", c.to_compact()).and_then(|_| stream.flush()).is_ok()
    };
    let mut all = String::new();
    let mut sent = 0usize;
    let mut stop_cut: Option<usize> = None;
    let mut finish = "length";
    let mut broken = false;
    let answer = vlm
        .generate_with(&prompt, max, &sampling, |piece| {
            all.push_str(piece);
            if let Some(cut) = stop_texts.iter().filter_map(|s| all.find(s.as_str())).min() {
                finish = "stop";
                stop_cut = Some(cut);
                all.truncate(cut);
                if stream_out && all.len() > sent {
                    let from = (0..=sent.min(all.len())).rev().find(|&i| all.is_char_boundary(i)).unwrap_or(0);
                    if all.len() > from {
                        broken |= !chunk(stream, &all[from..], None);
                    }
                    sent = all.len();
                }
                return false;
            }
            if stream_out {
                let safe_limit = all.trim_end_matches('\u{fffd}').len().min(all.len().saturating_sub(hold));
                let to = (0..=safe_limit).rev().find(|&i| all.is_char_boundary(i)).unwrap_or(0);
                if to > sent {
                    let from = (0..=sent.min(to)).rev().find(|&i| all.is_char_boundary(i)).unwrap_or(0);
                    if to > from {
                        broken |= !chunk(stream, &all[from..to], None);
                    }
                    sent = to;
                }
            }
            !broken && !stop.load(Ordering::Relaxed)
        })
        .map_err(|e| ApiErr::server(e.to_string()))?;
    if finish != "stop" && answer.ids.len() < max {
        finish = "stop";
    }
    line.tokens = answer.ids.len();
    let usage = obj! { "prompt_tokens" => prompt.ids.len() as i64, "completion_tokens" => answer.ids.len() as i64, "total_tokens" => (prompt.ids.len() + answer.ids.len()) as i64 };
    if stream_out {
        if !broken {
            if stop_cut.is_none() && all.len() > sent {
                let from = (0..=sent.min(all.len())).rev().find(|&i| all.is_char_boundary(i)).unwrap_or(0);
                if all.len() > from {
                    broken |= !chunk(stream, &all[from..], None);
                }
            }
            if !broken {
                chunk(stream, "", Some(finish));
                if include_usage {
                    let uchunk = obj! { "id" => id.clone(), "object" => "chat.completion.chunk", "created" => now() as i64, "model" => name, "choices" => Json::Array(Vec::new()), "usage" => usage };
                    let _ = write!(stream, "data: {}\n\n", uchunk.to_compact()).and_then(|_| stream.flush());
                }
                let _ = write!(stream, "data: [DONE]\n\n").and_then(|_| stream.flush());
            }
        }
    } else {
        let mut choice = obj! { "index" => 0i64, "message" => obj! { "role" => "assistant", "content" => all } };
        choice.insert("finish_reason", finish);
        respond(stream, 200, &obj! { "id" => id, "object" => "chat.completion", "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]), "usage" => usage }.to_compact(), cors);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_ids_and_model_id_routing() {
        let a = next_id("chatcmpl");
        let b = next_id("chatcmpl");
        assert_ne!(a, b);
        assert!(a.starts_with("chatcmpl-"));
        assert_eq!(model_id_param("/v1/models/my-model"), Some("my-model"));
        assert_eq!(model_id_param("/v1/models/current"), None);
        assert_eq!(model_id_param("/v1/models/"), None);
        assert_eq!(model_id_param("/v1/models/a/b"), None);
    }

    /// Whatever the pieces, the same text and calls come out, and no part of a tag shows.
    #[test]
    fn tool_calls_are_cut_out_of_a_stream() {
        let whole = "Let me <b>look</b>. <tool_call>{\"name\":\"a\",\"arguments\":{\"x\":1}}</tool_call>\n<tool_call>{\"name\":\"b\"}</tool_call><tool_call>not a call</tool_call> é <tool";
        for size in [1, 2, 3, 7, 1000] {
            let mut s = ToolScan { on: true, ..Default::default() };
            let (mut text, mut calls) = (String::new(), Vec::new());
            for piece in whole.chars().collect::<Vec<_>>().chunks(size) {
                let (t, c) = s.push(&piece.iter().collect::<String>());
                assert!(!t.contains("\"name\""), "{t}");
                text.push_str(&t);
                calls.extend(c);
            }
            text.push_str(&s.rest().0);
            assert_eq!(text, "Let me <b>look</b>. \n<tool_call>not a call</tool_call> é <tool");
            assert_eq!(calls.iter().filter_map(|c| c.at(&["function", "name"]).and_then(Json::as_str)).collect::<Vec<_>>(), ["a", "b"]);
            assert_eq!((s.calls, calls[0].at(&["function", "arguments"]).and_then(Json::as_str)), (2, Some("{\"x\":1}")));
        }
        // An answer that ends before the closing tag: a whole call counts, half of one is text.
        for (said, calls) in [("<tool_call>{\"name\":\"a\",\"arguments\":{}}", 1), ("<tool_call>{\"name\":\"a\",", 0)] {
            let mut s = ToolScan { on: true, ..Default::default() };
            assert_eq!(s.push(said), (String::new(), Vec::new()));
            let (text, found) = s.rest();
            assert_eq!((found.len(), s.calls, text.as_str()), (calls, calls, if calls == 1 { "" } else { said }));
        }
    }

    #[test]
    fn earlier_calls_and_results_are_shown_to_the_model() {
        let j = Json::parse(
            r#"[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather?"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"w","arguments":"{\"city\":\"Cairo\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"31"},{"role":"tool","tool_call_id":"c2","content":"dry"},{"role":"user","content":"And?"}]"#,
        )
        .unwrap();
        let t: Vec<(String, String)> = turns_of(j.as_array().unwrap(), vec!["TOOLS".into()]).into_iter().map(|m| (m.role, m.content)).collect();
        let want = [
            ("system", "TOOLS\n\nBe brief."),
            ("user", "Weather?"),
            ("assistant", r#"<tool_call>{"name":"w","arguments":{"city":"Cairo"}}</tool_call>"#),
            ("user", "<tool_response>\n31\n</tool_response>\n<tool_response>\ndry\n</tool_response>"),
            ("user", "And?"),
        ];
        assert_eq!(t.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), want);
        // Written back the way it is read.
        assert_eq!(extract_tool_calls(&t[2].1).len(), 1);
    }

    #[test]
    fn sampling_validation_rejects_bad_numbers_and_tools() {
        assert!(sampling_of(&obj! { "temperature" => 0.7, "top_p" => 0.9 }).is_ok());
        assert!(sampling_of(&obj! { "temperature" => -1.0 }).is_err());
        assert!(sampling_of(&obj! { "top_p" => 1.5 }).is_err());
        assert!(sampling_of(&obj! { "frequency_penalty" => 3.0 }).is_err());
        assert!(is_route("POST", "/v1/embeddings"));
        assert!(is_route("POST", "/embeddings"));
        assert!(check_supported_params(&obj! { "tools" => Json::Array(vec![obj! { "type" => "function", "function" => obj! { "name" => "get_weather" } }]) }).is_ok());
        assert!(check_supported_params(&obj! { "functions" => Json::Array(vec![obj! { "name" => "f" }]) }).is_err());
        assert!(check_supported_params(&obj! { "tools" => Json::Array(Vec::new()) }).is_ok());
        let tool = |n: &str| obj! { "type" => "function", "function" => obj! { "name" => n } };
        let ask = |c: Json| obj! { "tools" => Json::Array(vec![tool("a"), tool("b")]), "tool_choice" => c };
        assert_eq!(offered_tools(&ask("none".into())).0.len(), 0);
        assert_eq!((offered_tools(&ask("auto".into())).0.len(), offered_tools(&ask("auto".into())).1), (2, false));
        assert!(offered_tools(&ask("required".into())).1);
        assert_eq!(offered_tools(&ask(tool("b"))).0.len(), 1);
        assert!(check_supported_params(&ask(tool("b"))).is_ok());
        assert!(check_supported_params(&ask(tool("c"))).is_err());
        assert!(check_supported_params(&ask("sometimes".into())).is_err());
        let parsed = extract_tool_calls("Thinking...\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Cairo\"}}</tool_call>");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].at(&["function", "name"]).and_then(Json::as_str), Some("get_weather"));
    }
}
