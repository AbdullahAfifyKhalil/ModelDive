//! The OpenAI-compatible routes, so other tools (evaluation harnesses, chat apps, scripts) can
//! use the open model through ModelDive's engine: GET /v1/models, POST /v1/chat/completions and
//! /v1/completions (streamed as server-sent events or whole, with logprobs), POST /tokenize and
//! /detokenize. One generation runs at a time.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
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
    if j.get("functions").is_some_and(|v| !matches!(v, Json::Null) && !matches!(v, Json::Array(a) if a.is_empty())) {
        return Err(ApiErr::bad_param("legacy 'functions' is not supported; pass OpenAI 'tools' instead", "functions", Some("unsupported_parameter")));
    }
    Ok(())
}

/// Format OpenAI `tools` definitions into a concise system prompt block instructing the model to
/// emit `<tool_call>{"name":"...","arguments":{...}}</tool_call>` when calling a tool.
fn format_tools_prompt(tools: &[Json]) -> Option<String> {
    if tools.is_empty() {
        return None;
    }
    let mut s = String::from("You may call tools by replying with <tool_call>{\"name\":\"<tool>\",\"arguments\":{...}}</tool_call>.\nAvailable tools:\n");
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
fn serve_embeddings(stream: &mut TcpStream, engine: &Engine, name: &str, body: &str, busy: &Mutex<()>, cors: &[(&str, String)]) -> (u16, usize) {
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
    let Ok(_guard) = busy.try_lock() else {
        let mut h = cors.to_vec();
        h.push(("Retry-After", "2".into()));
        error_typed(stream, 429, "Another inference request is running; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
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
pub fn handle(stream: &mut TcpStream, req: &super::http::Request, engine: &Engine, name: &str, busy: &Mutex<()>, stop: &AtomicBool, cors: &[(&str, String)]) -> LogLine {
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
            let (st, pt) = serve_embeddings(stream, engine, name, &body, busy, cors);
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
            let Ok(_guard) = busy.try_lock() else {
                let mut h = cors.to_vec();
                h.push(("Retry-After", "2".into()));
                error_typed(stream, 429, "Another generation is already running; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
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

#[allow(clippy::too_many_arguments)]
fn complete(stream: &mut TcpStream, engine: &Engine, name: &str, j: &Json, chat: bool, line: &mut LogLine, stop: &AtomicBool, cors: &[(&str, String)], sse_started: &mut bool) -> Result<(), ApiErr> {
    check_supported_params(j)?;
    let has_tools = chat && j.get("tools").and_then(Json::as_array).is_some_and(|a| !a.is_empty());
    let json_mode_prompt = if chat { format_response_format_prompt(j) } else { None };
    let json_mode = json_mode_prompt.as_ref().is_some_and(|(_, on)| *on);
    let ids = if chat {
        let mut messages: Vec<Message> = j
            .get("messages")
            .and_then(Json::as_array)
            .ok_or_else(|| ApiErr::bad_param("messages is missing", "messages", None))?
            .iter()
            .map(|m| {
                let content = match m.get("content") {
                    Some(Json::Str(s)) => s.clone(),
                    // Content parts: keep the text ones.
                    Some(Json::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join("\n"),
                    _ => String::new(),
                };
                Message { role: m.get("role").and_then(Json::as_str).unwrap_or("user").to_string(), content }
            })
            .collect();
        if let Some((rf_sys, _)) = json_mode_prompt {
            messages.insert(0, Message { role: "system".into(), content: rf_sys });
        }
        if let Some(tool_sys) = j.get("tools").and_then(Json::as_array).and_then(format_tools_prompt) {
            messages.insert(0, Message { role: "system".into(), content: tool_sys });
        }
        crate::views::run::prompt(engine, &messages, false)
    } else {
        let text = match j.get("prompt") {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Array(a)) => a.first().and_then(Json::as_str).unwrap_or("").to_string(),
            _ => return Err(ApiErr::bad_param("prompt is missing", "prompt", None)),
        };
        engine.tokenizer.with_start(engine.tokenizer.encode(&text))
    };
    let max_val = match opt_finite(j, "max_tokens", 1.0, 32768.0)? {
        Some(v) => Some(v),
        None => opt_finite(j, "max_completion_tokens", 1.0, 32768.0)?,
    };
    let max = max_val.unwrap_or(512.0) as usize;
    let sampling = sampling_of(j)?;
    let want_logprobs = j.get("logprobs").is_some_and(|v| v.as_bool().unwrap_or(false) || v.as_i64().is_some_and(|n| n > 0));
    let top_logprobs = opt_finite(j, "top_logprobs", 0.0, 20.0)?
        .or_else(|| j.get("logprobs").and_then(Json::as_i64).map(|v| (v as f64).clamp(0.0, 20.0)))
        .unwrap_or(0.0) as usize;
    let stream_out = j.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = j.at(&["stream_options", "include_usage"]).and_then(Json::as_bool).unwrap_or(false);
    let mut stop_ids = crate::views::run::stop_tokens(engine);
    let stop_texts: Vec<String> = match j.get("stop") {
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
    let hold = stop_texts.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
    stop_ids.sort_unstable();
    line.prompt_tokens = ids.len();
    let id = next_id(if chat { "chatcmpl" } else { "cmpl" });
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    if stream_out {
        // Short per-chunk write timeout so slow/stalled readers cannot wedge `busy.lock()`.
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        *sse_started = true;
        if !super::http::sse_start(stream, cors) {
            return Ok(());
        }
        if chat {
            let role_chunk = obj! {
                "id" => id.clone(),
                "object" => object,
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
    }
    let mut out: Vec<u32> = Vec::new();
    let mut text_sent = 0usize;
    let mut stop_cut: Option<usize> = None;
    let mut chat_logprobs: Vec<Json> = Vec::new();
    // Legacy /v1/completions logprobs arrays: tokens, token_logprobs, top_logprobs, text_offset.
    let mut legacy_tokens: Vec<Json> = Vec::new();
    let mut legacy_lps: Vec<Json> = Vec::new();
    let mut legacy_tops: Vec<Json> = Vec::new();
    let mut legacy_offsets: Vec<Json> = Vec::new();
    let mut text_offset = 0usize;
    let mut finish = "length";
    let mut session = Session::new(&engine.model);
    let mut broken = false;
    let send_chunk = |stream: &mut TcpStream, delta: &str, lp_field: Option<Json>, finish: Option<&str>| -> bool {
        let mut choice = if chat { obj! { "index" => 0i64, "delta" => if delta.is_empty() { Json::object() } else { obj! { "content" => delta } } } } else { obj! { "index" => 0i64, "text" => delta } };
        if let Some(lp) = lp_field {
            choice.insert("logprobs", lp);
        }
        choice.insert("finish_reason", finish.map(Json::from).unwrap_or(Json::Null));
        let chunk = obj! { "id" => id.clone(), "object" => object, "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]) };
        write!(stream, "data: {}\n\n", chunk.to_compact()).and_then(|_| stream.flush()).is_ok()
    };
    session
        .generate(&ids, &sampling, max, &stop_ids, |st| {
            if stop_ids.binary_search(&st.token).is_ok() {
                finish = "stop";
                return Flow::Stop;
            }
            out.push(st.token);
            let text = engine.tokenizer.decode(&out, true);
            // Stop strings: end before them.
            if let Some(cut) = stop_texts.iter().filter_map(|s| text.find(s.as_str())).min() {
                finish = "stop";
                stop_cut = Some(cut);
                if stream_out && cut > text_sent {
                    let from = (0..=text_sent.min(cut)).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                    let to = (0..=cut).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                    if to > from {
                        broken |= !send_chunk(stream, &text[from..to], None, None);
                    }
                }
                text_sent = cut;
                return Flow::Stop;
            }
            let chunk_lp = if want_logprobs {
                let tok_str = engine.tokenizer.decode(&[st.token], false);
                let tok_lp = (st.probability.max(1e-30) as f64).ln();
                if chat {
                    let tops: Vec<Json> = st.alternatives.iter().take(top_logprobs).map(|(t, p)| obj! { "token" => engine.tokenizer.decode(&[*t], false), "logprob" => (p.max(1e-30) as f64).ln() }).collect();
                    let entry = obj! { "token" => tok_str, "logprob" => tok_lp, "top_logprobs" => Json::Array(tops) };
                    chat_logprobs.push(entry.clone());
                    Some(obj! { "content" => Json::Array(vec![entry]) })
                } else {
                    let mut top_map = Json::object();
                    for (t, p) in st.alternatives.iter().take(top_logprobs) {
                        top_map.insert(engine.tokenizer.decode(&[*t], false), (p.max(1e-30) as f64).ln());
                    }
                    let off = text_offset as i64;
                    text_offset += tok_str.len();
                    legacy_tokens.push(Json::from(tok_str.clone()));
                    legacy_lps.push(Json::from(tok_lp));
                    legacy_tops.push(top_map.clone());
                    legacy_offsets.push(Json::from(off));
                    Some(obj! {
                        "tokens" => Json::Array(vec![Json::from(tok_str)]),
                        "token_logprobs" => Json::Array(vec![Json::from(tok_lp)]),
                        "top_logprobs" => Json::Array(vec![top_map]),
                        "text_offset" => Json::Array(vec![Json::from(off)]),
                    })
                }
            } else {
                None
            };
            // Send only whole characters and hold back enough trailing bytes so multi-token stop prefixes do not leak.
            if stream_out {
                let safe_limit = text.trim_end_matches('\u{fffd}').len().min(text.len().saturating_sub(hold));
                let to = (0..=safe_limit).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                if to > text_sent {
                    let from = (0..=text_sent.min(to)).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                    if to > from && !send_chunk(stream, &text[from..to], chunk_lp, None) {
                        broken = true;
                        return Flow::Stop;
                    }
                    text_sent = to;
                }
            }
            if stop.load(Ordering::Relaxed) {
                return Flow::Stop;
            }
            Flow::Continue
        })
        .map_err(|e| ApiErr::server(e.to_string()))?;
    line.tokens = out.len();
    let text = engine.tokenizer.decode(&out, true);
    // A stop string cut the text short (including cut == 0).
    let final_text = match stop_cut {
        Some(cut) if cut <= text.len() && text.is_char_boundary(cut) => text[..cut].to_string(),
        _ => text.clone(),
    };
    let usage = obj! { "prompt_tokens" => ids.len() as i64, "completion_tokens" => out.len() as i64, "total_tokens" => (ids.len() + out.len()) as i64 };
    if stream_out {
        if !broken {
            if stop_cut.is_none() && final_text.len() > text_sent {
                let from = (0..=text_sent.min(final_text.len())).rev().find(|&i| final_text.is_char_boundary(i)).unwrap_or(0);
                if final_text.len() > from {
                    broken |= !send_chunk(stream, &final_text[from..], None, None);
                }
            }
            if !broken {
                send_chunk(stream, "", None, Some(finish));
                if include_usage {
                    let uchunk = obj! { "id" => id.clone(), "object" => object, "created" => now() as i64, "model" => name, "choices" => Json::Array(Vec::new()), "usage" => usage };
                    let _ = write!(stream, "data: {}\n\n", uchunk.to_compact()).and_then(|_| stream.flush());
                }
                let _ = write!(stream, "data: [DONE]\n\n").and_then(|_| stream.flush());
            }
        }
    } else {
        let final_text = if json_mode { clean_json_mode_text(&final_text) } else { final_text };
        let tool_calls = if has_tools { extract_tool_calls(&final_text) } else { Vec::new() };
        let eff_finish = if !tool_calls.is_empty() { "tool_calls" } else { finish };
        let mut choice = if chat {
            let mut msg = obj! { "role" => "assistant", "content" => final_text };
            if !tool_calls.is_empty() {
                msg.insert("tool_calls", Json::Array(tool_calls));
            }
            obj! { "index" => 0i64, "message" => msg }
        } else {
            obj! { "index" => 0i64, "text" => final_text }
        };
        if want_logprobs {
            if chat {
                choice.insert("logprobs", obj! { "content" => Json::Array(chat_logprobs) });
            } else {
                choice.insert(
                    "logprobs",
                    obj! {
                        "tokens" => Json::Array(legacy_tokens),
                        "token_logprobs" => Json::Array(legacy_lps),
                        "top_logprobs" => Json::Array(legacy_tops),
                        "text_offset" => Json::Array(legacy_offsets),
                    },
                );
            }
        }
        choice.insert("finish_reason", eff_finish);
        let body = obj! { "id" => id, "object" => if chat { "chat.completion" } else { "text_completion" }, "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]), "usage" => usage };
        respond(stream, 200, &body.to_compact(), cors);
    }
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
pub fn handle_vlm(stream: &mut TcpStream, req: &super::http::Request, vlm: &modeldive_engine::vlm::Vlm, name: &str, busy: &Mutex<()>, stop: &AtomicBool, files: bool, cors: &[(&str, String)]) -> LogLine {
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
                    let Ok(_guard) = busy.try_lock() else {
                let mut h = cors.to_vec();
                h.push(("Retry-After", "2".into()));
                error_typed(stream, 429, "Another generation is already running; retry shortly.", "rate_limit_error", None, Some("server_busy"), &h);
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
    let stop_texts: Vec<String> = match j.get("stop") {
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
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
        let parsed = extract_tool_calls("Thinking...\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Cairo\"}}</tool_call>");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].at(&["function", "name"]).and_then(Json::as_str), Some("get_weather"));
    }
}
