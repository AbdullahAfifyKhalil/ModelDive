//! The OpenAI-compatible routes, so other tools (evaluation harnesses, chat apps, scripts) can
//! use the open model through ModelDive's engine: GET /v1/models, POST /v1/chat/completions and
//! /v1/completions (streamed as server-sent events or whole, with logprobs), POST /tokenize and
//! /detokenize. One generation runs at a time.

use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::template::Message;

use crate::Engine;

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

fn respond(stream: &mut TcpStream, status: u16, body: &str, cors: &[(&str, String)]) {
    super::http::respond(stream, status, "application/json", cors, body.as_bytes());
}

fn error(stream: &mut TcpStream, status: u16, message: &str, cors: &[(&str, String)]) {
    respond(stream, status, &obj! { "error" => obj! { "message" => message, "type" => "invalid_request_error" } }.to_compact(), cors);
}

fn sse_error(stream: &mut TcpStream, message: &str) {
    let body = obj! { "error" => obj! { "message" => message, "type" => "server_error" } }.to_compact();
    let _ = write!(stream, "data: {body}\n\ndata: [DONE]\n\n").and_then(|_| stream.flush());
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Is this one of the OpenAI-compatible routes?
pub fn is_route(method: &str, path: &str) -> bool {
    matches!((method, path), ("GET", "/v1/models" | "/models") | ("POST", "/tokenize" | "/detokenize" | "/v1/chat/completions" | "/v1/completions" | "/chat/completions" | "/completions"))
}

/// Answer an OpenAI-compatible request with the open model's engine.
pub fn handle(stream: &mut TcpStream, req: &super::http::Request, engine: &Engine, name: &str, busy: &Mutex<()>, stop: &AtomicBool, cors: &[(&str, String)]) -> LogLine {
    let started = std::time::Instant::now();
    let route = format!("{} {}", req.method, req.path);
    let mut line = LogLine { when: crate::bench::now_string(), route: route.clone(), status: 200, prompt_tokens: 0, tokens: 0, seconds: 0.0 };
    let path = req.path.trim_end_matches('/').to_string();
    let body = String::from_utf8_lossy(&req.body).into_owned();
    match (req.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => respond(stream, 200, &obj! { "object" => "list", "data" => Json::Array(vec![obj! { "id" => name, "object" => "model", "created" => now() as i64, "owned_by" => "modeldive" }]) }.to_compact(), cors),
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
        _ => {
            let chat = path.ends_with("chat/completions");
            let Ok(j) = Json::parse(&body) else {
                error(stream, 400, "The body is not valid JSON.", cors);
                line.status = 400;
                line.seconds = started.elapsed().as_secs_f64();
                return line;
            };
            let _guard = busy.lock().unwrap_or_else(|e| e.into_inner());
            let mut sse_started = false;
            let r = complete(stream, engine, name, &j, chat, &mut line, stop, cors, &mut sse_started);
            if let Err(e) = r {
                if sse_started {
                    sse_error(stream, &e);
                    line.status = 500;
                } else {
                    error(stream, 400, &e, cors);
                    line.status = 400;
                }
            }
        }
    }
    line.seconds = started.elapsed().as_secs_f64();
    line
}

fn complete(stream: &mut TcpStream, engine: &Engine, name: &str, j: &Json, chat: bool, line: &mut LogLine, stop: &AtomicBool, cors: &[(&str, String)], sse_started: &mut bool) -> Result<(), String> {
    let num = |k: &str| j.get(k).and_then(Json::as_f64);
    let ids = if chat {
        let messages: Vec<Message> = j
            .get("messages")
            .and_then(Json::as_array)
            .ok_or("messages is missing")?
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
        crate::views::run::prompt(engine, &messages, false)
    } else {
        let text = match j.get("prompt") {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Array(a)) => a.first().and_then(Json::as_str).unwrap_or("").to_string(),
            _ => return Err("prompt is missing".into()),
        };
        engine.tokenizer.with_start(engine.tokenizer.encode(&text))
    };
    let max = num("max_tokens").or_else(|| num("max_completion_tokens")).unwrap_or(512.0).clamp(1.0, 32768.0) as usize;
    let sampling = sampling_of(j);
    let want_logprobs = j.get("logprobs").is_some_and(|v| v.as_bool().unwrap_or(false) || v.as_i64().is_some_and(|n| n > 0));
    let top_logprobs = num("top_logprobs").or_else(|| j.get("logprobs").and_then(Json::as_i64).map(|v| v as f64)).unwrap_or(0.0) as usize;
    let stream_out = j.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let mut stop_ids = crate::views::run::stop_tokens(engine);
    let stop_texts: Vec<String> = match j.get("stop") {
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
    let hold = stop_texts.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
    stop_ids.sort_unstable();
    line.prompt_tokens = ids.len();
    let id = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, now());
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    if stream_out {
        *sse_started = true;
        if !super::http::sse_start(stream, cors) {
            return Ok(());
        }
    }
    let mut out: Vec<u32> = Vec::new();
    let mut text_sent = 0usize;
    let mut stop_cut: Option<usize> = None;
    let mut logprobs: Vec<Json> = Vec::new();
    let mut finish = "length";
    let mut session = Session::new(&engine.model);
    let mut broken = false;
    let send_chunk = |stream: &mut TcpStream, delta: &str, lp: Option<Json>, finish: Option<&str>| -> bool {
        let mut choice = if chat { obj! { "index" => 0i64, "delta" => if delta.is_empty() { Json::object() } else { obj! { "content" => delta } } } } else { obj! { "index" => 0i64, "text" => delta } };
        if let Some(lp) = lp {
            choice.insert("logprobs", obj! { "content" => Json::Array(vec![lp]) });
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
            let lp = want_logprobs.then(|| {
                let tops: Vec<Json> = st.alternatives.iter().take(top_logprobs).map(|(t, p)| obj! { "token" => engine.tokenizer.decode(&[*t], false), "logprob" => (p.max(1e-30) as f64).ln() }).collect();
                obj! { "token" => engine.tokenizer.decode(&[st.token], false), "logprob" => (st.probability.max(1e-30) as f64).ln(), "top_logprobs" => Json::Array(tops) }
            });
            if let Some(l) = &lp {
                logprobs.push(l.clone());
            }
            // Send only whole characters and hold back enough trailing bytes so multi-token stop prefixes do not leak.
            if stream_out {
                let safe_limit = text.trim_end_matches('\u{fffd}').len().min(text.len().saturating_sub(hold));
                let to = (0..=safe_limit).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                if to > text_sent {
                    let from = (0..=text_sent.min(to)).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                    if to > from && !send_chunk(stream, &text[from..to], lp, None) {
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
        .map_err(|e| e.to_string())?;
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
                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", obj! { "id" => id.clone(), "object" => object, "model" => name, "choices" => Json::Array(Vec::new()), "usage" => usage }.to_compact()).and_then(|_| stream.flush());
            }
        }
    } else {
        let mut choice = if chat { obj! { "index" => 0i64, "message" => obj! { "role" => "assistant", "content" => final_text } } } else { obj! { "index" => 0i64, "text" => final_text } };
        if want_logprobs {
            choice.insert("logprobs", obj! { "content" => Json::Array(logprobs) });
        }
        choice.insert("finish_reason", finish);
        let body = obj! { "id" => id, "object" => if chat { "chat.completion" } else { "text_completion" }, "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]), "usage" => usage };
        respond(stream, 200, &body.to_compact(), cors);
    }
    Ok(())
}

/// The request's sampling fields (OpenAI's defaults: temperature 1, top-p 1).
fn sampling_of(j: &Json) -> Sampling {
    let num = |k: &str| j.get(k).and_then(Json::as_f64);
    Sampling {
        temperature: num("temperature").unwrap_or(1.0) as f32,
        top_p: num("top_p").unwrap_or(1.0) as f32,
        top_k: num("top_k").unwrap_or(0.0) as usize,
        min_p: num("min_p").unwrap_or(0.0) as f32,
        seed: num("seed").map(|s| s as u64).unwrap_or_else(now),
        frequency_penalty: num("frequency_penalty").unwrap_or(0.0) as f32,
        presence_penalty: num("presence_penalty").unwrap_or(0.0) as f32,
        repetition_penalty: num("repetition_penalty").unwrap_or(1.0) as f32,
        ..Sampling::default()
    }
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
        ("GET", "/v1/models") | ("GET", "/models") => respond(stream, 200, &obj! { "object" => "list", "data" => Json::Array(vec![obj! { "id" => name, "object" => "model", "created" => now() as i64, "owned_by" => "modeldive" }]) }.to_compact(), cors),
        ("POST", p) if p.ends_with("chat/completions") => {
            let body = String::from_utf8_lossy(&req.body).into_owned();
            match Json::parse(&body) {
                Err(_) => fail(stream, &mut line, 400, "The body is not valid JSON."),
                Ok(j) => {
                    let _guard = busy.lock().unwrap_or_else(|e| e.into_inner());
                    let mut sse_started = false;
                    if let Err(e) = complete_vlm(stream, vlm, name, &j, &mut line, stop, files, cors, &mut sse_started) {
                        if sse_started {
                            sse_error(stream, &e);
                            line.status = 500;
                        } else {
                            fail(stream, &mut line, 400, &e);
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

fn complete_vlm(stream: &mut TcpStream, vlm: &modeldive_engine::vlm::Vlm, name: &str, j: &Json, line: &mut LogLine, stop: &AtomicBool, files: bool, cors: &[(&str, String)], sse_started: &mut bool) -> Result<(), String> {
    let mut turns: Vec<(String, usize, String)> = Vec::new();
    let mut images = Vec::new();
    for m in j.get("messages").and_then(Json::as_array).ok_or("messages is missing")? {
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
                                return Err("at most 8 pictures per request".into());
                            }
                            let url = p.get("image_url").and_then(|u| u.get("url").and_then(Json::as_str).or_else(|| u.as_str())).or_else(|| p.get("image").and_then(Json::as_str)).ok_or("an image_url part has no url")?;
                            images.push(picture(url, files)?);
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
        return Err("at most 8 pictures per request".into());
    }
    let max = j.get("max_tokens").or_else(|| j.get("max_completion_tokens")).and_then(Json::as_f64).unwrap_or(256.0).clamp(1.0, 4096.0) as usize;
    let sampling = sampling_of(j);
    let stream_out = j.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let stop_texts: Vec<String> = match j.get("stop") {
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).filter(|s| !s.is_empty()).map(String::from).collect(),
        _ => Vec::new(),
    };
    let hold = stop_texts.iter().map(String::len).max().unwrap_or(0).saturating_sub(1);
    let text = vlm.chat_text(&turns).map_err(|e| e.to_string())?;
    let prompt = vlm.prepare(&text, &images).map_err(|e| e.to_string())?;
    line.prompt_tokens = prompt.ids.len();
    let id = format!("chatcmpl-{}", now());
    if stream_out {
        *sse_started = true;
        if !super::http::sse_start(stream, cors) {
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
        .map_err(|e| e.to_string())?;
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
                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", obj! { "id" => id.clone(), "object" => "chat.completion.chunk", "model" => name, "choices" => Json::Array(Vec::new()), "usage" => usage }.to_compact()).and_then(|_| stream.flush());
            }
        }
    } else {
        let mut choice = obj! { "index" => 0i64, "message" => obj! { "role" => "assistant", "content" => all } };
        choice.insert("finish_reason", finish);
        respond(stream, 200, &obj! { "id" => id, "object" => "chat.completion", "created" => now() as i64, "model" => name, "choices" => Json::Array(vec![choice]), "usage" => usage }.to_compact(), cors);
    }
    Ok(())
}
