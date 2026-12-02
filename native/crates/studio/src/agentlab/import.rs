//! Imported traces → runs: OpenTelemetry JSON (OTLP export, GenAI semantic conventions),
//! LangSmith-style run lists, and Claude Code / Agent SDK JSONL transcripts (main session plus
//! sidechain sub-agents). Each reader keeps what the trace says — names, parents, times, models,
//! token counts, inputs/outputs — and maps span kinds onto the lab's node kinds.

use super::{clip, Kind, Node, Port, Run, State, Tokens};
use modeldive_core::Json;
use std::collections::HashMap;

/// Read any supported trace (or a saved run).
pub fn any(text: &str, name: &str) -> Result<Run, String> {
    let t = text.trim_start();
    if t.starts_with('{') || t.starts_with('[') {
        if let Ok(j) = Json::parse(t) {
            if let Some(r) = super::Run::from_json(&j) {
                return Ok(r);
            }
            if j.get("resourceSpans").is_some() {
                return otel(&j, name);
            }
            let runs = j.get("runs").and_then(Json::as_array).or_else(|| j.as_array());
            if let Some(list) = runs {
                if list.iter().any(|r| r.get("run_type").is_some()) {
                    return langsmith(list, name);
                }
            }
            if j.get("type").is_some() && j.get("message").is_some() {
                return claude_code(text, name);
            }
            return Err("this JSON is not a trace the lab reads (OpenTelemetry resourceSpans, LangSmith runs, a Claude Code transcript or a saved run)".into());
        }
    }
    // JSONL: one event per line.
    if t.lines().take(5).filter(|l| !l.trim().is_empty()).all(|l| Json::parse(l).is_ok()) {
        return claude_code(text, name);
    }
    Err("not JSON or JSONL".into())
}

/// Seconds since the epoch from an ISO-8601 time ("2026-11-20T10:00:01.250Z", offsets allowed).
pub fn iso_seconds(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.len() < 19 {
        return None;
    }
    let n = |a: usize, l: usize| s.get(a..a + l)?.parse::<i64>().ok();
    let (y, mo, d, h, mi, se) = (n(0, 4)?, n(5, 2)?, n(8, 2)?, n(11, 2)?, n(14, 2)?, n(17, 2)?);
    // Days from civil (Howard Hinnant).
    let yy = if mo <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let mut t = (days * 86400 + h * 3600 + mi * 60 + se) as f64;
    let mut rest = &s[19..];
    if let Some(fr) = rest.strip_prefix('.') {
        let digits: String = fr.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            t += format!("0.{digits}").parse::<f64>().unwrap_or(0.0);
        }
        rest = &fr[digits.len()..];
    }
    if rest.len() >= 6 && (rest.starts_with('+') || rest.starts_with('-')) {
        let sign = if rest.starts_with('-') { -1.0 } else { 1.0 };
        let oh = rest.get(1..3)?.parse::<f64>().ok()?;
        let om = rest.get(4..6)?.parse::<f64>().ok()?;
        t -= sign * (oh * 3600.0 + om * 60.0);
    }
    Some(t)
}

fn text_of(j: &Json) -> String {
    match j {
        Json::Str(s) => s.clone(),
        Json::Null => String::new(),
        other => other.to_pretty(),
    }
}

// ---------------------------------------------------------------------------------------------
// OpenTelemetry

fn otel_value(v: &Json) -> Json {
    for k in ["stringValue", "intValue", "doubleValue", "boolValue"] {
        if let Some(x) = v.get(k) {
            // OTLP JSON writes 64-bit ints as strings.
            if k == "intValue" {
                if let Some(s) = x.as_str() {
                    return s.parse::<i64>().map(Json::Int).unwrap_or(Json::Null);
                }
            }
            return x.clone();
        }
    }
    if let Some(a) = v.at(&["arrayValue", "values"]).and_then(Json::as_array) {
        return Json::Array(a.iter().map(otel_value).collect());
    }
    Json::Null
}

fn nanos(j: Option<&Json>) -> f64 {
    match j {
        Some(Json::Str(s)) => s.parse::<f64>().unwrap_or(0.0) / 1e9,
        Some(x) => x.as_f64().unwrap_or(0.0) / 1e9,
        None => 0.0,
    }
}

pub fn otel(j: &Json, name: &str) -> Result<Run, String> {
    struct Span {
        id: String,
        parent: String,
        name: String,
        t0: f64,
        t1: f64,
        attrs: HashMap<String, Json>,
        error: bool,
        message: String,
    }
    let mut spans = Vec::new();
    for rs in j.get("resourceSpans").and_then(Json::as_array).unwrap_or(&[]) {
        for ss in rs.get("scopeSpans").and_then(Json::as_array).unwrap_or(&[]) {
            for s in ss.get("spans").and_then(Json::as_array).unwrap_or(&[]) {
                let mut attrs = HashMap::new();
                for a in s.get("attributes").and_then(Json::as_array).unwrap_or(&[]) {
                    if let (Some(k), Some(v)) = (a.get("key").and_then(Json::as_str), a.get("value")) {
                        attrs.insert(k.to_string(), otel_value(v));
                    }
                }
                let code = s.at(&["status", "code"]).map(|c| c.as_i64().unwrap_or(0) == 2 || c.as_str() == Some("STATUS_CODE_ERROR")).unwrap_or(false);
                spans.push(Span {
                    id: s.get("spanId").and_then(Json::as_str).unwrap_or("").into(),
                    parent: s.get("parentSpanId").and_then(Json::as_str).unwrap_or("").into(),
                    name: s.get("name").and_then(Json::as_str).unwrap_or("span").into(),
                    t0: nanos(s.get("startTimeUnixNano")),
                    t1: nanos(s.get("endTimeUnixNano")),
                    attrs,
                    error: code,
                    message: s.at(&["status", "message"]).and_then(Json::as_str).unwrap_or("").into(),
                });
            }
        }
    }
    if spans.is_empty() {
        return Err("the OpenTelemetry file has no spans".into());
    }
    spans.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal));
    let start = spans[0].t0;
    let mut run = Run::new("otel", &format!("OpenTelemetry · {name}"));
    let mut ids: HashMap<String, usize> = HashMap::new();
    let sa = |s: &Span, k: &str| s.attrs.get(k).map(text_of).unwrap_or_default();
    let si = |s: &Span, k: &str| s.attrs.get(k).and_then(Json::as_i64).unwrap_or(0);
    for s in &spans {
        let op = sa(s, "gen_ai.operation.name");
        let lname = s.name.to_ascii_lowercase();
        let kind = match op.as_str() {
            "chat" | "text_completion" | "generate_content" | "embeddings" => Kind::Model,
            "execute_tool" => Kind::Tool,
            "invoke_agent" | "create_agent" => Kind::Agent,
            _ if lname.contains("gate") || lname.contains("check") || lname.contains("test") => Kind::Gate,
            _ if lname.contains("plan") => Kind::Plan,
            _ if lname.contains("diff") || lname.contains("patch") => Kind::Diff,
            _ if lname.contains("queue") || lname.contains("dispatch") => Kind::Queue,
            _ if lname.contains("eval") || lname.contains("verdict") || lname.contains("review") => Kind::Verdict,
            _ if lname.contains("prompt") || lname.contains("template") => Kind::Prompt,
            _ => Kind::Tool,
        };
        let title = match kind {
            Kind::Tool if !sa(s, "gen_ai.tool.name").is_empty() => sa(s, "gen_ai.tool.name"),
            Kind::Agent if !sa(s, "gen_ai.agent.name").is_empty() => sa(s, "gen_ai.agent.name"),
            _ => s.name.clone(),
        };
        let mut n = Node::new(0, kind, &title, s.t0 - start);
        n.t1 = (s.t1 - start).max(n.t0);
        n.state = if s.error { State::Failed } else { State::Done };
        n.model = sa(s, "gen_ai.response.model");
        if n.model.is_empty() {
            n.model = sa(s, "gen_ai.request.model");
        }
        n.sub = if n.model.is_empty() { sa(s, "gen_ai.system") } else { n.model.clone() };
        n.tokens = Tokens { input: si(s, "gen_ai.usage.input_tokens"), output: si(s, "gen_ai.usage.output_tokens"), cache_write: si(s, "gen_ai.usage.cache_creation_input_tokens"), cache_read: si(s, "gen_ai.usage.cache_read_input_tokens") };
        // Anthropic counts cached tokens outside input_tokens; others include them: keep plain input ≥ 0.
        n.input = ["gen_ai.prompt", "gen_ai.input.messages", "gen_ai.tool.call.arguments", "input.value"].iter().map(|k| sa(s, k)).find(|v| !v.is_empty()).unwrap_or_default();
        n.output = ["gen_ai.completion", "gen_ai.output.messages", "gen_ai.tool.call.result", "output.value"].iter().map(|k| sa(s, k)).find(|v| !v.is_empty()).unwrap_or_default();
        if s.error {
            n.output = format!("{}{}", if n.output.is_empty() { "" } else { "\n" }, s.message);
            n.chips.push("error".into());
        }
        if kind == Kind::Model {
            n.outs = vec![Port { name: "in".into(), value: super::kfmt(n.tokens.total_in()) }, Port { name: "out".into(), value: super::kfmt(n.tokens.output) }];
        }
        let mut chips: Vec<String> = s.attrs.iter().filter(|(k, _)| k.starts_with("modeldive.chip")).map(|(_, v)| text_of(v)).collect();
        chips.sort();
        n.chips.extend(chips);
        n.retries = si(s, "retry.count").max(0) as u32;
        let id = run.add(n);
        ids.insert(s.id.clone(), id);
        let ev = if s.error { "failed" } else { "ok" };
        run.log(s.t1 - start, &sa(s, "gen_ai.request.model"), &s.name, ev, si(s, "retry.count").max(0) as u32);
    }
    // Parents: the closest agent above a node is its agent; wires go parent → child.
    for s in &spans {
        let (Some(&c), Some(&p)) = (ids.get(&s.id), ids.get(&s.parent)) else { continue };
        let payload = clip(&run.nodes[c].input, 2000);
        let t = run.nodes[c].t0;
        let label = run.nodes[c].title.clone();
        run.wire(p, c, &label, &payload, t);
        let mut a = Some(p);
        while let Some(x) = a {
            if run.nodes[x].kind == Kind::Agent {
                run.nodes[c].agent = Some(x);
                break;
            }
            a = spans.iter().find(|q| ids.get(&q.id) == Some(&x)).and_then(|q| ids.get(&q.parent)).copied();
        }
        // Results flow back up.
        let out = clip(&run.nodes[c].output, 2000);
        if !out.is_empty() && matches!(run.nodes[c].kind, Kind::Tool | Kind::Gate | Kind::Verdict) {
            let t1 = run.nodes[c].t1;
            run.wire(c, p, "result", &out, t1);
        }
    }
    run.log.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// LangSmith

pub fn langsmith(list: &[Json], name: &str) -> Result<Run, String> {
    let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let mut items: Vec<&Json> = list.iter().collect();
    let t0 = |r: &Json| iso_seconds(&s(r, "start_time")).unwrap_or(0.0);
    items.sort_by(|a, b| t0(a).partial_cmp(&t0(b)).unwrap_or(std::cmp::Ordering::Equal));
    let start = items.first().map(|r| t0(r)).unwrap_or(0.0);
    let mut run = Run::new("langsmith", &format!("LangSmith · {name}"));
    let mut ids: HashMap<String, usize> = HashMap::new();
    for r in &items {
        let rt = s(r, "run_type");
        let lname = s(r, "name").to_ascii_lowercase();
        let kind = match rt.as_str() {
            "llm" | "embedding" => Kind::Model,
            "tool" | "retriever" => Kind::Tool,
            "prompt" => Kind::Prompt,
            "parser" => Kind::Diff,
            _ if lname.contains("agent") => Kind::Agent,
            _ if lname.contains("gate") || lname.contains("check") => Kind::Gate,
            _ if lname.contains("plan") => Kind::Plan,
            _ if lname.contains("eval") || lname.contains("judge") || lname.contains("review") => Kind::Verdict,
            _ => Kind::Agent,
        };
        let a = t0(r) - start;
        let b = iso_seconds(&s(r, "end_time")).map(|e| e - start).unwrap_or(a);
        let mut n = Node::new(0, kind, &s(r, "name"), a);
        n.t1 = b.max(a);
        let err = s(r, "error");
        n.state = if !err.is_empty() { State::Failed } else if r.get("end_time").is_none_or(Json::is_null) { State::Running } else { State::Done };
        n.model = r.at(&["extra", "metadata", "ls_model_name"]).and_then(Json::as_str).or_else(|| r.at(&["extra", "invocation_params", "model"]).and_then(Json::as_str)).unwrap_or("").to_string();
        n.sub = if n.model.is_empty() { rt.clone() } else { n.model.clone() };
        let gi = |k: &str| r.get(k).and_then(Json::as_i64).unwrap_or(0);
        let ui = |k: &str| r.at(&["outputs", "llm_output", "token_usage", k]).and_then(Json::as_i64).unwrap_or(0);
        let (pi, co) = (gi("prompt_tokens").max(ui("prompt_tokens")), gi("completion_tokens").max(ui("completion_tokens")));
        let cached = r.at(&["extra", "usage_metadata", "input_token_details", "cache_read"]).and_then(Json::as_i64).unwrap_or(0);
        n.tokens = Tokens { input: (pi - cached).max(0), output: co, cache_write: 0, cache_read: cached };
        n.input = r.get("inputs").map(text_of).unwrap_or_default();
        n.output = if err.is_empty() { r.get("outputs").map(text_of).unwrap_or_default() } else { err.clone() };
        if kind == Kind::Model {
            n.outs = vec![Port { name: "in".into(), value: super::kfmt(pi) }, Port { name: "out".into(), value: super::kfmt(co) }];
        }
        for tag in r.get("tags").and_then(Json::as_array).unwrap_or(&[]) {
            if let Some(t) = tag.as_str() {
                n.chips.push(t.to_string());
            }
        }
        let id = run.add(n);
        ids.insert(s(r, "id"), id);
        run.log(b, &run.nodes[id].model.clone(), &s(r, "name"), if err.is_empty() { "ok" } else { &err }, 0);
    }
    for r in &items {
        let (Some(&c), Some(&p)) = (ids.get(&s(r, "id")), ids.get(&s(r, "parent_run_id"))) else { continue };
        let (inp, out, t, t1, title) = (clip(&run.nodes[c].input, 2000), clip(&run.nodes[c].output, 2000), run.nodes[c].t0, run.nodes[c].t1, run.nodes[c].title.clone());
        run.wire(p, c, &title, &inp, t);
        if !out.is_empty() {
            run.wire(c, p, "outputs", &out, t1);
        }
        let mut a = Some(p);
        while let Some(x) = a {
            if run.nodes[x].kind == Kind::Agent {
                run.nodes[c].agent = Some(x);
                break;
            }
            a = items.iter().find(|q| ids.get(&s(q, "id")) == Some(&x)).and_then(|q| ids.get(&s(q, "parent_run_id"))).copied();
        }
    }
    run.log.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// Claude Code / Agent SDK transcripts

/// One line per event: `{"type":"user"|"assistant"|"system", "uuid", "parentUuid", "isSidechain",
/// "timestamp", "message": {"model", "content": [...], "usage": {...}}}`. Assistant messages are
/// model requests; their `tool_use` blocks become tool nodes, answered by `tool_result` blocks in
/// later user lines; a `Task` (or `Agent`) tool call opens a sub-agent whose sidechain lines
/// follow. Gates are recognised from tool calls that run tests or checks.
pub fn claude_code(text: &str, name: &str) -> Result<Run, String> {
    let lines: Vec<Json> = text.lines().filter(|l| !l.trim().is_empty()).filter_map(|l| Json::parse(l).ok()).collect();
    if lines.is_empty() {
        return Err("the transcript is empty".into());
    }
    let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let start = lines.iter().filter_map(|l| iso_seconds(&s(l, "timestamp"))).fold(f64::MAX, f64::min);
    let start = if start == f64::MAX { 0.0 } else { start };
    let mut run = Run::new("claude-code", &format!("Claude Code · {name}"));
    let mut main = Node::new(0, Kind::Agent, "main session", 0.0);
    main.sub = "worker · main session".into();
    main.state = State::Done;
    let main = run.add(main);
    // Sub-agents by the Task call that opened them, in order; sidechain lines attach to the
    // newest open one (or to the one named by `agentId` / `parent_tool_use_id`).
    let mut subagents: Vec<(String, usize)> = Vec::new();
    let mut open_sub: Option<usize> = None;
    let mut tool_nodes: HashMap<String, usize> = HashMap::new();
    let mut last_req: HashMap<usize, usize> = HashMap::new();
    let mut pending_feed: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut user_turn = 0;
    let mut prev_t = 0.0;
    for l in &lines {
        let t = iso_seconds(&s(l, "timestamp")).map(|x| x - start).unwrap_or(prev_t);
        prev_t = t;
        let side = l.get("isSidechain").and_then(Json::as_bool).unwrap_or(false);
        let named = l.get("parent_tool_use_id").and_then(Json::as_str).map(String::from).or_else(|| l.get("agentId").and_then(Json::as_str).map(String::from));
        let agent = if side {
            named.and_then(|n| subagents.iter().find(|s| s.0 == n).map(|s| s.1)).or(open_sub).unwrap_or(main)
        } else {
            main
        };
        let msg = l.get("message").cloned().unwrap_or_default();
        let content: Vec<Json> = match msg.get("content") {
            Some(Json::Array(a)) => a.clone(),
            Some(Json::Str(x)) => vec![modeldive_core::obj! { "type" => "text", "text" => x.clone() }],
            _ => Vec::new(),
        };
        match s(l, "type").as_str() {
            "user" => {
                let mut fed = Vec::new();
                for b in &content {
                    match b.get("type").and_then(Json::as_str) {
                        Some("tool_result") => {
                            let id = s(b, "tool_use_id");
                            let out = match b.get("content") {
                                Some(Json::Array(a)) => a.iter().filter_map(|x| x.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join("\n"),
                                Some(x) => text_of(x),
                                None => String::new(),
                            };
                            let err = b.get("is_error").and_then(Json::as_bool).unwrap_or(false);
                            if let Some(&n) = tool_nodes.get(&id) {
                                let node = &mut run.nodes[n];
                                node.output = out.clone();
                                node.t1 = t.max(node.t0);
                                node.state = if err { State::Failed } else { State::Done };
                                if node.kind == Kind::Gate {
                                    node.chips = vec![if err { "fails".into() } else { "passes".into() }];
                                }
                                node.outs = vec![Port { name: "result".into(), value: clip(out.lines().next().unwrap_or(""), 40) }];
                                let title = node.title.clone();
                                run.log(t, "", &format!("tool {title}"), if err { &out } else { "ok" }, 0);
                                fed.push(n);
                                // A finished sub-agent closes.
                                if let Some(&(_, a)) = subagents.iter().find(|x| x.0 == id) {
                                    run.nodes[a].t1 = t;
                                    run.nodes[a].state = if err { State::Failed } else { State::Done };
                                    run.nodes[a].output = out.clone();
                                    if open_sub == Some(a) {
                                        open_sub = subagents.iter().rev().map(|x| x.1).find(|&x| x != a && run.nodes[x].state == State::Running);
                                    }
                                }
                            }
                        }
                        Some("text") => {
                            let q = s(b, "text");
                            if !side && !q.trim().is_empty() {
                                user_turn += 1;
                                let mut p = Node::new(0, Kind::Prompt, &format!("user turn {user_turn}"), t);
                                p.state = State::Done;
                                p.output = q.clone();
                                p.agent = Some(main);
                                p.outs = vec![Port { name: "tokens≈".into(), value: super::kfmt(super::prompt::estimate_tokens(&q) as i64) }];
                                let id = run.add(p);
                                run.wire(main, id, "user", &q, t);
                                fed.push(id);
                            }
                        }
                        _ => {}
                    }
                }
                pending_feed.entry(agent).or_default().extend(fed);
            }
            "assistant" => {
                let model = s(&msg, "model");
                let u = msg.get("usage").cloned().unwrap_or_default();
                let gi = |k: &str| u.get(k).and_then(Json::as_i64).unwrap_or(0);
                let tokens = Tokens { input: gi("input_tokens"), output: gi("output_tokens"), cache_write: gi("cache_creation_input_tokens"), cache_read: gi("cache_read_input_tokens") };
                // One request can arrive as several lines with the same message id (one per block).
                let mid = s(&msg, "id");
                let same = last_req.get(&agent).copied().filter(|&r| !mid.is_empty() && run.nodes[r].input == mid);
                let req = match same {
                    Some(r) => r,
                    None => {
                        let k = run.nodes.iter().filter(|n| n.kind == Kind::Model && n.agent == Some(agent)).count() + 1;
                        let mut n = Node::new(0, Kind::Model, &format!("{} · {k}", super::short_model(&model)), t);
                        n.model = model.clone();
                        n.sub = if agent == main { "worker · main session".into() } else { "scout · sub-agent".into() };
                        n.agent = Some(agent);
                        n.input = mid.clone();
                        n.tokens = tokens;
                        n.state = State::Done;
                        n.outs = vec![Port { name: "in".into(), value: super::kfmt(tokens.total_in()) }, Port { name: "out".into(), value: super::kfmt(tokens.output) }, Port { name: "cache".into(), value: super::kfmt(tokens.cache_read) }];
                        let id = run.add(n);
                        let feed = pending_feed.remove(&agent).unwrap_or_default();
                        if feed.is_empty() {
                            if let Some(&prev) = last_req.get(&agent) {
                                run.wire(prev, id, "context", "conversation so far", t);
                            } else {
                                run.wire(agent, id, "prompt", "", t);
                            }
                        }
                        for f in feed {
                            let (lab, pay) = (run.nodes[f].title.clone(), clip(&run.nodes[f].output, 2000));
                            run.wire(f, id, &lab, &pay, t);
                        }
                        last_req.insert(agent, id);
                        run.log(t, &model, "request", &format!("{} in · {} out · {} cached", super::kfmt(tokens.total_in()), super::kfmt(tokens.output), super::kfmt(tokens.cache_read)), 0);
                        id
                    }
                };
                // Later lines of the same message carry the final usage.
                if same.is_some() && tokens.total() > 0 {
                    run.nodes[req].tokens = tokens;
                }
                run.nodes[req].t1 = t.max(run.nodes[req].t0);
                for b in &content {
                    match b.get("type").and_then(Json::as_str) {
                        Some("text") => {
                            let x = s(b, "text");
                            let n = &mut run.nodes[req];
                            if !n.output.is_empty() {
                                n.output.push('\n');
                            }
                            n.output.push_str(&x);
                        }
                        Some("thinking") => {
                            let n = &mut run.nodes[req];
                            n.chips.push("thinking".into());
                        }
                        Some("tool_use") => {
                            let tname = s(b, "name");
                            let args = b.get("input").map(Json::to_pretty).unwrap_or_default();
                            let tid = s(b, "id");
                            let cmd = b.at(&["input", "command"]).and_then(Json::as_str).unwrap_or("").to_ascii_lowercase();
                            let kind = match tname.as_str() {
                                "Task" | "Agent" => Kind::Agent,
                                "TodoWrite" | "ExitPlanMode" => Kind::Plan,
                                "Edit" | "MultiEdit" | "Write" | "NotebookEdit" => Kind::Diff,
                                "Bash" if cmd.contains("test") || cmd.contains("clippy") || cmd.contains("check") || cmd.contains("lint") => Kind::Gate,
                                _ => Kind::Tool,
                            };
                            let title = match kind {
                                Kind::Agent => b.at(&["input", "subagent_type"]).and_then(Json::as_str).map(|x| format!("sub-agent · {x}")).unwrap_or_else(|| "sub-agent".into()),
                                Kind::Gate => "gate · checks".to_string(),
                                _ => tname.clone(),
                            };
                            let mut n = Node::new(0, kind, &title, t);
                            n.input = args.clone();
                            n.agent = Some(agent);
                            n.ins = vec![Port { name: "input".into(), value: clip(b.at(&["input", "description"]).and_then(Json::as_str).unwrap_or(&tname), 40) }];
                            if kind == Kind::Agent {
                                n.sub = "scout · sub-agent".into();
                                n.chips = vec!["dispatched".into()];
                            }
                            if kind == Kind::Gate {
                                n.chips = vec!["passes?".into()];
                            }
                            if kind == Kind::Diff {
                                let file = b.at(&["input", "file_path"]).and_then(Json::as_str).unwrap_or("");
                                n.outs = vec![Port { name: "file".into(), value: clip(file.rsplit('/').next().unwrap_or(file), 28) }];
                            }
                            let id = run.add(n);
                            run.wire(req, id, &tname, &args, t);
                            tool_nodes.insert(tid.clone(), id);
                            if kind == Kind::Agent {
                                subagents.push((tid, id));
                                open_sub = Some(id);
                            }
                            run.log(t, &model, &format!("call {tname}"), "", 0);
                        }
                        _ => {}
                    }
                }
                if let Some(sr) = msg.get("stop_reason").and_then(Json::as_str) {
                    if !run.nodes[req].chips.iter().any(|c| c == sr) {
                        run.nodes[req].chips.push(sr.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    // Sub-agent requests are wired from their Task node.
    for &(_, a) in &subagents {
        if let Some(first) = run.nodes.iter().position(|n| n.kind == Kind::Model && n.agent == Some(a)) {
            if !run.edges.iter().any(|e| e.from == a && e.to == first) {
                let (t, inp) = (run.nodes[first].t0, run.nodes[a].input.clone());
                run.wire(a, first, "prompt", &inp, t);
            }
        }
        if let Some(last) = run.nodes.iter().rposition(|n| n.kind == Kind::Model && n.agent == Some(a)) {
            let (t, out) = (run.nodes[a].t1, run.nodes[last].output.clone());
            run.wire(last, a, "report", &out, t);
        }
    }
    let end = run.nodes.iter().map(|n| n.t1).fold(0.0, f64::max);
    run.nodes[main].t1 = end;
    run.duration = end;
    // The last main request's text is the verdict.
    if let Some(last) = run.nodes.iter().rposition(|n| n.kind == Kind::Model && n.agent == Some(main)) {
        let mut v = Node::new(0, Kind::Verdict, "final answer", run.nodes[last].t1);
        v.state = State::Done;
        v.input = run.nodes[last].output.clone();
        v.chips = vec!["done?".into()];
        let vid = run.add(v);
        let (t, out) = (run.nodes[last].t1, run.nodes[last].output.clone());
        run.wire(last, vid, "answer", &out, t);
    }
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_times() {
        assert_eq!(iso_seconds("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(iso_seconds("2000-03-01T00:00:00Z"), Some(951_868_800.0));
        let a = iso_seconds("2026-11-20T10:00:01.250Z").unwrap();
        let b = iso_seconds("2026-11-20T12:00:01.250+02:00").unwrap();
        assert!((a - b).abs() < 1e-6);
        assert!((a.fract() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn fixtures_import() {
        let o = any(include_str!("../../assets/agentlab/otel_trace.json"), "otel").unwrap();
        assert_eq!(o.source, "otel");
        assert!(o.nodes.iter().any(|n| n.kind == Kind::Model && n.tokens.input > 0));
        assert!(o.nodes.iter().any(|n| n.kind == Kind::Tool));
        assert!(o.nodes.iter().any(|n| n.state == State::Failed));
        assert!(o.edges.len() >= o.nodes.len() - 1);
        let l = any(include_str!("../../assets/agentlab/langsmith_runs.json"), "ls").unwrap();
        assert_eq!(l.source, "langsmith");
        assert!(l.nodes.iter().any(|n| n.kind == Kind::Model && n.model == "gpt-4o-mini"));
        assert!(l.nodes.iter().any(|n| n.kind == Kind::Tool));
        let c = any(include_str!("../../assets/agentlab/claude_code.jsonl"), "cc").unwrap();
        assert_eq!(c.source, "claude-code");
        let models = c.models(f64::MAX);
        assert!(models.len() >= 2, "{models:?}");
        assert!(c.nodes.iter().any(|n| n.kind == Kind::Agent && n.title.starts_with("sub-agent")));
        assert!(c.nodes.iter().any(|n| n.kind == Kind::Gate));
        assert!(c.nodes.iter().any(|n| n.kind == Kind::Diff));
        assert!(c.nodes.iter().any(|n| n.kind == Kind::Plan));
        assert!(c.nodes.iter().filter(|n| n.kind == Kind::Model).all(|n| n.tokens.total() > 0));
        // Sub-agent requests hang off their Task node.
        let sub = c.nodes.iter().find(|n| n.kind == Kind::Agent && n.title.starts_with("sub-agent")).unwrap().id;
        assert!(c.nodes.iter().any(|n| n.kind == Kind::Model && n.agent == Some(sub)));
        assert!(c.edges.iter().any(|e| e.from == sub));
        assert!(any("{\"x\":1}", "bad").is_err());
    }
}
