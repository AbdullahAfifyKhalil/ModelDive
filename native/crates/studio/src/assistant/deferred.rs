//! Deferred tool loading for hosted providers (and the MCP server's short listing).
//!
//! The catalog has hundreds of capabilities (~94k tokens as tool definitions). Sending them all
//! on every request made each new chat a large cache write, and the list grew with every view.
//! Instead a hosted provider gets a small core:
//!
//! 1. stable tools: `app.info`, `model.*`, `views.*`, `workspace.get`, `jobs.list|get`, plus
//!    `tools_search` (find capabilities by words and/or view; returns their schemas) and
//!    `tools_call` (run any capability by name with arguments) — the same on every request, so
//!    they form a cacheable prefix (a cache breakpoint sits on the last of them);
//! 2. the current view's own actions, after that breakpoint (a second breakpoint on the last).
//!
//! Anything else is found with `tools_search` and run with `tools_call` in the next round; the
//! tool list never changes inside a conversation's turn, so the cached prefix stays valid. A
//! `tools_call` is unwrapped (`inner`) before confirmations, steps and the catalog see it, so the
//! user's yes, scopes and the catalog's argument checks are exactly those of a direct call.
//!
//! Provider-neutral on purpose: it works the same with Anthropic, OpenAI-compatible servers and
//! the MCP server. (Anthropic's own server-side tool search with `defer_loading` would still send
//! every definition on every request and does not exist for the other providers.)

use super::{tool_specs, Call};
use crate::catalog::{slug, tool_name, Capability};
use modeldive_core::{obj, Json};

/// The search tool's name, as the model sees it.
pub const SEARCH: &str = "tools_search";
/// The generic call tool's name.
pub const CALL: &str = "tools_call";

/// Capabilities outside views that are always sent: what is open, which views exist, opening
/// them, and following jobs.
const CORE: [&str; 17] = ["models.ready", "models.use", "learn.why", "app.info", "model.open", "model.close", "model.current", "model.config", "model.family", "model.hardware", "views.list", "views.current", "views.explain", "views.context", "views.open", "workspace.get", "jobs.get"];

/// Is this capability part of the stable core?
pub fn is_core(c: &Capability) -> bool {
    c.view.is_none() && CORE.contains(&c.name.as_str())
}

/// Is it one of the given view's own actions (`view` is a view's display name or slug)?
pub fn in_view(c: &Capability, view: &str) -> bool {
    let v = slug(view);
    c.view.is_some_and(|(n, _)| slug(n) == v)
}

/// The search and call tools in the neutral form (`name`, `description`, `parameters`).
pub fn meta_tools() -> Vec<Json> {
    vec![
        obj! {
            "name" => SEARCH,
            "description" => "Find app capabilities that are not in your tool list (views' actions such as convert, architecture map, attention, benchmarks; runner, hub, tokenizer, results, settings…). Give words and/or a view name; returns matching tools with their input schemas. Then run one with tools_call.",
            "parameters" => obj! {
                "type" => "object",
                "properties" => obj! {
                    "query" => obj! { "type" => "string", "description" => "Words to match against tool names, titles and descriptions (e.g. \"quantise plan\")." },
                    "view" => obj! { "type" => "string", "description" => "Only this view's actions (e.g. \"Convert\", \"Architecture map\"). With no query, lists all of them." },
                    "limit" => obj! { "type" => "integer", "minimum" => 1, "maximum" => 25, "description" => "Most tools to return (default 8)." },
                },
                "additionalProperties" => false,
            },
        },
        obj! {
            "name" => CALL,
            "description" => "Run any app capability by name (as tools_search lists it, e.g. view_convert_plan) with its arguments. Same checks and confirmations as calling it directly.",
            "parameters" => obj! {
                "type" => "object",
                "properties" => obj! {
                    "name" => obj! { "type" => "string", "description" => "Tool name from tools_search." },
                    "arguments" => obj! { "type" => "object", "description" => "Arguments matching that tool's input schema." },
                },
                "required" => Json::Array(vec![Json::from("name")]),
                "additionalProperties" => false,
            },
        },
    ]
}

/// The tools a hosted provider gets for this view: stable core + search + call (the last of
/// these marked `"cache": true`), then the view's own actions. Neutral form.
pub fn specs(caps: &[Capability], view: &str) -> Json {
    let core: Vec<Capability> = caps.iter().filter(|c| is_core(c)).cloned().collect();
    let here: Vec<Capability> = caps.iter().filter(|c| in_view(c, view)).cloned().collect();
    let mut out: Vec<Json> = tool_specs(&core).as_array().map(|a| a.to_vec()).unwrap_or_default();
    out.extend(meta_tools());
    if let Some(Json::Object(last)) = out.last_mut() {
        last.push(("cache".to_string(), Json::Bool(true)));
    }
    if let Some(a) = tool_specs(&here).as_array() {
        out.extend(a.iter().cloned());
    }
    Json::Array(out)
}

/// The call the app should run: a `tools_call` unwrapped to the capability it names (by its
/// tool name, dots accepted), anything else unchanged.
pub fn inner(c: &Call) -> Call {
    if c.name != CALL {
        return c.clone();
    }
    let name = c.args.get("name").and_then(Json::as_str).map(tool_name).unwrap_or_default();
    let args = match c.args.get("arguments") {
        None | Some(Json::Null) => Json::object(),
        Some(Json::Str(s)) => Json::parse(s).unwrap_or_else(|_| Json::object()),
        Some(a) => a.clone(),
    };
    Call { id: c.id.clone(), name, args }
}

fn words(s: &str) -> Vec<String> {
    s.split(|ch: char| !ch.is_alphanumeric()).filter(|w| w.len() > 1).map(|w| w.to_lowercase()).collect()
}

/// Score of a capability for these query words (0: no word matched).
fn score(c: &Capability, q: &[String]) -> u32 {
    let name = c.name.to_lowercase();
    // The exact name (dots or underscores) wins.
    if words(&name) == q {
        return 1000;
    }
    let title = c.title.to_lowercase();
    let desc = c.description.to_lowercase();
    let view = c.view.map(|v| v.0.to_lowercase()).unwrap_or_default();
    let mut s = 0;
    for w in q {
        // Light stemming: "quantise"/"quantize"/"quantisation" share a stem.
        let stem: String = w.chars().take(6).collect::<String>().replace('s', "z");
        let has = |t: &str| t.contains(w.as_str()) || (stem.len() >= 4 && t.replace('s', "z").contains(&stem));
        let mut ws = 0;
        if has(&name) {
            ws += 6;
        }
        if has(&view) {
            ws += 4;
        }
        if has(&title) {
            ws += 3;
        }
        if has(&desc) {
            ws += 1;
        }
        s += ws;
    }
    s
}

/// `tools_search`: matching capabilities with schemas. `extra` describes each hit further (the
/// assistant marks the ones that will ask the user first).
pub fn search(caps: &[Capability], args: &Json, extra: &dyn Fn(&Capability) -> Option<(&'static str, Json)>) -> Json {
    let raw = args.get("query").and_then(Json::as_str).unwrap_or("").trim();
    // The exact name (dots or underscores) comes first.
    let exact = tool_name(&raw.to_lowercase());
    let q = words(raw);
    let view = args.get("view").and_then(Json::as_str).unwrap_or("").trim();
    let limit = args.get("limit").and_then(Json::as_i64).unwrap_or(8).clamp(1, 25) as usize;
    let mut hits: Vec<(u32, &Capability)> = caps
        .iter()
        .filter(|c| view.is_empty() || in_view(c, view))
        .map(|c| (if c.tool_name() == exact { 10_000 } else if q.is_empty() { u32::from(raw.is_empty()) } else { score(c, &q) }, c))
        .filter(|(s, _)| *s > 0)
        .collect();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.name.cmp(&b.1.name)));
    let total = hits.len();
    let tools: Vec<Json> = hits
        .iter()
        .take(limit)
        .map(|(_, c)| {
            let mut t = obj! { "name" => c.tool_name(), "description" => c.description.chars().take(1000).collect::<String>(), "input_schema" => c.input_schema() };
            if let Some((k, v)) = extra(c) {
                t.insert(k, v);
            }
            t
        })
        .collect();
    let mut out = obj! { "tools" => Json::Array(tools), "total" => total as i64 };
    if total == 0 {
        let mut views: Vec<&str> = caps.iter().filter_map(|c| c.view.map(|v| v.0)).collect();
        views.dedup();
        out.insert("hint", format!("Nothing matched. Try other words, or a view: {}.", views.join(", ")));
    } else {
        out.insert("hint", format!("Run one with {CALL} {{\"name\": …, \"arguments\": {{…}}}}{}.", if total > limit { format!("; {} more match (raise limit or add words)", total - limit) } else { String::new() }));
    }
    out
}

/// Rough token count of a tool list's JSON for budgeting: ≈ 2.2 bytes per token (Anthropic's
/// `count_tokens` on the catalog's tools, Sonnet 5.5, 2026-11-25, gave 2.2–2.5), rounded up so
/// the budget errs on the safe side.
pub fn approx_tokens(json: &str) -> usize {
    json.len() * 10 / 22
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps() -> (crate::catalog::headless::Headless, Vec<Capability>) {
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", std::time::Duration::from_secs(60), &mut |_, _| true).expect("open");
        let meta = h.handle.meta();
        let caps = meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect();
        (h, caps)
    }

    /// The always-sent core stays small for every view: fails when it passes the budget.
    #[test]
    fn core_stays_within_budget() {
        let (_h, caps) = caps();
        let all = approx_tokens(&tool_specs(&caps).to_compact());
        let mut views: Vec<&str> = caps.iter().filter_map(|c| c.view.map(|v| v.0)).collect();
        views.sort();
        views.dedup();
        let stable = approx_tokens(&specs(&caps, "no such view").to_compact());
        assert!(stable <= 3_500, "stable core is ≈{stable} tokens (budget 3,500)");
        // The minimum cacheable prefix on Sonnet is 1,024 tokens (2,048 on some models): the
        // stable part should be worth a breakpoint.
        assert!(stable >= 1_100, "stable core ≈{stable} tokens");
        let mut worst = ("", 0);
        for v in &views {
            let n = approx_tokens(&specs(&caps, v).to_compact());
            if n > worst.1 {
                worst = (v, n);
            }
        }
        assert!(worst.1 <= 12_000, "core with the {} view's actions is ≈{} tokens (budget 12,000)", worst.0, worst.1);
        assert!(all > worst.1 * 5, "the full list (≈{all}) should be far larger than the core (≈{})", worst.1);
        // Every capability stays reachable through search.
        for c in &caps {
            let r = search(&caps, &obj! { "query" => c.name.clone(), "limit" => 1 }, &|_| None);
            let first = r.at(&["tools"]).and_then(Json::as_array).and_then(|t| t.first()).and_then(|t| t.get("name")).and_then(Json::as_str).map(String::from);
            assert_eq!(first, Some(c.tool_name()), "{} is not the first hit for its own name", c.name);
            if let Some((v, _)) = c.view {
                let r = search(&caps, &obj! { "view" => v, "limit" => 25 }, &|_| None);
                assert!(r.get("tools").and_then(Json::as_array).is_some_and(|t| t.iter().any(|t| t.get("name").and_then(Json::as_str) == Some(c.tool_name().as_str()))) || r.get("total").and_then(Json::as_i64).unwrap_or(0) > 25, "{} not listed under its view", c.name);
            }
        }
    }

    #[test]
    fn search_finds_by_words_and_view() {
        let (_h, caps) = caps();
        let r = search(&caps, &obj! { "query" => "quantise plan" }, &|_| None);
        let names: Vec<&str> = r.get("tools").and_then(Json::as_array).unwrap().iter().filter_map(|t| t.get("name").and_then(Json::as_str)).collect();
        assert!(names.contains(&"view_convert_plan"), "{names:?}");
        let r = search(&caps, &obj! { "view" => "Architecture map" }, &|_| None);
        let t = r.get("tools").and_then(Json::as_array).unwrap();
        assert!(!t.is_empty() && t.iter().all(|t| t.get("name").and_then(Json::as_str).unwrap().starts_with("view_architecture_map_")));
        assert!(t[0].get("input_schema").is_some());
        let r = search(&caps, &obj! { "query" => "zzqx" }, &|_| None);
        assert_eq!(r.get("total").and_then(Json::as_i64), Some(0));
    }

    #[test]
    fn calls_unwrap_to_the_capability() {
        let c = Call { id: "1".into(), name: CALL.into(), args: obj! { "name" => "view.convert.plan", "arguments" => obj! { "preset" => "Q4_K_M" } } };
        let i = inner(&c);
        assert_eq!(i.name, "view_convert_plan");
        assert_eq!(i.args.get("preset").and_then(Json::as_str), Some("Q4_K_M"));
        assert_eq!(i.id, "1");
        let d = Call { id: "2".into(), name: "views_open".into(), args: Json::object() };
        assert_eq!(inner(&d).name, "views_open");
    }
}

/// A real hosted run (costs money): `MODELDIVE_LIVE_KEY_FILE=… MODELDIVE_LIVE_MODE=deferred|full
/// cargo test … deferred::live -- --ignored --nocapture`. Starts on Overview with nothing open;
/// the task needs tools outside the core (open a model, the Convert plan, the Architecture map).
#[cfg(test)]
mod live {
    use super::super::*;
    use super::{inner, specs, CALL};

    #[test]
    #[ignore = "a paid hosted run: needs MODELDIVE_LIVE_KEY_FILE=path"]
    fn real_multi_step_task() {
        let path = std::env::var("MODELDIVE_LIVE_KEY_FILE").expect("MODELDIVE_LIVE_KEY_FILE=path");
        let key = std::fs::read_to_string(path).expect("key").trim().to_string();
        let full = std::env::var("MODELDIVE_LIVE_MODE").is_ok_and(|m| m == "full");
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let snap = || {
            let meta = h.handle.meta();
            let tools: Vec<crate::catalog::Capability> = meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect();
            Snapshot { model: None, engine: None, source: None, view: "Overview".into(), views: Vec::new(), screen: String::new(), handle: Some(h.handle.clone()), tools }
        };
        let first = snap();
        // "full": the old behaviour, every capability that applies to the model (taken from a
        // second app with the model open, since this one starts with nothing open).
        let tools = if full {
            let h2 = crate::catalog::headless::spawn(None, false).expect("owner");
            let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
            h2.handle.call_wait("model.open", obj! { "path" => model }, "test", std::time::Duration::from_secs(60), &mut |_, _| true).expect("open");
            let meta = h2.handle.meta();
            tool_specs(&meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect::<Vec<_>>())
        } else {
            specs(&first.tools, "Overview")
        };
        let system = system_prompt(&first, &Settings::default());
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        let q = format!("Open the model at {model}. Then run the Convert view's quantisation plan for it (Q4_K_M preset, do not write any file) and tell me the planned output size. Then read the Architecture map and tell me how many tensors the file has and the byte offset of the first tensor's data. Be brief.");
        let p = Provider { name: "Anthropic".into(), kind: ApiKind::Anthropic, base_url: "https://api.anthropic.com/v1".into(), model: "claude-sonnet-5-5".into(), needs_key: true };
        let usage = std::sync::Mutex::new(Usage::default());
        let done = std::sync::Mutex::new(None);
        let names = std::sync::Mutex::new(Vec::<String>::new());
        let send = |e: Event| {
            match e {
                Event::Calls(calls, reply) => {
                    let s = snap();
                    let out = calls
                        .iter()
                        .map(|c| {
                            let i = inner(c);
                            let refused = s.tools.iter().find(|t| t.tool_name() == i.name).is_some_and(needs_yes);
                            names.lock().unwrap().push(format!("{}{}", c.name, if c.name == CALL { format!("→{}", i.name) } else { String::new() }));
                            (c.id.clone(), if refused { "error: the user declined this action in the app; do not retry it unless they ask.".to_string() } else { run_tool(c, &s) })
                        })
                        .collect();
                    let _ = reply.send(out);
                }
                Event::Usage(u, _) => usage.lock().unwrap().add(&u),
                Event::Done(t) => *done.lock().unwrap() = Some(t),
                _ => {}
            }
            true
        };
        let r = run_remote(&p, &key, &system, &tools, vec![Turn::user(q)], &send, &crate::jobs::Progress::default());
        let u = *usage.lock().unwrap();
        eprintln!("MODE {} tools={} bytes={}", if full { "full" } else { "deferred" }, tools.as_array().map_or(0, |a| a.len()), tools.to_compact().len());
        eprintln!("CALLS {:?}", names.lock().unwrap());
        eprintln!("USAGE requests={} in={} out={} cache_write={} cache_read={} cost={:?}", u.requests, u.input, u.output, u.cache_write, u.cache_read, u.cost("claude-sonnet-5-5"));
        if let Some(Turn::Assistant { text, .. }) = done.lock().unwrap().as_ref().and_then(|t| t.last()) {
            eprintln!("ANSWER {text}");
        }
        r.expect("run");
    }
}

#[cfg(test)]
mod measure {
    use crate::assistant::tool_specs;
    use modeldive_core::Json;

    /// `MD_DUMP=dir cargo test … deferred::measure -- --ignored --nocapture`: sizes by group and
    /// the full list / core lists as Anthropic tool JSON (for `count_tokens`).
    #[test]
    #[ignore = "a report, not a check: needs MD_DUMP=folder"]
    fn print_sizes() {
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", modeldive_core::obj! { "path" => model }, "test", std::time::Duration::from_secs(60), &mut |_, _| true).expect("open");
        let meta = h.handle.meta();
        let caps: Vec<crate::catalog::Capability> = meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect();
        let all = tool_specs(&caps).to_compact();
        eprintln!("ALL count={} bytes={}", caps.len(), all.len());
        let mut groups: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
        for c in &caps {
            let g = match c.view {
                Some((v, _)) => format!("view:{v}"),
                None => c.name.split('.').next().unwrap_or("").to_string(),
            };
            let b = tool_specs(std::slice::from_ref(c)).to_compact().len();
            let e = groups.entry(g).or_default();
            e.0 += 1;
            e.1 += b;
        }
        for (g, (n, b)) in &groups {
            let core = super::specs(&caps, g.trim_start_matches("view:"));
            eprintln!("GROUP {g} n={n} bytes={b} core_count={} core_bytes={}", core.as_array().map_or(0, |a| a.len()), core.to_compact().len());
        }
        let dir = std::env::var("MD_DUMP").expect("MD_DUMP=folder");
        let anthropic = |list: &Json| Json::Array(list.as_array().unwrap_or(&[]).iter().map(|t| modeldive_core::obj! { "name" => t.get("name").cloned().unwrap_or_default(), "description" => t.get("description").cloned().unwrap_or_default(), "input_schema" => t.get("parameters").cloned().unwrap_or_default() }).collect()).to_compact();
        let _ = std::fs::write(format!("{dir}/all.json"), anthropic(&tool_specs(&caps)));
        for v in ["", "Convert", "Architecture map", "Overview"] {
            let _ = std::fs::write(format!("{dir}/core_{}.json", crate::catalog::slug(if v.is_empty() { "none" } else { v })), anthropic(&super::specs(&caps, v)));
        }
    }
}
