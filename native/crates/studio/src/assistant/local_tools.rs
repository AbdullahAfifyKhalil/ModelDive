//! Tool calling for the open model: the tools are written into the system prompt the way
//! Qwen-style chat templates (Hermes format) expect, the model answers with
//! `<tool_call>{"name": …, "arguments": {…}}</tool_call>` blocks, and those are parsed back into
//! catalog calls. Tool results go back as `<tool_response>` blocks in a user turn, as the
//! templates render a `tool` message.

use modeldive_core::Json;

use super::Call;

/// How many tools a small local model is shown (the whole catalog would fill its context).
pub const MAX_TOOLS: usize = 14;

/// The tools worth offering a small model: the view on screen's actions, navigation, and the
/// app's read-only basics; each description cut short.
pub fn pick(tools: &Json, view_slug: &str) -> Vec<Json> {
    let all = tools.as_array().unwrap_or(&[]);
    let name = |t: &Json| t.get("name").and_then(Json::as_str).unwrap_or("").to_string();
    let rank = |n: &str| -> u8 {
        if n == "views_open" {
            0
        } else if n.starts_with(&format!("view_{view_slug}_")) {
            1
        } else if matches!(n, "model_current" | "model_config" | "model_hardware" | "views_list" | "views_context" | "app_info") {
            2
        } else {
            9
        }
    };
    let mut picked: Vec<&Json> = all.iter().filter(|t| rank(&name(t)) < 9).collect();
    picked.sort_by_key(|t| rank(&name(t)));
    picked.truncate(MAX_TOOLS);
    picked
        .into_iter()
        .map(|t| {
            let mut t = t.clone();
            let d: String = t.get("description").and_then(Json::as_str).unwrap_or("").chars().take(160).collect();
            t.insert("description", d);
            t
        })
        .collect()
}

/// The "# Tools" section Qwen2.5's template adds to the system message.
pub fn system_block(tools: &[Json]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for t in tools {
        let f = modeldive_core::obj! { "type" => "function", "function" => t.clone() };
        s.push('\n');
        s.push_str(&f.to_compact());
    }
    s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\nTo show the user a view, call views_open with {\"view\": \"<view name>\"}.");
    s
}

/// Split a reply into its text and the tool calls in it. A block that is not valid JSON stays in
/// the text (the user sees what the model wrote). `round` makes the call ids unique.
pub fn parse(reply: &str, round: usize) -> (String, Vec<Call>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut rest = reply;
    while let Some(start) = rest.find("<tool_call>") {
        text.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let (body, next) = match after.find("</tool_call>") {
            Some(end) => (&after[..end], &after[end + "</tool_call>".len()..]),
            None => (after, ""),
        };
        match Json::parse(body.trim()) {
            Ok(j) if j.get("name").and_then(Json::as_str).is_some() => {
                let name = j.get("name").and_then(Json::as_str).unwrap_or("").to_string();
                let args = match j.get("arguments") {
                    Some(Json::Str(s)) => Json::parse(s).unwrap_or_else(|_| Json::object()),
                    Some(a) => a.clone(),
                    None => Json::object(),
                };
                calls.push(Call { id: format!("local_{round}_{}", calls.len()), name, args });
            }
            _ => {
                text.push_str("<tool_call>");
                text.push_str(body);
            }
        }
        rest = next;
    }
    text.push_str(rest);
    (text.trim().to_string(), calls)
}

/// How a call is written back into the assistant's turn (so the next round sees it).
pub fn render_call(c: &Call) -> String {
    let j = modeldive_core::obj! { "name" => c.name.clone(), "arguments" => c.args.clone() };
    format!("<tool_call>\n{}\n</tool_call>", j.to_compact())
}

/// Tool results as the user turn the template makes of `tool` messages.
pub fn render_results(results: &[String]) -> String {
    results.iter().map(|r| format!("<tool_response>\n{r}\n</tool_response>")).collect::<Vec<_>>().join("\n")
}

/// Can the open model hold a conversation? A language model with a chat template (in its
/// tokenizer config, a template file, or GGUF metadata), or an RWKV World model (its
/// `User:`/`Assistant:` convention).
pub fn chat_capable(path: &std::path::Path) -> bool {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(|p| p.to_path_buf()).unwrap_or_default() };
    if path.extension().is_some_and(|e| e == "gguf" || e == "pth") {
        return true;
    }
    if dir.join("chat_template.jinja").exists() || dir.join("chat_template.json").exists() {
        return true;
    }
    std::fs::read_to_string(dir.join("tokenizer_config.json")).is_ok_and(|s| s.contains("\"chat_template\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_tool_calls() {
        let reply = "Let me open it.\n<tool_call>\n{\"name\": \"views_open\", \"arguments\": {\"view\": \"Attention\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"app_info\", \"arguments\": \"{}\"}\n</tool_call>";
        let (text, calls) = parse(reply, 2);
        assert_eq!(text, "Let me open it.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "views_open");
        assert_eq!(calls[0].args.get("view").and_then(Json::as_str), Some("Attention"));
        assert_eq!(calls[0].id, "local_2_0");
        assert_eq!(calls[1].name, "app_info");
        assert!(calls[1].args.as_object().is_some());
    }

    #[test]
    fn broken_blocks_stay_text() {
        let (text, calls) = parse("x <tool_call>{not json</tool_call> y", 0);
        assert!(calls.is_empty());
        assert!(text.contains("{not json"));
        let (_, calls) = parse("<tool_call>{\"name\":\"views_open\",\"arguments\":{\"view\":\"Heads\"}}", 0);
        assert_eq!(calls.len(), 1, "an unclosed last block still counts");
    }

    #[test]
    fn prompt_block_lists_tools() {
        let tools = Json::Array(vec![modeldive_core::obj! { "name" => "views_open", "description" => "Open a view", "parameters" => Json::object() }, modeldive_core::obj! { "name" => "hub_search", "description" => "x", "parameters" => Json::object() }]);
        let p = pick(&tools, "overview");
        assert_eq!(p.len(), 1);
        let b = system_block(&p);
        assert!(b.contains("<tools>") && b.contains("\"views_open\"") && b.contains("<tool_call>"));
        let c = Call { id: "a".into(), name: "views_open".into(), args: modeldive_core::obj! { "view" => "Heads" } };
        assert!(render_call(&c).starts_with("<tool_call>\n{"));
        assert_eq!(render_results(&["ok".into()]), "<tool_response>\nok\n</tool_response>");
    }
}
