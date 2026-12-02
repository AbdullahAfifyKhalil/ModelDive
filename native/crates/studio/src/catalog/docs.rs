//! The capability reference in Markdown (`modeldive capabilities --markdown`, written to
//! `native/docs/api.md` below the hand-written guide).

use modeldive_core::Json;

use super::Capability;

fn ty(schema: &Json) -> String {
    match schema.get("type").and_then(Json::as_str) {
        Some("array") => "list of strings".into(),
        Some(t) => {
            let mut s = t.to_string();
            if schema.get("format").and_then(Json::as_str) == Some("path") {
                s = "path".into();
            }
            if let Some(e) = schema.get("enum").and_then(Json::as_array) {
                s = format!("one of {}", e.iter().filter_map(Json::as_str).map(|v| format!("`{v}`")).collect::<Vec<_>>().join(", "));
            }
            if let (Some(a), Some(b)) = (schema.get("minimum").and_then(Json::as_f64), schema.get("maximum").and_then(Json::as_f64)) {
                s.push_str(&format!(" ({a}–{b})"));
            }
            s
        }
        None => "JSON".into(),
    }
}

pub fn markdown(caps: &[Capability]) -> String {
    let mut out = String::from("## Capability reference\n\nGenerated from the catalog (`modeldive capabilities --markdown`). Each capability is `POST /v1/call/<name>` over HTTP, the MCP tool `<name with _ for .>`, and `modeldive call <name>`.\n\n");
    let mut group = "";
    for c in caps {
        let g = c.name.split('.').next().unwrap_or("");
        if g != group {
            group = g;
            out.push_str(&format!("### {g}\n\n"));
        }
        let mut flags = Vec::new();
        if c.long {
            flags.push("long-running (a job with progress)");
        }
        if c.read_only {
            flags.push("read-only");
        }
        if c.writes {
            flags.push("writes a file");
        }
        if c.open_world {
            flags.push("uses the network");
        }
        if !c.needs_model {
            flags.push("works with no model open");
        }
        out.push_str(&format!("#### `{}` — {}\n\n{}\n\n", c.name, c.title, c.description));
        if !flags.is_empty() || !c.kinds.is_empty() {
            let kinds = if c.kinds.is_empty() { String::new() } else { format!(" For: {}.", c.kinds.join(", ")) };
            out.push_str(&format!("*{}*{kinds}\n\n", flags.join(", ")));
        }
        if !c.params.is_empty() {
            out.push_str("| argument | type | required | description |\n|---|---|---|---|\n");
            for p in &c.params {
                out.push_str(&format!("| `{}` | {} | {} | {} |\n", p.name, ty(&p.schema()), if p.required { "yes" } else { "" }, p.description.replace('|', "\\|")));
            }
            out.push('\n');
        }
    }
    out
}
