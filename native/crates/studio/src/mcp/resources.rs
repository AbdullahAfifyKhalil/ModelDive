//! MCP resources: the open model (overview, config, family, tensors), the Workspace, results,
//! jobs, and for every view its context (text) and a snapshot (PNG). Each read is a catalog call.

use std::time::Duration;

use modeldive_core::{obj, Json};

use crate::catalog::clients::Caller;
use crate::catalog::confirm::Gate;
use crate::catalog::owner::Handle;
use crate::catalog::{slug, CallError, Value};

const FIXED: [(&str, &str, &str, &str, bool); 7] = [
    ("modeldive://model/overview", "model-overview", "The open model: name, path, kind and summary (architecture, sizes, format, quantisation).", "model.current", true),
    ("modeldive://model/config", "model-config", "The open model's configuration and format metadata.", "model.config", true),
    ("modeldive://model/family", "model-family", "The model family the open model belongs to, with evidence.", "model.family", true),
    ("modeldive://model/tensors", "model-tensors", "Every weight tensor: name, shape, type, element count.", "tensors.list", true),
    ("modeldive://workspace", "workspace", "The shared selection (layer, head, token, tensor, prompt, file…).", "workspace.get", false),
    ("modeldive://results", "results", "Stored runs (benchmarks, generations…), newest first.", "results.list", false),
    ("modeldive://jobs", "jobs", "Background jobs and API tasks with progress.", "jobs.list", false),
];

pub fn list(h: &Handle) -> Json {
    let meta = h.meta();
    let open = meta.kind.is_some();
    let mut out: Vec<Json> = FIXED.iter().filter(|f| open || !f.4).map(|(uri, name, desc, _, _)| obj! { "uri" => *uri, "name" => *name, "description" => *desc, "mimeType" => "application/json" }).collect();
    for v in &meta.views_here {
        out.push(obj! { "uri" => format!("modeldive://view/{}/context", slug(v)), "name" => format!("{v} context"), "title" => format!("{v}: what it shows"), "description" => format!("What the {v} view is showing, in words and numbers."), "mimeType" => "text/plain" });
        out.push(obj! { "uri" => format!("modeldive://snapshot/{}.png", slug(v)), "name" => format!("{v} snapshot"), "title" => format!("{v}: picture"), "description" => format!("A picture of the {v} view (1280×800)."), "mimeType" => "image/png" });
    }
    Json::Array(out)
}

pub fn templates() -> Json {
    Json::Array(vec![
        obj! { "uriTemplate" => "modeldive://view/{view}/context", "name" => "view-context", "description" => "What a view shows, in words (view as in its capability names: logit_lens, attention…).", "mimeType" => "text/plain" },
        obj! { "uriTemplate" => "modeldive://snapshot/{view}.png", "name" => "view-snapshot", "description" => "A picture of a view (PNG).", "mimeType" => "image/png" },
        obj! { "uriTemplate" => "modeldive://tensor/{name}", "name" => "tensor", "description" => "Statistics of one weight tensor.", "mimeType" => "application/json" },
        obj! { "uriTemplate" => "modeldive://results/{id}", "name" => "result", "description" => "One stored run.", "mimeType" => "application/json" },
    ])
}

/// Who reads: a resource holds what this caller would get from the calls behind it.
pub struct Reader<'a> {
    pub handle: &'a Handle,
    pub gate: &'a Gate,
    pub caller: Option<Caller>,
}

impl Reader<'_> {
    fn call(&self, name: &str, args: Json, seconds: u64) -> Result<Value, CallError> {
        let origin = match &self.caller {
            Some(c) => format!("mcp:resource [{}]", c.label()),
            // The stdio server's own user.
            None => "local:resource".to_string(),
        };
        self.handle.call_wait_checked(name, args, &origin, self.caller.clone(), self.gate, Duration::from_secs(seconds), &mut |_, _| true)
    }
}

/// A view by its slug (or name).
fn view_named(r: &Reader, s: &str) -> Result<String, CallError> {
    let s = percent_decode(s);
    let v = r.call("views.list", obj! { "all" => true }, 10)?;
    let views = v.json.get("views").and_then(Json::as_array).unwrap_or(&[]);
    views.iter().filter_map(|x| x.get("name")?.as_str()).find(|n| slug(n) == slug(&s) || n.eq_ignore_ascii_case(&s)).map(String::from).ok_or_else(|| CallError::new("not_found", format!("no view {s}")))
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()).ok_or(()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Read a resource: its contents list.
pub fn read(r: &Reader, uri: &str) -> Result<Json, CallError> {
    let call = |name: &str, args: Json| r.call(name, args, 120);
    let text = |j: Json| Ok(Json::Array(vec![obj! { "uri" => uri, "mimeType" => "application/json", "text" => j.to_pretty() }]));
    if let Some((_, _, _, cap, _)) = FIXED.iter().find(|f| f.0 == uri) {
        let args = if *cap == "tensors.list" { obj! { "limit" => 5000 } } else { Json::object() };
        return text(call(cap, args)?.json);
    }
    let rest = uri.strip_prefix("modeldive://").ok_or_else(|| CallError::new("not_found", format!("unknown resource {uri}")))?;
    if let Some(v) = rest.strip_prefix("view/").and_then(|r| r.strip_suffix("/context")) {
        let view = view_named(r, v)?;
        let ctx = call("views.context", obj! { "view" => view })?;
        let t = ctx.json.get("context").and_then(Json::as_str).unwrap_or("").to_string();
        return Ok(Json::Array(vec![obj! { "uri" => uri, "mimeType" => "text/plain", "text" => if t.is_empty() { "(nothing to describe yet)".to_string() } else { t } }]));
    }
    if let Some(v) = rest.strip_prefix("snapshot/").and_then(|r| r.strip_suffix(".png")) {
        let view = view_named(r, v)?;
        let shot = call("snapshot.view", obj! { "view" => view })?;
        let png = shot.png.ok_or_else(|| CallError::failed("no picture"))?;
        return Ok(Json::Array(vec![obj! { "uri" => uri, "mimeType" => "image/png", "blob" => crate::catalog::util::base64(&png) }]));
    }
    if let Some(name) = rest.strip_prefix("tensor/") {
        return text(call("tensors.stats", obj! { "name" => percent_decode(name) })?.json);
    }
    if let Some(id) = rest.strip_prefix("results/") {
        return text(call("results.get", obj! { "id" => percent_decode(id) })?.json);
    }
    Err(CallError::new("not_found", format!("unknown resource {uri}")))
}
