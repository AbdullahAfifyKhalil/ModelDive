//! The capability catalog: every feature of the app as one named, typed call.
//!
//! The catalog is generated from the app itself: every view's `actions()` (typed with
//! `spec::ActionSpec`) becomes `view.<view>.<action>`, and the app-level features (open a model,
//! the Workspace, jobs, results, snapshots, settings, the Hub, tensors, the tokenizer, the model
//! runners) are listed in `app_caps` and `runners`. The same list feeds the HTTP API
//! (`server::api`), the OpenAPI document (`openapi`), the MCP server (`crate::mcp`), the command
//! line (`modeldive call` / `capabilities`) and the in-app assistant's tools.
//!
//! Calls run on the thread that owns the `Studio` (the window's, or the headless owner's):
//! other threads send them through a `owner::Handle`; long ones become tasks (`tasks`) with
//! progress, partial results and cancel.

pub mod app_caps;
pub mod docs;
pub mod events;
pub mod headless;
pub mod openapi;
pub mod owner;
pub mod pending;
pub mod clients;
pub mod confirm;
pub mod runners;
pub mod scopes;
pub mod sha256;
pub mod spec;
pub mod tasks;
pub mod token_caps;
pub mod tokenize;
pub mod util;

use modeldive_core::{obj, Json};

use crate::ModelKind;
use spec::{ActionSpec, Param, KINDS};

/// The catalog's version: bumped when a capability changes incompatibly.
pub const VERSION: u32 = 1;

/// One capability, as every surface lists it.
#[derive(Debug, Clone)]
pub struct Capability {
    /// Stable name: `model.open`, `view.attention.select`, `jobs.cancel`…
    pub name: String,
    pub version: u32,
    /// A short title (the palette label for view actions).
    pub title: String,
    /// English, written for an LLM reader.
    pub description: String,
    pub params: Vec<Param>,
    pub output: Json,
    pub long: bool,
    pub read_only: bool,
    /// Talks to the network (the Hugging Face Hub).
    pub open_world: bool,
    /// Writes a file at a path the caller gives (refuses to overwrite unless asked).
    pub writes: bool,
    /// Works on the open model.
    pub needs_model: bool,
    /// It takes the open model when there is one, and runs without (its page is useful with none).
    pub model_optional: bool,
    /// Model kinds it is for (slugs of `spec::KINDS`); empty = every kind.
    pub kinds: Vec<&'static str>,
    /// For view actions: (view name, action name).
    pub view: Option<(&'static str, &'static str)>,
}

impl Capability {
    pub fn input_schema(&self) -> Json {
        spec::params_schema(&self.params)
    }
    /// Does it apply with this model open (None: nothing open)?
    pub fn applies(&self, kind: Option<ModelKind>) -> bool {
        match kind {
            None => !self.needs_model || self.model_optional,
            Some(k) => self.kinds.is_empty() || self.kinds.contains(&spec::kind_slug(k)),
        }
    }
    /// The name as an MCP / assistant tool: dots become underscores (`view_attention_select`),
    /// which every LLM API accepts.
    pub fn tool_name(&self) -> String {
        tool_name(&self.name)
    }
    pub fn to_json(&self, kind: Option<ModelKind>) -> Json {
        obj! {
            "name" => self.name.clone(), "version" => self.version, "title" => self.title.clone(), "description" => self.description.clone(),
            "tool" => self.tool_name(), "input_schema" => self.input_schema(), "output_schema" => self.output.clone(),
            "long_running" => self.long, "read_only" => self.read_only, "open_world" => self.open_world, "writes_files" => self.writes,
            "needs_model" => self.needs_model, "kinds" => Json::Array(self.kinds.iter().map(|k| Json::from(*k)).collect()),
            "applies" => self.applies(kind),
        }
    }
}

pub fn tool_name(name: &str) -> String {
    name.replace('.', "_")
}

/// A view's name as it appears in capability names: lower case, words joined by `_`.
pub fn slug(view: &str) -> String {
    let mut s = String::new();
    for c in view.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('_') && !s.is_empty() {
            s.push('_');
        }
    }
    s.trim_end_matches('_').to_string()
}

/// The standard result of a view action.
pub fn view_output(extra: &[(&'static str, Json)]) -> Json {
    let mut fields = vec![
        ("view", spec::t("string", "The view that acted.")),
        ("action", spec::t("string", "The action.")),
        ("message", spec::t("string", "What the view said it did.")),
        ("context", spec::t("string", "What the view shows afterwards, in words and numbers.")),
        ("done", spec::t("boolean", "For long actions: the work finished (false when it timed out still running).")),
        ("data", spec::t("object", "What the view shows afterwards, as data (fields depend on the view).")),
    ];
    for (k, v) in extra {
        if !fields.iter().any(|(f, _)| f == k) {
            fields.push((k, v.clone()));
        }
    }
    spec::object(&fields)
}

/// What a view contributes.
pub struct ViewInfo {
    pub name: &'static str,
    pub hint: &'static str,
    pub kinds: Vec<&'static str>,
    /// The page is useful with no model open (`View::works_without_model`), and so are its actions.
    pub without_model: bool,
    pub actions: Vec<ActionSpec>,
}

/// Build the catalog from the views and the app-level lists.
pub fn build(views: &[ViewInfo]) -> Vec<Capability> {
    let mut out = app_caps::capabilities(views);
    out.extend(runners::capabilities());
    out.extend(token_caps::capabilities());
    out.extend(crate::pipeline::caps::capabilities());
    for v in views {
        for a in &v.actions {
            let kinds: Vec<&'static str> = if a.kinds.is_empty() { v.kinds.clone() } else { a.kinds.to_vec() };
            let full_name = format!("view.{}.{}", slug(v.name), a.name);
            let writes_by_name = !a.read_only
                && (["save", "export", "write", "quantize", "cast", "merge", "record", "ft_export"].iter().any(|w| a.name == *w || a.name.starts_with(&format!("{w}_")) || a.name.ends_with(&format!("_{w}")))
                    || matches!(full_name.as_str(), "view.franken_model.build" | "view.edit.apply" | "view.convert.lora" | "view.convert.imatrix" | "view.design.clean" | "view.design.tokenizer"));
            // One of its operations writes; the call's arguments decide (`scopes::exports_room`).
            let writes_by_op = full_name == "view.headset.rooms";
            let writes = !writes_by_op && a.params.iter().any(|p| p.name == "overwrite" || (p.ty == spec::Ty::Path && matches!(p.name, "output" | "out" | "save_to"))) || writes_by_name;
            out.push(Capability {
                name: full_name,
                version: VERSION,
                title: a.label.to_string(),
                description: format!("{} (View \"{}\": {}.)", a.description, v.name, v.hint.trim_end_matches('.')),
                params: a.params.clone(),
                output: view_output(&a.result),
                long: a.long,
                read_only: a.read_only,
                // Benchmarks fetch their questions, an A/B test may ask a hosted model.
                open_world: v.name == "Datasets"
                    || (v.name == "Upstream" && a.name == "check")
                    || (v.name == "Bioinformatics" && matches!(a.name, "alphafold" | "uniprot" | "pdb"))
                    || (v.name == "Agent lab" && a.name == "ab_run")
                    || (v.name == "Benchmark" && a.name == "start"),
                writes,
                // The Architecture map's examples and live watching, headset mode and Upstream need no model.
                needs_model: !(v.name == "Headset" || v.name == "Models" || v.name == "Upstream" || (v.name == "Architecture map" && !matches!(a.name, "model" | "open_tensor" | "open_layer"))),
                model_optional: v.without_model && v.name != "Architecture map",
                kinds,
                view: Some((v.name, a.name)),
            });
        }
    }
    out
}

/// The catalog of a fresh app (every view's actions and the app-level capabilities).
pub fn standard() -> Vec<Capability> {
    let views = crate::views::all();
    let infos: Vec<ViewInfo> = views.iter().map(|v| ViewInfo { name: v.name(), hint: v.hint(), kinds: view_kinds(v.as_ref()), without_model: v.works_without_model(), actions: v.actions() }).collect();
    build(&infos)
}

/// Cached full capability catalog across all views and model kinds (built once per process).
pub fn all() -> &'static [Capability] {
    static ALL: std::sync::OnceLock<Vec<Capability>> = std::sync::OnceLock::new();
    ALL.get_or_init(standard)
}

/// Look up any capability in the full catalog by dot name (`settings.set`) or tool name
/// (`settings_set`), regardless of whether a model is currently open.
pub fn lookup_any(name: &str) -> Option<&'static Capability> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<String, usize>> = std::sync::OnceLock::new();
    let caps = all();
    let idx = INDEX.get_or_init(|| {
        let mut m = std::collections::HashMap::with_capacity(caps.len() * 2);
        for (i, c) in caps.iter().enumerate() {
            m.insert(c.name.clone(), i);
            m.insert(c.tool_name(), i);
        }
        m
    });
    idx.get(name).and_then(|&i| caps.get(i))
}

/// Which kinds a view applies to, from its `applies`.
pub fn view_kinds(v: &dyn crate::views::View) -> Vec<&'static str> {
    let all: Vec<&'static str> = KINDS.iter().filter(|(_, k)| v.applies(*k)).map(|(s, _)| *s).collect();
    if all.len() == KINDS.len() {
        Vec::new()
    } else {
        all
    }
}

/// A finished call's value: JSON, and a picture when the call made one.
#[derive(Debug, Clone, Default)]
pub struct Value {
    pub json: Json,
    pub png: Option<Vec<u8>>,
}

impl Value {
    pub fn json(j: Json) -> Value {
        Value { json: j, png: None }
    }
    /// The JSON with the picture inline (base64) for transports without binary parts.
    pub fn with_image_inline(&self) -> Json {
        let mut j = self.json.clone();
        if let Some(p) = &self.png {
            if let Json::Object(_) = j {
                j.insert("image", util::base64(p));
                j.insert("image_mime", "image/png");
            }
        }
        j
    }
}

/// A call that did not work, typed.
#[derive(Debug, Clone, PartialEq)]
pub struct CallError {
    /// not_found, invalid_arguments, no_model, not_applicable, refused, forbidden (a scope is
    /// missing), denied (the user said no in the window), failed, cancelled, timeout, busy,
    /// rate_limited, unavailable.
    pub code: &'static str,
    pub message: String,
}

impl CallError {
    pub fn new(code: &'static str, message: impl Into<String>) -> CallError {
        CallError { code, message: message.into() }
    }
    pub fn failed(message: impl Into<String>) -> CallError {
        CallError::new("failed", message)
    }
    pub fn bad(message: impl Into<String>) -> CallError {
        CallError::new("invalid_arguments", message)
    }
    pub fn status(&self) -> u16 {
        match self.code {
            "not_found" => 404,
            "invalid_arguments" => 400,
            "no_model" | "not_applicable" | "busy" => 409,
            "refused" | "forbidden" | "denied" => 403,
            "rate_limited" => 429,
            "timeout" => 504,
            "unavailable" => 503,
            "cancelled" => 499,
            _ => 500,
        }
    }
    pub fn to_json(&self) -> Json {
        obj! { "error" => obj! { "code" => self.code, "message" => self.message.clone() } }
    }
}

impl From<String> for CallError {
    fn from(s: String) -> Self {
        CallError::failed(s)
    }
}
impl From<&str> for CallError {
    fn from(s: &str) -> Self {
        CallError::failed(s)
    }
}
