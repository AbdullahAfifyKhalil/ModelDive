//! What a view action is, typed: the parameters it takes (as JSON Schema), what it returns,
//! whether it runs for a while, and a description written for a language-model reader.
//!
//! Views build these with a small builder (`ActionSpec::new(..).str(..).req().long()`); the
//! catalog turns them into capabilities, the OpenAPI document, MCP tools and the assistant's
//! tool list, and checks every call's arguments against the same schema.

use modeldive_core::{obj, Json};

use crate::ModelKind;

/// The type of one parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Str,
    Int,
    Num,
    Bool,
    /// A list of strings (a single string with one item per line is accepted too).
    List,
    /// A file path (a string; checked like the app would check a file it opens).
    Path,
    /// Any JSON value.
    Any,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: &'static str,
    pub ty: Ty,
    pub description: &'static str,
    pub required: bool,
    pub choices: &'static [&'static str],
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl Param {
    pub fn schema(&self) -> Json {
        let mut s = match self.ty {
            Ty::Str => obj! { "type" => "string" },
            Ty::Path => obj! { "type" => "string", "format" => "path" },
            Ty::Int => obj! { "type" => "integer" },
            Ty::Num => obj! { "type" => "number" },
            Ty::Bool => obj! { "type" => "boolean" },
            Ty::List => obj! { "type" => "array", "items" => obj! { "type" => "string" } },
            Ty::Any => Json::object(),
        };
        s.insert("description", self.description);
        if !self.choices.is_empty() {
            s.insert("enum", Json::Array(self.choices.iter().map(|c| Json::from(*c)).collect()));
        }
        if let Some(m) = self.min {
            s.insert("minimum", m);
        }
        if let Some(m) = self.max {
            s.insert("maximum", m);
        }
        s
    }
}

/// One action of a view, as the catalog and the command palette see it.
#[derive(Debug, Clone)]
pub struct ActionSpec {
    pub name: &'static str,
    /// What the command palette shows (translated with `tr`).
    pub label: &'static str,
    /// English, for an LLM or a developer reading the API.
    pub description: &'static str,
    pub params: Vec<Param>,
    /// Extra fields of the result beyond the standard ones (`view`, `message`, `context`).
    pub result: Vec<(&'static str, Json)>,
    /// Starts work that takes a while (the call becomes a job with progress).
    pub long: bool,
    /// Only reads (does not change the selection, the view or files).
    pub read_only: bool,
    /// Model kinds it is for, when narrower than the view's (slugs from `KINDS`).
    pub kinds: &'static [&'static str],
}

impl ActionSpec {
    pub fn new(name: &'static str, label: &'static str, description: &'static str) -> ActionSpec {
        ActionSpec { name, label, description, params: Vec::new(), result: Vec::new(), long: false, read_only: false, kinds: &[] }
    }
    fn add(mut self, name: &'static str, ty: Ty, description: &'static str) -> Self {
        self.params.push(Param { name, ty, description, required: false, choices: &[], min: None, max: None });
        self
    }
    pub fn str(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Str, description)
    }
    pub fn int(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Int, description)
    }
    pub fn num(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Num, description)
    }
    pub fn bool(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Bool, description)
    }
    pub fn list(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::List, description)
    }
    pub fn path(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Path, description)
    }
    pub fn any(self, name: &'static str, description: &'static str) -> Self {
        self.add(name, Ty::Any, description)
    }
    pub fn choice(self, name: &'static str, description: &'static str, choices: &'static [&'static str]) -> Self {
        let mut s = self.add(name, Ty::Str, description);
        if let Some(p) = s.params.last_mut() {
            p.choices = choices;
        }
        s
    }
    /// The parameter just added must be given.
    pub fn req(mut self) -> Self {
        if let Some(p) = self.params.last_mut() {
            p.required = true;
        }
        self
    }
    /// The parameter just added lies in `[lo, hi]`.
    pub fn range(mut self, lo: f64, hi: f64) -> Self {
        if let Some(p) = self.params.last_mut() {
            p.min = Some(lo);
            p.max = Some(hi);
        }
        self
    }
    pub fn long(mut self) -> Self {
        self.long = true;
        self
    }
    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }
    pub fn kinds(mut self, kinds: &'static [&'static str]) -> Self {
        self.kinds = kinds;
        self
    }
    pub fn returns(mut self, field: &'static str, schema: Json) -> Self {
        self.result.push((field, schema));
        self
    }

    /// The JSON Schema of the arguments.
    pub fn params_schema(&self) -> Json {
        params_schema(&self.params)
    }
}

pub fn params_schema(params: &[Param]) -> Json {
    let mut props = Json::object();
    for p in params {
        props.insert(p.name, p.schema());
    }
    let required: Vec<Json> = params.iter().filter(|p| p.required).map(|p| Json::from(p.name)).collect();
    let mut s = obj! { "type" => "object", "properties" => props, "additionalProperties" => false };
    if !required.is_empty() {
        s.insert("required", Json::Array(required));
    }
    s
}

/// Schema helpers for result descriptions.
pub fn t(ty: &str, description: &str) -> Json {
    obj! { "type" => ty, "description" => description }
}
pub fn object(fields: &[(&str, Json)]) -> Json {
    let mut props = Json::object();
    for (k, v) in fields {
        props.insert(*k, v.clone());
    }
    obj! { "type" => "object", "properties" => props }
}
pub fn array_of(items: Json, description: &str) -> Json {
    obj! { "type" => "array", "items" => items, "description" => description }
}

/// The model kinds, by the slug the API uses.
pub const KINDS: [(&str, ModelKind); 14] = [
    ("text-generation", ModelKind::TextGeneration),
    ("text-to-text", ModelKind::Translation),
    ("speech-to-text", ModelKind::SpeechToText),
    ("text-to-speech", ModelKind::TextToSpeech),
    ("text-encoder", ModelKind::Encoder),
    ("vision", ModelKind::VisionEncoder),
    ("network", ModelKind::Network(modeldive_engine::graph::Family::Other)),
    ("image-generation", ModelKind::ImageGeneration),
    ("rl-policy", ModelKind::Policy),
    ("time-series", ModelKind::Forecaster),
    ("graph", ModelKind::Gnn),
    ("generative", ModelKind::Generative),
    ("recommender", ModelKind::Recommender),
    ("not-runnable", ModelKind::Unknown),
];

pub fn kind_slug(kind: ModelKind) -> &'static str {
    match kind {
        ModelKind::Network(_) => "network",
        k => KINDS.iter().find(|(_, x)| *x == k).map(|(s, _)| *s).unwrap_or("not-runnable"),
    }
}

/// Check `args` against a parameter list: an object, known keys only, required present, types
/// and ranges right. Integers given as whole floats are accepted. Returns the first problem.
pub fn validate(params: &[Param], args: &Json) -> Result<(), String> {
    let fields = match args {
        Json::Null => return params.iter().find(|p| p.required).map_or(Ok(()), |p| Err(format!("\"{}\" is required", p.name))),
        Json::Object(f) => f,
        _ => return Err("the arguments must be a JSON object".into()),
    };
    for (k, v) in fields {
        let Some(p) = params.iter().find(|p| p.name == k) else {
            let known: Vec<&str> = params.iter().map(|p| p.name).collect();
            return Err(format!("unknown argument \"{k}\" (known: {})", if known.is_empty() { "none".into() } else { known.join(", ") }));
        };
        let ok = match p.ty {
            Ty::Str | Ty::Path => matches!(v, Json::Str(_)),
            Ty::Int => matches!(v, Json::Int(_)) || matches!(v, Json::Float(f) if f.fract() == 0.0 && f.is_finite()),
            Ty::Num => matches!(v, Json::Int(_) | Json::Float(_)),
            Ty::Bool => matches!(v, Json::Bool(_)),
            Ty::List => matches!(v, Json::Str(_)) || v.as_array().is_some_and(|a| a.iter().all(|x| matches!(x, Json::Str(_)))),
            Ty::Any => true,
        };
        if !ok {
            return Err(format!("\"{k}\" must be {}", match p.ty {
                Ty::Str | Ty::Path => "a string",
                Ty::Int => "an integer",
                Ty::Num => "a number",
                Ty::Bool => "true or false",
                Ty::List => "a list of strings",
                Ty::Any => "JSON",
            }));
        }
        if let Some(s) = v.as_str() {
            if !p.choices.is_empty() && !p.choices.contains(&s) {
                return Err(format!("\"{k}\" must be one of {}", p.choices.join(", ")));
            }
            if s.len() > 1 << 20 {
                return Err(format!("\"{k}\" is too long"));
            }
        }
        if let Some(x) = v.as_f64().filter(|_| matches!(p.ty, Ty::Int | Ty::Num)) {
            if p.min.is_some_and(|m| x < m) || p.max.is_some_and(|m| x > m) {
                return Err(format!("\"{k}\" must be between {} and {}", p.min.unwrap_or(f64::MIN), p.max.unwrap_or(f64::MAX)));
            }
        }
    }
    if let Some(p) = params.iter().find(|p| p.required && !fields.iter().any(|(k, _)| k == p.name)) {
        return Err(format!("\"{}\" is required", p.name));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates() {
        let a = ActionSpec::new("x", "x", "x").str("prompt", "p").req().int("n", "n").range(1.0, 5.0).choice("part", "p", &["a", "b"]).list("labels", "l");
        assert!(validate(&a.params, &Json::parse(r#"{"prompt":"hi","n":3,"part":"a","labels":["x"]}"#).unwrap()).is_ok());
        assert!(validate(&a.params, &Json::parse(r#"{"n":3}"#).unwrap()).unwrap_err().contains("required"));
        assert!(validate(&a.params, &Json::parse(r#"{"prompt":"hi","n":9}"#).unwrap()).is_err());
        assert!(validate(&a.params, &Json::parse(r#"{"prompt":"hi","part":"c"}"#).unwrap()).is_err());
        assert!(validate(&a.params, &Json::parse(r#"{"prompt":"hi","zzz":1}"#).unwrap()).unwrap_err().contains("unknown"));
        assert!(validate(&a.params, &Json::parse(r#"[1]"#).unwrap()).is_err());
        assert!(validate(&a.params, &Json::parse(r#"{"prompt":"hi","n":2.0,"labels":"a\nb"}"#).unwrap()).is_ok());
        assert_eq!(a.params_schema().at(&["required"]).and_then(Json::as_array).map(|r| r.len()), Some(1));
    }
}
