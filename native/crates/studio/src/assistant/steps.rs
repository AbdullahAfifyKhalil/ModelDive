//! The assistant's tool calls as steps the user can read: "Opened Attention · layer 12 · head 3",
//! "Tensors · Select a tensor · name …", each with the view it touched (for an "Open" link).

use std::collections::HashMap;

use modeldive_core::Json;

use super::Call;
use crate::lang::{tr_dyn, trf};

/// The step's words, and the view it opened or acted on.
pub fn line(c: &Call, names: &HashMap<String, (String, Option<&'static str>)>) -> (String, Option<String>) {
    // A generic `tools_call` reads as the capability it ran.
    let c = &super::deferred::inner(c);
    if c.name == super::deferred::SEARCH {
        let args = summary(&c.args, &[]);
        return (if args.is_empty() { tr_dyn("Search capabilities") } else { format!("{} · {args}", tr_dyn("Search capabilities")) }, None);
    }
    let args = summary(&c.args, &["view"]);
    let with = |s: String| if args.is_empty() { s } else { format!("{s} · {args}") };
    if c.name == "views_open" || c.name == "views.open" {
        let v = c.args.get("view").and_then(Json::as_str).unwrap_or("").to_string();
        return (with(trf("Opened {}", &[&tr_dyn(&v)])), (!v.is_empty()).then_some(v));
    }
    match names.get(&c.name) {
        Some((title, Some(view))) => (with(format!("{} · {}", tr_dyn(view), tr_dyn(title))), Some(view.to_string())),
        Some((title, None)) => (with(tr_dyn(title)), None),
        None => (with(c.name.replace('_', ".")), None),
    }
}

/// `layer 12 · head 3`: the arguments, short.
fn summary(args: &Json, skip: &[&str]) -> String {
    let Json::Object(o) = args else { return String::new() };
    let parts: Vec<String> = o
        .iter()
        .filter(|(k, _)| !skip.contains(&k.as_str()))
        .map(|(k, v)| {
            let v = match v {
                Json::Str(s) => s.chars().take(40).collect::<String>(),
                other => other.to_compact().chars().take(40).collect(),
            };
            format!("{k} {v}")
        })
        .collect();
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::obj;

    #[test]
    fn steps_name_the_capability_and_view() {
        let mut names = HashMap::new();
        names.insert("view_attention_select".to_string(), ("Select layer and head".to_string(), Some("Attention")));
        let c = Call { id: "1".into(), name: "view_attention_select".into(), args: obj! { "layer" => 12, "head" => 3 } };
        let (s, v) = line(&c, &names);
        assert!(s.starts_with("Attention · Select layer and head"), "{s}");
        assert!(s.contains("layer 12") && s.contains("head 3"), "{s}");
        assert_eq!(v.as_deref(), Some("Attention"));
        let o = Call { id: "2".into(), name: "views_open".into(), args: obj! { "view" => "Heads" } };
        assert_eq!(line(&o, &names), ("Opened Heads".to_string(), Some("Heads".to_string())));
    }
}
