//! Provenance and licence card: where a model says it comes from, under which licence, built on
//! what, and the SHA-256 of each file — read from the model card (README front matter), licence
//! files, `config.json` and the format's own metadata (GGUF `general.*`, Core ML, ONNX,
//! safetensors `__metadata__`). Nothing is fetched.

use crate::lang::mark;
use modeldive_core::{obj, Json};
use std::path::Path;

/// A small YAML reader for model-card front matter: `key: value`, `key: [a, b]`, and block lists
/// (`key:` then `- item` lines). Nested maps are kept as their first-level keys only.
pub fn front_matter(text: &str) -> Vec<(String, Json)> {
    let text = text.trim_start_matches('\u{feff}');
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return Vec::new();
    }
    let mut out: Vec<(String, Json)> = Vec::new();
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    for line in lines {
        if line.trim() == "---" || line.trim() == "..." {
            break;
        }
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let indented = line.starts_with(' ') || line.starts_with('\t');
        let t = line.trim();
        if indented || t.starts_with("- ") {
            if let Some(item) = t.strip_prefix("- ") {
                if let Some((_, Json::Array(a))) = out.last_mut() {
                    a.push(Json::from(unquote(item)));
                }
            }
            continue;
        }
        let Some((k, v)) = t.split_once(':') else { continue };
        let v = v.trim();
        let value = if v.is_empty() {
            Json::Array(Vec::new())
        } else if v.starts_with('[') && v.ends_with(']') {
            Json::Array(v[1..v.len() - 1].split(',').map(unquote).filter(|s| !s.is_empty()).map(Json::from).collect())
        } else {
            Json::from(unquote(v))
        };
        out.push((k.trim().to_string(), value));
    }
    out
}

/// What a licence id allows, in short. (commercial use: "yes" / "no" / "conditions"; a note.)
pub fn licence_terms(id: &str) -> (&'static str, &'static str, &'static str) {
    let id = id.to_lowercase();
    let id = id.as_str();
    match id {
        "apache-2.0" => (mark("Apache 2.0"), "yes", mark("Permissive: keep the notice; patent grant included.")),
        "mit" => (mark("MIT"), "yes", mark("Permissive: keep the copyright notice.")),
        "bsd" | "bsd-2-clause" | "bsd-3-clause" => (mark("BSD"), "yes", mark("Permissive: keep the notice.")),
        "cc0-1.0" | "unlicense" => (mark("Public domain"), "yes", mark("No conditions.")),
        "cc-by-4.0" | "cc-by-3.0" | "cc-by-2.0" => (mark("Creative Commons Attribution"), "yes", mark("Credit the authors.")),
        "cc-by-sa-4.0" | "cc-by-sa-3.0" => (mark("Creative Commons Attribution-ShareAlike"), "conditions", mark("Credit the authors; share changes under the same licence.")),
        "gpl-3.0" | "gpl-2.0" | "agpl-3.0" | "lgpl-3.0" | "lgpl-2.1" => (mark("GNU GPL family"), "conditions", mark("Copyleft: share the source of what you distribute (AGPL: also over a network).")),
        "openrail" | "openrail++" | "creativeml-openrail-m" | "bigscience-openrail-m" | "bigscience-bloom-rail-1.0" | "bigcode-openrail-m" => (mark("OpenRAIL"), "conditions", mark("Commercial use allowed with use restrictions that must be passed on.")),
        "llama2" | "llama3" | "llama3.1" | "llama3.2" | "llama3.3" | "llama4" => (mark("Llama community licence"), "conditions", mark("Commercial use allowed under 700 M monthly users; acceptable-use policy; name derivatives with \"Llama\".")),
        "gemma" => (mark("Gemma terms of use"), "conditions", mark("Commercial use allowed; prohibited-use policy passes on to derivatives.")),
        "deepseek" => (mark("DeepSeek licence"), "conditions", mark("Commercial use allowed with use restrictions.")),
        "qwen" | "tongyi-qianwen" => (mark("Qwen licence"), "conditions", mark("Commercial use allowed; over 100 M monthly users needs a licence.")),
        "mistral-ai-research" | "mnpl" => (mark("Mistral non-production"), "no", mark("Research and non-production use only.")),
        "cc-by-nc-4.0" | "cc-by-nc-sa-4.0" | "cc-by-nc-nd-4.0" | "cc-by-nc-2.0" | "cc-by-nc-3.0" | "cc-by-nc-sa-3.0" => (mark("Creative Commons NonCommercial"), "no", mark("No commercial use.")),
        "afl-3.0" | "artistic-2.0" | "bsl-1.0" | "ecl-2.0" | "isc" | "mpl-2.0" | "postgresql" | "zlib" | "wtfpl" | "odc-by" | "pddl" => (mark("Permissive"), "yes", mark("Permissive open licence; read its text for notices.")),
        "other" => (mark("Other"), "unknown", mark("A licence of its own: read the licence file or link.")),
        "" => (mark("Not stated"), "unknown", mark("No licence was found: assume all rights reserved until you know otherwise.")),
        _ => (mark("Unrecognised"), "unknown", mark("Read the licence text.")),
    }
}

/// Guess a licence id from the text of a LICENSE file.
pub fn licence_from_text(text: &str) -> Option<&'static str> {
    let t: String = text.chars().take(6000).collect::<String>().to_lowercase();
    let pairs: &[(&str, &str)] = &[
        ("apache license", "apache-2.0"),
        ("permission is hereby granted, free of charge", "mit"),
        ("llama 4 community license", "llama4"),
        ("llama 3.3 community license", "llama3.3"),
        ("llama 3.2 community license", "llama3.2"),
        ("llama 3.1 community license", "llama3.1"),
        ("meta llama 3 community license", "llama3"),
        ("llama 2 community license", "llama2"),
        ("gemma terms of use", "gemma"),
        ("tongyi qianwen", "tongyi-qianwen"),
        ("qwen license", "qwen"),
        ("openrail", "openrail"),
        ("creative commons attribution-noncommercial", "cc-by-nc-4.0"),
        ("attribution-noncommercial", "cc-by-nc-4.0"),
        ("creative commons attribution-sharealike", "cc-by-sa-4.0"),
        ("creative commons attribution 4.0", "cc-by-4.0"),
        ("gnu affero general public license", "agpl-3.0"),
        ("gnu lesser general public license", "lgpl-3.0"),
        ("gnu general public license", "gpl-3.0"),
        ("redistribution and use in source and binary forms", "bsd-3-clause"),
        ("mozilla public license", "mpl-2.0"),
        ("this is free and unencumbered software", "unlicense"),
    ];
    pairs.iter().find(|(k, _)| t.contains(k)).map(|(_, v)| *v)
}

/// The card, without file hashes (those come from `hash_files`).
pub fn card(path: &Path, metadata: &Json, config: &Json, format: &str) -> Json {
    let (root, files) = super::safety::files_of(path);
    let mut fields: Vec<(String, Json, String)> = Vec::new(); // key, value, where it was read
    let mut put = |k: &str, v: Json, from: &str| {
        let empty = match &v {
            Json::Null => true,
            Json::Str(s) => s.trim().is_empty(),
            Json::Array(a) => a.is_empty(),
            _ => false,
        };
        if !empty && !fields.iter().any(|(fk, _, _)| fk == k) {
            fields.push((k.to_string(), v, from.to_string()));
        }
    };
    let mut readme_found = false;
    let mut licence_file: Option<(String, Option<&'static str>)> = None;
    for p in &files {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
        if name == "readme.md" && p.parent() == Some(root.as_path()) {
            readme_found = true;
            let text = std::fs::read_to_string(p).unwrap_or_default();
            for (k, v) in front_matter(&text) {
                let key = match k.as_str() {
                    "license" => "licence",
                    "license_name" => "licence_name",
                    "license_link" => "licence_link",
                    "base_model" => "base_model",
                    "base_model_relation" => "base_model_relation",
                    "datasets" => "datasets",
                    "language" => "languages",
                    "library_name" => "library",
                    "pipeline_tag" => "task",
                    "tags" => "tags",
                    "model_creator" | "author" => "author",
                    "quantized_by" => "quantized_by",
                    "model_name" => "name",
                    _ => continue,
                };
                put(key, v, "README.md");
            }
        }
        if (name.starts_with("license") || name.starts_with("licence")) && licence_file.is_none() {
            let text = std::fs::read_to_string(p).unwrap_or_default();
            licence_file = Some((super::safety_rel(&root, p), licence_from_text(&text)));
        }
    }
    // The format's own metadata.
    let g = |k: &str| metadata.get(k).cloned().unwrap_or(Json::Null);
    put("name", g("general.name"), "GGUF");
    put("licence", g("general.license"), "GGUF");
    put("author", g("general.author"), "GGUF");
    put("author", g("general.organization"), "GGUF");
    put("base_model", g("general.base_model.0.name"), "GGUF");
    put("base_model", g("general.base_model.0.repo_url"), "GGUF");
    put("source_url", g("general.source.url"), "GGUF");
    put("source_url", g("general.source.huggingface.repository"), "GGUF");
    put("quantized_by", g("general.quantized_by"), "GGUF");
    put("version", g("general.version"), "GGUF");
    for (k, key) in [("author", "author"), ("license", "licence"), ("licence", "licence"), ("producer_name", "producer"), ("producer_version", "producer_version"), ("description", "description")] {
        put(key, g(k), format);
    }
    put("producer", g("format").as_str().map(|f| Json::from(format!("safetensors ({f})"))).unwrap_or(Json::Null), "safetensors");
    put("name", config.get("_name_or_path").cloned().unwrap_or(Json::Null), "config.json");
    put("architecture", config.get("architectures").and_then(Json::as_array).and_then(|a| a.first()).cloned().unwrap_or(Json::Null), "config.json");
    put("producer_version", config.get("transformers_version").map(|v| Json::from(format!("transformers {}", v.as_str().unwrap_or("")))).unwrap_or(Json::Null), "config.json");
    // Hugging Face cache folders say the repository: …/models--owner--name/snapshots/<rev>/.
    let full = path.display().to_string().replace('\\', "/");
    if let Some(i) = full.find("models--") {
        let rest = &full[i + 8..];
        let repo = rest.split('/').next().unwrap_or("").replacen("--", "/", 1);
        let rev = rest.split("/snapshots/").nth(1).and_then(|r| r.split('/').next()).unwrap_or("");
        put("source_url", Json::from(format!("https://huggingface.co/{repo}")), "Hugging Face cache path");
        put("revision", Json::from(rev.to_string()), "Hugging Face cache path");
    }
    if let Some((lf, Some(id))) = &licence_file {
        put("licence", Json::from(id.to_string()), lf);
    }
    let licence = fields.iter().find(|(k, _, _)| k == "licence").and_then(|(_, v, _)| v.as_str().map(String::from)).unwrap_or_default();
    let (lname, commercial, lnote) = licence_terms(&licence);
    let relation = fields.iter().find(|(k, _, _)| k == "base_model_relation").and_then(|(_, v, _)| v.as_str().map(String::from));
    let base = fields.iter().find(|(k, _, _)| k == "base_model").map(|(_, v, _)| match v {
        Json::Array(a) => a.iter().filter_map(Json::as_str).collect::<Vec<_>>().join(", "),
        other => other.as_str().unwrap_or("").to_string(),
    });
    let lineage = match (&base, relation.as_deref()) {
        (Some(b), Some(r)) => format!("{r} of {b}"),
        (Some(b), None) => format!("built on {b}"),
        _ => String::new(),
    };
    let mut warnings: Vec<String> = Vec::new();
    if licence.is_empty() {
        warnings.push(mark("no licence stated anywhere in the files").into());
    }
    if !readme_found {
        warnings.push(mark("no model card (README.md)").into());
    }
    if licence_file.is_none() && matches!(licence.as_str(), "other" | "llama2" | "llama3" | "llama3.1" | "llama3.2" | "llama3.3" | "llama4" | "gemma") {
        warnings.push(mark("the licence is a custom one but no LICENSE file ships with the model").into());
    }
    if let Some((_, Some(id))) = &licence_file {
        if !licence.is_empty() && licence != *id && licence != "other" && !id.starts_with(&licence) && !licence.starts_with(id) {
            warnings.push(format!("the model card says {licence} but the licence file reads like {id}"));
        }
    }
    let file_rows: Vec<Json> = files
        .iter()
        .map(|p| {
            let m = std::fs::metadata(p).ok();
            let modified = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0);
            obj! { "file" => super::safety_rel(&root, p), "bytes" => m.map(|m| m.len() as i64).unwrap_or(0), "modified" => modified, "expected_sha256" => super::expected_hash(p) }
        })
        .collect();
    obj! {
        "path" => path.display().to_string(),
        "format" => format,
        "fields" => Json::Array(fields.iter().map(|(k, v, from)| obj! { "key" => k.clone(), "value" => v.clone(), "from" => from.clone() }).collect()),
        "licence" => obj! { "id" => licence.clone(), "name" => lname, "commercial" => commercial, "note" => lnote, "file" => licence_file.as_ref().map(|(f, _)| f.clone()), "file_reads_as" => licence_file.as_ref().and_then(|(_, g)| g.map(String::from)) },
        "lineage" => lineage,
        "model_card" => readme_found,
        "warnings" => Json::Array(warnings.into_iter().map(Json::from).collect()),
        "files" => Json::Array(file_rows),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_front_matter() {
        let t = "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen2.5-1.5B\nlanguage:\n- en\n- ar\ntags: [a, \"b\"]\n---\n# Card";
        let f = front_matter(t);
        assert_eq!(f[0], ("license".into(), Json::from("apache-2.0")));
        assert_eq!(f[2].1, Json::Array(vec![Json::from("en"), Json::from("ar")]));
        assert_eq!(f[3].1, Json::Array(vec![Json::from("a"), Json::from("b")]));
        assert_eq!(licence_from_text("                                 Apache License\n Version 2.0"), Some("apache-2.0"));
        assert_eq!(licence_terms("cc-by-nc-4.0").1, "no");
    }
}
