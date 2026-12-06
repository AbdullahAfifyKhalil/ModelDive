//! The shareable report: one self-contained HTML file (no scripts, no network), light and dark
//! by the reader's system setting, right-to-left for RTL languages, printable to PDF from any
//! browser. It holds the model summary, the provenance and licence card, file fingerprints and
//! the safety scan, in the app's language.

use crate::lang::tr;
use crate::util::{arr, s};
use modeldive_core::Json;

pub fn esc(t: &str) -> String {
    t.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn value(v: &Json) -> String {
    match v {
        Json::Str(s) => s.clone(),
        Json::Array(a) => a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_compact())).collect::<Vec<_>>().join(", "),
        Json::Null => String::new(),
        other => other.to_compact(),
    }
}

/// Field keys as people read them.
pub fn field_label(key: &str) -> String {
    tr(match key {
        "licence" => "Licence",
        "licence_name" => "Licence name",
        "licence_link" => "Licence link",
        "base_model" => "Base model",
        "base_model_relation" => "Relation to the base",
        "datasets" => "Datasets",
        "languages" => "Languages",
        "library" => "Library",
        "task" => "Task",
        "tags" => "Tags",
        "author" => "Author",
        "quantized_by" => "Quantised by",
        "name" => "Name",
        "source_url" => "Source",
        "revision" => "Revision",
        "version" => "Version",
        "producer" => "Written by",
        "producer_version" => "Writer version",
        "description" => "Description",
        "architecture" => "Architecture",
        _ => "Other",
    })
}

pub fn verdict_words(v: &str) -> (String, String) {
    match v {
        "danger" => (tr("Could run code"), tr("Something in these files runs code when the model is loaded with the usual Python tools.")),
        "review" => (tr("Needs a look"), tr("Nothing known to be harmful, but some parts are not on the known-safe lists.")),
        _ => (tr("No code found"), tr("The files hold data only: nothing in them runs when the model is loaded.")),
    }
}

pub fn severity_word(sev: &str) -> String {
    tr(match sev {
        "danger" => "Danger",
        "review" => "Review",
        _ => "Info",
    })
}

/// The report. `hashes` are (file, sha256) pairs; `generated` is a date line.
pub fn html(summary: &Json, card: &Json, safety: &Json, hashes: &[(String, String)], generated: &str) -> String {
    let rtl = crate::lang::rtl();
    let name = s(summary, "name");
    let mut h = String::new();
    h.push_str(&format!("<!doctype html><html lang=\"{}\" dir=\"{}\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{} — {}</title>", crate::lang::code(), if rtl { "rtl" } else { "ltr" }, esc(name), esc(&tr("Model report"))));
    h.push_str(r#"<style>
:root{--page:#f7f7f5;--card:#fff;--ink:#1b1c1e;--ink2:#4a4d52;--muted:#7b7f86;--line:#e3e3df;--good:#1f7a4d;--warn:#a15c00;--bad:#b3261e;--wash:#f0f0ec}
@media (prefers-color-scheme: dark){:root{--page:#141517;--card:#1d1f22;--ink:#ececec;--ink2:#c2c4c8;--muted:#8d9198;--line:#2e3135;--good:#5cc28f;--warn:#e0a344;--bad:#ff7a70;--wash:#24272b}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 -apple-system,"Segoe UI",system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}h1{font-size:28px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px}
.sub{color:var(--muted);margin:0 0 20px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:0 0 12px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}.stat b{display:block;font-size:20px}.stat span{color:var(--muted);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:7px 8px;border-bottom:1px solid var(--line);text-align:start;vertical-align:top}th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
code,.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;word-break:break-all}
.pill{display:inline-block;border-radius:99px;padding:1px 10px;font-size:12px;font-weight:600;border:1px solid currentColor}
.danger{color:var(--bad)}.review{color:var(--warn)}.info,.clean{color:var(--good)}.verdict{font-size:20px;font-weight:700}
.note{color:var(--ink2);font-size:13px}footer{color:var(--muted);font-size:12px;margin-top:40px}
@media print{body{background:#fff;color:#000}.card{break-inside:avoid}}
</style></head><body><main>"#);
    h.push_str(&format!("<h1>{}</h1><p class=\"sub\">{} · {}</p>", esc(name), esc(&tr("Model report")), esc(generated)));
    // Summary.
    let kind = summary.get("kind").map(|k| s(k, "label").to_string()).unwrap_or_default();
    let arch = summary.get("kind").map(|k| s(k, "architecture").to_string()).unwrap_or_default();
    let params = summary.get("params").and_then(Json::as_f64).unwrap_or(0.0);
    let bytes = summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
    h.push_str("<div class=\"stats\">");
    for (label, v) in [(tr("Kind"), kind), (tr("Architecture"), arch), (tr("Format"), s(summary, "format").to_string()), (tr("Parameters"), crate::util::thousands(params as u64)), (tr("Size"), crate::util::bytes(bytes)), (tr("Tensors"), crate::util::thousands(summary.get("tensor_count").and_then(Json::as_i64).unwrap_or(0) as u64))] {
        h.push_str(&format!("<div class=\"card stat\"><span>{}</span><b>{}</b></div>", esc(&label), esc(&v)));
    }
    h.push_str("</div>");
    // Safety.
    let verdict = s(safety, "verdict");
    let (vw, vexpl) = verdict_words(verdict);
    h.push_str(&format!("<h2>{}</h2><div class=\"card\"><div class=\"verdict {}\">{}</div><p class=\"note\">{} {}</p>", esc(&tr("Safety scan")), esc(verdict), esc(&vw), esc(&vexpl), esc(&crate::lang::trf("{} files read, {} pickles walked opcode by opcode (never run).", &[&safety.get("files_scanned").and_then(Json::as_i64).unwrap_or(0), &safety.get("pickles").and_then(Json::as_i64).unwrap_or(0)]))));
    let findings = arr(safety, "findings");
    if !findings.is_empty() {
        h.push_str(&format!("<table><tr><th>{}</th><th>{}</th><th>{}</th></tr>", esc(&tr("Severity")), esc(&tr("File")), esc(&tr("Finding"))));
        for f in findings {
            let sev = s(f, "severity");
            let scls = match sev {
                "danger" => "danger",
                "review" => "review",
                _ => "info",
            };
            h.push_str(&format!("<tr><td><span class=\"pill {scls}\">{}</span></td><td class=\"mono\">{}</td><td>{}</td></tr>", esc(&severity_word(sev)), esc(s(f, "file")), esc(s(f, "what"))));
        }
        h.push_str("</table>");
    }
    let imports = arr(safety, "imports");
    if !imports.is_empty() {
        h.push_str(&format!("<h3>{}</h3><table><tr><th>{}</th><th>{}</th><th>{}</th><th>{}</th></tr>", esc(&tr("Imports in pickles")), esc(&tr("Severity")), esc(&tr("Import")), esc(&tr("Times")), esc(&tr("File"))));
        for i in imports.iter().take(400) {
            let sev = s(i, "severity");
            let scls = match sev {
                "danger" => "danger",
                "review" => "review",
                _ => "info",
            };
            h.push_str(&format!("<tr><td><span class=\"pill {scls}\">{}</span></td><td class=\"mono\">{}.{}</td><td>{}</td><td class=\"mono\">{}</td></tr>", esc(&severity_word(sev)), esc(s(i, "module")), esc(s(i, "name")), i.get("count").and_then(Json::as_i64).unwrap_or(0), esc(s(i, "file"))));
        }
        h.push_str("</table>");
    }
    h.push_str("</div>");
    // Provenance and licence.
    let lic = card.get("licence").cloned().unwrap_or(Json::Null);
    let commercial = s(&lic, "commercial");
    let ccls = match commercial {
        "yes" => "clean",
        "no" => "danger",
        _ => "review",
    };
    h.push_str(&format!("<h2>{}</h2><div class=\"card\"><div class=\"verdict\">{}</div><p><span class=\"pill {ccls}\">{}</span> <span class=\"note\">{}</span></p>", esc(&tr("Provenance and licence")), esc(&if s(&lic, "id").is_empty() { tr("No licence stated") } else { format!("{} ({})", crate::lang::tr_dyn(s(&lic, "name")), s(&lic, "id")) }), esc(&commercial_words(commercial)), esc(&crate::lang::tr_dyn(s(&lic, "note")))));
    if !s(card, "lineage").is_empty() {
        h.push_str(&format!("<p>{}: <b>{}</b></p>", esc(&tr("Lineage")), esc(s(card, "lineage"))));
    }
    h.push_str(&format!("<table><tr><th>{}</th><th>{}</th><th>{}</th></tr>", esc(&tr("Field")), esc(&tr("Value")), esc(&tr("Read from"))));
    for f in arr(card, "fields") {
        h.push_str(&format!("<tr><td>{}</td><td>{}</td><td class=\"note\">{}</td></tr>", esc(&field_label(s(f, "key"))), esc(&value(f.get("value").unwrap_or(&Json::Null))), esc(s(f, "from"))));
    }
    h.push_str("</table>");
    for w in arr(card, "warnings").iter().filter_map(Json::as_str) {
        h.push_str(&format!("<p class=\"review\">⚠ {}</p>", esc(&crate::lang::tr_dyn(w))));
    }
    h.push_str("</div>");
    // Files.
    h.push_str(&format!("<h2>{}</h2><div class=\"card\"><table><tr><th>{}</th><th>{}</th><th>SHA-256</th><th>{}</th></tr>", esc(&tr("Files and fingerprints")), esc(&tr("File")), esc(&tr("Size")), esc(&tr("Check"))));
    for f in arr(card, "files") {
        let file = s(f, "file");
        let hash = hashes.iter().find(|(n, _)| n == file).map(|(_, h)| h.as_str()).unwrap_or("—");
        let (cls, check) = check_words(hash, s(f, "expected_sha256"));
        h.push_str(&format!("<tr><td class=\"mono\">{}</td><td>{}</td><td class=\"mono\">{}</td><td class=\"{cls}\">{}</td></tr>", esc(file), esc(&crate::util::bytes(f.get("bytes").and_then(Json::as_f64).unwrap_or(0.0))), esc(hash), esc(&check)));
    }
    h.push_str("</table></div>");
    // Annotations on this model (ROADMAP E27).
    let path = s(summary, "path");
    let model = if path.is_empty() { name } else { path };
    if !model.is_empty() {
        let notes = crate::notes::for_model(model);
        if !notes.is_empty() {
            h.push_str(&crate::notes::html_section(&notes));
        }
    }
    h.push_str(&format!("<footer>{}</footer></main></body></html>", esc(&tr("Made by ModelDive from the files on this computer. Licence summaries are a guide, not legal advice: read the licence text."))));
    h
}

pub fn commercial_words(c: &str) -> String {
    tr(match c {
        "yes" => "Commercial use allowed",
        "no" => "No commercial use",
        "conditions" => "Commercial use with conditions",
        _ => "Commercial use unknown",
    })
}

/// Whether a computed hash matches the one the Hub recorded: (css class, words).
pub fn check_words(hash: &str, expected: &str) -> (&'static str, String) {
    if expected.is_empty() {
        ("note", String::new())
    } else if hash.len() != 64 {
        ("note", tr("Hub hash known"))
    } else if hash == expected {
        ("clean", tr("Matches the Hub"))
    } else {
        ("danger", tr("Differs from the Hub"))
    }
}
