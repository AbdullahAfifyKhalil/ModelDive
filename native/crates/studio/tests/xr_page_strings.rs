//! The headset page speaks the app's language: every word it asks `T()` for is one the server
//! sends (`PAGE_STRINGS`, which `lang.rs` holds every table to), and no visible text is written
//! into the page around it. Reads the page's source; nothing is run.

use modeldive_studio::xr::server::PAGE_STRINGS;

const JS: &str = include_str!("../src/xr/client/xr.js");
const HTML: &str = include_str!("../src/xr/client/index.html");

/// Text shown as it is in every language: names, units and formats, not words.
const AS_IS: &[&str] = &["ModelDive", "ModelDive XR", " · ModelDive", " fps · ", "PCA", "UMAP"];

/// One quoted literal: where it starts, its text, and the code just before it.
struct Lit<'a> {
    line: usize,
    text: String,
    before: &'a str,
}

/// The '…' and "…" literals of the script, comments left out.
fn literals(js: &str) -> Vec<Lit<'_>> {
    let mut out = Vec::new();
    for (n, line) in js.lines().enumerate() {
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if line[i..].starts_with("//") && (i == 0 || b[i - 1] != b':') {
                break;
            }
            if b[i] != b'\'' && b[i] != b'"' {
                i += 1;
                while !line.is_char_boundary(i) {
                    i += 1;
                }
                continue;
            }
            let (quote, start) = (b[i], i);
            i += 1;
            while i < b.len() && b[i] != quote {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            let Some(text) = line.get(start + 1..i) else { break };
            out.push(Lit { line: n + 1, text: text.replace("\\'", "'"), before: &line[..start] });
            i += 1;
        }
    }
    out
}

/// Is this literal the first argument of `T(` or `TF(` (also the arms of `T(a ? 'x' : 'y')`)?
fn translated(before: &str) -> bool {
    let mut depth = 0;
    for (i, c) in before.char_indices().rev() {
        match c {
            ')' | ']' => depth += 1,
            '(' | '[' if depth > 0 => depth -= 1,
            '(' => {
                let name = before[..i].rsplit(|c: char| !c.is_alphanumeric() && c != '_' && c != '$').next().unwrap_or("");
                return name == "T" || name == "TF";
            }
            '[' | ',' | ';' | '{' if depth == 0 => return false,
            _ => {}
        }
    }
    false
}

fn has_word(s: &str) -> bool {
    s.split(|c: char| !c.is_alphabetic()).any(|w| w.chars().count() >= 3)
}

#[test]
fn every_page_word_is_sent_to_the_page() {
    let mut missing = Vec::new();
    let mut seen = 0;
    for l in literals(JS) {
        let direct = l.before.ends_with("T(") || l.before.ends_with("TF(");
        if direct && translated(l.before) {
            seen += 1;
            if !PAGE_STRINGS.contains(&l.text.as_str()) {
                missing.push(format!("xr.js:{}: {:?}", l.line, l.text));
            }
        }
    }
    for attr in ["data-t=\"", "data-ph=\"", "aria-label=\""] {
        for (n, line) in HTML.lines().enumerate() {
            for part in line.split(attr).skip(1) {
                let key = part.split('"').next().unwrap_or("").replace("&amp;", "&");
                seen += 1;
                if has_word(&key) && !PAGE_STRINGS.contains(&key.as_str()) {
                    missing.push(format!("index.html:{}: {key:?}", n + 1));
                }
            }
        }
    }
    assert!(seen > 300, "the scan found only {seen} words: has the page's style changed?");
    assert!(missing.is_empty(), "add to PAGE_STRINGS (and every assets/lang/*.tsv):\n{}", missing.join("\n"));
}

#[test]
fn no_visible_text_is_written_into_the_page() {
    // Where the script puts text a person reads.
    const SINKS: &[&str] = &["text: ", "toast(", "textContent = ", ".title = ", ".placeholder = ", "fillText(", "drawKey(", "'aria-label', "];
    let mut bad = Vec::new();
    for l in literals(JS) {
        let phrase = l.text.starts_with(|c: char| c.is_uppercase()) && l.text.trim().contains(' ') && has_word(&l.text);
        let sink = SINKS.iter().filter_map(|s| l.before.rfind(s).map(|i| &l.before[i + s.len()..])).min_by_key(|s| s.len());
        // Directly shown: the statement has not ended between the sink and the text, and the
        // text is not compared, looked up or passed to another call.
        let shown = sink.is_some_and(|s| !s.contains(';') && (s.is_empty() || s.trim_end().ends_with(['+', '?', ',']) || (s.trim_end().ends_with(':') && s.contains('?')))) && has_word(&l.text);
        // Menu rows: their labels and answers start with a capital, the values they set do not
        // (`onOff` translates its name, `openRoom` takes the app's own room id).
        let row = l.before.contains("body.push(") && !l.before.ends_with("onOff(") && !l.before.ends_with("openRoom(") && l.text.split(|c: char| !c.is_alphabetic()).any(|w| w.starts_with(char::is_uppercase) && w.chars().count() >= 3);
        let returned = l.before.trim_end().ends_with("return") && phrase;
        if (shown || row || returned) && !translated(l.before) && !AS_IS.contains(&l.text.as_str()) {
            bad.push(format!("xr.js:{}: {:?}", l.line, l.text));
        }
    }
    // Text between tags whose element does not name its key.
    let body = HTML.split("<body").nth(1).unwrap_or("");
    let body = body.split("<script").next().unwrap_or("");
    for part in body.split('<').skip(1) {
        let Some((tag, text)) = part.split_once('>') else { continue };
        let (tag, text) = (tag.trim(), text.trim());
        if has_word(text) && !tag.contains("data-t=") && !AS_IS.contains(&text) {
            bad.push(format!("index.html: <{tag}>{text}"));
        }
    }
    assert!(bad.is_empty(), "put these through T() / data-t:\n{}", bad.join("\n"));
}
