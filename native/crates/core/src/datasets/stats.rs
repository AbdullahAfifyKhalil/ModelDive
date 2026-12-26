//! What a set of rows looks like: the schema, per-column statistics, class balance, chat shapes,
//! duplicates and the language each text seems to be in.

use std::collections::HashMap;

use super::minhash;
use crate::Json;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColumnType {
    Null,
    Bool,
    Int,
    Float,
    Text,
    List,
    Object,
    Image,
    Audio,
    Mixed,
}

impl ColumnType {
    pub fn name(&self) -> &'static str {
        match self {
            ColumnType::Null => "null",
            ColumnType::Bool => "bool",
            ColumnType::Int => "int",
            ColumnType::Float => "float",
            ColumnType::Text => "text",
            ColumnType::List => "list",
            ColumnType::Object => "struct",
            ColumnType::Image => "image",
            ColumnType::Audio => "audio",
            ColumnType::Mixed => "mixed",
        }
    }
}

/// Is this object a Hugging Face image or audio feature ({bytes, path}, or a path to a file)?
pub fn media_kind(v: &Json) -> Option<ColumnType> {
    let path = v.get("path").and_then(Json::as_str).or_else(|| v.as_str());
    let has_bytes = v.get("bytes").is_some_and(|b| !b.is_null());
    let has_array = v.get("array").is_some();
    if has_array || v.get("sampling_rate").is_some() {
        return Some(ColumnType::Audio);
    }
    let ext = path.and_then(|p| p.rsplit('.').next()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "gif" | "webp" | "bmp" | "tif" | "tiff" | "heic") && (has_bytes || v.as_str().is_some() || v.get("path").is_some()) {
        return Some(ColumnType::Image);
    }
    if matches!(ext.as_str(), "wav" | "mp3" | "m4a" | "flac" | "ogg" | "aac" | "aiff" | "opus") && (has_bytes || v.as_str().is_some() || v.get("path").is_some()) {
        return Some(ColumnType::Audio);
    }
    if has_bytes && v.get("path").is_some() {
        // A {bytes, path} struct with an unknown or missing extension: sniff the bytes.
        if let Some(b) = v.get("bytes").and_then(super::bytes_of) {
            if b.starts_with(&[0xff, 0xd8]) || b.starts_with(b"\x89PNG") || b.starts_with(b"RIFF") && b.get(8..12) == Some(b"WEBP") {
                return Some(ColumnType::Image);
            }
            if b.starts_with(b"RIFF") || b.starts_with(b"ID3") || b.starts_with(b"fLaC") || b.starts_with(&[0xff, 0xfb]) {
                return Some(ColumnType::Audio);
            }
        }
        return Some(ColumnType::Image);
    }
    None
}

pub fn value_type(v: &Json) -> ColumnType {
    match v {
        Json::Null => ColumnType::Null,
        Json::Bool(_) => ColumnType::Bool,
        Json::Int(_) => ColumnType::Int,
        Json::Float(_) => ColumnType::Float,
        Json::Str(s) => media_kind(v).filter(|_| s.len() < 1024).unwrap_or(ColumnType::Text),
        Json::Array(_) => ColumnType::List,
        Json::Object(_) => media_kind(v).unwrap_or(ColumnType::Object),
    }
}

#[derive(Debug, Clone)]
pub struct ColumnInfo {
    pub name: String,
    pub kind: ColumnType,
    pub nulls: usize,
    pub count: usize,
    pub example: String,
    /// Distinct values seen (capped), for label detection.
    pub distinct: usize,
}

impl ColumnInfo {
    pub fn null_percent(&self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            100.0 * self.nulls as f32 / self.count as f32
        }
    }
}

/// A short, one-line rendering of a value.
pub fn brief(v: &Json, max: usize) -> String {
    let s = match v {
        Json::Null => "null".to_string(),
        Json::Str(s) => s.clone(),
        Json::Object(_) if media_kind(v).is_some() => {
            let path = v.get("path").and_then(Json::as_str).unwrap_or("");
            let n = v.get("bytes").and_then(super::bytes_len).unwrap_or(0);
            if n > 0 {
                format!("{} ({} bytes)", if path.is_empty() { "embedded" } else { path }, n)
            } else {
                path.to_string()
            }
        }
        other => other.to_compact(),
    };
    let s = s.replace('\n', " ");
    if s.chars().count() > max {
        let cut: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{cut}…")
    } else {
        s
    }
}

/// Column names and types across the rows (top-level keys only).
pub fn schema(rows: &[Json]) -> Vec<ColumnInfo> {
    let mut order: Vec<String> = Vec::new();
    let mut info: HashMap<String, (ColumnType, usize, usize, String, std::collections::HashSet<String>)> = HashMap::new();
    for row in rows {
        let Some(entries) = row.as_object() else {
            // Rows that are not objects: one column called "value".
            let e = info.entry("value".to_string()).or_insert_with(|| {
                order.push("value".into());
                (ColumnType::Null, 0, 0, String::new(), Default::default())
            });
            note(e, row);
            continue;
        };
        for (k, v) in entries {
            let e = info.entry(k.clone()).or_insert_with(|| {
                order.push(k.clone());
                (ColumnType::Null, 0, 0, String::new(), Default::default())
            });
            note(e, v);
        }
    }
    let n = rows.len();
    order
        .into_iter()
        .map(|name| {
            let (kind, _count, nulls, example, distinct) = info.remove(&name).unwrap();
            let nulls = nulls + n.saturating_sub(_count);
            ColumnInfo { name, kind, nulls, count: n, example, distinct: distinct.len() }
        })
        .collect()
}

fn note(e: &mut (ColumnType, usize, usize, String, std::collections::HashSet<String>), v: &Json) {
    e.1 += 1;
    if v.is_null() {
        e.2 += 1;
        return;
    }
    let t = value_type(v);
    e.0 = match (&e.0, &t) {
        (ColumnType::Null, t) => t.clone(),
        (a, b) if a == b => a.clone(),
        (ColumnType::Int, ColumnType::Float) | (ColumnType::Float, ColumnType::Int) => ColumnType::Float,
        _ => ColumnType::Mixed,
    };
    if e.3.is_empty() {
        e.3 = brief(v, 80);
    }
    if e.4.len() < 200 {
        e.4.insert(brief(v, 64));
    }
}

/// Summary numbers for one column.
#[derive(Debug, Clone, Default)]
pub struct NumericStats {
    pub count: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub histogram: Vec<f32>,
}

pub fn numeric(values: impl Iterator<Item = f64>) -> NumericStats {
    let v: Vec<f64> = values.filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return NumericStats::default();
    }
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64;
    let bins = 24;
    let mut histogram = vec![0f32; bins];
    let span = (max - min).max(1e-12);
    for x in &v {
        let i = (((x - min) / span) * bins as f64).floor().clamp(0.0, (bins - 1) as f64) as usize;
        histogram[i] += 1.0;
    }
    NumericStats { count: v.len(), min, max, mean, std: var.sqrt(), histogram }
}

#[derive(Debug, Clone, Default)]
pub struct TextStats {
    pub chars: NumericStats,
    pub words: NumericStats,
    pub tokens: Option<NumericStats>,
    pub top_words: Vec<(String, usize)>,
    pub exact_duplicates: usize,
    pub near_duplicates: usize,
    pub longest: usize,
    pub shortest: usize,
    pub languages: Vec<(String, usize)>,
    pub empty: usize,
}

const STOP: &[&str] = &["the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that", "this", "for", "on", "with", "as", "are", "was", "be", "by", "at", "from", "i", "you", "he", "she", "we", "they", "not", "but", "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "if", "so", "its", "their", "there", "what", "which", "who", "how", "when", "s", "t"];

/// Statistics over texts (the tokens stats are filled in by the caller when a tokenizer is at hand).
pub fn text(texts: &[String]) -> TextStats {
    if texts.is_empty() {
        return TextStats::default();
    }
    let chars: Vec<usize> = texts.iter().map(|t| t.chars().count()).collect();
    let words_n: Vec<usize> = texts.iter().map(|t| t.split_whitespace().count()).collect();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in texts.iter().take(5000) {
        for w in minhash::words(t) {
            if w.len() > 1 && !STOP.contains(&w.as_str()) && !w.bytes().all(|b| b.is_ascii_digit()) {
                *counts.entry(w).or_default() += 1;
            }
        }
    }
    let mut top: Vec<(String, usize)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.truncate(30);
    let mut seen = std::collections::HashSet::new();
    let exact = texts.iter().filter(|t| !seen.insert(t.trim())).count();
    let near = minhash::near_duplicates(texts, 3, 0.8).len().saturating_sub(exact);
    let longest = chars.iter().enumerate().max_by_key(|(_, c)| **c).map(|(i, _)| i).unwrap_or(0);
    let shortest = chars.iter().enumerate().min_by_key(|(_, c)| **c).map(|(i, _)| i).unwrap_or(0);
    let mut langs: HashMap<&'static str, usize> = HashMap::new();
    for t in texts {
        *langs.entry(language(t)).or_default() += 1;
    }
    let mut languages: Vec<(String, usize)> = langs.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    languages.sort_by_key(|a| std::cmp::Reverse(a.1));
    TextStats {
        chars: numeric(chars.iter().map(|&c| c as f64)),
        words: numeric(words_n.iter().map(|&c| c as f64)),
        tokens: None,
        top_words: top,
        exact_duplicates: exact,
        near_duplicates: near,
        longest,
        shortest,
        languages,
        empty: texts.iter().filter(|t| t.trim().is_empty()).count(),
    }
}

/// A guess at the language from the script of its letters (and a few common words for Latin).
pub fn language(text: &str) -> &'static str {
    let mut counts = [0usize; 12];
    for c in text.chars().take(4000) {
        let u = c as u32;
        let i = match u {
            0x0041..=0x024F if c.is_alphabetic() => 0,
            0x0400..=0x04FF => 1,
            0x0600..=0x06FF | 0x0750..=0x077F => 2,
            0x0590..=0x05FF => 3,
            0x3040..=0x30FF => 4,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => 5,
            0xAC00..=0xD7AF | 0x1100..=0x11FF => 6,
            0x0900..=0x097F => 7,
            0x0E00..=0x0E7F => 8,
            0x0370..=0x03FF => 9,
            0x0980..=0x0DFF => 10,
            _ => continue,
        };
        counts[i] += 1;
    }
    let total: usize = counts.iter().sum();
    if total == 0 {
        return "unknown";
    }
    let (best, n) = counts.iter().enumerate().max_by_key(|(_, c)| **c).unwrap();
    if *n * 2 < total {
        return "mixed";
    }
    match best {
        0 => latin_language(text),
        1 => "Cyrillic (Russian, Ukrainian…)",
        2 => "Arabic script",
        3 => "Hebrew",
        4 => "Japanese",
        5 => "Chinese",
        6 => "Korean",
        7 => "Devanagari (Hindi…)",
        8 => "Thai",
        9 => "Greek",
        _ => "Indic script",
    }
}

fn latin_language(text: &str) -> &'static str {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).take(400).collect();
    let score = |markers: &[&str]| words.iter().filter(|w| markers.contains(w)).count();
    let en = score(&["the", "and", "of", "to", "is", "that", "with", "for", "you", "it"]);
    let es = score(&["el", "la", "de", "que", "los", "las", "por", "una", "para", "es"]);
    let fr = score(&["le", "la", "les", "des", "est", "une", "pour", "dans", "que", "pas"]);
    let de = score(&["der", "die", "und", "das", "ist", "nicht", "ein", "mit", "sich", "ich"]);
    let pt = score(&["não", "uma", "para", "com", "que", "os", "do", "da", "em", "é"]);
    let it = score(&["il", "di", "che", "per", "non", "una", "con", "del", "della", "sono"]);
    let nl = score(&["de", "het", "een", "van", "en", "niet", "dat", "ik", "je", "zijn"]);
    let tr = score(&["bir", "ve", "bu", "için", "ile", "da", "de", "ne", "çok", "ben"]);
    let vi = score(&["của", "và", "là", "có", "không", "được", "trong", "một", "những", "cho"]);
    let id = score(&["yang", "dan", "di", "dengan", "untuk", "ini", "itu", "tidak", "dari", "adalah"]);
    let best = [("English", en), ("Spanish", es), ("French", fr), ("German", de), ("Portuguese", pt), ("Italian", it), ("Dutch", nl), ("Turkish", tr), ("Vietnamese", vi), ("Indonesian", id)].into_iter().max_by_key(|(_, s)| *s).unwrap();
    if best.1 == 0 {
        "Latin script"
    } else {
        best.0
    }
}

/// Which columns look like labels: few distinct values repeated across many rows.
///
/// The likeliest comes first: a column named like a label, then a text or yes / no column (the last
/// one before the others), then the last column, then whole numbers, which are often counts.
pub fn label_columns(columns: &[ColumnInfo]) -> Vec<String> {
    let named = |c: &ColumnInfo| c.name.to_lowercase().split(|x: char| !x.is_alphanumeric()).any(|w| matches!(w, "label" | "labels" | "class" | "target" | "species" | "category" | "outcome" | "y"));
    let last = columns.len().saturating_sub(1);
    let rank = |i: usize, c: &ColumnInfo| match (named(c), matches!(c.kind, ColumnType::Text | ColumnType::Bool), i == last) {
        (true, ..) => 0,
        (_, true, true) => 1,
        (_, true, _) => 2,
        (.., true) => 3,
        _ => 4,
    };
    let mut order: Vec<(usize, &ColumnInfo)> = columns.iter().enumerate().collect();
    order.sort_by_key(|(i, c)| rank(*i, c));
    order
        .into_iter()
        .map(|x| x.1)
        .filter(|c| c.count >= 10 && c.distinct >= 2 && c.distinct <= 50 && (c.distinct as f32) < (c.count as f32).sqrt() * 2.0)
        .filter(|c| matches!(c.kind, ColumnType::Text | ColumnType::Int | ColumnType::Bool) || c.name.to_lowercase().contains("label"))
        .map(|c| c.name.clone())
        .collect()
}

/// Counts of each value in a column, most common first.
pub fn class_balance(rows: &[Json], column: &str) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for r in rows {
        if let Some(v) = r.get(column) {
            *counts.entry(brief(v, 48)).or_default() += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

/// How conversations are laid out in the rows.
#[derive(Debug, Clone, Default)]
pub struct ChatShape {
    /// "messages", "pairs", or "" when none found.
    pub kind: String,
    pub column: String,
    pub response_column: String,
    pub turns: NumericStats,
    pub roles: Vec<(String, usize)>,
    pub system_prompts: usize,
    pub rows_with_chat: usize,
}

const ROLE_KEYS: &[&str] = &["role", "from", "speaker", "sender"];
const CONTENT_KEYS: &[&str] = &["content", "value", "text", "message"];
const PROMPT_KEYS: &[&str] = &["prompt", "instruction", "question", "input", "query", "user", "human"];
const RESPONSE_KEYS: &[&str] = &["response", "output", "answer", "completion", "chosen", "assistant", "gpt", "target"];

pub fn message_role(m: &Json) -> Option<&str> {
    ROLE_KEYS.iter().find_map(|k| m.get(k).and_then(Json::as_str))
}

pub fn message_text(m: &Json) -> String {
    for k in CONTENT_KEYS {
        if let Some(v) = m.get(k) {
            if let Some(s) = v.as_str() {
                return s.to_string();
            }
            if let Some(parts) = v.as_array() {
                return parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str).or_else(|| p.as_str())).collect::<Vec<_>>().join("\n");
            }
        }
    }
    String::new()
}

/// Is this value a list of messages with roles?
pub fn is_messages(v: &Json) -> bool {
    v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|m| message_role(m).is_some()))
}

pub fn chat_shape(rows: &[Json], columns: &[ColumnInfo]) -> ChatShape {
    let mut shape = ChatShape::default();
    // messages[] column.
    let msg_col = columns.iter().find(|c| c.kind == ColumnType::List && rows.iter().filter_map(|r| r.get(&c.name)).take(50).filter(|v| !v.is_null()).all(is_messages) && rows.iter().any(|r| r.get(&c.name).is_some_and(|v| !v.is_null())));
    if let Some(c) = msg_col {
        shape.kind = "messages".into();
        shape.column = c.name.clone();
        let mut turns = Vec::new();
        let mut roles: HashMap<String, usize> = HashMap::new();
        for r in rows {
            let Some(msgs) = r.get(&c.name).and_then(Json::as_array) else { continue };
            shape.rows_with_chat += 1;
            turns.push(msgs.len() as f64);
            if msgs.iter().any(|m| message_role(m).is_some_and(|r| r == "system")) {
                shape.system_prompts += 1;
            }
            for m in msgs {
                *roles.entry(message_role(m).unwrap_or("?").to_string()).or_default() += 1;
            }
        }
        shape.turns = numeric(turns.into_iter());
        shape.roles = roles.into_iter().collect();
        shape.roles.sort_by_key(|a| std::cmp::Reverse(a.1));
        return shape;
    }
    let lower: Vec<(String, String)> = columns.iter().map(|c| (c.name.clone(), c.name.to_lowercase())).collect();
    let p = lower.iter().find(|(_, l)| PROMPT_KEYS.contains(&l.as_str()));
    let r = lower.iter().find(|(_, l)| RESPONSE_KEYS.contains(&l.as_str()));
    if let (Some(p), Some(r)) = (p, r) {
        shape.kind = "pairs".into();
        shape.column = p.0.clone();
        shape.response_column = r.0.clone();
        shape.rows_with_chat = rows.iter().filter(|row| row.get(&p.0).is_some_and(|v| !v.is_null()) && row.get(&r.0).is_some_and(|v| !v.is_null())).count();
        shape.turns = numeric(std::iter::repeat_n(2.0, shape.rows_with_chat));
        shape.roles = vec![("user".into(), shape.rows_with_chat), ("assistant".into(), shape.rows_with_chat)];
        if lower.iter().any(|(_, l)| l == "system") {
            shape.system_prompts = rows.iter().filter(|row| row.get("system").and_then(Json::as_str).is_some_and(|s| !s.is_empty())).count();
        }
        if lower.iter().any(|(_, l)| l == "rejected") {
            shape.kind = "preference".into();
        }
    }
    shape
}

/// Every piece of text in a row, flattened, for searching and contamination checks.
pub fn row_text(row: &Json, out: &mut String) {
    match row {
        Json::Str(s) => {
            out.push_str(s);
            out.push('\n');
        }
        Json::Array(a) => a.iter().for_each(|v| row_text(v, out)),
        Json::Object(o) => {
            if media_kind(row).is_some() {
                return;
            }
            o.iter().for_each(|(_, v)| row_text(v, out))
        }
        _ => {}
    }
}

/// The main text of a row: the longest string column, or the chat's content.
pub fn main_text(row: &Json, preferred: &str) -> String {
    if !preferred.is_empty() {
        if let Some(v) = row.get(preferred) {
            if let Some(s) = v.as_str() {
                return s.to_string();
            }
            if is_messages(v) {
                return v.as_array().unwrap().iter().map(message_text).collect::<Vec<_>>().join("\n");
            }
        }
    }
    let mut best = String::new();
    if let Some(o) = row.as_object() {
        for (_, v) in o {
            if let Some(s) = v.as_str() {
                if s.len() > best.len() {
                    best = s.to_string();
                }
            } else if is_messages(v) {
                let s = v.as_array().unwrap().iter().map(message_text).collect::<Vec<_>>().join("\n");
                if s.len() > best.len() {
                    best = s;
                }
            }
        }
    } else if let Some(s) = row.as_str() {
        best = s.to_string();
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obj;

    #[test]
    fn schema_and_labels() {
        let rows: Vec<Json> = (0..40).map(|i| obj! { "text" => format!("row {i}"), "label" => (i % 3) as i64, "score" => i as f64 / 2.0 }).collect();
        let s = schema(&rows);
        assert_eq!(s.len(), 3);
        assert_eq!(s[1].kind, ColumnType::Int);
        assert_eq!(s[2].kind, ColumnType::Float);
        assert_eq!(label_columns(&s), vec!["label"]);
        assert_eq!(class_balance(&rows, "label")[0].1, 14);
    }

    #[test]
    fn chat_shapes() {
        let rows = vec![obj! { "messages" => Json::Array(vec![obj! { "role" => "system", "content" => "be nice" }, obj! { "role" => "user", "content" => "hi" }, obj! { "role" => "assistant", "content" => "hello" }]) }];
        let s = chat_shape(&rows, &schema(&rows));
        assert_eq!(s.kind, "messages");
        assert_eq!(s.system_prompts, 1);
        assert_eq!(s.turns.mean, 3.0);
        let rows = vec![obj! { "prompt" => "q", "chosen" => "a", "rejected" => "b" }];
        assert_eq!(chat_shape(&rows, &schema(&rows)).kind, "preference");
    }

    #[test]
    fn languages_and_media() {
        assert_eq!(language("The cat sat on the mat and it was happy with the sun"), "English");
        assert_eq!(language("Привет, как дела?"), "Cyrillic (Russian, Ukrainian…)");
        assert_eq!(language("这是一个测试"), "Chinese");
        assert_eq!(media_kind(&obj! { "bytes" => Json::Null, "path" => "cat.jpg" }), Some(ColumnType::Image));
        assert_eq!(media_kind(&Json::Str("a.wav".into())), Some(ColumnType::Audio));
    }
}
