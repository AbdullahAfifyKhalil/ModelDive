//! The text of each token in a model's vocabulary, so rows of an embedding table can be named.

use std::collections::HashMap;
use std::path::Path;

use crate::{Json, Source};

const MAX_BYTES: u64 = 64 << 20;

/// The vocabulary in a `tokenizer.json`, indexed by token id.
pub fn tokens_from_json(data: &Json) -> Option<Vec<String>> {
    let mut tokens: HashMap<usize, String> = HashMap::new();
    match data.at(&["model", "vocab"]) {
        Some(Json::Object(entries)) => {
            // BPE and WordPiece: token -> id
            for (token, id) in entries {
                if let Some(id) = id.as_i64() {
                    tokens.insert(id as usize, token.clone());
                }
            }
        }
        Some(Json::Array(items)) => {
            // Unigram: [token, score] in id order
            for (id, item) in items.iter().enumerate() {
                if let Some(token) = item.as_array().and_then(|p| p.first()).and_then(Json::as_str) {
                    tokens.insert(id, token.to_string());
                }
            }
        }
        _ => {}
    }
    for added in data.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
        if let (Some(id), Some(content)) = (added.get("id").and_then(Json::as_i64), added.get("content").and_then(Json::as_str)) {
            tokens.insert(id as usize, content.to_string());
        }
    }
    let max = *tokens.keys().max()?;
    Some((0..=max).map(|i| tokens.remove(&i).unwrap_or_default()).collect())
}

fn small_file(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    (meta.is_file() && meta.len() <= MAX_BYTES).then(|| std::fs::read_to_string(path).ok()).flatten()
}

/// The vocabulary stored beside a model, indexed by token id.
pub fn load_tokens(folder: &Path) -> Option<Vec<String>> {
    if let Some(text) = small_file(&folder.join("tokenizer.json")) {
        return Json::parse(&text).ok().and_then(|data| tokens_from_json(&data));
    }
    if let Some(text) = small_file(&folder.join("vocab.json")) {
        let Json::Object(entries) = Json::parse(&text).ok()? else { return None };
        let by_id: HashMap<usize, String> = entries.into_iter().filter_map(|(t, id)| id.as_i64().map(|id| (id as usize, t))).collect();
        let max = *by_id.keys().max()?;
        return Some((0..=max).map(|i| by_id.get(&i).cloned().unwrap_or_default()).collect());
    }
    small_file(&folder.join("vocab.txt")).map(|text| text.lines().map(str::to_string).collect())
}

/// The vocabulary for a model: tokenizer files beside it, else one stored in the weights file.
pub fn tokens(source: &dyn Source) -> Option<Vec<String>> {
    load_tokens(&source.folder()).or_else(|| source.embedded_tokens())
}

/// Why a folder's vocabulary cannot be read, in words for the user, or `None` if it can.
pub fn diagnose(folder: &Path) -> Option<String> {
    let name = crate::source::display_name(folder);
    let tokenizer = folder.join("tokenizer.json");
    if tokenizer.is_file() {
        let ok = std::fs::read_to_string(&tokenizer).ok().is_some_and(|t| Json::parse(&t).is_ok());
        if ok {
            return None;
        }
        let size = std::fs::metadata(&tokenizer).map(|m| m.len()).unwrap_or(0);
        return Some(format!(
            "tokenizer.json in {name} is damaged: it stops partway through, after {size} bytes. That usually means its download was interrupted."
        ));
    }
    if folder.join("vocab.json").is_file() || folder.join("vocab.txt").is_file() {
        return None;
    }
    if folder.join("tokenizer_config.json").is_file() {
        return Some(format!(
            "{name} has no tokenizer.json, the file that lists the model's tokens. Its tokenizer_config.json is there, so the download was probably interrupted."
        ));
    }
    Some(format!("There are no tokenizer files beside the weights in {name}."))
}

/// The byte each stand-in character of a GPT-2 style byte-level vocabulary represents.
fn byte_alphabet() -> HashMap<char, u8> {
    let mut kept: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut characters = kept.clone();
    let mut extra = 0;
    for byte in 0..256u32 {
        if !kept.contains(&byte) {
            kept.push(byte);
            characters.push(256 + extra);
            extra += 1;
        }
    }
    kept.into_iter().zip(characters).filter_map(|(b, c)| char::from_u32(c).map(|c| (c, b as u8))).collect()
}

fn from_bytes(token: &str, alphabet: &HashMap<char, u8>) -> String {
    if token.is_ascii() || !token.chars().all(|c| alphabet.contains_key(&c)) {
        return token.to_string();
    }
    let bytes: Vec<u8> = token.chars().map(|c| alphabet[&c]).collect();
    String::from_utf8(bytes).unwrap_or_else(|_| token.to_string())
}

/// Tokens as a person would want to see them: real characters, spaces shown as a dot.
pub struct Readable {
    alphabet: HashMap<char, u8>,
}

impl Default for Readable {
    fn default() -> Self {
        Readable { alphabet: byte_alphabet() }
    }
}

impl Readable {
    pub fn show(&self, token: &str) -> String {
        let text = from_bytes(token, &self.alphabet)
            .replace(['Ġ', '▁'], "·")
            .replace('Ċ', "↵")
            .replace(' ', "·")
            .replace('\n', "↵");
        if text.is_empty() {
            "∅".into()
        } else {
            text
        }
    }
}

/// The vocabulary as names for a table of `rows` rows, or `None` if the table is not one row per token.
/// Tables are often rounded up a little past the vocabulary; spare rows are named as such.
pub fn for_rows(tokens: Option<&[String]>, rows: usize) -> Option<Vec<String>> {
    let tokens = tokens?;
    if tokens.is_empty() || rows < tokens.len() || rows as f64 > tokens.len() as f64 * 1.05 {
        return None;
    }
    let mut out = tokens.to_vec();
    out.extend((tokens.len()..rows).map(|i| format!("<unused row {i}>")));
    Some(out)
}
