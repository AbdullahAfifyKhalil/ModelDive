//! tokenizer.json normalisers and pre-tokenisers, run the way the `tokenizers` library runs them
//! (on whole strings and lists of pieces; offsets are not tracked).

use modeldive_core::{bail, Json, Result};

use crate::regex::Regex;
use crate::spm::{Piece, PieceType, SentencePiece, SPACE};
use crate::unorm::{self, Form};

pub enum Pattern {
    Text(String),
    Re(Box<Regex>),
}

impl Pattern {
    pub fn regex(r: &str) -> Result<Pattern> {
        Regex::new(r).map(|r| Pattern::Re(Box::new(r))).map_err(|e| modeldive_core::Error::new(format!("Tokenizer pattern {r:?}: {e}")))
    }

    fn from_json(p: Option<&Json>) -> Result<Pattern> {
        let Some(p) = p else { bail!("A tokenizer pattern is missing") };
        if let Some(s) = p.get("String").and_then(Json::as_str) {
            return Ok(Pattern::Text(s.to_string()));
        }
        if let Some(r) = p.get("Regex").and_then(Json::as_str) {
            return Regex::new(r).map(|r| Pattern::Re(Box::new(r))).map_err(|e| modeldive_core::Error::new(format!("Tokenizer pattern {r:?}: {e}")));
        }
        bail!("A tokenizer pattern is neither a string nor a regex")
    }

    /// Matches as char ranges.
    fn find(&self, chars: &[char]) -> Vec<(usize, usize)> {
        match self {
            Pattern::Re(r) => r.find_iter(chars).into_iter().filter(|(a, b)| b > a).collect(),
            Pattern::Text(t) => {
                let needle: Vec<char> = t.chars().collect();
                let mut out = Vec::new();
                if needle.is_empty() {
                    return out;
                }
                let mut i = 0;
                while i + needle.len() <= chars.len() {
                    if chars[i..i + needle.len()] == needle[..] {
                        out.push((i, i + needle.len()));
                        i += needle.len();
                    } else {
                        i += 1;
                    }
                }
                out
            }
        }
    }
}

pub enum Normalizer {
    Sequence(Vec<Normalizer>),
    Form(Form),
    StripAccents,
    Lowercase,
    Replace(Pattern, String),
    Prepend(String),
    Strip { left: bool, right: bool },
    Precompiled(Box<SentencePiece>),
    Bert { clean: bool, chinese: bool, strip_accents: bool, lowercase: bool },
    Nmt,
}

pub fn is_chinese(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// BERT's punctuation: ASCII punctuation or Unicode P*.
pub fn is_bert_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || unorm::is_punctuation(c)
}

fn bert_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | ' ') || unorm::is_space_separator(c)
}

fn bert_control(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\r') && unorm::is_other(c)
}

impl Normalizer {
    pub fn from_json(n: &Json) -> Result<Option<Normalizer>> {
        let flag = |k: &str, d: bool| n.get(k).and_then(Json::as_bool).unwrap_or(d);
        Ok(Some(match n.get("type").and_then(Json::as_str) {
            None => return Ok(None),
            Some("Sequence") => {
                let mut list = Vec::new();
                for x in n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]) {
                    list.extend(Normalizer::from_json(x)?);
                }
                Normalizer::Sequence(list)
            }
            Some("NFD") => Normalizer::Form(Form::Nfd),
            Some("NFC") => Normalizer::Form(Form::Nfc),
            Some("NFKD") => Normalizer::Form(Form::Nfkd),
            Some("NFKC") => Normalizer::Form(Form::Nfkc),
            Some("StripAccents") => Normalizer::StripAccents,
            Some("Lowercase") => Normalizer::Lowercase,
            Some("Replace") => Normalizer::Replace(Pattern::from_json(n.get("pattern"))?, n.get("content").and_then(Json::as_str).unwrap_or("").to_string()),
            Some("Prepend") => Normalizer::Prepend(n.get("prepend").and_then(Json::as_str).unwrap_or("").to_string()),
            Some("Strip") => Normalizer::Strip { left: flag("strip_left", true), right: flag("strip_right", true) },
            Some("Nmt") => Normalizer::Nmt,
            Some("Precompiled") => {
                let blob = n.get("precompiled_charsmap").and_then(Json::as_str).and_then(modeldive_core::datasets::unbase64).unwrap_or_default();
                if blob.is_empty() {
                    return Ok(None);
                }
                let dummy = vec![Piece { text: "<unk>".into(), score: 0.0, kind: PieceType::Unknown }];
                Normalizer::Precompiled(Box::new(SentencePiece::from_parts(dummy, 1, "precompiled".into(), &blob, false, false, false)?))
            }
            Some("BertNormalizer") => {
                let lowercase = flag("lowercase", true);
                let strip_accents = n.get("strip_accents").and_then(Json::as_bool).unwrap_or(lowercase);
                Normalizer::Bert { clean: flag("clean_text", true), chinese: flag("handle_chinese_chars", true), strip_accents, lowercase }
            }
            Some(other) => bail!("The tokenizer normaliser {other:?} is not supported"),
        }))
    }

    pub fn apply(&self, text: &str) -> String {
        match self {
            Normalizer::Sequence(list) => list.iter().fold(text.to_string(), |t, n| n.apply(&t)),
            Normalizer::Form(f) => unorm::normalize(text, *f),
            Normalizer::StripAccents => text.chars().filter(|&c| !unorm::is_mark(c)).collect(),
            Normalizer::Lowercase => text.chars().flat_map(char::to_lowercase).collect(),
            Normalizer::Replace(p, content) => {
                let chars: Vec<char> = text.chars().collect();
                let mut out = String::with_capacity(text.len());
                let mut at = 0;
                for (a, b) in p.find(&chars) {
                    out.extend(&chars[at..a]);
                    out.push_str(content);
                    at = b;
                }
                out.extend(&chars[at..]);
                out
            }
            Normalizer::Prepend(p) => {
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{p}{text}")
                }
            }
            Normalizer::Strip { left, right } => {
                let t = if *left { text.trim_start() } else { text };
                (if *right { t.trim_end() } else { t }).to_string()
            }
            Normalizer::Precompiled(m) => m.map_chars(text),
            Normalizer::Nmt => text
                .chars()
                .filter(|&c| !matches!(c as u32, 0x1..=0x8 | 0xB | 0xE..=0x1F | 0x7F | 0x8F | 0x9F))
                .map(|c| if matches!(c as u32, 0x9 | 0xA | 0xC | 0xD | 0x1680 | 0x200B..=0x200F | 0x2028 | 0x2029 | 0x2581 | 0xFEFF | 0xFFFD) { ' ' } else { c })
                .collect(),
            Normalizer::Bert { clean, chinese, strip_accents, lowercase } => {
                let mut out = String::with_capacity(text.len());
                for c in text.chars() {
                    if *clean && (c == '\0' || c == '\u{FFFD}' || bert_control(c)) {
                        continue;
                    }
                    let c = if *clean && bert_whitespace(c) { ' ' } else { c };
                    if *chinese && is_chinese(c) {
                        out.push(' ');
                        out.push(c);
                        out.push(' ');
                    } else {
                        out.push(c);
                    }
                }
                if *strip_accents {
                    out = unorm::decompose(&out, false).into_iter().filter(|&c| !unorm::is_nonspacing_mark(c)).collect();
                }
                if *lowercase {
                    out = out.chars().flat_map(char::to_lowercase).collect();
                }
                out
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl Behavior {
    fn from_json(v: Option<&Json>, default: Behavior) -> Behavior {
        match v.and_then(Json::as_str) {
            Some("Removed") => Behavior::Removed,
            Some("Isolated") => Behavior::Isolated,
            Some("MergedWithPrevious") => Behavior::MergedWithPrevious,
            Some("MergedWithNext") => Behavior::MergedWithNext,
            Some("Contiguous") => Behavior::Contiguous,
            _ => default,
        }
    }
}

/// Split `chars` at the `matches` (char ranges, in order, not overlapping) the way `tokenizers`
/// does for each behaviour.
pub fn split_matches(chars: &[char], matches: &[(usize, usize)], behavior: Behavior) -> Vec<String> {
    // (range, is_match) covering the whole string.
    let mut parts: Vec<((usize, usize), bool)> = Vec::new();
    let mut at = 0;
    for &(a, b) in matches {
        if a > at {
            parts.push(((at, a), false));
        }
        parts.push(((a, b), true));
        at = b;
    }
    if at < chars.len() {
        parts.push(((at, chars.len()), false));
    }
    split_parts(chars, &parts, behavior)
}

/// Split at the parts flagged as delimiters (`true`), as `tokenizers` does for each behaviour.
pub fn split_parts(chars: &[char], parts: &[((usize, usize), bool)], behavior: Behavior) -> Vec<String> {
    let text = |(a, b): (usize, usize)| chars[a..b].iter().collect::<String>();
    let mut out: Vec<String> = Vec::new();
    match behavior {
        Behavior::Removed => out.extend(parts.iter().filter(|p| !p.1).map(|p| text(p.0))),
        Behavior::Isolated => out.extend(parts.iter().map(|p| text(p.0))),
        Behavior::Contiguous => {
            // Two parts of the same sort side by side are one piece (gaps too, when inverted).
            let mut last = None;
            for &(r, m) in parts {
                match out.last_mut() {
                    Some(prev) if last == Some(m) => prev.push_str(&text(r)),
                    _ => out.push(text(r)),
                }
                last = Some(m);
            }
        }
        Behavior::MergedWithPrevious => {
            let mut last_match = false;
            for &(r, m) in parts {
                match out.last_mut() {
                    Some(prev) if m && !last_match => prev.push_str(&text(r)),
                    _ => out.push(text(r)),
                }
                last_match = m;
            }
        }
        Behavior::MergedWithNext => {
            let mut pending: Option<String> = None;
            for &(r, m) in parts {
                if m {
                    if let Some(p) = pending.take() {
                        out.push(p);
                    }
                    pending = Some(text(r));
                } else {
                    let t = text(r);
                    out.push(match pending.take() {
                        Some(p) => p + &t,
                        None => t,
                    });
                }
            }
            out.extend(pending);
        }
    }
    out.retain(|s| !s.is_empty());
    out
}

fn char_matches(chars: &[char], pred: impl Fn(char) -> bool) -> Vec<(usize, usize)> {
    chars.iter().enumerate().filter(|(_, &c)| pred(c)).map(|(i, _)| (i, i + 1)).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrependScheme {
    Always,
    First,
    Never,
}

pub enum PreTokenizer {
    Sequence(Vec<PreTokenizer>),
    Bert,
    Whitespace,
    WhitespaceSplit,
    Punctuation(Behavior),
    Digits(bool),
    Split { pattern: Pattern, behavior: Behavior, invert: bool },
    Metaspace { replacement: char, scheme: PrependScheme, split: bool },
    CharDelimiter(char),
}

/// `\w` as the `tokenizers` regex engine sees it.
fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || unorm::is_mark(c) || matches!(c, '\u{200C}' | '\u{200D}' | '\u{203F}' | '\u{2040}' | '\u{2054}' | '\u{FE33}' | '\u{FE34}' | '\u{FE4D}'..='\u{FE4F}' | '\u{FF3F}')
}

impl PreTokenizer {
    pub fn from_json(p: &Json) -> Result<Option<PreTokenizer>> {
        Ok(Some(match p.get("type").and_then(Json::as_str) {
            None => return Ok(None),
            Some("Sequence") => {
                let mut list = Vec::new();
                for x in p.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]) {
                    list.extend(PreTokenizer::from_json(x)?);
                }
                PreTokenizer::Sequence(list)
            }
            Some("BertPreTokenizer") => PreTokenizer::Bert,
            Some("Whitespace") => PreTokenizer::Whitespace,
            Some("WhitespaceSplit") => PreTokenizer::WhitespaceSplit,
            Some("Punctuation") => PreTokenizer::Punctuation(Behavior::from_json(p.get("behavior"), Behavior::Isolated)),
            Some("Digits") => PreTokenizer::Digits(p.get("individual_digits").and_then(Json::as_bool).unwrap_or(false)),
            Some("Split") => PreTokenizer::Split { pattern: Pattern::from_json(p.get("pattern"))?, behavior: Behavior::from_json(p.get("behavior"), Behavior::Isolated), invert: p.get("invert").and_then(Json::as_bool).unwrap_or(false) },
            Some("CharDelimiterSplit") => PreTokenizer::CharDelimiter(p.get("delimiter").and_then(Json::as_str).and_then(|s| s.chars().next()).unwrap_or(' ')),
            Some("Metaspace") => {
                let replacement = p.get("replacement").and_then(Json::as_str).and_then(|s| s.chars().next()).unwrap_or('\u{2581}');
                let scheme = match p.get("prepend_scheme").and_then(Json::as_str) {
                    Some("first") => PrependScheme::First,
                    Some("never") => PrependScheme::Never,
                    Some(_) => PrependScheme::Always,
                    None => {
                        if p.get("add_prefix_space").and_then(Json::as_bool).unwrap_or(true) {
                            PrependScheme::Always
                        } else {
                            PrependScheme::Never
                        }
                    }
                };
                PreTokenizer::Metaspace { replacement, scheme, split: p.get("split").and_then(Json::as_bool).unwrap_or(true) }
            }
            Some(other) => bail!("The tokenizer pre-tokeniser {other:?} is not supported here"),
        }))
    }

    /// Split every piece further. `first` says whether the first piece starts the input text.
    pub fn apply(&self, pieces: Vec<String>, first: bool) -> Vec<String> {
        let each = |f: &dyn Fn(&[char], usize) -> Vec<String>| -> Vec<String> {
            pieces
                .iter()
                .enumerate()
                .flat_map(|(i, p)| {
                    let chars: Vec<char> = p.chars().collect();
                    f(&chars, i)
                })
                .collect()
        };
        match self {
            PreTokenizer::Sequence(list) => list.iter().fold(pieces, |acc, p| p.apply(acc, first)),
            PreTokenizer::WhitespaceSplit => each(&|c, _| split_matches(c, &char_matches(c, char::is_whitespace), Behavior::Removed)),
            PreTokenizer::CharDelimiter(d) => each(&|c, _| split_matches(c, &char_matches(c, |x| x == *d), Behavior::Removed)),
            PreTokenizer::Bert => each(&|c, _| {
                split_matches(c, &char_matches(c, char::is_whitespace), Behavior::Removed)
                    .into_iter()
                    .flat_map(|w| {
                        let wc: Vec<char> = w.chars().collect();
                        split_matches(&wc, &char_matches(&wc, is_bert_punctuation), Behavior::Isolated)
                    })
                    .collect()
            }),
            PreTokenizer::Punctuation(b) => each(&|c, _| split_matches(c, &char_matches(c, is_bert_punctuation), *b)),
            PreTokenizer::Digits(individual) => each(&|c, _| split_matches(c, &char_matches(c, char::is_numeric), if *individual { Behavior::Isolated } else { Behavior::Contiguous })),
            PreTokenizer::Whitespace => each(&|c, _| {
                // \w+|[^\w\s]+ kept, everything else (whitespace) dropped.
                let mut out = Vec::new();
                let mut i = 0;
                while i < c.len() {
                    if c[i].is_whitespace() {
                        i += 1;
                        continue;
                    }
                    let word = is_word(c[i]);
                    let start = i;
                    while i < c.len() && !c[i].is_whitespace() && is_word(c[i]) == word {
                        i += 1;
                    }
                    out.push(c[start..i].iter().collect());
                }
                out
            }),
            PreTokenizer::Split { pattern, behavior, invert } => each(&|c, _| {
                let m = pattern.find(c);
                if !*invert {
                    return split_matches(c, &m, *behavior);
                }
                // Inverted: the matches are the pieces and the gaps between them the delimiters;
                // two matches side by side stay two pieces.
                let mut parts = Vec::new();
                let mut at = 0;
                for (a, b) in m {
                    if a > at {
                        parts.push(((at, a), true));
                    }
                    parts.push(((a, b), false));
                    at = b;
                }
                if at < c.len() {
                    parts.push(((at, c.len()), true));
                }
                split_parts(c, &parts, *behavior)
            }),
            PreTokenizer::Metaspace { replacement, scheme, split } => each(&|c, i| {
                let mut s: Vec<char> = c.iter().map(|&x| if x == ' ' { *replacement } else { x }).collect();
                let prepend = match scheme {
                    PrependScheme::Always => true,
                    PrependScheme::First => i == 0 && first,
                    PrependScheme::Never => false,
                };
                if prepend && s.first() != Some(replacement) {
                    s.insert(0, *replacement);
                }
                if *split {
                    split_matches(&s, &char_matches(&s, |x| x == *replacement), Behavior::MergedWithNext)
                } else {
                    vec![s.into_iter().collect()]
                }
            }),
        }
    }
}

/// The Metaspace marker as a string.
pub fn space_marker() -> &'static str {
    SPACE
}
