//! CLIP's byte-pair tokenizer: lower case, whitespace folded, the text cut into words by CLIP's
//! pattern, each word's bytes mapped to GPT-2's printable stand-ins, `</w>` stuck to the last
//! symbol of every word, merges applied by rank, then `<|startoftext|> … <|endoftext|>`.
//!
//! Read from a `tokenizer.json` (transformers), `vocab.json` + `merges.txt` (the older slow
//! files) or open_clip's `bpe_simple_vocab_16e6.txt(.gz)`. open_clip runs `ftfy` and HTML
//! unescaping over the text first; the parts of that which change ordinary text are done here
//! (`repair`: entities, Latin ligatures, full-width forms, curly quotes), not the repair of
//! wrongly decoded bytes (mojibake).

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, Error, Json, Result};

use crate::tok_pipe::{Behavior, Normalizer, Pattern, PreTokenizer};

const SPLIT: &str = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";
/// open_clip's pattern: the same without the special tokens (its own are spelled differently).
const OPEN_CLIP_SPLIT: &str = r"<start_of_text>|<end_of_text>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";
pub const START: &str = "<|startoftext|>";
pub const END: &str = "<|endoftext|>";

pub struct ClipBpe {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    merges: HashMap<(String, String), usize>,
    normalizer: Normalizer,
    split: PreTokenizer,
    suffix: String,
    pub bos: u32,
    pub eos: u32,
    unk: Option<u32>,
    bytes: [char; 256],
    /// open_clip's text clean-up (and its special tokens are not looked for in the text).
    open_clip: bool,
}

/// HTML entities as Python's `html.unescape` reads the common ones.
fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest[1..].find(';').map(|e| e + 1).filter(|&e| e <= 10);
        let decoded = end.and_then(|e| {
            let name = &rest[1..e];
            let c = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ if name.starts_with("#x") || name.starts_with("#X") => u32::from_str_radix(&name[2..], 16).ok().and_then(char::from_u32),
                _ if name.starts_with('#') => name[1..].parse().ok().and_then(char::from_u32),
                _ => None,
            };
            c.map(|c| (c, e + 1))
        });
        match decoded {
            Some((c, len)) => {
                out.push(c);
                rest = &rest[len..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// What ftfy's default fixes do to ordinary text: Latin ligatures spelled out, full-width
/// ASCII made plain, curly quotes made straight, then NFC.
pub fn repair(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{FB00}' => out.push_str("ff"),
            '\u{FB01}' => out.push_str("fi"),
            '\u{FB02}' => out.push_str("fl"),
            '\u{FB03}' => out.push_str("ffi"),
            '\u{FB04}' => out.push_str("ffl"),
            '\u{FB05}' | '\u{FB06}' => out.push_str("st"),
            '\u{0132}' => out.push_str("IJ"),
            '\u{0133}' => out.push_str("ij"),
            '\u{FF01}'..='\u{FF5E}' => out.push(char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)),
            '\u{3000}' => out.push(' '),
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => out.push('"'),
            _ => out.push(c),
        }
    }
    crate::unorm::normalize(&out, crate::unorm::Form::Nfc)
}

fn standard_normalizer() -> Result<Normalizer> {
    Ok(Normalizer::Sequence(vec![
        Normalizer::Form(crate::unorm::Form::Nfc),
        Normalizer::Replace(Pattern::regex(r"\s+")?, " ".into()),
        Normalizer::Lowercase,
        Normalizer::Strip { left: true, right: true },
    ]))
}

fn standard_split() -> Result<PreTokenizer> {
    Ok(PreTokenizer::Split { pattern: Pattern::regex(SPLIT)?, behavior: Behavior::Removed, invert: true })
}

/// The pre-tokeniser stages that are not byte-level (that one is done here).
fn without_byte_level(p: &Json) -> Json {
    if p.get("type").and_then(Json::as_str) == Some("Sequence") {
        let kept: Vec<Json> = p.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]).iter().filter(|x| x.get("type").and_then(Json::as_str) != Some("ByteLevel")).cloned().collect();
        return modeldive_core::obj! { "type" => "Sequence", "pretokenizers" => Json::Array(kept) };
    }
    if p.get("type").and_then(Json::as_str) == Some("ByteLevel") {
        return Json::Null;
    }
    p.clone()
}

impl ClipBpe {
    /// Whether a tokenizer.json is CLIP's (BPE with the `</w>` word suffix).
    pub fn is_clip(data: &Json) -> bool {
        data.at(&["model", "end_of_word_suffix"]).and_then(Json::as_str).is_some_and(|s| !s.is_empty())
    }

    /// From the files in a folder.
    pub fn open(folder: &Path) -> Result<ClipBpe> {
        if let Ok(text) = std::fs::read_to_string(folder.join("tokenizer.json")) {
            return ClipBpe::from_json(&Json::parse(&text)?);
        }
        if let (Ok(v), Ok(m)) = (std::fs::read_to_string(folder.join("vocab.json")), std::fs::read_to_string(folder.join("merges.txt"))) {
            let vocab = Json::parse(&v)?;
            let mut map = HashMap::new();
            for (t, id) in vocab.as_object().unwrap_or(&[]) {
                if let Some(i) = id.as_i64() {
                    map.insert(t.clone(), i as u32);
                }
            }
            let merges = m.lines().filter(|l| !l.starts_with("#version") && !l.is_empty()).filter_map(|l| l.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
            return ClipBpe::build(map, merges, standard_normalizer()?, standard_split()?, "</w>".into());
        }
        for name in ["bpe_simple_vocab_16e6.txt", "bpe_simple_vocab_16e6.txt.gz"] {
            if let Ok(bytes) = std::fs::read(folder.join(name)) {
                let text = if name.ends_with(".gz") { modeldive_core::datasets::compress::gzip(&bytes, 0)? } else { bytes };
                let mut t = ClipBpe::from_simple_vocab(&String::from_utf8_lossy(&text))?;
                t.open_clip = true;
                t.split = PreTokenizer::Split { pattern: Pattern::regex(OPEN_CLIP_SPLIT)?, behavior: Behavior::Removed, invert: true };
                return Ok(t);
            }
        }
        Err(Error::new("No CLIP tokenizer (tokenizer.json, vocab.json + merges.txt, or bpe_simple_vocab_16e6.txt.gz) beside the model"))
    }

    pub fn from_json(data: &Json) -> Result<ClipBpe> {
        let m = data.get("model").ok_or_else(|| Error::new("tokenizer.json has no model"))?;
        let mut vocab = HashMap::new();
        for (t, id) in m.get("vocab").and_then(Json::as_object).unwrap_or(&[]) {
            if let Some(i) = id.as_i64() {
                vocab.insert(t.clone(), i as u32);
            }
        }
        for a in data.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            if let (Some(c), Some(i)) = (a.get("content").and_then(Json::as_str), a.get("id").and_then(Json::as_i64)) {
                vocab.insert(c.to_string(), i as u32);
            }
        }
        let merges = m
            .get("merges")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(|x| match x {
                Json::Str(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                Json::Array(p) if p.len() == 2 => Some((p[0].as_str()?.to_string(), p[1].as_str()?.to_string())),
                _ => None,
            })
            .collect();
        let normalizer = match data.get("normalizer").filter(|n| !n.is_null()) {
            Some(n) => Normalizer::from_json(n)?.unwrap_or(Normalizer::Sequence(Vec::new())),
            None => standard_normalizer()?,
        };
        let split = match data.get("pre_tokenizer").map(without_byte_level).filter(|p| !p.is_null()) {
            Some(p) => PreTokenizer::from_json(&p)?.unwrap_or(standard_split()?),
            None => standard_split()?,
        };
        let suffix = m.get("end_of_word_suffix").and_then(Json::as_str).unwrap_or("</w>").to_string();
        let mut t = ClipBpe::build(vocab, merges, normalizer, split, suffix)?;
        t.unk = m.get("unk_token").and_then(Json::as_str).and_then(|u| t.vocab.get(u).copied());
        Ok(t)
    }

    /// open_clip's vocabulary file: a version line, then merges; the vocabulary is the 256 byte
    /// symbols, the same with `</w>`, every merge, then the two special tokens.
    pub fn from_simple_vocab(text: &str) -> Result<ClipBpe> {
        let merges: Vec<(String, String)> = text.lines().skip(1).take(49152 - 256 - 2).filter_map(|l| l.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
        let bytes = crate::tokenizer::byte_alphabet();
        // bytes_to_unicode's order: printable ranges first, then the rest.
        let mut order: Vec<u8> = (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let rest: Vec<u8> = (0..=255u8).filter(|b| !order.contains(b)).collect();
        order.extend(rest);
        let mut list: Vec<String> = order.iter().map(|&b| bytes[b as usize].to_string()).collect();
        let with: Vec<String> = list.iter().map(|s| format!("{s}</w>")).collect();
        list.extend(with);
        list.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        list.push(START.into());
        list.push(END.into());
        let vocab = list.into_iter().enumerate().map(|(i, s)| (s, i as u32)).collect();
        ClipBpe::build(vocab, merges, standard_normalizer()?, standard_split()?, "</w>".into())
    }

    fn build(vocab: HashMap<String, u32>, merges: Vec<(String, String)>, normalizer: Normalizer, split: PreTokenizer, suffix: String) -> Result<ClipBpe> {
        let (Some(&bos), Some(&eos)) = (vocab.get(START), vocab.get(END)) else { bail!("The CLIP vocabulary has no {START} / {END} tokens") };
        let size = vocab.values().map(|&i| (i as usize).saturating_add(1)).max().unwrap_or(0);
        if size > 2_000_000 {
            bail!("The CLIP vocabulary size ({size}) exceeds the supported limit");
        }
        let mut tokens = vec![String::new(); size];
        for (t, &i) in &vocab {
            tokens[i as usize] = t.clone();
        }
        let mut ranks = HashMap::new();
        for (r, m) in merges.into_iter().enumerate() {
            ranks.entry(m).or_insert(r);
        }
        Ok(ClipBpe { vocab, tokens, merges: ranks, normalizer, split, suffix, bos, eos, unk: None, bytes: crate::tokenizer::byte_alphabet(), open_clip: false })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or("", String::as_str)
    }

    /// A token as readable text (`</w>` as a space after the word).
    pub fn display(&self, id: u32) -> String {
        let t = self.token(id);
        if id == self.bos || id == self.eos {
            return t.to_string();
        }
        let rev: HashMap<char, u8> = self.bytes.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let (body, end) = match t.strip_suffix(self.suffix.as_str()) {
            Some(b) => (b, true),
            None => (t, false),
        };
        let raw: Vec<u8> = body.chars().filter_map(|c| rev.get(&c).copied()).collect();
        let mut s = String::from_utf8_lossy(&raw).into_owned();
        if end {
            s.push(' ');
        }
        s
    }

    fn word(&self, piece: &str, out: &mut Vec<u32>) {
        if !self.open_clip && (piece == START || piece == END) {
            out.extend(self.vocab.get(piece));
            return;
        }
        if self.open_clip && (piece == "<start_of_text>" || piece == "<end_of_text>") {
            out.push(if piece == "<start_of_text>" { self.bos } else { self.eos });
            return;
        }
        let mut symbols: Vec<String> = piece.bytes().map(|b| self.bytes[b as usize].to_string()).collect();
        if let Some(last) = symbols.last_mut() {
            last.push_str(&self.suffix);
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let next = symbols.remove(i + 1);
            symbols[i].push_str(&next);
        }
        for s in symbols {
            match self.vocab.get(&s) {
                Some(&id) => out.push(id),
                None => out.extend(self.unk),
            }
        }
    }

    /// The id of a vocabulary entry.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// The ids of a text without the start and end tokens.
    pub fn body(&self, text: &str) -> Vec<u32> {
        let normal = if self.open_clip { self.normalizer.apply(&repair(&unescape(&unescape(text)))) } else { self.normalizer.apply(text) };
        let mut out = Vec::new();
        for piece in self.split.apply(vec![normal], true) {
            if !piece.is_empty() {
                self.word(&piece, &mut out);
            }
        }
        out
    }

    /// `<|startoftext|> text <|endoftext|>`, cut to `max_len` tokens (the end token kept).
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<u32> {
        let mut body = self.body(text);
        body.truncate(max_len.saturating_sub(2));
        let mut ids = vec![self.bos];
        ids.extend(body);
        ids.push(self.eos);
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_vocab_layout_and_suffix_merges() {
        // A two-merge vocabulary: "a b</w>" then "c ab</w>".
        let t = ClipBpe::from_simple_vocab("#version: 0.2\na b</w>\nc ab</w>\n").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(t.vocab_size(), 512 + 2 + 2);
        let ids = t.encode("  CAB ", 77);
        assert_eq!(ids.len(), 3);
        assert_eq!(t.token(ids[1]), "cab</w>");
        assert_eq!(ids[0], t.bos);
        assert_eq!(*ids.last().unwrap_or(&0), t.eos);
    }
}
