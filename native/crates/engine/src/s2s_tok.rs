//! Tokenisers of the encoder–decoder runner: Marian's pair of SentencePiece models over one
//! `vocab.json`, any `tokenizer.json` / SentencePiece folder through the shared pipeline
//! (T5, BART, Pegasus, mBART, M2M100, NLLB), and ByT5's bytes. Language codes (mBART `en_XX`,
//! NLLB `eng_Latn`, M2M100 `__en__`, Marian `>>ara<<`) are found in the vocabulary.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{Error, Json, Result};

use crate::enc_tok::EncoderTokenizer;
use crate::spm::SentencePiece;

/// Where the source language code goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LangStyle {
    /// No language codes.
    None,
    /// `text </s> en_XX`, and the target code starts the decoder (mBART cc25).
    Suffix,
    /// `en_XX text </s>`, and the target code is forced as the first written token (mBART-50, M2M100, NLLB).
    Prefix,
    /// Marian multilingual targets: `>>ara<< text` (the code is part of the source text).
    Marian,
}

enum Kind {
    Marian { source: Box<SentencePiece>, target: Box<SentencePiece>, ids: HashMap<String, u32> },
    Pipe(Box<EncoderTokenizer>),
    Bytes,
}

pub struct S2sTokenizer {
    kind: Kind,
    tokens: Vec<String>,
    /// Ids decoding leaves out.
    special: Vec<u32>,
    pub eos: u32,
    pub pad: u32,
    pub unk: u32,
    pub style: LangStyle,
    /// (code, id), in vocabulary order.
    pub languages: Vec<(String, u32)>,
    clean_up: bool,
}

/// fairseq's M2M100 language codes, given ids after the vocabulary in this order.
const M2M100_CODES: &str = "af,am,ar,ast,az,ba,be,bg,bn,br,bs,ca,ceb,cs,cy,da,de,el,en,es,et,fa,ff,fi,fr,fy,ga,gd,gl,gu,ha,he,hi,hr,ht,hu,hy,id,ig,ilo,is,it,ja,jv,ka,kk,km,kn,ko,lb,lg,ln,lo,lt,lv,mg,mk,ml,mn,mr,ms,my,ne,nl,no,ns,oc,or,pa,pl,ps,pt,ro,ru,sd,si,sk,sl,so,sq,sr,ss,su,sv,sw,ta,th,tl,tn,tr,uk,ur,uz,vi,wo,xh,yi,yo,zh,zu";
const WMT21_CODES: &str = "en,ha,is,ja,cs,ru,zh,de";

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or(Json::Null)
}

/// Whether a token looks like a language code: `en_XX`, `eng_Latn`, `__en__`.
fn is_lang_code(t: &str) -> bool {
    let b = t.as_bytes();
    let low = |s: &[u8]| !s.is_empty() && s.iter().all(u8::is_ascii_lowercase);
    if let Some(inner) = t.strip_prefix("__").and_then(|r| r.strip_suffix("__")) {
        return (2..=3).contains(&inner.len()) && low(inner.as_bytes());
    }
    match b.len() {
        5 => low(&b[..2]) && b[2] == b'_' && b[3..].iter().all(u8::is_ascii_uppercase),
        8 => low(&b[..3]) && b[3] == b'_' && b[4].is_ascii_uppercase() && low(&b[5..]),
        _ => false,
    }
}

/// UTF-8 with invalid bytes dropped (Python's `errors="ignore"`, as ByT5 decodes).
fn utf8_ignore(mut b: &[u8]) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(b) {
            Ok(s) => {
                out.push_str(s);
                return out;
            }
            Err(e) => {
                let (ok, rest) = b.split_at(e.valid_up_to());
                out.push_str(std::str::from_utf8(ok).unwrap_or(""));
                match e.error_len() {
                    Some(n) => b = &rest[n..],
                    None => return out,
                }
            }
        }
    }
}

/// transformers' `clean_up_tokenization`.
pub fn clean_up(text: &str) -> String {
    let mut t = text.to_string();
    for (from, to) in [(" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")] {
        t = t.replace(from, to);
    }
    t
}

impl S2sTokenizer {
    /// The tokenizer of a model folder; `model_type` picks Marian's own layout.
    pub fn open(folder: &Path, model_type: &str, config: &Json) -> Result<S2sTokenizer> {
        let tc = read_json(&folder.join("tokenizer_config.json"));
        let get = |key: &str| config.get(key).and_then(Json::as_i64).map(|v| v as u32);
        let class = tc.get("tokenizer_class").and_then(Json::as_str).unwrap_or("").to_string();
        let m2m_files = model_type == "m2m_100" && !folder.join("tokenizer.json").is_file() && folder.join("vocab.json").is_file() && folder.join("sentencepiece.bpe.model").is_file();
        if model_type == "marian" || m2m_files {
            let text = std::fs::read_to_string(folder.join("vocab.json")).map_err(|_| Error::new("The translation model has no vocab.json"))?;
            let mut ids = HashMap::new();
            for (piece, id) in Json::parse(&text)?.as_object().unwrap_or(&[]) {
                if let Some(id) = id.as_i64() {
                    ids.insert(piece.clone(), id as u32);
                }
            }
            let size = ids.values().map(|&i| (i as usize).saturating_add(1)).max().unwrap_or(0);
            if size > 2_000_000 {
                return Err(Error::new(format!("The translation vocabulary size ({size}) exceeds the supported limit")));
            }
            let mut tokens = vec![String::new(); size];
            for (t, &i) in &ids {
                tokens[i as usize] = t.clone();
            }
            let mut languages: Vec<(String, u32)> = ids.iter().filter(|(t, _)| t.starts_with(">>") && t.ends_with("<<") && t.len() > 4).map(|(t, &i)| (t.clone(), i)).collect();
            languages.sort_by_key(|l| l.1);
            if m2m_files {
                // M2M100Tokenizer: `__xx__` codes numbered after the vocabulary.
                let codes = if tc.get("language_codes").and_then(Json::as_str) == Some("wmt21") { WMT21_CODES } else { M2M100_CODES };
                let base = tokens.len() as u32;
                languages = codes.split(',').enumerate().map(|(i, c)| (format!("__{c}__"), base + i as u32)).collect();
                for (c, _) in &languages {
                    tokens.push(c.clone());
                }
                let spm = folder.join("sentencepiece.bpe.model");
                let pad = get("pad_token_id").or_else(|| ids.get("<pad>").copied()).unwrap_or(1);
                let eos = get("eos_token_id").or_else(|| ids.get("</s>").copied()).unwrap_or(2);
                let unk = ids.get("<unk>").copied().unwrap_or(3);
                let mut special: Vec<u32> = vec![eos, pad, unk, ids.get("<s>").copied().unwrap_or(0)];
                special.extend(languages.iter().map(|l| l.1));
                return Ok(S2sTokenizer {
                    kind: Kind::Marian { source: Box::new(SentencePiece::open(&spm)?), target: Box::new(SentencePiece::open(&spm)?), ids },
                    tokens,
                    special,
                    eos,
                    pad,
                    unk,
                    style: LangStyle::Prefix,
                    languages,
                    clean_up: tc.get("clean_up_tokenization_spaces").and_then(Json::as_bool).unwrap_or(false),
                });
            }
            let pad = get("pad_token_id").or_else(|| ids.get("<pad>").copied()).unwrap_or(0);
            let eos = get("eos_token_id").unwrap_or(0);
            let unk = ids.get("<unk>").copied().unwrap_or(1);
            return Ok(S2sTokenizer {
                kind: Kind::Marian { source: Box::new(SentencePiece::open(&folder.join("source.spm"))?), target: Box::new(SentencePiece::open(&folder.join("target.spm"))?), ids },
                tokens,
                special: vec![eos, pad, unk],
                eos,
                pad,
                unk,
                style: if languages.is_empty() { LangStyle::None } else { LangStyle::Marian },
                languages,
                clean_up: tc.get("clean_up_tokenization_spaces").and_then(Json::as_bool).unwrap_or(false),
            });
        }
        let clean_up = tc.get("clean_up_tokenization_spaces").and_then(Json::as_bool).unwrap_or(false);
        if class.starts_with("ByT5") || (!folder.join("tokenizer.json").is_file() && !folder.join("spiece.model").is_file() && model_type == "t5" && config.get("vocab_size").and_then(Json::as_i64) == Some(384)) {
            let mut tokens: Vec<String> = vec!["<pad>".into(), "</s>".into(), "<unk>".into()];
            tokens.extend((0..256u32).map(|b| char::from_u32(b).map(String::from).unwrap_or_default()));
            let extra = config.get("vocab_size").and_then(Json::as_i64).unwrap_or(384) as usize;
            let n = tokens.len();
            tokens.extend((0..extra.saturating_sub(n)).map(|i| format!("<extra_id_{}>", extra - n - 1 - i)));
            return Ok(S2sTokenizer { kind: Kind::Bytes, tokens, special: vec![0, 1, 2], eos: 1, pad: 0, unk: 2, style: LangStyle::None, languages: Vec::new(), clean_up });
        }
        let tok = EncoderTokenizer::open(folder)?;
        let tokens: Vec<String> = (0..tok.vocab_size() as u32).map(|i| tok.token(i).to_string()).collect();
        let id_of = |name: &str| tokens.iter().position(|t| t == name).map(|i| i as u32);
        let eos = get("eos_token_id").or_else(|| id_of("</s>")).unwrap_or(1);
        let pad = get("pad_token_id").unwrap_or(tok.pad);
        let unk = id_of("<unk>").unwrap_or(u32::MAX);
        let mut special = tok.special_ids();
        special.extend([eos, pad]);
        let languages: Vec<(String, u32)> = tok.added_tokens().into_iter().filter(|(t, _, _)| is_lang_code(t)).map(|(t, i, _)| (t, i)).collect();
        let style = if languages.is_empty() {
            LangStyle::None
        } else if model_type == "mbart" && !class.contains("50") {
            LangStyle::Suffix
        } else {
            LangStyle::Prefix
        };
        Ok(S2sTokenizer { kind: Kind::Pipe(Box::new(tok)), tokens, special, eos, pad, unk, style, languages, clean_up })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or("", String::as_str)
    }

    /// The id of a language code (`en` also finds M2M100's `__en__`).
    pub fn lang_id(&self, code: &str) -> Option<u32> {
        let wrapped = format!("__{code}__");
        self.languages.iter().find(|l| l.0 == code || l.0 == wrapped).map(|l| l.1)
    }

    /// Source text to (pieces, ids) with the model's special tokens; `lang` is the source
    /// language code for models that mark it.
    pub fn encode(&self, text: &str, lang: Option<&str>) -> (Vec<String>, Vec<u32>) {
        let ids = match &self.kind {
            Kind::Marian { source, ids, .. } => {
                let mut pieces = Vec::new();
                let mut rest = text;
                if let Some(code) = text.strip_prefix(">>").and_then(|t| t.find("<<").map(|e| &text[..e + 4])) {
                    pieces.push(code.to_string());
                    rest = &text[code.len()..];
                }
                pieces.extend(source.encode_pieces(rest));
                pieces.push("</s>".to_string());
                let mut ids: Vec<u32> = pieces.iter().map(|p| ids.get(p).copied().unwrap_or(self.unk)).collect();
                if let (LangStyle::Prefix, Some(code)) = (self.style, lang.and_then(|l| self.lang_id(l))) {
                    ids.insert(0, code);
                    pieces.insert(0, self.token(code).to_string());
                }
                return (pieces, ids);
            }
            Kind::Bytes => {
                let mut v: Vec<u32> = text.bytes().map(|b| b as u32 + 3).collect();
                v.push(self.eos);
                v
            }
            Kind::Pipe(t) => match (self.style, lang.and_then(|l| self.lang_id(l))) {
                (LangStyle::Suffix, Some(code)) => {
                    let mut v = t.body(text);
                    v.extend([self.eos, code]);
                    v
                }
                (LangStyle::Prefix, Some(code)) => {
                    let mut v = vec![code];
                    v.extend(t.body(text));
                    v.push(self.eos);
                    v
                }
                _ => t.encode(text, None).ids,
            },
        };
        let pieces = ids.iter().map(|&i| self.token(i).to_string()).collect();
        (pieces, ids)
    }

    /// A translation's ids as the model would write them: Marian cuts the target with a table of its own.
    pub fn encode_target(&self, text: &str, lang: Option<&str>) -> Vec<u32> {
        match &self.kind {
            Kind::Marian { target, ids, .. } if self.style != LangStyle::Prefix => {
                target.encode_pieces(text).iter().map(|p| ids.get(p).copied().unwrap_or(self.unk)).chain([self.eos]).collect()
            }
            _ => self.encode(text, lang).1,
        }
    }

    /// Written ids to text (special tokens left out).
    pub fn decode(&self, ids: &[u32]) -> String {
        let text = match &self.kind {
            Kind::Marian { target, .. } => {
                let pieces: Vec<&str> = ids.iter().filter(|i| !self.special.contains(i)).map(|&i| self.token(i)).collect();
                target.decode_pieces(&pieces)
            }
            Kind::Bytes => {
                let bytes: Vec<u8> = ids.iter().filter(|&&i| (3..259).contains(&i)).map(|&i| (i - 3) as u8).collect();
                utf8_ignore(&bytes)
            }
            Kind::Pipe(t) => t.decode(ids, &self.special),
        };
        if self.clean_up {
            clean_up(&text)
        } else {
            text
        }
    }

    /// A token as the views show it (`▁` / `Ġ` as a space).
    pub fn display(&self, id: u32) -> String {
        match &self.kind {
            Kind::Pipe(t) => t.display(id),
            _ => self.token(id).replace('\u{2581}', " "),
        }
    }
}
