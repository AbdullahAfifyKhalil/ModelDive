//! Turning text into token ids and back, from a Hugging Face `tokenizer.json`.
//!
//! Every model ModelDive runs uses byte-pair encoding, in one of two flavours: byte-level (GPT-2,
//! Llama 3, Qwen, gpt-oss) or with a `▁` space marker and byte fallback (Llama 2, Gemma). Both are
//! implemented here from the file's own description, so the ids match the model's own tokenizer.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, Error, Json, Result};

use crate::regex::Regex;

const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

#[derive(Debug, Clone)]
enum Normalizer {
    Replace(String, String),
    Prepend(String),
    Lowercase,
    Sequence(Vec<Normalizer>),
    /// Unicode composition forms; text typed in is nearly always composed already.
    Nothing,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Behavior {
    Isolated,
    Removed,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

#[derive(Debug, Clone)]
enum Pattern {
    Literal(String),
    Regex(Regex),
}

#[derive(Debug, Clone)]
enum PreTokenizer {
    ByteLevel { prefix_space: bool, regex: Option<Regex> },
    Split { pattern: Pattern, behavior: Behavior, invert: bool },
    Metaspace { replacement: char, prefix: bool, split: bool },
    Digits(bool),
    Whitespace,
    WhitespaceSplit,
    Punctuation,
    Sequence(Vec<PreTokenizer>),
}

#[derive(Debug, Clone)]
enum Decoder {
    ByteLevel,
    Replace(String, String),
    ByteFallback,
    Fuse,
    Strip(char, usize, usize),
    Metaspace { replacement: char, prefix: bool },
    Sequence(Vec<Decoder>),
}

#[derive(Debug, Clone)]
struct Added {
    id: u32,
    content: String,
    special: bool,
    lstrip: bool,
    rstrip: bool,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_fallback: bool,
    ignore_merges: bool,
    unk: Option<u32>,
    added: Vec<Added>,
    normalizer: Option<Normalizer>,
    pre: Option<PreTokenizer>,
    decoder: Option<Decoder>,
    /// Ids the post-processor puts before and after a single text.
    template: (Vec<u32>, Vec<u32>),
    pub bos: Option<u32>,
    /// The start token the model names, whether or not encoding adds it (chat templates write it).
    pub start_token: Option<u32>,
    pub eos: Vec<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// RWKV World models: the byte trie replaces everything above.
    world: Option<std::sync::Arc<crate::rwkv_tok::World>>,
}

/// GPT-2's map from bytes to printable stand-in characters.
pub(crate) fn byte_alphabet() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        let keep = (b'!' as u32..=b'~' as u32).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        table[b as usize] = if keep {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

fn text_of(v: Option<&Json>) -> String {
    match v {
        Some(Json::Str(s)) => s.clone(),
        Some(o @ Json::Object(_)) => o.get("String").and_then(Json::as_str).or_else(|| o.get("Regex").and_then(Json::as_str)).unwrap_or("").to_string(),
        _ => String::new(),
    }
}

fn parse_normalizer(n: &Json) -> Result<Option<Normalizer>> {
    if n.is_null() {
        return Ok(None);
    }
    Ok(Some(match n.get("type").and_then(Json::as_str).unwrap_or("") {
        "Replace" => Normalizer::Replace(text_of(n.get("pattern")), n.get("content").and_then(Json::as_str).unwrap_or("").to_string()),
        "Prepend" => Normalizer::Prepend(n.get("prepend").and_then(Json::as_str).unwrap_or("").to_string()),
        "Lowercase" => Normalizer::Lowercase,
        "Sequence" => Normalizer::Sequence(
            n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| parse_normalizer(x).transpose()).collect::<Result<_>>()?,
        ),
        "NFC" | "NFKC" | "NFD" | "NFKD" | "Strip" | "StripAccents" => Normalizer::Nothing,
        other => bail!("The tokenizer uses a {other} normalizer, which ModelDive does not support yet"),
    }))
}

fn regex(pattern: &str) -> Result<Regex> {
    Regex::new(pattern).map_err(|e| Error::new(format!("The tokenizer's splitting pattern is not supported ({e})")))
}

fn parse_pre(p: &Json) -> Result<Option<PreTokenizer>> {
    if p.is_null() {
        return Ok(None);
    }
    Ok(Some(match p.get("type").and_then(Json::as_str).unwrap_or("") {
        "ByteLevel" => PreTokenizer::ByteLevel {
            prefix_space: p.get("add_prefix_space").and_then(Json::as_bool).unwrap_or(false),
            regex: if p.get("use_regex").and_then(Json::as_bool).unwrap_or(true) { Some(regex(GPT2_PATTERN)?) } else { None },
        },
        "Split" => {
            let pattern = match p.get("pattern") {
                Some(o) if o.get("Regex").is_some() => Pattern::Regex(regex(&text_of(Some(o)))?),
                other => Pattern::Literal(text_of(other)),
            };
            let behavior = match p.get("behavior").and_then(Json::as_str).unwrap_or("Isolated") {
                "Removed" => Behavior::Removed,
                "MergedWithPrevious" => Behavior::MergedWithPrevious,
                "MergedWithNext" => Behavior::MergedWithNext,
                "Contiguous" => Behavior::Contiguous,
                _ => Behavior::Isolated,
            };
            PreTokenizer::Split { pattern, behavior, invert: p.get("invert").and_then(Json::as_bool).unwrap_or(false) }
        }
        "Metaspace" => PreTokenizer::Metaspace {
            replacement: p.get("replacement").and_then(Json::as_str).and_then(|s| s.chars().next()).unwrap_or('▁'),
            prefix: match p.get("prepend_scheme").and_then(Json::as_str) {
                Some(s) => s != "never",
                None => p.get("add_prefix_space").and_then(Json::as_bool).unwrap_or(true),
            },
            split: p.get("split").and_then(Json::as_bool).unwrap_or(true),
        },
        "Digits" => PreTokenizer::Digits(p.get("individual_digits").and_then(Json::as_bool).unwrap_or(false)),
        "Whitespace" => PreTokenizer::Whitespace,
        "WhitespaceSplit" => PreTokenizer::WhitespaceSplit,
        "Punctuation" => PreTokenizer::Punctuation,
        "Sequence" => PreTokenizer::Sequence(
            p.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| parse_pre(x).transpose()).collect::<Result<_>>()?,
        ),
        other => bail!("The tokenizer uses a {other} pre-tokenizer, which ModelDive does not support yet"),
    }))
}

fn parse_decoder(d: &Json) -> Option<Decoder> {
    if d.is_null() {
        return None;
    }
    Some(match d.get("type").and_then(Json::as_str).unwrap_or("") {
        "ByteLevel" => Decoder::ByteLevel,
        "Replace" => Decoder::Replace(text_of(d.get("pattern")), d.get("content").and_then(Json::as_str).unwrap_or("").to_string()),
        "ByteFallback" => Decoder::ByteFallback,
        "Fuse" => Decoder::Fuse,
        "Strip" => Decoder::Strip(
            d.get("content").and_then(Json::as_str).and_then(|s| s.chars().next()).unwrap_or(' '),
            d.get("start").and_then(Json::as_i64).unwrap_or(0) as usize,
            d.get("stop").and_then(Json::as_i64).unwrap_or(0) as usize,
        ),
        "Metaspace" => Decoder::Metaspace {
            replacement: d.get("replacement").and_then(Json::as_str).and_then(|s| s.chars().next()).unwrap_or('▁'),
            prefix: d.get("prepend_scheme").and_then(Json::as_str) != Some("never"),
        },
        "Sequence" => Decoder::Sequence(d.get("decoders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(parse_decoder).collect()),
        _ => return None,
    })
}

/// Split `piece` by a pattern according to a behaviour, as the tokenizers library does.
fn split_by(piece: &str, pattern: &Pattern, behavior: Behavior, invert: bool) -> Vec<String> {
    let chars: Vec<char> = piece.chars().collect();
    let mut matches: Vec<(usize, usize)> = match pattern {
        Pattern::Regex(r) => r.find_iter(&chars),
        Pattern::Literal(lit) => {
            let lit: Vec<char> = lit.chars().collect();
            let mut out = Vec::new();
            let mut i = 0;
            while !lit.is_empty() && i + lit.len() <= chars.len() {
                if chars[i..i + lit.len()] == lit[..] {
                    out.push((i, i + lit.len()));
                    i += lit.len();
                } else {
                    i += 1;
                }
            }
            out
        }
    };
    // Mark every char as matched or not, then cut.
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    let mut at = 0;
    if invert {
        let mut inverted = Vec::new();
        for &(a, b) in &matches {
            if a > at {
                inverted.push((at, a));
            }
            at = b;
        }
        if at < chars.len() {
            inverted.push((at, chars.len()));
        }
        matches = inverted;
        at = 0;
    }
    for &(a, b) in &matches {
        if a > at {
            spans.push((at, a, false));
        }
        spans.push((a, b, true));
        at = b;
    }
    if at < chars.len() {
        spans.push((at, chars.len(), false));
    }
    let text = |a: usize, b: usize| chars[a..b].iter().collect::<String>();
    let mut out: Vec<String> = Vec::new();
    match behavior {
        Behavior::Isolated => out = spans.iter().map(|&(a, b, _)| text(a, b)).collect(),
        Behavior::Removed => out = spans.iter().filter(|s| !s.2).map(|&(a, b, _)| text(a, b)).collect(),
        Behavior::MergedWithPrevious => {
            for &(a, b, matched) in &spans {
                match (matched, out.last_mut()) {
                    (true, Some(last)) => last.push_str(&text(a, b)),
                    _ => out.push(text(a, b)),
                }
            }
        }
        Behavior::MergedWithNext => {
            let mut pending = String::new();
            for &(a, b, matched) in &spans {
                if matched {
                    pending.push_str(&text(a, b));
                } else {
                    out.push(std::mem::take(&mut pending) + &text(a, b));
                }
            }
            if !pending.is_empty() {
                out.push(pending);
            }
        }
        Behavior::Contiguous => {
            let mut last_matched = None;
            for &(a, b, matched) in &spans {
                if last_matched == Some(matched) && matched {
                    out.last_mut().unwrap().push_str(&text(a, b));
                } else {
                    out.push(text(a, b));
                }
                last_matched = Some(matched);
            }
        }
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

impl Tokenizer {
    /// The tokenizer stored beside a model.
    pub fn open(folder: &Path) -> Result<Tokenizer> {
        let path = folder.join("tokenizer.json");
        if !path.exists() {
            if let Ok(text) = std::fs::read_to_string(folder.join(crate::rwkv_tok::VOCAB_FILE)) {
                return Tokenizer::world(&text);
            }
        }
        let text = std::fs::read_to_string(&path).map_err(|_| Error::new(format!("There is no tokenizer.json beside the weights in {}", folder.display())))?;
        let data = Json::parse(&text).map_err(|e| Error::new(format!("tokenizer.json is damaged: {e}")))?;
        let config = std::fs::read_to_string(folder.join("tokenizer_config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
        let model_config = std::fs::read_to_string(folder.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
        Tokenizer::from_json(&data, &config, &model_config)
    }

    pub fn from_json(data: &Json, config: &Json, model_config: &Json) -> Result<Tokenizer> {
        let model = data.get("model").ok_or_else(|| Error::new("tokenizer.json has no model"))?;
        let kind = model.get("type").and_then(Json::as_str).unwrap_or("BPE");
        if kind != "BPE" {
            bail!("The tokenizer is a {kind} tokenizer; ModelDive runs byte-pair-encoding tokenizers so far");
        }
        let mut vocab = HashMap::new();
        for (token, id) in model.get("vocab").and_then(Json::as_object).unwrap_or(&[]) {
            if let Some(id) = id.as_i64() {
                vocab.insert(token.clone(), id as u32);
            }
        }
        let mut merges = HashMap::new();
        for (rank, merge) in model.get("merges").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
            let pair = match merge {
                Json::Str(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                Json::Array(p) if p.len() == 2 => Some((p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string())),
                _ => None,
            };
            if let Some(pair) = pair {
                merges.entry(pair).or_insert(rank);
            }
        }
        let mut added = Vec::new();
        for a in data.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            let (Some(id), Some(content)) = (a.get("id").and_then(Json::as_i64), a.get("content").and_then(Json::as_str)) else { continue };
            vocab.entry(content.to_string()).or_insert(id as u32);
            added.push(Added {
                id: id as u32,
                content: content.to_string(),
                special: a.get("special").and_then(Json::as_bool).unwrap_or(false),
                lstrip: a.get("lstrip").and_then(Json::as_bool).unwrap_or(false),
                rstrip: a.get("rstrip").and_then(Json::as_bool).unwrap_or(false),
            });
        }
        // Longest first, so "<|im_start|>" wins over "<|im".
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));
        let size = vocab.values().copied().max().map_or(0, |m| (m as usize).saturating_add(1));
        if size > 2_000_000 {
            bail!("The tokenizer vocabulary size ({size}) exceeds the supported limit");
        }
        let mut tokens = vec![String::new(); size];
        for (t, &id) in &vocab {
            tokens[id as usize] = t.clone();
        }
        let id_of = |name: &Json| -> Option<u32> {
            let text = match name {
                Json::Str(s) => s.clone(),
                o @ Json::Object(_) => o.get("content").and_then(Json::as_str)?.to_string(),
                _ => return None,
            };
            vocab.get(&text).copied()
        };
        let mut template = (Vec::new(), Vec::new());
        if let Some(post) = data.get("post_processor").filter(|p| !p.is_null()) {
            let processors: Vec<Json> = if post.get("type").and_then(Json::as_str) == Some("Sequence") {
                post.get("processors").and_then(Json::as_array).unwrap_or(&[]).to_vec()
            } else {
                vec![post.clone()]
            };
            for p in processors {
                if p.get("type").and_then(Json::as_str) != Some("TemplateProcessing") {
                    continue;
                }
                let mut before = true;
                for item in p.get("single").and_then(Json::as_array).unwrap_or(&[]) {
                    if item.get("Sequence").is_some() {
                        before = false;
                    } else if let Some(special) = item.get("SpecialToken") {
                        let name = special.get("id").and_then(Json::as_str).unwrap_or("");
                        let ids: Vec<u32> = p
                            .at(&["special_tokens", name, "ids"])
                            .and_then(Json::as_array)
                            .map(|a| a.iter().filter_map(Json::as_i64).map(|i| i as u32).collect())
                            .unwrap_or_else(|| vocab.get(name).copied().into_iter().collect());
                        if before {
                            template.0.extend(ids);
                        } else {
                            template.1.extend(ids);
                        }
                    }
                }
            }
        }
        let named_bos = config.get("bos_token").and_then(id_of).or_else(|| model_config.get("bos_token_id").and_then(Json::as_i64).map(|i| i as u32));
        // A start token is added only when the tokenizer itself adds one: through its template, or
        // because its config says so. (Qwen, for one, names a start token but never adds it.)
        let adds = config.get("add_bos_token").and_then(Json::as_bool).or_else(|| model_config.get("add_bos_token").and_then(Json::as_bool));
        let bos = match adds {
            Some(true) => template.0.first().copied().or(named_bos),
            Some(false) => None,
            None => template.0.first().copied(),
        };
        let mut eos: Vec<u32> = config.get("eos_token").and_then(id_of).into_iter().collect();
        match model_config.get("eos_token_id") {
            Some(Json::Int(i)) => eos.push(*i as u32),
            Some(Json::Array(ids)) => eos.extend(ids.iter().filter_map(Json::as_i64).map(|i| i as u32)),
            _ => {}
        }
        eos.sort_unstable();
        eos.dedup();
        let byte_to_char = byte_alphabet();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            unk: model.get("unk_token").and_then(Json::as_str).and_then(|u| vocab.get(u).copied()),
            byte_fallback: model.get("byte_fallback").and_then(Json::as_bool).unwrap_or(false),
            ignore_merges: model.get("ignore_merges").and_then(Json::as_bool).unwrap_or(false),
            normalizer: parse_normalizer(data.get("normalizer").unwrap_or(&Json::Null))?,
            pre: parse_pre(data.get("pre_tokenizer").unwrap_or(&Json::Null))?,
            decoder: parse_decoder(data.get("decoder").unwrap_or(&Json::Null)),
            vocab,
            tokens,
            merges,
            added,
            template,
            bos,
            start_token: named_bos.or(bos),
            eos,
            byte_to_char,
            char_to_byte,
            world: None,
        })
    }

    /// The RWKV World tokenizer from its vocabulary file.
    pub fn world(text: &str) -> Result<Tokenizer> {
        let w = crate::rwkv_tok::World::parse(text)?;
        let tokens: Vec<String> = w.tokens.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect();
        let vocab = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let byte_to_char = byte_alphabet();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            vocab,
            tokens,
            merges: HashMap::new(),
            byte_fallback: false,
            ignore_merges: false,
            unk: None,
            added: vec![Added { id: 0, content: "<|endoftext|>".into(), special: true, lstrip: false, rstrip: false }],
            normalizer: None,
            pre: None,
            decoder: None,
            template: (Vec::new(), Vec::new()),
            bos: None,
            start_token: None,
            eos: vec![0],
            byte_to_char,
            char_to_byte,
            world: Some(std::sync::Arc::new(w)),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or("", String::as_str)
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// The BPE merge rank of the pair (a, b), lower = learned earlier (None: no such merge, or
    /// not a BPE tokenizer). Used to rebuild a token's merge tree.
    pub fn merge_rank(&self, a: &str, b: &str) -> Option<usize> {
        self.merges.get(&(a.to_string(), b.to_string())).copied()
    }

    /// How many merges the tokenizer has (0 for WordPiece / Unigram / byte tries).
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    /// The printable stand-in character byte-level BPE uses for a byte.
    pub fn byte_char(&self, b: u8) -> char {
        self.byte_to_char[b as usize]
    }

    fn normalize(&self, text: &str, n: &Normalizer) -> String {
        match n {
            Normalizer::Replace(from, to) => text.replace(from.as_str(), to),
            Normalizer::Prepend(p) => {
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{p}{text}")
                }
            }
            Normalizer::Lowercase => text.to_lowercase(),
            Normalizer::Sequence(list) => list.iter().fold(text.to_string(), |t, n| self.normalize(&t, n)),
            Normalizer::Nothing => text.to_string(),
        }
    }

    fn pre_tokenize(&self, pieces: Vec<String>, p: &PreTokenizer, first: bool) -> Vec<String> {
        match p {
            PreTokenizer::Sequence(list) => list.iter().fold(pieces, |acc, p| self.pre_tokenize(acc, p, first)),
            PreTokenizer::ByteLevel { prefix_space, regex } => pieces
                .into_iter()
                .enumerate()
                .flat_map(|(i, piece)| {
                    let piece = if *prefix_space && i == 0 && first && !piece.starts_with(' ') { format!(" {piece}") } else { piece };
                    let parts = match regex {
                        Some(r) => split_by(&piece, &Pattern::Regex(r.clone()), Behavior::Isolated, false),
                        None => vec![piece],
                    };
                    parts.into_iter().map(|part| part.bytes().map(|b| self.byte_to_char[b as usize]).collect::<String>()).collect::<Vec<_>>()
                })
                .collect(),
            PreTokenizer::Split { pattern, behavior, invert } => pieces.into_iter().flat_map(|piece| split_by(&piece, pattern, *behavior, *invert)).collect(),
            PreTokenizer::Metaspace { replacement, prefix, split } => pieces
                .into_iter()
                .enumerate()
                .flat_map(|(i, piece)| {
                    let mut text = piece.replace(' ', &replacement.to_string());
                    if *prefix && i == 0 && first && !text.starts_with(*replacement) {
                        text.insert(0, *replacement);
                    }
                    if *split {
                        split_by(&text, &Pattern::Literal(replacement.to_string()), Behavior::MergedWithNext, false)
                    } else {
                        vec![text]
                    }
                })
                .collect(),
            PreTokenizer::Digits(individual) => {
                let pattern = Pattern::Regex(Regex::new(if *individual { r"\p{N}" } else { r"\p{N}+" }).unwrap());
                pieces.into_iter().flat_map(|piece| split_by(&piece, &pattern, Behavior::Isolated, false)).collect()
            }
            PreTokenizer::Whitespace => {
                let pattern = Pattern::Regex(Regex::new(r"\w+|[^\w\s]+").unwrap());
                pieces.into_iter().flat_map(|piece| split_by(&piece, &pattern, Behavior::Removed, true)).collect()
            }
            PreTokenizer::WhitespaceSplit => pieces.into_iter().flat_map(|p| p.split_whitespace().map(str::to_string).collect::<Vec<_>>()).collect(),
            PreTokenizer::Punctuation => {
                let pattern = Pattern::Regex(Regex::new(r"[!-/:-@\[-`{-~]").unwrap());
                pieces.into_iter().flat_map(|piece| split_by(&piece, &pattern, Behavior::Isolated, false)).collect()
            }
        }
    }

    /// Byte-pair merges within one piece.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(piece) {
                out.push(id);
                return;
            }
        }
        let mut symbols: Vec<String> = piece.chars().map(String::from).collect();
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
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        for symbol in symbols {
            match self.vocab.get(&symbol) {
                Some(&id) => out.push(id),
                None if self.byte_fallback => {
                    for b in symbol.bytes() {
                        if let Some(&id) = self.vocab.get(&format!("<0x{b:02X}>")) {
                            out.push(id);
                        }
                    }
                }
                None => out.extend(self.unk),
            }
        }
    }

    /// Token ids for `text`, with whatever the tokenizer adds around a single text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if let Some(w) = &self.world {
            return w.encode(text);
        }
        let mut ids = self.template.0.clone();
        // Added tokens (such as <|im_start|>) are found in the raw text first and kept whole.
        let mut segments: Vec<(String, Option<u32>)> = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            let mut earliest: Option<(usize, &Added)> = None;
            for a in &self.added {
                if a.content.is_empty() {
                    continue;
                }
                if let Some(at) = rest.find(&a.content) {
                    if earliest.is_none_or(|(e, _)| at < e) {
                        earliest = Some((at, a));
                    }
                }
            }
            match earliest {
                Some((at, a)) => {
                    let mut before = &rest[..at];
                    if a.lstrip {
                        before = before.trim_end();
                    }
                    if !before.is_empty() {
                        segments.push((before.to_string(), None));
                    }
                    segments.push((a.content.clone(), Some(a.id)));
                    rest = &rest[at + a.content.len()..];
                    if a.rstrip {
                        rest = rest.trim_start();
                    }
                    let _ = a.special;
                    continue 'outer;
                }
                None => {
                    segments.push((rest.to_string(), None));
                    break;
                }
            }
        }
        for (i, (segment, id)) in segments.iter().enumerate() {
            if let Some(id) = id {
                ids.push(*id);
                continue;
            }
            let normalized = match &self.normalizer {
                Some(n) => self.normalize(segment, n),
                None => segment.clone(),
            };
            let pieces = match &self.pre {
                Some(p) => self.pre_tokenize(vec![normalized], p, i == 0),
                None => vec![normalized],
            };
            for piece in pieces {
                self.bpe(&piece, &mut ids);
            }
        }
        ids.extend(&self.template.1);
        ids
    }

    /// Token ids for `text` without what the post-processor adds around it.
    pub fn encode_bare(&self, text: &str) -> Vec<u32> {
        let ids = self.encode(text);
        if self.world.is_some() {
            return ids;
        }
        let (front, back) = (&self.template.0, &self.template.1);
        let mut ids = if ids.starts_with(front) { ids[front.len()..].to_vec() } else { ids };
        if !back.is_empty() && ids.ends_with(back) {
            ids.truncate(ids.len() - back.len());
        }
        ids
    }

    /// Put the start-of-text token in front, when the model has one and it is not there yet.
    /// Models saw it at the head of everything they were trained on; without it some just repeat.
    pub fn with_start(&self, mut ids: Vec<u32>) -> Vec<u32> {
        if let Some(bos) = self.bos {
            if ids.first() != Some(&bos) {
                ids.insert(0, bos);
            }
        }
        ids
    }

    fn decode_pieces(&self, pieces: Vec<String>, d: &Decoder) -> Vec<String> {
        match d {
            Decoder::Sequence(list) => list.iter().fold(pieces, |acc, d| self.decode_pieces(acc, d)),
            Decoder::ByteLevel => {
                let bytes: Vec<u8> = pieces.concat().chars().flat_map(|c| match self.char_to_byte.get(&c) {
                    Some(&b) => vec![b],
                    None => c.to_string().into_bytes(),
                }).collect();
                vec![String::from_utf8_lossy(&bytes).into_owned()]
            }
            Decoder::Replace(from, to) => pieces.into_iter().map(|p| p.replace(from.as_str(), to)).collect(),
            Decoder::ByteFallback => {
                let mut out = Vec::new();
                let mut bytes: Vec<u8> = Vec::new();
                let flush = |bytes: &mut Vec<u8>, out: &mut Vec<String>| {
                    if !bytes.is_empty() {
                        out.push(String::from_utf8_lossy(bytes).into_owned());
                        bytes.clear();
                    }
                };
                for p in pieces {
                    let byte = p.strip_prefix("<0x").and_then(|r| r.strip_suffix('>')).filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok());
                    match byte {
                        Some(b) => bytes.push(b),
                        None => {
                            flush(&mut bytes, &mut out);
                            out.push(p);
                        }
                    }
                }
                flush(&mut bytes, &mut out);
                out
            }
            Decoder::Fuse => vec![pieces.concat()],
            Decoder::Strip(c, start, stop) => pieces
                .into_iter()
                .map(|p| {
                    let chars: Vec<char> = p.chars().collect();
                    let a = chars.iter().take(*start).take_while(|&&x| x == *c).count();
                    let b = chars.iter().rev().take(*stop).take_while(|&&x| x == *c).count();
                    chars[a..chars.len().saturating_sub(b).max(a)].iter().collect()
                })
                .collect(),
            Decoder::Metaspace { replacement, prefix } => pieces
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    let text = p.replace(*replacement, " ");
                    if *prefix && i == 0 {
                        text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
                    } else {
                        text
                    }
                })
                .collect(),
        }
    }

    /// Text for a run of ids; special tokens are dropped if `skip_special`.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        if let Some(w) = &self.world {
            let kept: Vec<u32> = ids.iter().copied().filter(|&i| !(skip_special && i == 0)).collect();
            return String::from_utf8_lossy(&w.decode_bytes(&kept)).into_owned();
        }
        let pieces: Vec<String> = ids
            .iter()
            .filter(|&&id| !(skip_special && self.added.iter().any(|a| a.id == id && a.special)))
            .map(|&id| self.token(id).to_string())
            .collect();
        match &self.decoder {
            Some(d) => self.decode_pieces(pieces, d).concat(),
            None => pieces.concat(),
        }
    }
}
