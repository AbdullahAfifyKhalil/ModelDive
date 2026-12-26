//! Turning text into token ids and back, from a Hugging Face `tokenizer.json`.
//!
//! Supports BPE (`O(L log L)` heap-based merge), Unigram (exact Viterbi segmentation), WordPiece
//! (longest-match subword splitting), and RWKV World byte tries, with full Unicode normalization
//! (NFC/NFKC/NFD/NFKD via `unorm`), regex/literal pre-tokenization (compiled once in `OnceLock`),
//! and fast `HashSet<u32>` special-token filtering.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use modeldive_core::{bail, Error, Json, Result};

use crate::regex::Regex;
use crate::tok_pipe::{split_parts, Behavior, PrependScheme};
use crate::unorm;

const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

fn re_gpt2() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(GPT2_PATTERN).expect("GPT2_PATTERN valid"))
}

fn re_digits(individual: bool) -> &'static Regex {
    static INDIV: OnceLock<Regex> = OnceLock::new();
    static MULTI: OnceLock<Regex> = OnceLock::new();
    if individual {
        INDIV.get_or_init(|| Regex::new(r"\p{N}").expect("digits regex valid"))
    } else {
        MULTI.get_or_init(|| Regex::new(r"\p{N}+").expect("digits+ regex valid"))
    }
}

fn re_whitespace() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\w+|[^\w\s]+").expect("whitespace regex valid"))
}

fn re_punctuation() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[!-/:-@\[-`{-~]").expect("punctuation regex valid"))
}

#[derive(Debug, Clone)]
enum Normalizer {
    Replace(String, String),
    ReplaceRegex(Regex, String),
    Prepend(String),
    Lowercase,
    Unicode(unorm::Form),
    Strip { left: bool, right: bool },
    StripAccents,
    Bert { clean: bool, cjk: bool, strip_accents: bool, lowercase: bool },
    Sequence(Vec<Normalizer>),
    Nothing,
}

#[derive(Debug, Clone)]
enum Pattern {
    Literal(String),
    Regex(Regex),
}

#[derive(Debug, Clone)]
enum PreTokenizer {
    ByteLevel { prefix_space: bool, use_regex: bool },
    Split { pattern: Pattern, behavior: Behavior, invert: bool },
    Metaspace { replacement: char, scheme: PrependScheme, split: bool },
    Digits(bool),
    Whitespace,
    WhitespaceSplit,
    Punctuation,
    Bert,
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
    WordPiece { prefix: String, cleanup: bool },
    Sequence(Vec<Decoder>),
}

#[derive(Debug, Clone)]
enum TokModel {
    Bpe,
    Unigram { scores: Vec<f64>, max_piece_bytes: usize, unk_score: f64 },
    WordPiece { prefix: String, max_chars: usize },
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
    model_kind: TokModel,
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_fallback: bool,
    ignore_merges: bool,
    unk: Option<u32>,
    added: Vec<Added>,
    special_ids: HashSet<u32>,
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
        "Replace" => {
            let content = n.get("content").and_then(Json::as_str).unwrap_or("").to_string();
            if let Some(pat) = n.get("pattern").and_then(|o| o.get("Regex")).and_then(Json::as_str) {
                Normalizer::ReplaceRegex(regex(pat)?, content)
            } else {
                Normalizer::Replace(text_of(n.get("pattern")), content)
            }
        }
        "Prepend" => Normalizer::Prepend(n.get("prepend").and_then(Json::as_str).unwrap_or("").to_string()),
        "Lowercase" => Normalizer::Lowercase,
        "Sequence" => Normalizer::Sequence(
            n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| parse_normalizer(x).transpose()).collect::<Result<_>>()?,
        ),
        "NFC" => Normalizer::Unicode(unorm::Form::Nfc),
        "NFKC" => Normalizer::Unicode(unorm::Form::Nfkc),
        "NFD" => Normalizer::Unicode(unorm::Form::Nfd),
        "NFKD" => Normalizer::Unicode(unorm::Form::Nfkd),
        "Strip" => Normalizer::Strip {
            left: n.get("strip_left").and_then(Json::as_bool).unwrap_or(true),
            right: n.get("strip_right").and_then(Json::as_bool).unwrap_or(true),
        },
        "StripAccents" => Normalizer::StripAccents,
        "BertNormalizer" => {
            let lowercase = n.get("lowercase").and_then(Json::as_bool).unwrap_or(true);
            Normalizer::Bert {
                clean: n.get("clean_text").and_then(Json::as_bool).unwrap_or(true),
                cjk: n.get("handle_chinese_chars").and_then(Json::as_bool).unwrap_or(true),
                strip_accents: n.get("strip_accents").and_then(Json::as_bool).unwrap_or(lowercase),
                lowercase,
            }
        }
        "Precompiled" => Normalizer::Nothing,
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
            use_regex: p.get("use_regex").and_then(Json::as_bool).unwrap_or(true),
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
            scheme: match p.get("prepend_scheme").and_then(Json::as_str) {
                Some("first") => PrependScheme::First,
                Some("never") => PrependScheme::Never,
                None if p.get("add_prefix_space").and_then(Json::as_bool) == Some(false) => PrependScheme::Never,
                _ => PrependScheme::Always,
            },
            split: p.get("split").and_then(Json::as_bool).unwrap_or(true),
        },
        "Digits" => PreTokenizer::Digits(p.get("individual_digits").and_then(Json::as_bool).unwrap_or(false)),
        "Whitespace" => PreTokenizer::Whitespace,
        "WhitespaceSplit" => PreTokenizer::WhitespaceSplit,
        "Punctuation" => PreTokenizer::Punctuation,
        "BertPreTokenizer" => PreTokenizer::Bert,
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
        "WordPiece" => Decoder::WordPiece {
            prefix: d.get("prefix").and_then(Json::as_str).unwrap_or("##").to_string(),
            cleanup: d.get("cleanup").and_then(Json::as_bool).unwrap_or(true),
        },
        "Sequence" => Decoder::Sequence(d.get("decoders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(parse_decoder).collect()),
        _ => return None,
    })
}

/// Split `piece` by a precompiled regex according to `behavior`.
fn split_by_regex(piece: &str, re: &Regex, behavior: Behavior, invert: bool) -> Vec<String> {
    let chars: Vec<char> = piece.chars().collect();
    let matches = re.find_iter(&chars);
    split_matches(&chars, matches, behavior, invert)
}

/// Split `piece` by a pattern according to a behaviour, as the tokenizers library does.
fn split_by(piece: &str, pattern: &Pattern, behavior: Behavior, invert: bool) -> Vec<String> {
    let chars: Vec<char> = piece.chars().collect();
    let matches: Vec<(usize, usize)> = match pattern {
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
    split_matches(&chars, matches, behavior, invert)
}

/// Cut at the matches as the tokenizers library does, with the encoder tokenizers' own rules.
/// Inverted, the matches are the pieces and the gaps between them the delimiters.
fn split_matches(chars: &[char], matches: Vec<(usize, usize)>, behavior: Behavior, invert: bool) -> Vec<String> {
    let mut parts = Vec::new();
    let mut at = 0;
    for (a, b) in matches.into_iter().filter(|(a, b)| b > a) {
        if a > at {
            parts.push(((at, a), invert));
        }
        parts.push(((a, b), !invert));
        at = b;
    }
    if at < chars.len() {
        parts.push(((at, chars.len()), invert));
    }
    split_parts(chars, &parts, behavior)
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
        let kind = model.get("type").and_then(Json::as_str).unwrap_or_else(|| {
            if model.get("vocab").and_then(Json::as_array).is_some() {
                "Unigram"
            } else if model.get("merges").is_some() {
                // Before the prefix: GPT-2's file has an empty `continuing_subword_prefix` as well.
                "BPE"
            } else if model.get("continuing_subword_prefix").is_some() {
                "WordPiece"
            } else {
                "BPE"
            }
        });
        let mut vocab = HashMap::new();
        let mut merges = HashMap::new();
        let mut unigram_scores: Vec<f64> = Vec::new();
        let mut max_piece_bytes: usize = 0;
        let model_kind = match kind {
            "BPE" => {
                for (token, id) in model.get("vocab").and_then(Json::as_object).unwrap_or(&[]) {
                    if let Some(id) = id.as_i64() {
                        vocab.insert(token.clone(), id as u32);
                    }
                }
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
                TokModel::Bpe
            }
            "Unigram" => {
                let items = model.get("vocab").and_then(Json::as_array).ok_or_else(|| Error::new("Unigram tokenizer.json has no vocab array"))?;
                unigram_scores.reserve(items.len());
                let mut min_score = 0.0f64;
                for (idx, item) in items.iter().enumerate() {
                    let Some(pair) = item.as_array() else { continue };
                    let piece = pair.first().and_then(Json::as_str).unwrap_or("");
                    let score = pair.get(1).and_then(Json::as_f64).unwrap_or(0.0);
                    vocab.insert(piece.to_string(), idx as u32);
                    max_piece_bytes = max_piece_bytes.max(piece.len());
                    if score.is_finite() && score < min_score {
                        min_score = score;
                    }
                    unigram_scores.push(score);
                }
                TokModel::Unigram { scores: unigram_scores, max_piece_bytes: max_piece_bytes.max(1), unk_score: min_score - 10.0 }
            }
            "WordPiece" => {
                for (token, id) in model.get("vocab").and_then(Json::as_object).unwrap_or(&[]) {
                    if let Some(id) = id.as_i64() {
                        vocab.insert(token.clone(), id as u32);
                    }
                }
                let prefix = model.get("continuing_subword_prefix").and_then(Json::as_str).unwrap_or("##").to_string();
                let max_chars = model.get("max_input_chars_per_word").and_then(Json::as_i64).unwrap_or(100).max(1) as usize;
                TokModel::WordPiece { prefix, max_chars }
            }
            other => bail!("The tokenizer is a {other} tokenizer; ModelDive supports BPE, Unigram, WordPiece, and RWKV World"),
        };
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
        let special_ids: HashSet<u32> = added.iter().filter(|a| a.special).map(|a| a.id).collect();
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
                match p.get("type").and_then(Json::as_str) {
                    Some("TemplateProcessing") => {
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
                    Some("BertProcessing" | "RobertaProcessing") => {
                        if let Some(cls) = p.get("cls").and_then(Json::as_array).and_then(|a| a.get(1)).and_then(Json::as_i64) {
                            template.0.push(cls as u32);
                        }
                        if let Some(sep) = p.get("sep").and_then(Json::as_array).and_then(|a| a.get(1)).and_then(Json::as_i64) {
                            template.1.push(sep as u32);
                        }
                    }
                    _ => {}
                }
            }
        }
        let named_bos = config.get("bos_token").and_then(id_of).or_else(|| model_config.get("bos_token_id").and_then(Json::as_i64).map(|i| i as u32));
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
        let unk = model
            .get("unk_id")
            .and_then(Json::as_i64)
            .map(|i| i as u32)
            .or_else(|| model.get("unk_token").and_then(Json::as_str).and_then(|u| vocab.get(u).copied()));
        let byte_to_char = byte_alphabet();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            model_kind,
            unk,
            byte_fallback: model.get("byte_fallback").and_then(Json::as_bool).unwrap_or(false),
            ignore_merges: model.get("ignore_merges").and_then(Json::as_bool).unwrap_or(false),
            normalizer: parse_normalizer(data.get("normalizer").unwrap_or(&Json::Null))?,
            pre: parse_pre(data.get("pre_tokenizer").unwrap_or(&Json::Null))?,
            decoder: parse_decoder(data.get("decoder").unwrap_or(&Json::Null)),
            vocab,
            tokens,
            merges,
            added,
            special_ids,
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
            model_kind: TokModel::Bpe,
            vocab,
            tokens,
            merges: HashMap::new(),
            byte_fallback: false,
            ignore_merges: false,
            unk: None,
            added: vec![Added { id: 0, content: "<|endoftext|>".into(), special: true, lstrip: false, rstrip: false }],
            special_ids: [0u32].into_iter().collect(),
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

    /// Whether `encode()` wraps outputs with a post-processor template (e.g. BOS/EOS or CLS/SEP).
    pub fn has_template(&self) -> bool {
        !self.template.0.is_empty() || !self.template.1.is_empty()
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
            Normalizer::ReplaceRegex(re, to) => {
                let chars: Vec<char> = text.chars().collect();
                let matches = re.find_iter(&chars);
                if matches.is_empty() {
                    return text.to_string();
                }
                let mut out = String::with_capacity(text.len());
                let mut at = 0;
                for (a, b) in matches {
                    if a > at {
                        out.extend(&chars[at..a]);
                    }
                    out.push_str(to);
                    at = b;
                }
                if at < chars.len() {
                    out.extend(&chars[at..]);
                }
                out
            }
            Normalizer::Prepend(p) => {
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{p}{text}")
                }
            }
            Normalizer::Lowercase => text.to_lowercase(),
            Normalizer::Unicode(form) => unorm::normalize(text, *form),
            Normalizer::Strip { left, right } => match (*left, *right) {
                (true, true) => text.trim().to_string(),
                (true, false) => text.trim_start().to_string(),
                (false, true) => text.trim_end().to_string(),
                (false, false) => text.to_string(),
            },
            Normalizer::StripAccents => unorm::decompose(text, false).into_iter().filter(|&c| !unorm::is_nonspacing_mark(c)).collect(),
            Normalizer::Bert { clean, cjk, strip_accents, lowercase } => {
                let mut s = String::with_capacity(text.len());
                for c in text.chars() {
                    if *clean {
                        if c == '\0' || c == '\u{FFFD}' || (unorm::is_other(c) && !matches!(c, '\t' | '\n' | '\r')) {
                            continue;
                        }
                        if c.is_whitespace() || unorm::is_space_separator(c) {
                            s.push(' ');
                            continue;
                        }
                    }
                    let cp = c as u32;
                    let is_cjk = *cjk
                        && ((0x4E00..=0x9FFF).contains(&cp)
                            || (0x3400..=0x4DBF).contains(&cp)
                            || (0x20000..=0x2A6DF).contains(&cp)
                            || (0xF900..=0xFAFF).contains(&cp));
                    if is_cjk {
                        s.push(' ');
                        s.push(c);
                        s.push(' ');
                    } else {
                        s.push(c);
                    }
                }
                if *lowercase {
                    s = s.to_lowercase();
                }
                if *strip_accents {
                    s = unorm::decompose(&s, false).into_iter().filter(|&c| !unorm::is_nonspacing_mark(c)).collect();
                }
                s
            }
            Normalizer::Sequence(list) => list.iter().fold(text.to_string(), |t, n| self.normalize(&t, n)),
            Normalizer::Nothing => text.to_string(),
        }
    }

    fn pre_tokenize(&self, pieces: Vec<String>, p: &PreTokenizer, first: bool) -> Vec<String> {
        match p {
            PreTokenizer::Sequence(list) => list.iter().fold(pieces, |acc, p| self.pre_tokenize(acc, p, first)),
            PreTokenizer::ByteLevel { prefix_space, use_regex } => pieces
                .into_iter()
                .flat_map(|piece| {
                    // Every piece gets its space, also those after an added token.
                    let piece = if *prefix_space && !piece.starts_with(' ') { format!(" {piece}") } else { piece };
                    let parts = if *use_regex {
                        split_by_regex(&piece, re_gpt2(), Behavior::Isolated, false)
                    } else {
                        vec![piece]
                    };
                    parts.into_iter().map(|part| part.bytes().map(|b| self.byte_to_char[b as usize]).collect::<String>()).collect::<Vec<_>>()
                })
                .collect(),
            PreTokenizer::Split { pattern, behavior, invert } => pieces.into_iter().flat_map(|piece| split_by(&piece, pattern, *behavior, *invert)).collect(),
            PreTokenizer::Metaspace { replacement, scheme, split } => pieces
                .into_iter()
                .enumerate()
                .flat_map(|(i, piece)| {
                    let mut text = piece.replace(' ', &replacement.to_string());
                    let prepend = match scheme {
                        PrependScheme::Always => true,
                        PrependScheme::First => i == 0 && first,
                        PrependScheme::Never => false,
                    };
                    if prepend && !text.is_empty() && !text.starts_with(*replacement) {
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
                let re = re_digits(*individual);
                pieces.into_iter().flat_map(|piece| split_by_regex(&piece, re, Behavior::Isolated, false)).collect()
            }
            PreTokenizer::Whitespace => {
                let re = re_whitespace();
                pieces.into_iter().flat_map(|piece| split_by_regex(&piece, re, Behavior::Removed, true)).collect()
            }
            PreTokenizer::WhitespaceSplit => pieces.into_iter().flat_map(|p| p.split_whitespace().map(str::to_string).collect::<Vec<_>>()).collect(),
            PreTokenizer::Punctuation => {
                let re = re_punctuation();
                pieces.into_iter().flat_map(|piece| split_by_regex(&piece, re, Behavior::Isolated, false)).collect()
            }
            PreTokenizer::Bert => {
                let mut out = Vec::new();
                for piece in pieces {
                    for word in piece.split_whitespace() {
                        let mut cur = String::new();
                        for c in word.chars() {
                            if crate::tok_pipe::is_bert_punctuation(c) {
                                if !cur.is_empty() {
                                    out.push(std::mem::take(&mut cur));
                                }
                                out.push(c.to_string());
                            } else {
                                cur.push(c);
                            }
                        }
                        if !cur.is_empty() {
                            out.push(cur);
                        }
                    }
                }
                out
            }
        }
    }

    /// Encode one pre-tokenized piece according to BPE, Unigram, or WordPiece.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        match &self.model_kind {
            TokModel::Bpe => self.bpe(piece, out),
            TokModel::Unigram { scores, max_piece_bytes, unk_score } => self.unigram(piece, scores, *max_piece_bytes, *unk_score, out),
            TokModel::WordPiece { prefix, max_chars } => self.wordpiece(piece, prefix, *max_chars, out),
        }
    }

    /// O(L log L) byte-pair merges within one piece using doubly-linked symbol slots + min-heap.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(piece) {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<String> = piece.chars().map(String::from).collect();
        let n = syms.len();
        if n > 1 && !self.merges.is_empty() {
            let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
            let mut next: Vec<isize> = (0..n).map(|i| if i + 1 < n { (i + 1) as isize } else { -1 }).collect();
            let mut alive = vec![true; n];
            let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n);
            for i in 0..n - 1 {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    heap.push(Reverse((rank, i)));
                }
            }
            while let Some(Reverse((rank, i))) = heap.pop() {
                if !alive[i] {
                    continue;
                }
                let j = next[i];
                if j < 0 || !alive[j as usize] {
                    continue;
                }
                let j = j as usize;
                // Lazy invalidation: verify current pair still carries this rank.
                let cur_rank = self.merges.get(&(syms[i].clone(), syms[j].clone())).copied();
                if cur_rank != Some(rank) {
                    continue;
                }
                let right = std::mem::take(&mut syms[j]);
                syms[i].push_str(&right);
                alive[j] = false;
                let nj = next[j];
                next[i] = nj;
                if nj >= 0 {
                    prev[nj as usize] = i as isize;
                }
                if prev[i] >= 0 {
                    let p = prev[i] as usize;
                    if let Some(&r) = self.merges.get(&(syms[p].clone(), syms[i].clone())) {
                        heap.push(Reverse((r, p)));
                    }
                }
                if nj >= 0 {
                    let nj = nj as usize;
                    if let Some(&r) = self.merges.get(&(syms[i].clone(), syms[nj].clone())) {
                        heap.push(Reverse((r, i)));
                    }
                }
            }
            let mut cur = 0isize;
            while cur >= 0 {
                let idx = cur as usize;
                if alive[idx] {
                    self.emit_symbol(&syms[idx], out);
                }
                cur = next[idx];
            }
            return;
        }
        for symbol in &syms {
            self.emit_symbol(symbol, out);
        }
    }

    fn emit_symbol(&self, symbol: &str, out: &mut Vec<u32>) {
        match self.vocab.get(symbol) {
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

    /// Exact Viterbi maximum-likelihood segmentation for Unigram language-model tokenizers.
    fn unigram(&self, piece: &str, scores: &[f64], max_piece_bytes: usize, unk_score: f64, out: &mut Vec<u32>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        let mut best_score = vec![f64::NEG_INFINITY; len + 1];
        let mut best_prev: Vec<(usize, Option<u32>)> = vec![(0, None); len + 1];
        best_score[0] = 0.0;
        for (start, ch) in piece.char_indices() {
            let base = best_score[start];
            if !base.is_finite() {
                continue;
            }
            let mut matched_single = false;
            let limit = (start + max_piece_bytes).min(len);
            for (rel_end, _) in piece[start..limit].char_indices().skip(1).chain(std::iter::once((limit - start, '\0'))) {
                let end = start + rel_end;
                if !piece.is_char_boundary(end) || end == start {
                    continue;
                }
                let sub = &piece[start..end];
                if let Some(&id) = self.vocab.get(sub) {
                    let sc = base + scores.get(id as usize).copied().unwrap_or(unk_score);
                    if sc > best_score[end] {
                        best_score[end] = sc;
                        best_prev[end] = (start, Some(id));
                    }
                    if end == start + ch.len_utf8() {
                        matched_single = true;
                    }
                }
            }
            if !matched_single {
                let end = start + ch.len_utf8();
                let sc = base + unk_score;
                if sc > best_score[end] {
                    best_score[end] = sc;
                    best_prev[end] = (start, None);
                }
            }
        }
        let mut rev: Vec<(usize, usize, Option<u32>)> = Vec::new();
        let mut cur = len;
        while cur > 0 {
            let (prev, id) = best_prev[cur];
            rev.push((prev, cur, id));
            if prev == cur {
                break;
            }
            cur = prev;
        }
        rev.reverse();
        let mut prev_unk = false;
        for (a, b, id) in rev {
            match id {
                Some(id) => {
                    out.push(id);
                    prev_unk = false;
                }
                None if self.byte_fallback => {
                    for byte in piece[a..b].bytes() {
                        if let Some(&bid) = self.vocab.get(&format!("<0x{byte:02X}>")) {
                            out.push(bid);
                        }
                    }
                    prev_unk = false;
                }
                None => {
                    if !prev_unk {
                        out.extend(self.unk);
                        prev_unk = true;
                    }
                }
            }
        }
    }

    /// Greedy longest-match subword segmentation for WordPiece tokenizers (BERT, DistilBERT, etc.).
    fn wordpiece(&self, piece: &str, prefix: &str, max_chars: usize, out: &mut Vec<u32>) {
        let chars: Vec<char> = piece.chars().collect();
        if chars.is_empty() {
            return;
        }
        if chars.len() > max_chars {
            out.extend(self.unk);
            return;
        }
        let mut sub_ids = Vec::new();
        let mut start = 0usize;
        let mut candidate = String::new();
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                candidate.clear();
                if start > 0 {
                    candidate.push_str(prefix);
                }
                for &c in &chars[start..end] {
                    candidate.push(c);
                }
                if let Some(&id) = self.vocab.get(&candidate) {
                    found = Some((id, end));
                    break;
                }
                end -= 1;
            }
            match found {
                Some((id, next)) => {
                    sub_ids.push(id);
                    start = next;
                }
                None => {
                    out.extend(self.unk);
                    return;
                }
            }
        }
        out.extend(sub_ids);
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
                self.encode_piece(&piece, &mut ids);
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
            Decoder::WordPiece { prefix, cleanup } => {
                let mut joined = String::new();
                for (i, p) in pieces.iter().enumerate() {
                    if let Some(rest) = p.strip_prefix(prefix.as_str()) {
                        joined.push_str(rest);
                    } else {
                        if i > 0 {
                            joined.push(' ');
                        }
                        joined.push_str(p);
                    }
                }
                if *cleanup {
                    joined = joined.replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?");
                }
                vec![joined]
            }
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
            .filter(|&&id| !(skip_special && self.special_ids.contains(&id)))
            .map(|&id| self.token(id).to_string())
            .collect();
        match &self.decoder {
            Some(d) => self.decode_pieces(pieces, d).concat(),
            None => pieces.concat(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(text: &str, behavior: Behavior, invert: bool) -> Vec<String> {
        split_by(text, &Pattern::Literal("-".into()), behavior, invert)
    }

    /// The expected pieces are what the `tokenizers` library gives for the same calls.
    #[test]
    fn runs_of_matches_split_as_the_library_does() {
        assert_eq!(cut("a--b-c--", Behavior::MergedWithPrevious, false), ["a-", "-", "b-", "c-", "-"]);
        assert_eq!(cut("a--b-c--", Behavior::MergedWithPrevious, true), ["a", "-", "-b", "-c", "-", "-"]);
        assert_eq!(cut("a--b-c--", Behavior::MergedWithNext, false), ["a", "-", "-b", "-c", "-", "-"]);
        assert_eq!(cut("a--b-c--", Behavior::MergedWithNext, true), ["a-", "-", "b-", "c-", "-"]);
        assert_eq!(cut("a--b-c--", Behavior::Contiguous, false), ["a", "--", "b", "-", "c", "--"]);
        assert_eq!(cut("a--b-c--", Behavior::Contiguous, true), ["a", "--", "b", "-", "c", "--"]);
        assert_eq!(cut("a--b", Behavior::Isolated, true), ["a", "-", "-", "b"]);
        assert_eq!(cut("a--b", Behavior::Removed, false), ["a", "b"]);
    }

    fn tokens(json: &str, text: &str) -> Vec<String> {
        let t = Tokenizer::from_json(&Json::parse(json).unwrap(), &Json::Null, &Json::Null).unwrap();
        t.encode(text).into_iter().map(|i| t.token(i).to_string()).collect()
    }

    #[test]
    fn metaspace_keeps_double_spaces_and_prefixes_after_added_tokens() {
        let json = |scheme: &str| {
            format!(
                r#"{{"model":{{"type":"BPE","vocab":{{"▁":0,"a":1,"b":2,"▁a":3,"▁b":4}},"merges":["▁ a","▁ b"]}},
                "added_tokens":[{{"id":5,"content":"<x>","special":true}}],
                "pre_tokenizer":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"{scheme}","split":true}}}}"#
            )
        };
        assert_eq!(tokens(&json("always"), "a  b"), ["▁a", "▁", "▁b"]);
        assert_eq!(tokens(&json("always"), "a<x>a"), ["▁a", "<x>", "▁a"]);
        assert_eq!(tokens(&json("first"), "a<x>a"), ["▁a", "<x>", "a"]);
    }

    /// GPT-2's own file: no model type, an empty prefix, and merges.
    #[test]
    fn merges_without_a_type_mean_bpe() {
        let json = r#"{"model":{"continuing_subword_prefix":"","vocab":{"a":0,"b":1,"ab":2,"Ġ":3},"merges":["a b"]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false}}"#;
        assert_eq!(tokens(json, "abb"), ["ab", "b"]);
    }
}
