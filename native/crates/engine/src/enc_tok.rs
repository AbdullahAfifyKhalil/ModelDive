//! Tokenizers for encoder models, run like the `tokenizers` library: added tokens split out,
//! the normaliser and pre-tokeniser pipeline of tokenizer.json (`tok_pipe`), then the model —
//! WordPiece (BERT), Unigram (XLM-R, ALBERT, DeBERTa-v3, T5-style), or byte-level BPE (RoBERTa,
//! through the shared `Tokenizer`) — and the post-processor template that wraps one text or a
//! pair in special tokens. Folders with only a SentencePiece file (`spm.model`, `spiece.model`)
//! use SentencePiece's own normaliser and cutter.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, Error, Json, Result};

use crate::spm::{Piece, PieceType, SentencePiece, SPACE};
use crate::tok_pipe::{Normalizer, PreTokenizer};
use crate::tokenizer::Tokenizer;

enum Model {
    WordPiece { vocab: HashMap<String, u32>, prefix: String, unk: u32, max_chars: usize },
    /// Unigram pieces (ids are piece indexes). `whole` = a SentencePiece file that normalises itself.
    Unigram { sp: Box<SentencePiece>, byte_fallback: bool, whole: bool, bytes: Vec<Option<u32>> },
    Bpe(Box<Tokenizer>),
}

/// Raw-text tokens kept whole ([MASK], <mask>...).
struct Added {
    content: String,
    id: u32,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    special: bool,
}

#[derive(Debug, Clone)]
enum Item {
    Special(Vec<u32>, u32),
    /// Sequence A (false) or B (true), with its type id.
    Seq(bool, u32),
}

/// One tokenised text: ids, the piece text of each id, and the segment (0 or 1) of each.
#[derive(Debug, Clone, Default)]
pub struct Encoding {
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    pub types: Vec<u32>,
}

pub struct EncoderTokenizer {
    model: Model,
    tokens: Vec<String>,
    added: Vec<Added>,
    normalizer: Option<Normalizer>,
    pre: Option<PreTokenizer>,
    single: Vec<Item>,
    pair: Vec<Item>,
    /// The first special token of a single text, and the last (for truncation and spans).
    pub cls: Option<u32>,
    pub sep: Option<u32>,
    pub mask: Option<u32>,
    pub pad: u32,
    /// The BPE tokenizer adds the special tokens itself (a TemplateProcessing post-processor).
    inner_template: bool,
}

fn id_of(data: &Json, key: &str) -> Option<u32> {
    data.get(key).and_then(Json::as_i64).map(|v| v as u32)
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or(Json::Null)
}

/// BERT's punctuation (kept for callers that group words).
pub fn is_punctuation(c: char) -> bool {
    crate::tok_pipe::is_bert_punctuation(c)
}

fn template_items(list: Option<&Json>, named: &HashMap<String, Vec<u32>>) -> Vec<Item> {
    let mut out = Vec::new();
    for item in list.and_then(Json::as_array).unwrap_or(&[]) {
        if let Some(s) = item.get("SpecialToken") {
            let id = s.get("id").and_then(Json::as_str).unwrap_or("");
            let ty = id_of(s, "type_id").unwrap_or(0);
            out.push(Item::Special(named.get(id).cloned().unwrap_or_default(), ty));
        } else if let Some(s) = item.get("Sequence") {
            out.push(Item::Seq(s.get("id").and_then(Json::as_str) == Some("B"), id_of(s, "type_id").unwrap_or(0)));
        }
    }
    out
}

fn bert_template(cls: u32, sep: u32, double: bool) -> (Vec<Item>, Vec<Item>) {
    let single = vec![Item::Special(vec![cls], 0), Item::Seq(false, 0), Item::Special(vec![sep], 0)];
    let pair = if double {
        vec![Item::Special(vec![cls], 0), Item::Seq(false, 0), Item::Special(vec![sep], 0), Item::Special(vec![sep], 0), Item::Seq(true, 0), Item::Special(vec![sep], 0)]
    } else {
        vec![Item::Special(vec![cls], 0), Item::Seq(false, 0), Item::Special(vec![sep], 0), Item::Seq(true, 1), Item::Special(vec![sep], 1)]
    };
    (single, pair)
}

/// The template of a post-processor (Sequence processors are searched for one).
fn post_template(post: &Json, named: &HashMap<String, Vec<u32>>) -> Option<(Vec<Item>, Vec<Item>)> {
    match post.get("type").and_then(Json::as_str)? {
        "Sequence" => post.get("processors").and_then(Json::as_array)?.iter().find_map(|p| post_template(p, named)),
        t @ ("RobertaProcessing" | "BertProcessing") => {
            let pick = |k: &str| post.get(k).and_then(Json::as_array).and_then(|a| a.get(1)).and_then(Json::as_i64).map(|v| v as u32);
            Some(bert_template(pick("cls")?, pick("sep")?, t == "RobertaProcessing"))
        }
        "TemplateProcessing" => {
            let mut specials = named.clone();
            for (name, s) in post.get("special_tokens").and_then(Json::as_object).unwrap_or(&[]) {
                let ids: Vec<u32> = s.get("ids").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
                specials.insert(name.clone(), ids);
            }
            Some((template_items(post.get("single"), &specials), template_items(post.get("pair"), &specials)))
        }
        _ => None,
    }
}

impl EncoderTokenizer {
    pub fn open(folder: &Path) -> Result<EncoderTokenizer> {
        let config = read_json(&folder.join("tokenizer_config.json"));
        let model_config = read_json(&folder.join("config.json"));
        match std::fs::read_to_string(folder.join("tokenizer.json")) {
            Ok(text) => Self::from_json(&Json::parse(&text)?, &config, &model_config),
            Err(_) => {
                for name in ["spm.model", "spiece.model", "sentencepiece.bpe.model", "tokenizer.model"] {
                    if folder.join(name).is_file() {
                        let sp = SentencePiece::open(&folder.join(name))?;
                        return Self::from_sentencepiece(sp, &config, &model_config);
                    }
                }
                Err(Error::new("The model has no tokenizer.json or SentencePiece model"))
            }
        }
    }

    /// A SentencePiece file alone (DeBERTa-v3, ALBERT): `[CLS] a [SEP] b [SEP]`.
    pub fn from_sentencepiece(sp: SentencePiece, config: &Json, model_config: &Json) -> Result<EncoderTokenizer> {
        if sp.model_type != 1 {
            bail!("Only unigram SentencePiece models are read for encoders");
        }
        let mut tokens: Vec<String> = sp.pieces.iter().map(|p| p.text.clone()).collect();
        // A mask token the SentencePiece file lacks (DeBERTa-v3's [MASK]) comes after its pieces.
        let mask_name = config.get("mask_token").and_then(|v| v.as_str().map(str::to_string).or_else(|| v.get("content").and_then(Json::as_str).map(str::to_string))).unwrap_or_else(|| "[MASK]".into());
        let deberta_type = model_config.get("model_type").and_then(Json::as_str).is_some_and(|t| t.starts_with("deberta"));
        if deberta_type && !tokens.contains(&mask_name) {
            tokens.push(mask_name);
        }
        let tokens = tokens;
        let id = |t: &str| tokens.iter().position(|x| x == t).map(|i| i as u32);
        let name = |k: &str, d: &str| config.get(k).and_then(|v| v.as_str().map(str::to_string).or_else(|| v.get("content").and_then(Json::as_str).map(str::to_string))).unwrap_or_else(|| d.to_string());
        let (cls, sep, mask) = (id(&name("cls_token", "[CLS]")), id(&name("sep_token", "[SEP]")), id(&name("mask_token", "[MASK]")));
        let pad = id(&name("pad_token", "[PAD]")).or_else(|| id_of(model_config, "pad_token_id")).unwrap_or(0);
        let lower = config.get("do_lower_case").and_then(Json::as_bool).unwrap_or(false);
        let mut added = Vec::new();
        if let Some(m) = mask.filter(|&m| m as usize >= sp.pieces.len()) {
            added.push(Added { content: tokens[m as usize].clone(), id: m, lstrip: false, rstrip: false, normalized: false, special: true });
        }
        for (i, p) in sp.pieces.iter().enumerate() {
            if matches!(p.kind, PieceType::Control | PieceType::UserDefined | PieceType::Unknown) && p.text.starts_with(['[', '<']) {
                added.push(Added { content: p.text.clone(), id: i as u32, lstrip: false, rstrip: false, normalized: false, special: true });
            }
        }
        let (single, pair) = match (cls, sep) {
            (Some(c), Some(s)) => bert_template(c, s, false),
            _ => (vec![Item::Seq(false, 0)], vec![Item::Seq(false, 0), Item::Seq(true, 1)]),
        };
        let bytes = byte_ids(&tokens);
        // transformers converts a DeBERTa-v2/v3 spm.model into this pipeline (no SentencePiece
        // normaliser): spaces folded, NFC, right strip, Metaspace, then the unigram pieces.
        let deberta = model_config.get("model_type").and_then(Json::as_str).is_some_and(|t| t.starts_with("deberta"));
        let (model, normalizer, pre) = if deberta {
            let pieces = sp.pieces.iter().map(|p| Piece { text: p.text.clone(), score: p.score, kind: if p.kind == PieceType::Unknown { PieceType::Unknown } else { PieceType::Normal } }).collect();
            let unigram = SentencePiece::from_parts(pieces, 1, "identity".into(), &[], false, false, false)?;
            let mut steps = vec![Normalizer::Replace(crate::tok_pipe::Pattern::regex(r"\s{2,}|[\n\r\t]")?, " ".into())];
            if lower {
                steps.push(Normalizer::Lowercase);
            }
            steps.extend([Normalizer::Form(crate::unorm::Form::Nfc), Normalizer::Strip { left: false, right: true }]);
            let pre = PreTokenizer::Metaspace { replacement: '\u{2581}', scheme: crate::tok_pipe::PrependScheme::Always, split: true };
            (Model::Unigram { sp: Box::new(unigram), byte_fallback: false, whole: false, bytes }, Some(Normalizer::Sequence(steps)), Some(pre))
        } else {
            (Model::Unigram { sp: Box::new(sp), byte_fallback: false, whole: true, bytes }, lower.then_some(Normalizer::Lowercase), None)
        };
        Ok(EncoderTokenizer {
            model,
            tokens,
            added,
            normalizer,
            pre,
            single,
            pair,
            cls,
            sep,
            mask,
            pad,
            inner_template: false,
        })
    }

    pub fn from_json(data: &Json, config: &Json, model_config: &Json) -> Result<EncoderTokenizer> {
        let m = data.get("model").ok_or_else(|| Error::new("tokenizer.json has no model"))?;
        // Older files leave the model type out: tell it from the vocabulary's shape.
        let kind = m.get("type").and_then(Json::as_str).unwrap_or(if m.get("vocab").and_then(Json::as_array).is_some() {
            "Unigram"
        } else if m.get("merges").is_some() {
            "BPE"
        } else {
            "WordPiece"
        });
        let mut added = Vec::new();
        let mut named: HashMap<String, Vec<u32>> = HashMap::new();
        for a in data.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            if let (Some(content), Some(id)) = (a.get("content").and_then(Json::as_str), id_of(a, "id")) {
                named.insert(content.to_string(), vec![id]);
                let flag = |k: &str| a.get(k).and_then(Json::as_bool).unwrap_or(false);
                let special = flag("special");
                added.push(Added { content: content.to_string(), id, lstrip: flag("lstrip"), rstrip: flag("rstrip"), normalized: a.get("normalized").and_then(Json::as_bool).unwrap_or(!special), special });
            }
        }
        let mut tokens: Vec<String>;
        let model = match kind {
            "WordPiece" => {
                let mut vocab = HashMap::new();
                for (t, id) in m.get("vocab").and_then(Json::as_object).unwrap_or(&[]) {
                    if let Some(id) = id.as_i64() {
                        vocab.insert(t.clone(), id as u32);
                    }
                }
                let unk_name = m.get("unk_token").and_then(Json::as_str).unwrap_or("[UNK]");
                let unk = vocab.get(unk_name).copied().unwrap_or(0);
                let size = vocab.values().map(|&i| (i as usize).saturating_add(1)).max().unwrap_or(0);
                if size > 2_000_000 {
                    bail!("The WordPiece vocabulary size ({size}) exceeds the supported limit");
                }
                tokens = vec![String::new(); size];
                for (t, &i) in &vocab {
                    tokens[i as usize] = t.clone();
                }
                Model::WordPiece { prefix: m.get("continuing_subword_prefix").and_then(Json::as_str).unwrap_or("##").to_string(), unk, max_chars: m.get("max_input_chars_per_word").and_then(Json::as_i64).unwrap_or(100) as usize, vocab }
            }
            "Unigram" => {
                let unk = m.get("unk_id").and_then(Json::as_i64);
                let mut pieces = Vec::new();
                for (i, v) in m.get("vocab").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
                    let pair = v.as_array().unwrap_or(&[]);
                    let text = pair.first().and_then(Json::as_str).unwrap_or("").to_string();
                    let score = pair.get(1).and_then(Json::as_f64).unwrap_or(0.0) as f32;
                    let kind = if Some(i as i64) == unk { PieceType::Unknown } else { PieceType::Normal };
                    pieces.push(Piece { text, score, kind });
                }
                if pieces.is_empty() {
                    bail!("The Unigram tokenizer has no pieces");
                }
                tokens = pieces.iter().map(|p| p.text.clone()).collect();
                let sp = SentencePiece::from_parts(pieces, 1, "identity".into(), &[], false, false, false)?;
                Model::Unigram { sp: Box::new(sp), byte_fallback: m.get("byte_fallback").and_then(Json::as_bool).unwrap_or(false), whole: false, bytes: byte_ids(&tokens) }
            }
            "BPE" => {
                let t = Tokenizer::from_json(data, config, model_config)?;
                tokens = (0..t.vocab_size() as u32).map(|i| t.token(i).to_string()).collect();
                Model::Bpe(Box::new(t))
            }
            other => bail!("The encoder tokenizer is {other:?}; WordPiece, Unigram and BPE are supported"),
        };
        for a in &added {
            if tokens.len() <= a.id as usize {
                tokens.resize(a.id as usize + 1, String::new());
            }
            tokens[a.id as usize] = a.content.clone();
        }
        let bpe = matches!(model, Model::Bpe(_));
        let normalizer = if bpe { None } else { data.get("normalizer").map(Normalizer::from_json).transpose()?.flatten() };
        let pre = if bpe { None } else { data.get("pre_tokenizer").map(PreTokenizer::from_json).transpose()?.flatten() };
        let post = data.get("post_processor").cloned().unwrap_or(Json::Null);
        let (single, pair) = post_template(&post, &named).unwrap_or_else(|| (vec![Item::Seq(false, 0)], vec![Item::Seq(false, 0), Item::Seq(true, 1)]));
        let inner_template = bpe && post.get("type").and_then(Json::as_str) == Some("TemplateProcessing");
        let first_special = |items: &[Item], last: bool| {
            let mut it: Vec<&Item> = items.iter().collect();
            if last {
                it.reverse();
            }
            it.into_iter().find_map(|i| match i {
                Item::Special(ids, _) => ids.first().copied(),
                Item::Seq(..) => None,
            })
        };
        let cls = single.first().and_then(|i| if let Item::Special(ids, _) = i { ids.first().copied() } else { None });
        let sep = single.last().and_then(|i| if let Item::Special(ids, _) = i { ids.last().copied() } else { None }).or_else(|| first_special(&pair, true));
        let pick = |key: &str, fallback: &[&str]| -> Option<u32> {
            let name = config.get(key).and_then(|v| v.as_str().map(str::to_string).or_else(|| v.get("content").and_then(Json::as_str).map(str::to_string)));
            let one = |n: &str| named.get(n).and_then(|v| v.first().copied());
            name.and_then(|n| one(&n)).or_else(|| fallback.iter().find_map(|f| one(f)))
        };
        let mask = pick("mask_token", &["[MASK]", "<mask>"]);
        let pad = pick("pad_token", &["[PAD]", "<pad>"]).or_else(|| id_of(model_config, "pad_token_id")).unwrap_or(0);
        Ok(EncoderTokenizer { model, tokens, added, normalizer, pre, single, pair, cls, sep, mask, pad, inner_template })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or("", String::as_str)
    }

    /// The mask token's text, as it is typed into a prompt.
    pub fn mask_text(&self) -> Option<&str> {
        self.mask.map(|m| self.token(m))
    }

    fn wordpiece(&self, word: &str, out: &mut Vec<u32>) {
        let Model::WordPiece { vocab, prefix, unk, max_chars } = &self.model else { return };
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > *max_chars {
            out.push(*unk);
            return;
        }
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let mut s: String = chars[start..end].iter().collect();
                if start > 0 {
                    s = format!("{prefix}{s}");
                }
                if let Some(&id) = vocab.get(&s) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    pieces.push(id);
                    start = end;
                }
                None => {
                    out.push(*unk);
                    return;
                }
            }
        }
        out.extend(pieces);
    }

    fn unigram(&self, sp: &SentencePiece, piece: &str, byte_fallback: bool, bytes: &[Option<u32>], out: &mut Vec<u32>) {
        for (id, text) in sp.cut(piece) {
            if id == sp.unk_id() && byte_fallback {
                let ids: Option<Vec<u32>> = text.bytes().map(|b| bytes[b as usize]).collect();
                if let Some(ids) = ids {
                    out.extend(ids);
                    continue;
                }
            }
            out.push(id as u32);
        }
    }

    /// The model's ids for one segment of text with no added tokens in it.
    fn model_ids(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        let normalized = match &self.normalizer {
            Some(n) => n.apply(text),
            None => text.to_string(),
        };
        if let Model::Unigram { sp, whole: true, .. } = &self.model {
            let n = sp.normalize(&normalized);
            if let Model::Unigram { byte_fallback, bytes, .. } = &self.model {
                self.unigram(sp, &n, *byte_fallback, bytes, out);
            }
            return;
        }
        // Added tokens matched on normalised text.
        for (part, hit, at_start) in self.split_added(&normalized, true) {
            if let Some(id) = hit {
                out.push(id);
                continue;
            }
            let pieces = match &self.pre {
                Some(p) => p.apply(vec![part.to_string()], first && at_start),
                None => vec![part.to_string()],
            };
            for piece in pieces {
                match &self.model {
                    Model::WordPiece { .. } => self.wordpiece(&piece, out),
                    Model::Unigram { sp, byte_fallback, bytes, .. } => self.unigram(sp, &piece, *byte_fallback, bytes, out),
                    Model::Bpe(_) => {}
                }
            }
        }
    }

    /// Cut text at added tokens (leftmost, longest first): (text, the token's id when it is one,
    /// whether the part starts the text). `normalized` picks which added tokens are looked for.
    fn split_added<'a>(&self, text: &'a str, normalized: bool) -> Vec<(&'a str, Option<u32>, bool)> {
        let mut out: Vec<(&'a str, Option<u32>, bool)> = Vec::new();
        let mut rest = text;
        let mut offset = 0;
        let mut strip_next = false;
        while !rest.is_empty() {
            let hit = self.added.iter().filter(|a| !a.content.is_empty() && a.normalized == normalized).filter_map(|a| rest.find(&a.content).map(|at| (at, a))).min_by_key(|(at, a)| (*at, usize::MAX - a.content.len()));
            let Some((at, a)) = hit else {
                let r = if strip_next { rest.trim_start() } else { rest };
                if !r.is_empty() {
                    out.push((r, None, offset == 0));
                }
                break;
            };
            let mut before = &rest[..at];
            if strip_next {
                before = before.trim_start();
            }
            if a.lstrip {
                before = before.trim_end();
            }
            if !before.is_empty() {
                out.push((before, None, offset == 0));
            }
            out.push((&rest[at..at + a.content.len()], Some(a.id), false));
            strip_next = a.rstrip;
            offset += at + a.content.len();
            rest = &rest[at + a.content.len()..];
        }
        out
    }

    /// The ids of one text, without special tokens around it.
    pub fn body(&self, text: &str) -> Vec<u32> {
        if let Model::Bpe(t) = &self.model {
            let mut ids = t.encode(text);
            if self.inner_template {
                if self.cls.is_some() && ids.first() == self.cls.as_ref() {
                    ids.remove(0);
                }
                if self.sep.is_some() && ids.last() == self.sep.as_ref() {
                    ids.pop();
                }
            }
            return ids;
        }
        let mut ids = Vec::new();
        for (part, hit, first) in self.split_added(text, false) {
            match hit {
                Some(id) => ids.push(id),
                // A text that starts with spaces does not start at offset 0 once they are gone.
                None => self.model_ids(part, first && !part.starts_with(char::is_whitespace), &mut ids),
            }
        }
        ids
    }

    /// One text, or a pair (question and context, query and passage), with special tokens.
    pub fn encode(&self, text: &str, pair: Option<&str>) -> Encoding {
        let a = self.body(text);
        let b = pair.map(|p| self.body(p));
        let template = if b.is_some() { &self.pair } else { &self.single };
        let mut ids = Vec::new();
        let mut types = Vec::new();
        for item in template {
            match item {
                Item::Special(s, ty) => {
                    ids.extend(s);
                    types.resize(ids.len(), *ty);
                }
                Item::Seq(second, ty) => {
                    let seq = if *second { b.as_deref().unwrap_or(&[]) } else { &a };
                    ids.extend_from_slice(seq);
                    types.resize(ids.len(), *ty);
                }
            }
        }
        let pieces = ids.iter().map(|&i| self.token(i).to_string()).collect();
        Encoding { ids, pieces, types }
    }

    /// Readable text of a token (no `##`, `Ġ` / `▁` turned into a space).
    pub fn display(&self, id: u32) -> String {
        let t = self.token(id);
        match &self.model {
            Model::WordPiece { prefix, .. } => t.strip_prefix(prefix.as_str()).map_or_else(|| t.to_string(), str::to_string),
            Model::Unigram { .. } => t.replace(SPACE, " "),
            Model::Bpe(b) => b.decode(&[id], false),
        }
    }

    /// The ids of the added tokens marked special (`</s>`, `<pad>`, language codes…).
    pub fn special_ids(&self) -> Vec<u32> {
        self.added.iter().filter(|a| a.special).map(|a| a.id).collect()
    }

    /// The added tokens (content, id, special), for language codes and task prefixes.
    pub fn added_tokens(&self) -> Vec<(String, u32, bool)> {
        self.added.iter().map(|a| (a.content.clone(), a.id, a.special)).collect()
    }

    /// Ids back to text: SentencePiece pieces joined (`▁` → space, `<0xXX>` bytes put back, the
    /// first space dropped), BPE through its own decoder; ids in `skip` are left out.
    pub fn decode(&self, ids: &[u32], skip: &[u32]) -> String {
        let kept: Vec<u32> = ids.iter().copied().filter(|i| !skip.contains(i)).collect();
        match &self.model {
            Model::Bpe(b) => b.decode(&kept, true),
            Model::WordPiece { prefix, .. } => {
                let mut out = String::new();
                for &i in &kept {
                    let t = self.token(i);
                    match t.strip_prefix(prefix.as_str()) {
                        Some(rest) => out.push_str(rest),
                        None => {
                            if !out.is_empty() {
                                out.push(' ');
                            }
                            out.push_str(t);
                        }
                    }
                }
                out
            }
            Model::Unigram { .. } => {
                let mut bytes = Vec::new();
                for &i in &kept {
                    let t = self.token(i);
                    let byte = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2).and_then(|h| u8::from_str_radix(h, 16).ok());
                    match byte {
                        Some(b) => bytes.push(b),
                        None => bytes.extend_from_slice(t.replace(SPACE, " ").as_bytes()),
                    }
                }
                let text = String::from_utf8_lossy(&bytes).into_owned();
                text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
            }
        }
    }

    /// Whether a token continues the previous word (WordPiece `##`, or no leading space marker).
    pub fn continues(&self, id: u32) -> bool {
        let t = self.token(id);
        match &self.model {
            Model::WordPiece { prefix, .. } => t.starts_with(prefix.as_str()),
            Model::Unigram { .. } | Model::Bpe(_) => !t.starts_with('Ġ') && !t.starts_with('▁'),
        }
    }
}

/// Ids of the `<0xXX>` byte pieces, by byte value.
fn byte_ids(tokens: &[String]) -> Vec<Option<u32>> {
    let mut out = vec![None; 256];
    for (i, t) in tokens.iter().enumerate() {
        if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                out[b as usize] = Some(i as u32);
            }
        }
    }
    out
}
