//! SentencePiece models (`.spm` / `.model` files), read without the SentencePiece library.
//!
//! A SentencePiece model is a protobuf message holding the pieces (text, score, type), how the
//! model was trained (unigram or BPE) and how text is normalised before it is cut (a compiled
//! character map plus a few switches). Marian translation models ship one for the source
//! language and one for the target language.
//!
//! What is implemented here is what unigram models need: the normaliser exactly as SentencePiece
//! runs it (the compiled `nmt_nfkc` map is a darts-clone double-array trie, looked up here
//! directly), the Viterbi search for the most likely cut, and turning pieces back into text.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, Error, Result};

/// What a piece is for, as SentencePiece numbers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Normal,
    Unknown,
    /// `<s>`, `</s>`: never produced by cutting text.
    Control,
    /// Pieces the trainer was told to keep whole.
    UserDefined,
    Unused,
    Byte,
}

impl PieceType {
    fn from_number(n: u64) -> PieceType {
        match n {
            2 => PieceType::Unknown,
            3 => PieceType::Control,
            4 => PieceType::UserDefined,
            5 => PieceType::Unused,
            6 => PieceType::Byte,
            _ => PieceType::Normal,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    pub kind: PieceType,
}

/// A loaded SentencePiece model.
pub struct SentencePiece {
    pub pieces: Vec<Piece>,
    /// 1 = unigram, 2 = BPE, 3 = word, 4 = char (from the trainer settings).
    pub model_type: u64,
    /// The normaliser's name ("nmt_nfkc", "identity", ...).
    pub normalizer: String,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    /// The compiled character map: double-array trie units, and the replacement strings.
    trie: Vec<u32>,
    replacements: Vec<u8>,
    /// Piece text -> index, for the pieces cutting may produce.
    lookup: HashMap<String, usize>,
    /// Longest piece, in bytes.
    longest: usize,
    min_score: f32,
    max_score: f32,
    unk: usize,
}

// ---------------------------------------------------------------------------------------------
// Protobuf wire format: just enough to walk a message's fields.

struct Wire<'a> {
    bytes: &'a [u8],
    pos: usize,
}

enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64,
    Bytes(&'a [u8]),
}

impl<'a> Wire<'a> {
    fn new(bytes: &'a [u8]) -> Wire<'a> {
        Wire { bytes, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.bytes.get(self.pos).ok_or_else(|| Error::new("The SentencePiece model ends in the middle of a number"))?;
            self.pos += 1;
            value |= ((byte & 0x7F) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("The SentencePiece model has a malformed number")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or_else(|| Error::new("The SentencePiece model is truncated"))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// The next (field number, value), or None at the end.
    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Fixed64
            }
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Field::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            other => bail!("The SentencePiece model uses protobuf wire type {other}, which it should not"),
        };
        Ok(Some((key >> 3, field)))
    }
}

// ---------------------------------------------------------------------------------------------
// Darts-clone double-array trie (the compiled normalisation map)

fn unit_has_leaf(u: u32) -> bool {
    (u >> 8) & 1 == 1
}
fn unit_value(u: u32) -> u32 {
    u & 0x7FFF_FFFF
}
fn unit_label(u: u32) -> u32 {
    u & (0x8000_0000 | 0xFF)
}
fn unit_offset(u: u32) -> u32 {
    (u >> 10) << ((u & (1 << 9)) >> 6)
}

/// Every prefix of `key` stored in the trie: (value, length in bytes), shortest first.
fn common_prefixes(trie: &[u32], key: &[u8]) -> Vec<(u32, usize)> {
    let mut found = Vec::new();
    if trie.is_empty() {
        return found;
    }
    let mut node = unit_offset(trie[0]) as usize;
    for (i, &byte) in key.iter().enumerate() {
        node ^= byte as usize;
        let Some(&unit) = trie.get(node) else { break };
        if unit_label(unit) != byte as u32 {
            break;
        }
        node ^= unit_offset(unit) as usize;
        if unit_has_leaf(unit) {
            if let Some(&leaf) = trie.get(node) {
                found.push((unit_value(leaf), i + 1));
            }
        }
    }
    found
}

/// Length in bytes of the UTF-8 character starting `bytes`, or 1 for an invalid one.
fn char_len(bytes: &[u8]) -> usize {
    let n = match bytes[0] {
        b if b < 0x80 => 1,
        b if b >> 5 == 0b110 => 2,
        b if b >> 4 == 0b1110 => 3,
        b if b >> 3 == 0b11110 => 4,
        _ => 1,
    };
    if n > bytes.len() || std::str::from_utf8(&bytes[..n]).is_err() {
        1
    } else {
        n
    }
}

/// The space marker SentencePiece puts where spaces were.
pub const SPACE: &str = "\u{2581}";

/// The unknown piece costs this much more than the least likely real piece.
const UNKNOWN_PENALTY: f32 = 10.0;

impl SentencePiece {
    pub fn open(path: &Path) -> Result<SentencePiece> {
        let bytes = std::fs::read(path).map_err(|e| Error::new(format!("Could not read {}: {e}", path.display())))?;
        SentencePiece::parse(&bytes).map_err(|e| Error::new(format!("{}: {e}", path.display())))
    }

    pub fn parse(bytes: &[u8]) -> Result<SentencePiece> {
        let mut pieces = Vec::new();
        let mut model_type = 1;
        let mut normalizer = String::from("identity");
        let (mut add_dummy_prefix, mut remove_extra_whitespaces, mut escape_whitespaces) = (true, true, true);
        let mut charsmap: &[u8] = &[];
        let mut top = Wire::new(bytes);
        while let Some((number, field)) = top.next()? {
            match (number, field) {
                // ModelProto.pieces
                (1, Field::Bytes(b)) => {
                    let mut piece = Piece { text: String::new(), score: 0.0, kind: PieceType::Normal };
                    let mut w = Wire::new(b);
                    while let Some((n, f)) = w.next()? {
                        match (n, f) {
                            (1, Field::Bytes(t)) => piece.text = String::from_utf8_lossy(t).into_owned(),
                            (2, Field::Fixed32(s)) => piece.score = f32::from_bits(s),
                            (3, Field::Varint(t)) => piece.kind = PieceType::from_number(t),
                            _ => {}
                        }
                    }
                    pieces.push(piece);
                }
                // ModelProto.trainer_spec: only the model type matters here.
                (2, Field::Bytes(b)) => {
                    let mut w = Wire::new(b);
                    while let Some((n, f)) = w.next()? {
                        if let (3, Field::Varint(t)) = (n, f) {
                            model_type = t;
                        }
                    }
                }
                // ModelProto.normalizer_spec
                (3, Field::Bytes(b)) => {
                    let mut w = Wire::new(b);
                    while let Some((n, f)) = w.next()? {
                        match (n, f) {
                            (1, Field::Bytes(t)) => normalizer = String::from_utf8_lossy(t).into_owned(),
                            (2, Field::Bytes(t)) => charsmap = t,
                            (3, Field::Varint(v)) => add_dummy_prefix = v != 0,
                            (4, Field::Varint(v)) => remove_extra_whitespaces = v != 0,
                            (5, Field::Varint(v)) => escape_whitespaces = v != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        SentencePiece::from_parts(pieces, model_type, normalizer, charsmap, add_dummy_prefix, remove_extra_whitespaces, escape_whitespaces)
    }

    /// A model from its pieces and the compiled normalisation map (also how tokenizer.json's
    /// `Unigram` model and `Precompiled` normaliser are loaded).
    pub fn from_parts(pieces: Vec<Piece>, model_type: u64, normalizer: String, charsmap: &[u8], add_dummy_prefix: bool, remove_extra_whitespaces: bool, escape_whitespaces: bool) -> Result<SentencePiece> {
        if pieces.is_empty() {
            bail!("this is not a SentencePiece model (it has no pieces)");
        }
        // The compiled map: a u32 trie size, the trie, then NUL-terminated replacement strings.
        let (trie, replacements) = if charsmap.len() >= 4 {
            let size = u32::from_le_bytes([charsmap[0], charsmap[1], charsmap[2], charsmap[3]]) as usize;
            if 4 + size > charsmap.len() {
                bail!("its normalisation map is damaged");
            }
            let trie = charsmap[4..4 + size].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            (trie, charsmap[4 + size..].to_vec())
        } else {
            (Vec::new(), Vec::new())
        };
        let mut lookup = HashMap::new();
        let (mut min_score, mut max_score) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut longest = 0;
        let mut unk = 0;
        for (i, p) in pieces.iter().enumerate() {
            match p.kind {
                PieceType::Normal | PieceType::UserDefined => {
                    lookup.insert(p.text.clone(), i);
                    longest = longest.max(p.text.len());
                    if p.kind == PieceType::Normal {
                        min_score = min_score.min(p.score);
                        max_score = max_score.max(p.score);
                    }
                }
                PieceType::Unknown => unk = i,
                _ => {}
            }
        }
        Ok(SentencePiece {
            pieces,
            model_type,
            normalizer,
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            trie,
            replacements,
            lookup,
            longest,
            min_score: if min_score.is_finite() { min_score } else { 0.0 },
            max_score: if max_score.is_finite() { max_score } else { 0.0 },
            unk,
        })
    }

    /// The normalised form of the start of `input`, and how many bytes of it that used.
    fn normalize_prefix<'a>(&'a self, input: &'a [u8]) -> (std::borrow::Cow<'a, [u8]>, usize) {
        // The longest match in the map wins.
        if let Some(&(value, len)) = common_prefixes(&self.trie, input).last() {
            let start = value as usize;
            if start < self.replacements.len() {
                let end = self.replacements[start..].iter().position(|&b| b == 0).map_or(self.replacements.len(), |p| start + p);
                return (std::borrow::Cow::Borrowed(&self.replacements[start..end]), len);
            }
        }
        let n = char_len(input);
        if n == 1 && input[0] >= 0x80 {
            // Not valid UTF-8: SentencePiece puts U+FFFD in its place.
            return (std::borrow::Cow::Owned("\u{FFFD}".as_bytes().to_vec()), 1);
        }
        (std::borrow::Cow::Borrowed(&input[..n]), n)
    }

    /// The replacement for the shortest map entry that `key` starts with.
    fn first_replacement(&self, key: &[u8]) -> Option<&[u8]> {
        let &(value, _) = common_prefixes(&self.trie, key).first()?;
        let start = value as usize;
        let rest = self.replacements.get(start..)?;
        Some(&rest[..rest.iter().position(|&b| b == 0).unwrap_or(rest.len())])
    }

    /// Only the compiled character map, as tokenizer.json's `Precompiled` normaliser applies it:
    /// grapheme by grapheme (a short grapheme is replaced whole when the map knows its start),
    /// otherwise character by character. Spaces are left to the other normalisers.
    pub fn map_chars(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for g in crate::unorm::graphemes(text) {
            if g.len() < 6 {
                if let Some(r) = self.first_replacement(g.as_bytes()) {
                    out.push_str(&String::from_utf8_lossy(r));
                    continue;
                }
            }
            for c in g.chars() {
                let mut buf = [0u8; 4];
                let part = c.encode_utf8(&mut buf);
                match self.first_replacement(part.as_bytes()) {
                    Some(r) => out.push_str(&String::from_utf8_lossy(r)),
                    None => out.push(c),
                }
            }
        }
        out
    }

    /// The id of a piece, when it is in the vocabulary.
    pub fn piece_id(&self, text: &str) -> Option<usize> {
        self.lookup.get(text).copied()
    }

    pub fn unk_id(&self) -> usize {
        self.unk
    }

    /// Text as SentencePiece sees it before cutting: mapped through the normalisation table, extra
    /// spaces removed, spaces turned into `▁`, and a `▁` put in front.
    pub fn normalize(&self, text: &str) -> String {
        let mut input = text.as_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(input.len() + 3);
        if input.is_empty() {
            return String::new();
        }
        let space = SPACE.as_bytes();
        if self.add_dummy_prefix {
            out.extend_from_slice(if self.escape_whitespaces { space } else { b" " });
        }
        let mut previous_space = self.remove_extra_whitespaces;
        while !input.is_empty() {
            let (piece, used) = self.normalize_prefix(input);
            let mut piece: &[u8] = &piece;
            if previous_space {
                while let [b' ', rest @ ..] = piece {
                    piece = rest;
                }
            }
            if !piece.is_empty() {
                for &b in piece {
                    if self.escape_whitespaces && b == b' ' {
                        out.extend_from_slice(space);
                    } else {
                        out.push(b);
                    }
                }
                previous_space = piece.ends_with(b" ");
            }
            input = &input[used..];
            if !self.remove_extra_whitespaces {
                previous_space = false;
            }
        }
        if self.remove_extra_whitespaces {
            let marker: &[u8] = if self.escape_whitespaces { space } else { b" " };
            while out.ends_with(marker) {
                out.truncate(out.len() - marker.len());
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Cut normalised text into the most likely pieces (unigram Viterbi). Returns (piece index,
    /// the text it covers); runs of characters no piece covers become one unknown piece.
    pub fn cut(&self, normalized: &str) -> Vec<(usize, String)> {
        let bytes = normalized.as_bytes();
        let n = bytes.len();
        // best[i]: (score of the best path to byte i, where its last piece starts, piece index).
        let mut best: Vec<(f32, usize, usize)> = vec![(f32::NEG_INFINITY, 0, 0); n + 1];
        best[0].0 = 0.0;
        let unknown_score = self.min_score - UNKNOWN_PENALTY;
        let mut start = 0;
        while start < n {
            if best[start].0 == f32::NEG_INFINITY {
                start += 1;
                continue;
            }
            let here = best[start].0;
            let first_char = char_len(&bytes[start..]);
            let mut single = false;
            let mut end = start;
            // Every piece that matches here, shortest first (as the trie lists them).
            while end < n && end - start < self.longest {
                end += char_len(&bytes[end..]);
                let Ok(text) = std::str::from_utf8(&bytes[start..end]) else { continue };
                if let Some(&id) = self.lookup.get(text) {
                    let p = &self.pieces[id];
                    let score = if p.kind == PieceType::UserDefined { (text.chars().count() as f32) * self.max_score - 0.1 } else { p.score };
                    if here + score > best[end].0 {
                        best[end] = (here + score, start, id);
                    }
                    if end - start == first_char {
                        single = true;
                    }
                }
            }
            if !single {
                let end = start + first_char;
                if here + unknown_score > best[end].0 {
                    best[end] = (here + unknown_score, start, self.unk);
                }
            }
            start += first_char;
        }
        let mut spans = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, from, id) = best[end];
            spans.push((id, from, end));
            end = from;
        }
        spans.reverse();
        // Runs of unknown characters become one unknown piece, as SentencePiece does.
        let mut out: Vec<(usize, String)> = Vec::new();
        let mut last_unknown = false;
        for (id, from, end) in spans {
            let text = String::from_utf8_lossy(&bytes[from..end]).into_owned();
            let unknown = id == self.unk;
            match out.last_mut() {
                Some(previous) if unknown && last_unknown => previous.1.push_str(&text),
                _ => out.push((id, text)),
            }
            last_unknown = unknown;
        }
        out
    }

    /// The pieces of `text`, as SentencePiece's `encode(text, out_type=str)` gives them.
    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        let normalized = self.normalize(text);
        self.cut(&normalized).into_iter().map(|(id, text)| if id == self.unk && self.pieces[id].kind == PieceType::Unknown { text } else { self.pieces[id].text.clone() }).collect()
    }

    /// Pieces back to text: joined, `▁` turned back into spaces, the leading one dropped.
    pub fn decode_pieces(&self, pieces: &[&str]) -> String {
        let text = pieces.concat().replace(SPACE, " ");
        if self.add_dummy_prefix {
            text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
        } else {
            text
        }
    }
}
