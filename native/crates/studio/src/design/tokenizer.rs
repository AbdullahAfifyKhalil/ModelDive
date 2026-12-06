//! Train a byte-level BPE tokeniser on your own text (GPT-2 style: bytes, a pre-split into
//! words / numbers / punctuation with the leading space kept, greedy pair merges), analyse it,
//! and write it as a Hugging Face `tokenizer.json`.

use std::collections::HashMap;

use modeldive_core::{obj, Json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() || c.is_ascii_alphabetic() || (!c.is_ascii() && c.is_alphanumeric() && !c.is_numeric()) {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// Splits text into pre-tokens: an optional single leading space plus a run of one class
/// (letters, digits, other), or a run of whitespace.
pub fn pre_split(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < cs.len() {
        let st = cs[i].0;
        let mut j = i;
        if cs[j].1 == ' ' && j + 1 < cs.len() && class(cs[j + 1].1) != Class::Space {
            j += 1;
        }
        let k = class(cs[j].1);
        j += 1;
        while j < cs.len() && class(cs[j].1) == k && !(k == Class::Space && j + 1 < cs.len() && cs[j].1 == ' ' && class(cs[j + 1].1) != Class::Space) {
            j += 1;
        }
        let end = if j < cs.len() { cs[j].0 } else { text.len() };
        out.push(&text[st..end]);
        i = j;
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct Bpe {
    /// Token bytes by id (0–255 are the bytes).
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<(u32, u32)>,
    rank: HashMap<(u32, u32), u32>,
}

impl Bpe {
    pub fn train(docs: &[String], vocab_size: usize, progress: &dyn Fn(f32)) -> Bpe {
        let mut counts: HashMap<&[u8], u64> = HashMap::new();
        for d in docs {
            for w in pre_split(d) {
                *counts.entry(w.as_bytes()).or_default() += 1;
            }
        }
        let mut words: Vec<(Vec<u32>, u64)> = counts.into_iter().map(|(w, c)| (w.iter().map(|&b| b as u32).collect(), c)).collect();
        words.sort();
        let mut bpe = Bpe { vocab: (0..=255u8).map(|b| vec![b]).collect(), ..Default::default() };
        let target = vocab_size.max(257);
        while bpe.vocab.len() < target {
            let mut pairs: HashMap<(u32, u32), u64> = HashMap::new();
            for (w, c) in &words {
                for p in w.windows(2) {
                    *pairs.entry((p[0], p[1])).or_default() += c;
                }
            }
            let Some((&best, &n)) = pairs.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) else { break };
            if n < 2 {
                break;
            }
            let id = bpe.vocab.len() as u32;
            let mut bytes = bpe.vocab[best.0 as usize].clone();
            bytes.extend_from_slice(&bpe.vocab[best.1 as usize]);
            bpe.vocab.push(bytes);
            bpe.rank.insert(best, bpe.merges.len() as u32);
            bpe.merges.push(best);
            for (w, _) in words.iter_mut() {
                if w.len() < 2 {
                    continue;
                }
                let mut o = Vec::with_capacity(w.len());
                let mut i = 0;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == best.0 && w[i + 1] == best.1 {
                        o.push(id);
                        i += 2;
                    } else {
                        o.push(w[i]);
                        i += 1;
                    }
                }
                *w = o;
            }
            if bpe.merges.len().is_multiple_of(32) {
                progress((bpe.vocab.len() - 256) as f32 / (target - 256) as f32);
            }
        }
        bpe
    }

    /// Encodes by applying merges in rank order inside each pre-token (as HF's BPE does).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for w in pre_split(text) {
            let mut s: Vec<u32> = w.bytes().map(u32::from).collect();
            loop {
                let best = s.windows(2).enumerate().filter_map(|(i, p)| self.rank.get(&(p[0], p[1])).map(|r| (*r, i))).min();
                let Some((r, _)) = best else { break };
                let (a, b) = self.merges[r as usize];
                let id = 256 + r;
                let mut o = Vec::with_capacity(s.len());
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                        o.push(id);
                        i += 2;
                    } else {
                        o.push(s[i]);
                        i += 1;
                    }
                }
                s = o;
            }
            out.extend(s);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.vocab.get(i as usize).cloned().unwrap_or_default()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Compression and use on held-out text.
    pub fn analyse(&self, docs: &[String]) -> Json {
        let (mut bytes, mut tokens, mut words) = (0usize, 0usize, 0usize);
        let mut used = vec![0u64; self.vocab.len()];
        for d in docs {
            let ids = self.encode(d);
            bytes += d.len();
            tokens += ids.len();
            words += d.split_whitespace().count();
            for i in ids {
                used[i as usize] += 1;
            }
        }
        let mut top: Vec<(u64, usize)> = used.iter().enumerate().filter(|(i, _)| *i >= 256).map(|(i, c)| (*c, i)).collect();
        top.sort_by(|a, b| b.cmp(a));
        let learned = self.vocab.len().saturating_sub(256).max(1);
        obj! {
            "vocab_size" => self.vocab.len(), "merges" => self.merges.len(), "bytes" => bytes, "tokens" => tokens,
            "bytes_per_token" => if tokens > 0 { bytes as f64 / tokens as f64 } else { 0.0 },
            "tokens_per_word" => if words > 0 { tokens as f64 / words as f64 } else { 0.0 },
            "learned_tokens_used" => used.iter().skip(256).filter(|c| **c > 0).count() as f64 / learned as f64,
            "top_tokens" => Json::Array(top.iter().take(20).map(|(c, i)| obj! { "token" => String::from_utf8_lossy(&self.vocab[*i]).into_owned(), "count" => *c as i64 }).collect()),
        }
    }

    /// A Hugging Face `tokenizer.json` (byte-level BPE; the GPT-2 byte ↔ character table).
    pub fn to_hf(&self) -> Json {
        let map = byte_chars();
        let s = |id: u32| -> String { self.vocab[id as usize].iter().map(|b| map[*b as usize]).collect() };
        let vocab = Json::Object((0..self.vocab.len() as u32).map(|i| (s(i), Json::from(i as i64))).collect());
        let merges = Json::Array(self.merges.iter().map(|(a, b)| Json::from(format!("{} {}", s(*a), s(*b)))).collect());
        obj! {
            "version" => "1.0", "truncation" => Json::Null, "padding" => Json::Null, "added_tokens" => Json::Array(vec![]), "normalizer" => Json::Null,
            "pre_tokenizer" => obj! { "type" => "ByteLevel", "add_prefix_space" => false, "trim_offsets" => true, "use_regex" => true },
            "post_processor" => Json::Null, "decoder" => obj! { "type" => "ByteLevel", "add_prefix_space" => false, "trim_offsets" => true, "use_regex" => true },
            "model" => obj! { "type" => "BPE", "dropout" => Json::Null, "unk_token" => Json::Null, "continuing_subword_prefix" => Json::Null, "end_of_word_suffix" => Json::Null, "fuse_unk" => false, "byte_fallback" => false, "vocab" => vocab, "merges" => merges },
        }
    }
}

/// GPT-2's printable stand-ins for the 256 byte values.
pub fn byte_chars() -> Vec<char> {
    let mut keep: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut chars: Vec<u32> = keep.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !keep.contains(&b) {
            keep.push(b);
            chars.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec![' '; 256];
    for (b, c) in keep.iter().zip(chars) {
        out[*b as usize] = char::from_u32(c).unwrap_or('?');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trains_round_trips_and_compresses() {
        let text = "the cat sat on the mat. the cat ate the rat; the rat sat on the hat. 123 + 456 = 579\n".repeat(30);
        let docs = vec![text.clone()];
        let bpe = Bpe::train(&docs, 300, &|_| {});
        assert!(bpe.vocab.len() > 280);
        let ids = bpe.encode(&text);
        assert_eq!(bpe.decode(&ids), text);
        let a = bpe.analyse(&docs);
        assert!(a.get("bytes_per_token").and_then(Json::as_f64).unwrap() > 2.5);
        assert_eq!(pre_split("Hello  world, 42!"), vec!["Hello", " ", " world", ",", " 42", "!"]);
        // Arabic text stays whole words.
        assert_eq!(pre_split("مرحبا بالعالم"), vec!["مرحبا", " بالعالم"]);
    }

    #[test]
    fn writes_a_tokenizer_the_engine_reads() {
        let text = "low lower lowest newer wider new news ".repeat(50);
        let bpe = Bpe::train(std::slice::from_ref(&text), 290, &|_| {});
        let dir = std::env::temp_dir().join(format!("md-bpe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), bpe.to_hf().to_compact()).unwrap();
        let t = modeldive_engine::tokenizer::Tokenizer::open(&dir).expect("the engine opens it");
        let sample = "lower newest widen low";
        assert_eq!(t.encode_bare(sample), bpe.encode(sample));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
