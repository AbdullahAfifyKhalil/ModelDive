//! The RWKV "World" tokenizer: a byte trie over `rwkv_vocab_v20230424.txt`, encoding by the
//! longest match at each position (as the reference `TRIE_TOKENIZER`). Each vocabulary line is
//! `id literal length`, the literal a Python `'str'` or `b'bytes'` with escapes.

use modeldive_core::{Error, Result};

pub const VOCAB_FILE: &str = "rwkv_vocab_v20230424.txt";

#[derive(Default)]
struct Node {
    next: Vec<(u8, u32)>,
    id: Option<u32>,
}

pub struct World {
    nodes: Vec<Node>,
    pub tokens: Vec<Vec<u8>>,
}

/// The bytes of a Python string or bytes literal (the subset the vocabulary file uses).
fn literal(s: &str) -> Option<Vec<u8>> {
    let (bytes, body) = match s.strip_prefix('b') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let q = body.chars().next()?;
    if !(q == '\'' || q == '"') || !body.ends_with(q) || body.len() < 2 {
        return None;
    }
    let inner = &body[1..body.len() - 1];
    let mut out = Vec::new();
    let mut chars = inner.chars();
    let push = |out: &mut Vec<u8>, c: char| {
        let mut b = [0u8; 4];
        out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
    };
    while let Some(c) = chars.next() {
        if c != '\\' {
            push(&mut out, c);
            continue;
        }
        let e = chars.next()?;
        let hex = |chars: &mut std::str::Chars, n: usize| -> Option<u32> { u32::from_str_radix(&chars.by_ref().take(n).collect::<String>(), 16).ok() };
        match e {
            'n' => out.push(b'\n'),
            't' => out.push(b'\t'),
            'r' => out.push(b'\r'),
            '0' => out.push(0),
            'a' => out.push(7),
            'b' => out.push(8),
            'f' => out.push(12),
            'v' => out.push(11),
            '\\' | '\'' | '"' => out.push(e as u8),
            'x' => {
                let v = hex(&mut chars, 2)?;
                if bytes {
                    out.push(v as u8);
                } else {
                    push(&mut out, char::from_u32(v)?);
                }
            }
            'u' => push(&mut out, char::from_u32(hex(&mut chars, 4)?)?),
            'U' => push(&mut out, char::from_u32(hex(&mut chars, 8)?)?),
            _ => return None,
        }
    }
    Some(out)
}

impl World {
    pub fn parse(text: &str) -> Result<World> {
        let mut w = World { nodes: vec![Node::default()], tokens: vec![b"<|endoftext|>".to_vec()] };
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let bad = || Error::new(format!("{VOCAB_FILE} line {} is not `id literal length`.", n + 1));
            let (id, rest) = line.split_once(' ').ok_or_else(bad)?;
            let (lit, len) = rest.rsplit_once(' ').ok_or_else(bad)?;
            let id: usize = id.parse().map_err(|_| bad())?;
            let len: usize = len.trim().parse().map_err(|_| bad())?;
            let bytes = literal(lit.trim()).filter(|b| b.len() == len && !b.is_empty()).ok_or_else(bad)?;
            if id == 0 || id > 1 << 22 {
                return Err(bad());
            }
            if w.tokens.len() <= id {
                w.tokens.resize(id + 1, Vec::new());
            }
            w.tokens[id] = bytes.clone();
            let mut at = 0usize;
            for b in bytes {
                at = match w.nodes[at].next.iter().find(|(k, _)| *k == b) {
                    Some((_, nx)) => *nx as usize,
                    None => {
                        w.nodes.push(Node::default());
                        let nx = w.nodes.len() - 1;
                        w.nodes[at].next.push((b, nx as u32));
                        nx
                    }
                };
            }
            w.nodes[at].id = Some(id as u32);
        }
        Ok(w)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let src = text.as_bytes();
        let mut ids = Vec::new();
        let mut i = 0;
        while i < src.len() {
            let (mut at, mut best) = (0usize, None);
            let mut j = i;
            while j < src.len() {
                match self.nodes[at].next.iter().find(|(k, _)| *k == src[j]) {
                    Some((_, nx)) => {
                        at = *nx as usize;
                        j += 1;
                        if let Some(id) = self.nodes[at].id {
                            best = Some((id, j));
                        }
                    }
                    None => break,
                }
            }
            match best {
                Some((id, end)) => {
                    ids.push(id);
                    i = end;
                }
                // A byte the vocabulary lacks (only in cut-down vocabularies): skip it.
                None => i += 1,
            }
        }
        ids
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().filter(|&&i| i != 0).flat_map(|&i| self.tokens.get(i as usize).cloned().unwrap_or_default()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals() {
        assert_eq!(literal("'a b'"), Some(b"a b".to_vec()));
        assert_eq!(literal("b'\\x80'"), Some(vec![0x80]));
        assert_eq!(literal("'\\u2002'"), Some("\u{2002}".as_bytes().to_vec()));
        assert_eq!(literal("\"it's\""), Some(b"it's".to_vec()));
        assert_eq!(literal("'\\x0b'"), Some(vec![11]));
        assert_eq!(literal("oops"), None);
    }
}
