//! A small backtracking regular-expression engine, for the patterns tokenizers split text with.
//!
//! It covers what those patterns use: alternation, groups `(?:...)` and `(?i:...)`, classes with
//! `\p{..}`, `\s`, `\d`, `\w` and their negations, the quantifiers `? * + {m,n}` (greedy and lazy),
//! negative and positive look-ahead, and `^` / `$`. Alternatives are tried left to right, as in
//! Oniguruma and the Rust `fancy-regex` crate that tokenizers are built with.

use crate::unicode::Category;

#[derive(Debug, Clone)]
enum Item {
    Char(char),
    Any,
    Class(Box<Class>),
    Group(Box<Node>),
    LookAhead(Box<Node>, bool),
    Start,
    End,
}

#[derive(Debug, Clone)]
struct Class {
    negated: bool,
    parts: Vec<Part>,
}

#[derive(Debug, Clone)]
enum Part {
    Range(char, char),
    Category(Category, bool),
    Space(bool),
    Digit(bool),
    Word(bool),
}

#[derive(Debug, Clone)]
struct Piece {
    item: Item,
    min: usize,
    max: usize,
    lazy: bool,
    insensitive: bool,
}

/// Alternatives of sequences of pieces.
#[derive(Debug, Clone)]
struct Node {
    alternatives: Vec<Vec<Piece>>,
}

#[derive(Debug, Clone)]
pub struct Regex {
    root: Node,
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
    _text: &'a str,
}

impl Part {
    fn matches(&self, c: char, insensitive: bool) -> bool {
        match *self {
            Part::Range(lo, hi) => {
                (lo..=hi).contains(&c)
                    || insensitive && (c.to_lowercase().any(|l| (lo..=hi).contains(&l)) || c.to_uppercase().any(|u| (lo..=hi).contains(&u)))
            }
            Part::Category(cat, negated) => cat.contains(c) != negated,
            Part::Space(negated) => c.is_whitespace() != negated,
            Part::Digit(negated) => c.is_numeric() != negated,
            Part::Word(negated) => (c.is_alphanumeric() || c == '_') != negated,
        }
    }
}

impl Class {
    fn matches(&self, c: char, insensitive: bool) -> bool {
        self.parts.iter().any(|p| p.matches(c, insensitive)) != self.negated
    }
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn error(&self, what: &str) -> String {
        format!("unsupported pattern at {}: {what}", self.pos)
    }

    fn alternation(&mut self, insensitive: bool) -> Result<Node, String> {
        let mut alternatives = vec![self.sequence(insensitive)?];
        while self.eat('|') {
            alternatives.push(self.sequence(insensitive)?);
        }
        Ok(Node { alternatives })
    }

    fn sequence(&mut self, insensitive: bool) -> Result<Vec<Piece>, String> {
        let mut pieces = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let item = self.atom(insensitive)?;
            let (min, max) = match self.peek() {
                Some('?') => {
                    self.pos += 1;
                    (0, 1)
                }
                Some('*') => {
                    self.pos += 1;
                    (0, usize::MAX)
                }
                Some('+') => {
                    self.pos += 1;
                    (1, usize::MAX)
                }
                Some('{') if self.chars[self.pos..].iter().take_while(|&&c| c != '}').all(|c| c.is_ascii_digit() || *c == ',' || *c == '{') => {
                    self.pos += 1;
                    let mut text = String::new();
                    while let Some(c) = self.peek() {
                        self.pos += 1;
                        if c == '}' {
                            break;
                        }
                        text.push(c);
                    }
                    let (lo, hi) = match text.split_once(',') {
                        Some((lo, "")) => (lo.parse().unwrap_or(0), usize::MAX),
                        Some((lo, hi)) => (lo.parse().unwrap_or(0), hi.parse().unwrap_or(usize::MAX)),
                        None => {
                            let n = text.parse().unwrap_or(1);
                            (n, n)
                        }
                    };
                    (lo, hi)
                }
                _ => (1, 1),
            };
            let quantified = !(min == 1 && max == 1);
            let lazy = quantified && self.eat('?');
            // Possessive quantifiers are not used by tokenizer patterns; treat `+` after one as greedy.
            if quantified && !lazy {
                self.eat('+');
            }
            pieces.push(Piece { item, min, max, lazy, insensitive });
        }
        Ok(pieces)
    }

    fn escape(&mut self) -> Result<Part, String> {
        let c = self.peek().ok_or_else(|| self.error("trailing backslash"))?;
        self.pos += 1;
        Ok(match c {
            's' => Part::Space(false),
            'S' => Part::Space(true),
            'd' => Part::Digit(false),
            'D' => Part::Digit(true),
            'w' => Part::Word(false),
            'W' => Part::Word(true),
            'p' | 'P' => {
                let negated = c == 'P';
                let name = if self.eat('{') {
                    let mut name = String::new();
                    while let Some(d) = self.peek() {
                        self.pos += 1;
                        if d == '}' {
                            break;
                        }
                        name.push(d);
                    }
                    name
                } else {
                    self.peek().map(|d| {
                        self.pos += 1;
                        d.to_string()
                    }).unwrap_or_default()
                };
                Part::Category(Category::from_name(&name).ok_or_else(|| self.error(&format!("category {name}")))?, negated)
            }
            'n' => Part::Range('\n', '\n'),
            'r' => Part::Range('\r', '\r'),
            't' => Part::Range('\t', '\t'),
            'f' => Part::Range('\u{c}', '\u{c}'),
            'v' => Part::Range('\u{b}', '\u{b}'),
            'x' => {
                let mut hex = String::new();
                if self.eat('{') {
                    while let Some(d) = self.peek() {
                        self.pos += 1;
                        if d == '}' {
                            break;
                        }
                        hex.push(d);
                    }
                } else {
                    for _ in 0..2 {
                        if let Some(d) = self.peek() {
                            hex.push(d);
                            self.pos += 1;
                        }
                    }
                }
                let ch = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32).ok_or_else(|| self.error("bad \\x"))?;
                Part::Range(ch, ch)
            }
            'u' => {
                let hex: String = self.chars[self.pos..(self.pos + 4).min(self.chars.len())].iter().collect();
                self.pos += 4;
                let ch = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32).ok_or_else(|| self.error("bad \\u"))?;
                Part::Range(ch, ch)
            }
            other => Part::Range(other, other),
        })
    }

    fn class(&mut self) -> Result<Class, String> {
        let negated = self.eat('^');
        let mut parts = Vec::new();
        let mut first = true;
        loop {
            let c = self.peek().ok_or_else(|| self.error("unterminated class"))?;
            if c == ']' && !first {
                self.pos += 1;
                break;
            }
            first = false;
            self.pos += 1;
            let start = if c == '\\' {
                match self.escape()? {
                    Part::Range(a, _) => a,
                    other => {
                        parts.push(other);
                        continue;
                    }
                }
            } else {
                c
            };
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&n| n != ']') {
                self.pos += 1;
                let mut end = self.peek().unwrap();
                self.pos += 1;
                if end == '\\' {
                    if let Part::Range(a, _) = self.escape()? {
                        end = a;
                    }
                }
                parts.push(Part::Range(start, end));
            } else {
                parts.push(Part::Range(start, start));
            }
        }
        Ok(Class { negated, parts })
    }

    fn atom(&mut self, insensitive: bool) -> Result<Item, String> {
        let c = self.peek().ok_or_else(|| self.error("unexpected end"))?;
        self.pos += 1;
        Ok(match c {
            '.' => Item::Any,
            '^' => Item::Start,
            '$' => Item::End,
            '[' => Item::Class(Box::new(self.class()?)),
            '\\' => match self.escape()? {
                Part::Range(a, b) if a == b => Item::Char(a),
                part => Item::Class(Box::new(Class { negated: false, parts: vec![part] })),
            },
            '(' => {
                if self.depth >= 64 {
                    return Err(self.error("group nesting limit exceeded"));
                }
                self.depth += 1;
                let res = (|| {
                    let item = if self.eat('?') {
                        match self.peek() {
                            Some(':') => {
                                self.pos += 1;
                                Item::Group(Box::new(self.alternation(insensitive)?))
                            }
                            Some('!') | Some('=') => {
                                let negative = self.peek() == Some('!');
                                self.pos += 1;
                                Item::LookAhead(Box::new(self.alternation(insensitive)?), negative)
                            }
                            Some('i') => {
                                self.pos += 1;
                                if !self.eat(':') {
                                    return Err(self.error("flag groups other than (?i:...)"));
                                }
                                Item::Group(Box::new(self.alternation(true)?))
                            }
                            _ => return Err(self.error("group kind")),
                        }
                    } else {
                        Item::Group(Box::new(self.alternation(insensitive)?))
                    };
                    if !self.eat(')') {
                        return Err(self.error("missing )"));
                    }
                    Ok(item)
                })();
                self.depth -= 1;
                res?
            }
            other => Item::Char(other),
        })
    }
}

/// Matching state: the text as chars.
struct Matcher<'a> {
    text: &'a [char],
    steps: usize,
}

const MAX_STEPS: usize = 50_000_000;

impl Matcher<'_> {
    fn single(&self, item: &Item, at: usize, insensitive: bool) -> Option<usize> {
        let c = *self.text.get(at)?;
        let ok = match item {
            Item::Char(x) => *x == c || insensitive && c.to_lowercase().eq(x.to_lowercase()),
            Item::Any => c != '\n',
            Item::Class(class) => class.matches(c, insensitive),
            _ => return None,
        };
        ok.then_some(at + 1)
    }

    /// Match `pieces[i..]` at `at`, then call `rest` with each end position until it succeeds.
    fn seq(&mut self, pieces: &[Piece], i: usize, at: usize, rest: &mut dyn FnMut(&mut Self, usize) -> bool) -> bool {
        self.steps += 1;
        if self.steps > MAX_STEPS {
            return false;
        }
        let Some(piece) = pieces.get(i) else { return rest(self, at) };
        match &piece.item {
            Item::Start => at == 0 && self.seq(pieces, i + 1, at, rest),
            Item::End => at == self.text.len() && self.seq(pieces, i + 1, at, rest),
            Item::LookAhead(node, negative) => {
                let found = self.node(node, at, &mut |_, _| true);
                found != *negative && self.seq(pieces, i + 1, at, rest)
            }
            Item::Group(node) => {
                let node = node.clone();
                self.repeat_group(&node, piece, pieces, i, at, 0, rest)
            }
            item => {
                // Simple items: collect the positions reachable by each repetition count.
                let mut ends = vec![at];
                let mut pos = at;
                while ends.len() - 1 < piece.max {
                    match self.single(item, pos, piece.insensitive) {
                        Some(next) => {
                            pos = next;
                            ends.push(pos);
                        }
                        None => break,
                    }
                }
                if ends.len() - 1 < piece.min {
                    return false;
                }
                let counts: Vec<usize> = if piece.lazy { (piece.min..ends.len()).collect() } else { (piece.min..ends.len()).rev().collect() };
                for count in counts {
                    if self.seq(pieces, i + 1, ends[count], rest) {
                        return true;
                    }
                }
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn repeat_group(&mut self, node: &Node, piece: &Piece, pieces: &[Piece], i: usize, at: usize, done: usize, rest: &mut dyn FnMut(&mut Self, usize) -> bool) -> bool {
        if done >= 1024 {
            return false;
        }
        let can_stop = done >= piece.min;
        let can_more = done < piece.max;
        if piece.lazy && can_stop && self.seq(pieces, i + 1, at, rest) {
            return true;
        }
        if can_more {
            let more = self.node(node, at, &mut |m, end| {
                // An empty repetition would loop forever.
                end != at && m.repeat_group(node, piece, pieces, i, end, done + 1, rest)
            });
            if more {
                return true;
            }
        }
        !piece.lazy && can_stop && self.seq(pieces, i + 1, at, rest)
    }

    fn node(&mut self, node: &Node, at: usize, rest: &mut dyn FnMut(&mut Self, usize) -> bool) -> bool {
        for alternative in &node.alternatives {
            if self.seq(alternative, 0, at, rest) {
                return true;
            }
        }
        false
    }
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, String> {
        let mut parser = Parser { chars: pattern.chars().collect(), pos: 0, depth: 0, _text: pattern };
        let root = parser.alternation(false)?;
        if parser.pos != parser.chars.len() {
            return Err(parser.error("unbalanced )"));
        }
        Ok(Regex { root })
    }

    /// Non-overlapping matches, as char index ranges, scanning left to right.
    pub fn find_iter(&self, text: &[char]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut start = 0;
        let mut m = Matcher { text, steps: 0 };
        while start <= text.len() {
            if m.steps > MAX_STEPS {
                break;
            }
            let mut found = None;
            m.node(&self.root, start, &mut |_, end| {
                found = Some(end);
                true
            });
            match found {
                Some(end) => {
                    if end > start {
                        out.push((start, end));
                        start = end;
                    } else {
                        start += 1;
                    }
                }
                None => start += 1,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(pattern: &str, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        Regex::new(pattern).unwrap().find_iter(&chars).into_iter().map(|(a, b)| chars[a..b].iter().collect()).collect()
    }

    #[test]
    fn tokenizer_pattern() {
        let qwen = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(split(qwen, "Hello world's  123!\n\nok"), vec!["Hello", " world", "'s", " ", " ", "1", "2", "3", "!\n\n", "ok"]);
        assert_eq!(split(r"\p{N}{1,3}", "12345"), vec!["123", "45"]);
        assert_eq!(split(r"a+?b", "aaab"), vec!["aaab"]);
        assert_eq!(split(r"(?:ab)+", "ababx"), vec!["abab"]);
    }
}
