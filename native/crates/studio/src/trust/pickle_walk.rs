//! Walking pickles without running them: every opcode of protocols 0 to 5, on an abstract stack
//! that keeps only what is needed to name each import (strings, marks and "something").
//!
//! The walk must never be more lenient than Python in a way that hides an import: where it cannot
//! be sure (a name built at load time, an extension code, an opcode that does not fit the stack)
//! it records an unknown import or stops with an error, and the scan then asks for a review.

use super::{classify, Severity};
use std::collections::HashMap;

/// One import seen in a pickle.
#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub module: String,
    pub name: String,
    pub count: usize,
}

/// What walking a pickle stream found.
#[derive(Default, Debug)]
pub struct PickleScan {
    pub imports: Vec<Import>,
    index: HashMap<(String, String), usize>,
    /// Calls made while loading (REDUCE, BUILD, INST, OBJ, NEWOBJ …).
    pub calls: usize,
    /// Pickles read to their STOP.
    pub pickles: usize,
    pub protocol: u8,
    /// Opcodes read before the first error.
    pub ops: usize,
    /// Set when the stream could not be walked to its end.
    pub error: Option<String>,
}

/// More different imports than this in one file are not listed one by one.
const MAX_IMPORTS: usize = 10_000;
/// Stack and memo entries kept while walking one pickle.
const MAX_ENTRIES: usize = 1 << 24;
/// Longest string that can still be a module or attribute name.
const MAX_NAME: usize = 1024;
/// How much of an unreadable tail is searched for dangerous imports.
const SWEEP: usize = 64 << 20;
/// The first pickle of a `torch.save` file written before PyTorch 1.6: a magic number.
const TORCH_MAGIC: &[u8] = &[0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];
/// Those files hold five pickles (magic, protocol, system info, the object, storage keys), then raw tensor data.
const TORCH_PICKLES: usize = 5;

impl PickleScan {
    fn add(&mut self, module: &str, name: &str) {
        let key = (module.to_string(), name.to_string());
        if let Some(&i) = self.index.get(&key) {
            self.imports[i].count += 1;
            return;
        }
        if self.imports.len() >= MAX_IMPORTS {
            self.fail("it imports more than 10,000 different names".into());
            if classify(module, name) != Severity::Danger || self.imports.len() >= 2 * MAX_IMPORTS {
                return;
            }
        }
        self.index.insert(key, self.imports.len());
        self.imports.push(Import { module: module.into(), name: name.into(), count: 1 });
    }

    /// Keep the first problem: what comes after it is the less certain part.
    fn fail(&mut self, why: String) {
        self.error.get_or_insert(why);
    }

    /// An import Python could carry out: names made of identifier characters and dots.
    pub fn plausible_import(&self) -> bool {
        self.imports.iter().any(|i| i.module == "?" || (is_name(&i.module) && is_name(&i.name)))
    }

    pub fn danger(&self) -> bool {
        self.imports.iter().any(|i| classify(&i.module, &i.name) == Severity::Danger)
    }
}

fn is_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') && !s.starts_with(|c: char| c.is_ascii_digit())
}

/// What the walk remembers of a value: strings as ranges of the input, everything else as `Other`.
#[derive(Clone, Copy)]
enum Slot {
    Mark,
    /// UTF-8 text at (start, length).
    Text(usize, usize),
    /// A quoted protocol-0 string, with escapes.
    Quoted(usize, usize),
    /// A protocol-0 line of raw-unicode-escape text.
    RawUnicode(usize, usize),
    /// A joblib array wrapper: the array's raw bytes follow once its state is set.
    JoblibClass,
    JoblibArray,
    Other,
}

/// Python's string escapes, as far as names need them. None if an escape is not understood.
fn unescape(raw: &[u8], unicode_only: bool) -> Option<String> {
    let mut out = String::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] != b'\\' {
            let start = i;
            while i < raw.len() && raw[i] != b'\\' {
                i += 1;
            }
            out.push_str(std::str::from_utf8(&raw[start..i]).ok()?);
            continue;
        }
        let kind = *raw.get(i + 1)?;
        let hex = |n: usize| -> Option<char> { char::from_u32(u32::from_str_radix(std::str::from_utf8(raw.get(i + 2..i + 2 + n)?).ok()?, 16).ok()?) };
        let (c, used) = match (kind, unicode_only) {
            (b'u', true) => (hex(4)?, 6),
            (b'U', true) => (hex(8)?, 10),
            (_, true) => ('\\', 1),
            (b'x', _) => (hex(2)?, 4),
            (b'n', _) => ('\n', 2),
            (b't', _) => ('\t', 2),
            (b'r', _) => ('\r', 2),
            (b'\\' | b'\'' | b'"', _) => (kind as char, 2),
            (b'0'..=b'7', _) => {
                let digits = raw[i + 1..].iter().take(3).take_while(|b| (b'0'..=b'7').contains(b)).count();
                (char::from_u32(u32::from_str_radix(std::str::from_utf8(&raw[i + 1..i + 1 + digits]).ok()?, 8).ok()?)?, 1 + digits)
            }
            _ => return None,
        };
        out.push(c);
        i += used;
    }
    Some(out)
}

struct Walk<'a> {
    bytes: &'a [u8],
    pos: usize,
    stack: Vec<Slot>,
    memo: HashMap<u64, Slot>,
    /// Started in the middle: a value saved earlier may be read back.
    part: bool,
}

impl<'a> Walk<'a> {
    fn take(&mut self, n: u64) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(usize::try_from(n).ok()?)?;
        let s = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    fn le(&mut self, n: u64) -> Option<u64> {
        Some(self.take(n)?.iter().rev().fold(0u64, |a, &b| (a << 8) | b as u64))
    }

    /// The rest of the line, as (start, length) without its newline.
    fn line(&mut self) -> Option<(usize, usize)> {
        let rest = self.bytes.get(self.pos..)?;
        let n = rest.iter().position(|&b| b == b'\n')?;
        let at = self.pos;
        self.pos += n + 1;
        Some((at, n))
    }

    fn line_text(&mut self) -> Option<&'a str> {
        let (at, n) = self.line()?;
        std::str::from_utf8(&self.bytes[at..at + n]).ok()
    }

    fn line_index(&mut self) -> Option<u64> {
        self.line_text()?.trim().replace('_', "").parse().ok()
    }

    /// Pop one value; a mark is not a value.
    fn pop(&mut self) -> Option<Slot> {
        match self.stack.last()? {
            Slot::Mark => None,
            _ => self.stack.pop(),
        }
    }

    fn pops(&mut self, n: usize) -> Option<()> {
        (0..n).try_for_each(|_| self.pop().map(|_| ()))
    }

    /// Drop everything down to and including the topmost mark; the number of values dropped.
    fn pop_mark(&mut self) -> Option<usize> {
        let at = self.stack.iter().rposition(|s| matches!(s, Slot::Mark))?;
        let n = self.stack.len() - at - 1;
        self.stack.truncate(at);
        Some(n)
    }

    fn top(&self) -> Option<Slot> {
        self.stack.last().copied().filter(|s| !matches!(s, Slot::Mark))
    }

    fn name(&self, s: Slot) -> Option<String> {
        let get = |(at, n): (usize, usize)| self.bytes.get(at..at + n).filter(|_| n <= MAX_NAME);
        match s {
            Slot::Text(a, n) => Some(std::str::from_utf8(get((a, n))?).ok()?.to_string()),
            Slot::Quoted(a, n) => unescape(get((a, n))?, false),
            Slot::RawUnicode(a, n) => unescape(get((a, n))?, true),
            _ => None,
        }
    }

    fn push_global(&mut self, out: &mut PickleScan, module: &str, name: &str) {
        out.add(module, name);
        self.stack.push(if module == "joblib.numpy_pickle" && name.ends_with("ArrayWrapper") { Slot::JoblibClass } else { Slot::Other });
    }

    /// One opcode after its first byte. None when it is unknown, cut short or does not fit the stack.
    fn step(&mut self, op: u8, out: &mut PickleScan) -> Option<()> {
        let mut push = Some(Slot::Other);
        match op {
            b'(' => push = Some(Slot::Mark),
            b'0' => {
                // POP removes a mark when nothing was pushed after it.
                self.stack.pop()?;
                push = None;
            }
            b'1' => {
                self.pop_mark()?;
                push = None;
            }
            b'2' => push = Some(self.top()?),
            b'N' | b'}' | b']' | b')' | 0x88 | 0x89 | 0x8f | 0x97 => {}
            0x98 => {
                self.top()?;
                push = None;
            }
            b'a' => {
                self.pop()?;
                self.top()?;
                push = None;
            }
            b's' => {
                self.pops(2)?;
                self.top()?;
                push = None;
            }
            b'e' | b'u' | 0x90 => {
                self.pop_mark()?;
                self.top()?;
                push = None;
            }
            b'd' | b'l' | b't' | 0x91 => {
                self.pop_mark()?;
            }
            0x85..=0x87 => self.pops((op - 0x84) as usize)?,
            b'Q' => self.pops(1)?,
            b'R' | 0x81 | 0x92 => {
                out.calls += 1;
                self.pops(if op == 0x92 { 2 } else { 1 })?;
                if matches!(self.pop()?, Slot::JoblibClass) {
                    push = Some(Slot::JoblibArray);
                }
            }
            b'b' => {
                out.calls += 1;
                self.pop()?;
                if matches!(self.top()?, Slot::JoblibArray) {
                    // `joblib.load` skips the array's bytes here, `pickle.load` runs on into them.
                    // The walk goes on as `pickle.load` would; either way the rest is not vouched for.
                    out.fail(format!("joblib stores an array's raw data at byte {}", self.pos));
                }
                push = None;
            }
            b'o' => {
                out.calls += 1;
                if self.pop_mark()? == 0 {
                    return None;
                }
            }
            b'i' => {
                out.calls += 1;
                let (m, n) = (self.line_text()?, self.line_text()?);
                self.pop_mark()?;
                self.push_global(out, m, n);
                push = None;
            }
            b'c' => {
                let (m, n) = (self.line_text()?, self.line_text()?);
                self.push_global(out, m, n);
                push = None;
            }
            0x93 => {
                let name = self.pop()?;
                let module = self.pop()?;
                match (self.name(module), self.name(name)) {
                    (Some(m), Some(n)) => self.push_global(out, &m, &n),
                    _ => self.push_global(out, "?", "? (a name built at load time)"),
                }
                push = None;
            }
            0x82..=0x84 => {
                // An extension code stands for whatever the loading program registered under it.
                let code = self.le(1 << (op - 0x82))?;
                self.push_global(out, "?", &format!("? (extension code {code})"));
                push = None;
            }
            b'I' | b'L' => {
                let t = self.line_text()?.trim().trim_end_matches('L');
                let digits = t.trim_start_matches(['-', '+']);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit() || matches!(b, b'_' | b'x' | b'X' | b'o' | b'O')) {
                    return None;
                }
            }
            b'F' => {
                self.line_text()?.trim().replace('_', "").parse::<f64>().ok()?;
            }
            b'P' => {
                self.line()?;
            }
            b'S' => {
                let (at, n) = self.line()?;
                let raw = &self.bytes[at..at + n];
                let end = raw.iter().rposition(|b| !b.is_ascii_whitespace())? + 1;
                let start = raw.iter().position(|b| !b.is_ascii_whitespace())?;
                if end - start < 2 || raw[start] != raw[end - 1] || !matches!(raw[start], b'\'' | b'"') {
                    return None;
                }
                push = Some(Slot::Quoted(at + start + 1, end - start - 2));
            }
            b'V' => {
                let (at, n) = self.line()?;
                push = Some(Slot::RawUnicode(at, n));
            }
            b'g' | b'h' | b'j' => {
                let k = match op {
                    b'g' => self.line_index()?,
                    b'h' => self.le(1)?,
                    _ => self.le(4)?,
                };
                push = Some(self.memo.get(&k).copied().or(self.part.then_some(Slot::Other))?);
            }
            b'p' | b'q' | b'r' | 0x94 => {
                let k = match op {
                    b'p' => self.line_index()?,
                    b'q' => self.le(1)?,
                    b'r' => self.le(4)?,
                    _ => self.memo.len() as u64,
                };
                let v = self.top()?;
                self.memo.insert(k, v);
                push = None;
            }
            b'J' => {
                self.take(4)?;
            }
            b'K' => {
                self.take(1)?;
            }
            b'M' => {
                self.take(2)?;
            }
            b'G' => {
                self.take(8)?;
            }
            0x95 => {
                self.take(8)?;
                push = None;
            }
            0x80 => {
                let p = self.le(1)? as u8;
                if p > 5 {
                    return None;
                }
                out.protocol = out.protocol.max(p);
                push = None;
            }
            b'T' | b'X' | b'U' | 0x8c | 0x8d => {
                let n = self.le(match op {
                    b'T' | b'X' => 4,
                    0x8d => 8,
                    _ => 1,
                })?;
                let at = self.pos;
                push = Some(Slot::Text(at, self.take(n)?.len()));
            }
            b'B' | 0x8b | b'C' | 0x8a | 0x8e | 0x96 => {
                let n = self.le(match op {
                    b'B' | 0x8b => 4,
                    b'C' | 0x8a => 1,
                    _ => 8,
                })?;
                self.take(n)?;
            }
            _ => return None,
        }
        self.stack.extend(push);
        Some(())
    }
}

/// Walk the pickle(s) in `bytes` from `start`: every opcode, none executed. After a STOP it goes
/// on with whatever follows, since a loader may read several pickles from one file; only zero or
/// blank padding, and the raw tensor data of old `torch.save` files, end a file cleanly. What
/// cannot be walked is searched for dangerous imports.
pub fn scan_pickle(bytes: &[u8], start: usize) -> PickleScan {
    let mut out = PickleScan::default();
    if let Some(from) = walk(bytes, start, false, &mut out) {
        sweep(bytes, from, &mut out);
    }
    out
}

/// `scan_pickle` without the search of the unreadable rest, for bytes that are most likely tensors.
pub fn walk_pickle(bytes: &[u8], start: usize) -> PickleScan {
    let mut out = PickleScan::default();
    walk(bytes, start, false, &mut out);
    out
}

/// Returns where reading stopped, when that was before the end.
fn walk(bytes: &[u8], start: usize, part: bool, out: &mut PickleScan) -> Option<usize> {
    let mut pos = start;
    let torch = bytes.get(start..).is_some_and(|b| b.first() == Some(&0x80) && b.get(4..14) == Some(TORCH_MAGIC));
    loop {
        let mut w = Walk { bytes, pos, stack: Vec::new(), memo: HashMap::new(), part };
        let first = pos;
        loop {
            let at = w.pos;
            let Some(&op) = bytes.get(at) else {
                out.fail("the pickle ends early".into());
                return Some(first);
            };
            w.pos += 1;
            // STOP takes the finished object off the stack.
            let calls = out.calls;
            let ok = if op == b'.' { w.pop().map(|_| ()) } else { w.step(op, out) };
            if ok.is_none() {
                out.calls = calls;
                out.fail(format!("unknown, cut or misplaced opcode 0x{op:02x} at byte {at}"));
                return Some(at);
            }
            if out.error.is_none() {
                out.ops += 1;
            }
            if w.stack.len() > MAX_ENTRIES || w.memo.len() > MAX_ENTRIES {
                out.fail(format!("it needs more than {MAX_ENTRIES} values in memory at byte {at}"));
                return Some(at);
            }
            if op == b'.' {
                break;
            }
        }
        out.pickles += 1;
        pos = w.pos;
        let rest = &bytes[pos..];
        if rest.iter().all(|&b| b == 0 || b.is_ascii_whitespace()) {
            return None;
        }
        if torch && out.pickles >= TORCH_PICKLES {
            return Some(pos);
        }
    }
}

/// Whether the pickle code around `at`, an import spelled as two lines of text, goes on to call
/// what it imports. Ordinary text has such lines too: "macos" and "linux" read as `os.linux`.
fn calls_it(bytes: &[u8], at: usize, module: &str, name: &str, budget: &mut usize) -> bool {
    // The older call opcodes need a mark, which comes before the import.
    let marks = (at.saturating_sub(256)..at).rev().filter(|&i| bytes[i] == b'(');
    for start in std::iter::once(at).chain(marks) {
        if *budget == 0 {
            // Far more candidates than text has: made to wear the search out.
            return true;
        }
        let part = &bytes[start..bytes.len().min(start + (64 << 10))];
        let mut scan = PickleScan::default();
        walk(part, 0, true, &mut scan);
        *budget = budget.saturating_sub(scan.ops + 1);
        if scan.calls > 0 && scan.index.contains_key(&(module.to_string(), name.to_string())) {
            return true;
        }
    }
    false
}

/// Look for dangerous imports in bytes that could not be walked: the two ways a pickle spells an
/// import, wherever they start. Only names already rated dangerous count, so raw tensor data does
/// not produce findings by chance.
fn sweep(bytes: &[u8], from: usize, out: &mut PickleScan) {
    let end = bytes.len().min(from.saturating_add(SWEEP));
    let line = |at: usize| -> Option<(&str, usize)> {
        let rest = &bytes[at.min(end)..end.min(at.saturating_add(128))];
        let n = rest.iter().position(|&b| b == b'\n')?;
        Some((std::str::from_utf8(&rest[..n]).ok()?, at + n + 1))
    };
    // A short string, with the memo write that may follow it.
    let text = |at: usize| -> Option<(&str, usize)> {
        let (n, at) = match bytes.get(at)? {
            0x8c | b'U' => (*bytes.get(at + 1)? as usize, at + 2),
            b'X' | b'T' => (u32::from_le_bytes(bytes.get(at + 1..at + 5)?.try_into().ok()?) as usize, at + 5),
            _ => return None,
        };
        if n > 128 {
            return None;
        }
        let s = std::str::from_utf8(bytes.get(at..at + n)?).ok()?;
        let next = at + n;
        Some((
            s,
            next + match bytes.get(next) {
                Some(0x94) => 1,
                Some(b'q') => 2,
                Some(b'r') => 5,
                _ => 0,
            },
        ))
    };
    let mut budget = 50_000_000;
    for at in from..end {
        let found = match bytes[at] {
            b'c' | b'i' => line(at + 1).and_then(|(m, p)| line(p).map(|(n, _)| (m, n))),
            0x8c | b'X' | b'U' | b'T' => text(at).and_then(|(m, p)| text(p).filter(|(_, q)| bytes.get(*q) == Some(&0x93)).map(|(n, _)| (m, n))),
            _ => None,
        };
        if let Some((m, n)) = found.filter(|(m, n)| is_name(m) && is_name(n) && m.len() + n.len() > 4) {
            let text = matches!(bytes[at], b'c' | b'i');
            if classify(m, n) == Severity::Danger && !out.index.contains_key(&(m.to_string(), n.to_string())) && (!text || calls_it(bytes, at, m, n, &mut budget)) {
                // Spelled as code that runs it, not as words of a text.
                out.add(m, n);
                out.calls += 1;
            }
        }
    }
}
