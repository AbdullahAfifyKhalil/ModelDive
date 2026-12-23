//! A pickle reader that executes nothing.
//!
//! Pickle is a little stack machine whose programs normally import and call arbitrary Python code.
//! This one runs the machine with every import and call replaced by an inert record of what was
//! asked for. The few calls PyTorch uses to describe tensors are recognised afterwards, as data.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use crate::{bail, Error, Result};

#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    /// Dicts, and any object whose state was set: key/value pairs in insertion order.
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    /// A reference to a Python global, never resolved.
    Global(String, String),
    /// `callable(*args)`, never performed.
    Call(Box<Value>, Vec<Value>),
    /// A persistent id: how PyTorch refers to a tensor's storage.
    Persistent(Box<Value>),
    Mark,
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub fn items(&self) -> Option<Vec<Value>> {
        match self {
            Value::Tuple(items) => Some(items.clone()),
            Value::List(items) => Some(items.borrow().clone()),
            _ => None,
        }
    }

    fn dict() -> Value {
        Value::Dict(Rc::new(RefCell::new(Vec::new())))
    }
}

impl Drop for Value {
    fn drop(&mut self) {
        // Iterative drop prevents stack overflow on deeply nested tuples/calls/lists/dicts.
        let mut stack: Vec<Value> = Vec::new();
        let take_children = |v: &mut Value, stack: &mut Vec<Value>| match v {
            Value::Tuple(items) => stack.append(items),
            Value::Call(c, args) => {
                stack.push(std::mem::replace(c.as_mut(), Value::None));
                stack.append(args);
            }
            Value::Persistent(p) => {
                stack.push(std::mem::replace(p.as_mut(), Value::None));
            }
            Value::List(rc) if Rc::strong_count(rc) == 1 => {
                if let Ok(mut items) = rc.try_borrow_mut() {
                    stack.append(&mut *items);
                }
            }
            Value::Dict(rc) if Rc::strong_count(rc) == 1 => {
                if let Ok(mut pairs) = rc.try_borrow_mut() {
                    for (k, val) in pairs.drain(..) {
                        stack.push(k);
                        stack.push(val);
                    }
                }
            }
            _ => {}
        };
        take_children(self, &mut stack);
        while let Some(mut cur) = stack.pop() {
            take_children(&mut cur, &mut stack);
        }
    }
}

/// The key under which an object stand-in records its class ("torch.nn.modules.conv.Conv2d").
pub const CLASS_KEY: &str = "__class__";
/// Where a stand-in object keeps its constructor arguments (NumPy, scikit-learn and friends).
pub const ARGS_KEY: &str = "__args__";
/// Where a stand-in keeps a state that is not a dict (a NumPy array's state tuple).
pub const STATE_KEY: &str = "__state__";
/// The raw bytes of an array joblib stored after its wrapper.
pub const DATA_KEY: &str = "__data__";

/// An entry of a dict stand-in.
pub fn lookup(v: &Value, key: &str) -> Option<Value> {
    match v {
        Value::Dict(d) => d.borrow().iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v.clone()),
        _ => None,
    }
}

/// The NumPy dtype string of a `numpy.dtype(...)` stand-in ("f8", "<i4", "V64").
pub fn dtype_descr(v: &Value) -> Option<String> {
    let args = lookup(v, ARGS_KEY)?.items()?;
    let mut d = args.first()?.as_str()?.to_string();
    // The byte order lives in the dtype's state: (version, '<' | '>' | '|', ...).
    if let Some(order) = lookup(v, STATE_KEY).and_then(|s| s.items()).and_then(|s| s.get(1).and_then(|o| o.as_str().map(str::to_string))) {
        if !d.starts_with(['<', '>', '|', '=']) {
            d = format!("{order}{d}");
        }
    }
    Some(d)
}

/// Bytes per element of a NumPy dtype string (`"<f4"`, `"|u1"`, `"<U10"`, `"<M8[ns]"`, `"?"`, ...).
pub fn descr_size(d: &str) -> Option<usize> {
    let s = d.trim().trim_start_matches(['<', '>', '|', '=']);
    if s.is_empty() {
        return None;
    }
    if s.starts_with("datetime64") || s.starts_with("timedelta64") {
        return Some(8);
    }
    match s {
        "bool" | "bool_" | "?" | "b" | "B" => return Some(1),
        "int8" | "uint8" => return Some(1),
        "int16" | "uint16" | "float16" | "h" | "H" | "e" => return Some(2),
        "int32" | "uint32" | "float32" | "i" | "I" | "f" => return Some(4),
        "int64" | "uint64" | "float64" | "complex64" | "l" | "L" | "q" | "Q" | "d" | "F" => return Some(8),
        "complex128" | "D" => return Some(16),
        _ => {}
    }
    let mut chars = s.chars();
    let kind = chars.next()?;
    let rest = chars.as_str();
    let num_str = match kind {
        'M' | 'm' => rest.split('[').next().unwrap_or(""),
        _ => rest,
    };
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: usize = num_str.parse().ok()?;
    match kind {
        'U' => n.checked_mul(4),
        'S' | 'a' | 'V' => Some(n),
        'b' | 'i' | 'u' | 'f' | 'c' | 'M' | 'm' if n > 0 => Some(n),
        _ => None,
    }
}

fn joblib_bytes(wrapper: &Value) -> Option<usize> {
    let shape = lookup(wrapper, "shape")?.items()?;
    let count = shape.iter().try_fold(1usize, |a, d| a.checked_mul(usize::try_from(d.as_int()?).ok()?))?;
    let dtype = lookup(wrapper, "dtype")?;
    let d = dtype_descr(&dtype)?;
    if d.contains('O') {
        return None;
    }
    count.checked_mul(descr_size(&d)?)
}

const MAX_STACK: usize = 1 << 20;
const MAX_MEMO: usize = 1 << 24;
const MAX_COPIED_BYTES: usize = 256 << 20;
/// Tuples and calls nested deeper than this are refused (Python's own pickler stops near 1000 too):
/// copying, comparing and showing them is recursive.
const MAX_NESTED: usize = 1000;

pub fn load(bytes: &[u8]) -> Result<Value> {
    load_at(bytes, 0, 0).map(|(v, _)| v)
}

/// Run the pickle starting at `start`; returns the value and the position after its STOP.
/// joblib writes an object array as a whole pickle of its own inside the outer one (`depth`).
pub(crate) fn load_at(bytes: &[u8], start: usize, depth: usize) -> Result<(Value, usize)> {
    let mut pos = start;
    let mut copied = 0usize;
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: std::collections::HashMap<u64, Value> = std::collections::HashMap::new();
    let mut dicts = DictIndex::default();
    // A memo entry is a copy. Honest pickles store each value once, so what they store grows with
    // the file; the allowance is generous for that and still stops one value stored a million times.
    let mut stored = 0usize;
    let max_stored = MAX_COPIED_BYTES.saturating_add(bytes.len().saturating_mul(16));
    let mut store = |stack: &[Value]| -> Result<Value> {
        let Some(top) = stack.last() else { return Ok(Value::None) };
        stored = stored.saturating_add(weight(top, max_stored)?);
        if stored > max_stored {
            bail!("The pickle repeats its own contents too many times");
        }
        Ok(top.clone())
    };
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        let end = pos.checked_add(n).filter(|&e| e <= bytes.len()).ok_or_else(|| Error::new("The checkpoint's pickle ends early"))?;
        let s = &bytes[*pos..end];
        *pos = end;
        Ok(s)
    };
    let pop = |stack: &mut Vec<Value>| stack.pop().ok_or_else(|| Error::new("Malformed pickle: empty stack"));
    let pop_mark = |stack: &mut Vec<Value>| -> Result<Vec<Value>> {
        let at = stack.iter().rposition(|v| matches!(v, Value::Mark)).ok_or_else(|| Error::new("Malformed pickle: no mark"))?;
        let items = stack.split_off(at + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        if stack.len() > MAX_STACK || memo.len() > MAX_MEMO {
            bail!("The checkpoint's pickle is unreasonably large");
        }
        let op = take(&mut pos, 1)?[0];
        match op {
            0x80 => {
                take(&mut pos, 1)?;
            } // PROTO
            0x95 => {
                take(&mut pos, 8)?;
            } // FRAME
            b'.' => {
                let value = pop(&mut stack)?;
                check_nesting(&value)?;
                return Ok((value, pos));
            } // STOP
            b'(' => stack.push(Value::Mark),
            b'0' => {
                pop(&mut stack)?;
            }
            b'1' => {
                pop_mark(&mut stack)?;
            }
            b'2' => {
                let top = stack.last().ok_or_else(|| Error::new("Malformed pickle"))?;
                copied = copied.saturating_add(weight(top, MAX_COPIED_BYTES)?);
                if copied > MAX_COPIED_BYTES {
                    bail!("The pickle repeats its own contents too many times");
                }
                stack.push(top.clone());
            }
            b'N' => stack.push(Value::None),
            0x88 => stack.push(Value::Bool(true)),
            0x89 => stack.push(Value::Bool(false)),
            b'J' => stack.push(Value::Int(i32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as i64)),
            b'K' => stack.push(Value::Int(take(&mut pos, 1)?[0] as i64)),
            b'M' => stack.push(Value::Int(u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap()) as i64)),
            0x8a | 0x8b => {
                let n = if op == 0x8a { take(&mut pos, 1)?[0] as usize } else { u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize };
                let raw = take(&mut pos, n)?;
                let mut v: i128 = 0;
                for (i, &b) in raw.iter().enumerate().take(16) {
                    v |= (b as i128) << (8 * i);
                }
                if n > 0 && n < 16 && raw[n - 1] & 0x80 != 0 {
                    v -= 1i128 << (8 * n);
                }
                stack.push(Value::Int(v.clamp(i64::MIN as i128, i64::MAX as i128) as i64));
            }
            b'G' => stack.push(Value::Float(f64::from_be_bytes(take(&mut pos, 8)?.try_into().unwrap()))),
            b'I' | b'L' => {
                let end = bytes[pos..].iter().position(|&b| b == b'\n').ok_or_else(|| Error::new("Malformed pickle"))?;
                let text = String::from_utf8_lossy(&bytes[pos..pos + end]).trim_end_matches('L').to_string();
                pos += end + 1;
                stack.push(match text.as_str() {
                    "00" => Value::Bool(false),
                    "01" => Value::Bool(true),
                    t => Value::Int(t.parse().unwrap_or(0)),
                });
            }
            0x8c | b'X' | 0x8d => {
                let n = match op {
                    0x8c => take(&mut pos, 1)?[0] as usize,
                    b'X' => u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize,
                    _ => usize::try_from(u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap())).map_err(|_| Error::new("The checkpoint's pickle ends early"))?,
                };
                stack.push(Value::Str(String::from_utf8_lossy(take(&mut pos, n)?).into_owned()));
            }
            b'U' | b'T' | b'C' | b'B' | 0x8e | 0x96 => {
                let n = match op {
                    b'U' | b'C' => take(&mut pos, 1)?[0] as usize,
                    b'T' | b'B' => u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize,
                    _ => usize::try_from(u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap())).map_err(|_| Error::new("The checkpoint's pickle ends early"))?,
                };
                let raw = take(&mut pos, n)?.to_vec();
                // Old-style strings (U, T) are text in Python 2 pickles.
                stack.push(if matches!(op, b'U' | b'T') { Value::Str(String::from_utf8_lossy(&raw).into_owned()) } else { Value::Bytes(raw) });
            }
            b'}' => stack.push(Value::dict()),
            b']' => stack.push(Value::List(Rc::new(RefCell::new(Vec::new())))),
            b')' => stack.push(Value::Tuple(Vec::new())),
            0x8f => stack.push(Value::List(Rc::new(RefCell::new(Vec::new())))), // EMPTY_SET, kept as a list
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                if stack.len() < n {
                    bail!("Malformed pickle");
                }
                let items = stack.split_off(stack.len() - n);
                stack.push(Value::Tuple(items));
            }
            b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::List(Rc::new(RefCell::new(items))));
            }
            b'd' => {
                let items = pop_mark(&mut stack)?;
                let mut pairs = Vec::with_capacity(items.len() / 2);
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    pairs.push((k, v));
                }
                stack.push(Value::Dict(Rc::new(RefCell::new(pairs))));
            }
            b'a' => {
                let item = pop(&mut stack)?;
                if let Some(Value::List(list)) = stack.last() {
                    if let Ok(mut g) = list.try_borrow_mut() {
                        g.push(item);
                    }
                }
            }
            b'e' | 0x90 => {
                let items = pop_mark(&mut stack)?;
                if let Some(Value::List(list)) = stack.last() {
                    if let Ok(mut g) = list.try_borrow_mut() {
                        g.extend(items);
                    }
                }
            }
            b's' => {
                let value = pop(&mut stack)?;
                let key = pop(&mut stack)?;
                dicts.set(stack.last(), key, value);
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    dicts.set(stack.last(), k, v);
                }
            }
            0x91 => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            } // FROZENSET
            b'q' => {
                let at = take(&mut pos, 1)?[0] as u64;
                memo.insert(at, store(&stack)?);
            }
            b'r' => {
                let at = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as u64;
                memo.insert(at, store(&stack)?);
            }
            0x94 => {
                let at = memo.len() as u64;
                memo.insert(at, store(&stack)?);
            }
            b'h' | b'j' => {
                let at = if op == b'h' { take(&mut pos, 1)?[0] as u64 } else { u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as u64 };
                let v = memo.get(&at).ok_or_else(|| Error::new("Malformed pickle: missing memo entry"))?;
                // Tuples, strings, and byte buffers are copied by value: bound total copied memory
                // so a "billion laughs" pickle cannot trigger OOM.
                copied = copied.saturating_add(weight(v, MAX_COPIED_BYTES)?);
                if copied > MAX_COPIED_BYTES {
                    bail!("The pickle repeats its own contents too many times");
                }
                stack.push(v.clone());
            }
            b'c' => {
                let mut line = || -> Result<String> {
                    let end = bytes[pos..].iter().position(|&b| b == b'\n').ok_or_else(|| Error::new("Malformed pickle"))?;
                    let s = String::from_utf8_lossy(&bytes[pos..pos + end]).into_owned();
                    pos += end + 1;
                    Ok(s)
                };
                let module = line()?;
                let name = line()?;
                stack.push(Value::Global(module, name));
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                stack.push(Value::Global(module.as_str().unwrap_or("").to_string(), name.as_str().unwrap_or("").to_string()));
            }
            b'R' | 0x81 => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(call(callable, into_items(args)?));
            }
            0x92 => {
                let _kwargs = pop(&mut stack)?;
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(call(callable, into_items(args)?));
            }
            b'o' => {
                let mut items = pop_mark(&mut stack)?;
                if items.is_empty() {
                    bail!("Malformed pickle");
                }
                let callable = items.remove(0);
                stack.push(call(callable, items));
            }
            b'b' => {
                let state = pop(&mut stack)?;
                // Setting an object's state: keep a dict's entries; anything else (a NumPy array's
                // or dtype's state tuple) is kept whole under STATE_KEY.
                let state = match &state {
                    Value::Tuple(parts) if parts.len() == 2 && matches!(parts[0], Value::Dict(_)) => parts[0].clone(),
                    _ => state,
                };
                if let (Some(target @ Value::Dict(_)), Value::Dict(entries)) = (stack.last(), &state) {
                    // Check cloned byte weight before copying pairs out of a potentially self-referential dict.
                    let pair_weight: usize = entries.borrow().iter().try_fold(0usize, |acc, (k, v)| {
                        Ok::<_, Error>(acc.saturating_add(weight(k, MAX_COPIED_BYTES)?).saturating_add(weight(v, MAX_COPIED_BYTES)?))
                    })?;
                    copied = copied.saturating_add(pair_weight);
                    if copied > MAX_COPIED_BYTES {
                        bail!("The pickle repeats its own contents too many times");
                    }
                    // Clone pairs first so a self-referential dict cannot trigger RefCell BorrowMutError.
                    let pairs: Vec<(Value, Value)> = entries.borrow().clone();
                    for (k, v) in pairs {
                        dicts.set(Some(target), k, v);
                    }
                } else if let Some(target @ Value::Dict(_)) = stack.last() {
                    dicts.set(Some(target), Value::Str(STATE_KEY.into()), state);
                }
                // joblib writes a NumPy array's bytes straight after its wrapper object.
                if let Some(target @ Value::Dict(d)) = stack.last() {
                    // `call` puts the class first.
                    let wrapper = d.borrow().first().is_some_and(|(k, v)| k.as_str() == Some(CLASS_KEY) && v.as_str() == Some("joblib.numpy_pickle.NumpyArrayWrapper"));
                    if wrapper {
                        copied = copied.saturating_add(d.borrow().len() * 32);
                        if let Some(n) = joblib_bytes(target) {
                            if lookup(target, "numpy_array_alignment_bytes").is_some_and(|v| !matches!(v, Value::None)) {
                                let pad = take(&mut pos, 1)?[0] as usize;
                                take(&mut pos, pad)?;
                            }
                            let raw = take(&mut pos, n)?.to_vec();
                            dicts.set(Some(target), Value::Str(DATA_KEY.into()), Value::Bytes(raw));
                        } else if depth < 8 && lookup(target, "dtype").as_ref().and_then(dtype_descr).is_some_and(|d| d.contains('O')) {
                            let (inner, end) = load_at(bytes, pos, depth + 1)?;
                            pos = end;
                            dicts.set(Some(target), Value::Str(DATA_KEY.into()), inner);
                        }
                    }
                }
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                stack.push(Value::Persistent(Box::new(pid)));
            }
            b'P' => {
                let end = bytes[pos..].iter().position(|&b| b == b'\n').ok_or_else(|| Error::new("Malformed pickle"))?;
                let pid = String::from_utf8_lossy(&bytes[pos..pos + end]).into_owned();
                pos += end + 1;
                stack.push(Value::Persistent(Box::new(Value::Str(pid))));
            }
            other => bail!("The checkpoint uses pickle opcode {other:#04x}, which ModelDive does not read"),
        }
    }
}

/// Estimated bytes a clone of `v` allocates (shared lists and dicts count only their Rc), up to
/// `cap`. An error when it is nested too deeply to be cloned at all.
fn weight(v: &Value, cap: usize) -> Result<usize> {
    let mut n = 32usize;
    let mut todo: Vec<(&Value, usize)> = vec![(v, 0)];
    while let Some((x, depth)) = todo.pop() {
        if depth > MAX_NESTED {
            bail!("The checkpoint's pickle is nested more than {MAX_NESTED} levels deep");
        }
        if n >= cap {
            return Ok(cap);
        }
        match x {
            Value::Bytes(b) => n = n.saturating_add(b.len()),
            Value::Str(s) => n = n.saturating_add(s.len()),
            Value::Global(m, name) => n = n.saturating_add(m.len()).saturating_add(name.len()),
            _ => {
                let before = todo.len();
                push_children(x, depth, &mut todo);
                n = n.saturating_add((todo.len() - before).saturating_mul(32));
            }
        }
    }
    Ok(n.min(cap))
}

fn push_children<'a>(v: &'a Value, depth: usize, todo: &mut Vec<(&'a Value, usize)>) {
    match v {
        Value::Tuple(items) => todo.extend(items.iter().map(|x| (x, depth + 1))),
        Value::Call(f, args) => {
            todo.push((f, depth + 1));
            todo.extend(args.iter().map(|x| (x, depth + 1)));
        }
        Value::Persistent(p) => todo.push((p, depth + 1)),
        _ => {}
    }
}

/// Everything reachable from a finished pickle can be cloned and walked: no tuple or call in it is
/// nested past the limit. Each shared list and dict is visited once.
fn check_nesting(value: &Value) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    let mut shared: Vec<Value> = Vec::new();
    fn walk<'a>(roots: impl Iterator<Item = &'a Value>, seen: &mut std::collections::HashSet<usize>, shared: &mut Vec<Value>) -> Result<()> {
        let mut todo: Vec<(&Value, usize)> = roots.map(|v| (v, 0)).collect();
        while let Some((v, depth)) = todo.pop() {
            if depth > MAX_NESTED {
                bail!("The checkpoint's pickle is nested more than {MAX_NESTED} levels deep");
            }
            let at = match v {
                Value::List(rc) => Rc::as_ptr(rc) as usize,
                Value::Dict(rc) => Rc::as_ptr(rc) as usize,
                _ => {
                    push_children(v, depth, &mut todo);
                    continue;
                }
            };
            if seen.insert(at) {
                shared.push(v.clone());
            }
        }
        Ok(())
    }
    walk(std::iter::once(value), &mut seen, &mut shared)?;
    while let Some(v) = shared.pop() {
        match &v {
            Value::List(items) => walk(items.borrow().iter(), &mut seen, &mut shared)?,
            Value::Dict(pairs) => walk(pairs.borrow().iter().flat_map(|(k, v)| [k, v]), &mut seen, &mut shared)?,
            _ => {}
        }
    }
    Ok(())
}

/// The arguments of a call, moved out of their tuple.
fn into_items(mut args: Value) -> Result<Vec<Value>> {
    Ok(match &mut args {
        Value::Tuple(items) => std::mem::take(items),
        Value::List(_) => {
            weight(&args, MAX_COPIED_BYTES)?;
            args.items().unwrap_or_default()
        }
        _ => Vec::new(),
    })
}

#[derive(PartialEq, Eq, Hash)]
enum Key {
    Str(String),
    Int(i64),
}

fn index_key(v: &Value) -> Option<Key> {
    match v {
        Value::Str(s) => Some(Key::Str(s.clone())),
        Value::Int(i) => Some(Key::Int(*i)),
        _ => None,
    }
}

type Pairs = RefCell<Vec<(Value, Value)>>;

/// Where each key of the larger dicts is, so that filling one stays linear. The weak reference
/// keeps a dict's address from being used again while it is a key here.
#[derive(Default)]
struct DictIndex(std::collections::HashMap<usize, (Weak<Pairs>, std::collections::HashMap<Key, usize>)>);

impl DictIndex {
    /// Set an entry of a dict stand-in; a key that is already there keeps its place.
    fn set(&mut self, target: Option<&Value>, key: Value, value: Value) {
        let Some(Value::Dict(dict)) = target else { return };
        let Ok(mut entries) = dict.try_borrow_mut() else { return };
        // Keys of other kinds are never compared, as before.
        let Some(k) = index_key(&key) else {
            entries.push((key, value));
            return;
        };
        let at = if entries.len() < 32 {
            entries.iter().position(|(old, _)| match (old, &key) {
                (Value::Str(a), Value::Str(b)) => a == b,
                (Value::Int(a), Value::Int(b)) => a == b,
                _ => false,
            })
        } else {
            let (_, index) = self.0.entry(Rc::as_ptr(dict) as usize).or_insert_with(|| {
                let mut index = std::collections::HashMap::new();
                for (i, (k, _)) in entries.iter().enumerate() {
                    if let Some(k) = index_key(k) {
                        index.entry(k).or_insert(i);
                    }
                }
                (Rc::downgrade(dict), index)
            });
            let next = entries.len();
            Some(*index.entry(k).or_insert(next)).filter(|&i| i < next)
        };
        match at {
            Some(i) => {
                // Dropped after the borrow ends: the old value may hold this very dict.
                let old = std::mem::replace(&mut entries[i].1, value);
                drop(entries);
                drop(old);
            }
            None => entries.push((key, value)),
        }
    }
}

/// A call recorded as data. A few constructors are turned into the containers they would build,
/// so that their contents can be filled in by the instructions that follow.
fn call(callable: Value, args: Vec<Value>) -> Value {
    if let Value::Global(module, name) = &callable {
        match (module.as_str(), name.as_str()) {
            ("collections", "OrderedDict") | ("builtins", "dict") | ("__builtin__", "dict") => return Value::dict(),
            ("torch", "Size") => return args.into_iter().next().unwrap_or(Value::Tuple(Vec::new())),
            ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => {
                return args.into_iter().next().unwrap_or(Value::None);
            }
            _ => {}
        }
        // Any other object: a dict-like stand-in that absorbs whatever is set on it, and remembers
        // its class (so a pickled nn.Module still says it was a Conv2d or a ReLU).
        if !module.starts_with("torch._utils") {
            let class = Value::Str(format!("{module}.{name}"));
            let mut entries = vec![(Value::Str(CLASS_KEY.into()), class)];
            let keeps_args = ["numpy", "sklearn", "joblib", "xgboost", "lightgbm", "scipy", "copyreg", "builtins"].iter().any(|m| module.starts_with(m));
            if keeps_args && !args.is_empty() {
                entries.push((Value::Str(ARGS_KEY.into()), Value::Tuple(args)));
            }
            return Value::Dict(Rc::new(RefCell::new(entries)));
        }
    }
    Value::Call(Box::new(callable), args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested(levels: usize, op: &[u8]) -> Vec<u8> {
        let mut b = b"\x80\x04)".to_vec();
        (0..levels).for_each(|_| b.extend(op));
        b.push(b'.');
        b
    }

    #[test]
    fn deep_tuples_are_refused_not_followed() {
        for op in [&b"\x85"[..], b"\x85\x94", b"Q", b"\x85\x942\x86"] {
            let e = load(&nested(300_000, op)).unwrap_err().to_string();
            assert!(e.contains("nested") || e.contains("repeats"), "{e}");
        }
        // Copied before the end: DUP, then a list around it.
        let mut b = nested(300_000, b"\x85");
        b.pop();
        b.extend(b"2\x86.");
        assert!(load(&b).is_err());
        // Nested deeper than any real checkpoint, and still read.
        assert!(load(&nested(900, b"\x85")).is_ok());
    }

    #[test]
    fn storing_one_value_many_times_is_bounded() {
        // 1 MB of text put into the memo 5,000 times would be 5 GB.
        let mut b = b"\x80\x04X\x00\x00\x10\x00".to_vec();
        b.extend(std::iter::repeat_n(b'a', 1 << 20));
        b.extend(std::iter::repeat_n(0x94, 5000));
        b.push(b'.');
        assert!(load(&b).unwrap_err().to_string().contains("repeats"));
    }

    #[test]
    fn a_large_dict_is_filled_in_linear_time_and_keeps_its_order() {
        let mut b = b"\x80\x04}".to_vec();
        let n = 200_000u32;
        for i in (0..n).chain([5, 7]) {
            b.extend([b"X\x08\x00\x00\x00", format!("{i:08}").as_bytes(), b"J", &(i + 1).to_le_bytes(), b"s"].concat());
        }
        b.push(b'.');
        let t = std::time::Instant::now();
        let v = load(&b).unwrap();
        let Value::Dict(d) = &v else { panic!() };
        let d = d.borrow();
        assert_eq!(d.len(), n as usize);
        assert_eq!((d[5].0.as_str(), d[5].1.as_int()), (Some("00000005"), Some(6)));
        // Comparing with every earlier key takes 20 billion comparisons.
        assert!(t.elapsed().as_secs() < 20);
    }
}
