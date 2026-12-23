//! Chat templates: the Jinja programs that models ship to turn a conversation into the exact text
//! they were trained on. This is an interpreter for the part of Jinja those templates use, run
//! the way Hugging Face runs them (trim_blocks and lstrip_blocks on, loop controls allowed).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use modeldive_core::{Error, Json, Result};

// Templates come with the model file, so what they may use is bounded. Parsing and running are
// recursive, and a template can loop or double a text as often as it likes. The limits are far
// above any real template (a long one is a few levels deep and takes some thousand steps).

/// Brackets, blocks and prefix operators inside each other.
const MAX_NESTED: usize = 64;
/// Height of one expression, counting chains such as `a ~ b ~ c` and `x | f | g`.
const MAX_HEIGHT: usize = 300;
/// Expressions, blocks and macro calls being evaluated inside each other.
const MAX_RUNNING: usize = 400;
/// Lists and dicts inside each other.
const MAX_VALUE_DEPTH: usize = 300;
const MAX_STEPS: usize = 200_000_000;
/// All text and lists made while rendering, together.
const MAX_MADE: usize = 1 << 30;

fn too_big(what: &str) -> Error {
    Error::new(format!("The chat template {what}"))
}

// ---------------------------------------------------------------------------------------------
// Values

#[derive(Clone, Debug)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(Rc<Vec<Value>>),
    Dict(Rc<Vec<(Value, Value)>>),
    Namespace(Rc<RefCell<Vec<(String, Value)>>>),
    Macro(Rc<MacroDef>),
    Builtin(&'static str),
}

#[derive(Debug)]
pub struct MacroDef {
    params: Vec<(String, Option<Expr>)>,
    body: Vec<Node>,
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(Rc::from(s))
    }

    pub fn from_json(j: &Json) -> Value {
        match j {
            Json::Null => Value::None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Int(i) => Value::Int(*i),
            Json::Float(f) => Value::Float(*f),
            Json::Str(s) => Value::str(s),
            Json::Array(a) => Value::List(Rc::new(a.iter().map(Value::from_json).collect())),
            Json::Object(o) => Value::Dict(Rc::new(o.iter().map(|(k, v)| (Value::str(k), Value::from_json(v))).collect())),
        }
    }

    fn truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Dict(d) => !d.is_empty(),
            Value::Namespace(_) | Value::Macro(_) | Value::Builtin(_) => true,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    fn number(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            Value::Bool(b) => Some(*b as i64 as f64),
            _ => None,
        }
    }

    /// The text Jinja prints for a value.
    fn render(&self) -> String {
        match self {
            Value::Undefined => String::new(),
            Value::None => "None".into(),
            Value::Bool(b) => if *b { "True" } else { "False" }.into(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => py_float(*f),
            Value::Str(s) => s.to_string(),
            other => other.repr(),
        }
    }

    /// Python's repr, for lists and dicts printed directly.
    fn repr(&self) -> String {
        match self {
            Value::Str(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'").replace('\n', "\\n")),
            Value::List(l) => format!("[{}]", l.iter().map(|v| v.repr()).collect::<Vec<_>>().join(", ")),
            Value::Dict(d) => format!("{{{}}}", d.iter().map(|(k, v)| format!("{}: {}", k.repr(), v.repr())).collect::<Vec<_>>().join(", ")),
            Value::Namespace(_) => "<Namespace>".into(),
            Value::Macro(_) | Value::Builtin(_) => "<function>".into(),
            other => other.render(),
        }
    }

    fn get(&self, key: &Value) -> Value {
        match (self, key) {
            (Value::Dict(d), k) => d.iter().find(|(kk, _)| equal(kk, k)).map(|(_, v)| v.clone()).unwrap_or(Value::Undefined),
            (Value::Namespace(n), Value::Str(k)) => n.borrow().iter().find(|(kk, _)| kk.as_str() == &**k).map(|(_, v)| v.clone()).unwrap_or(Value::Undefined),
            (Value::List(l), Value::Int(i)) => {
                let i = if *i < 0 { l.len() as i64 + *i } else { *i };
                l.get(i as usize).cloned().unwrap_or(Value::Undefined)
            }
            (Value::Str(s), Value::Int(i)) => {
                let chars: Vec<char> = s.chars().collect();
                let i = if *i < 0 { chars.len() as i64 + i } else { *i };
                chars.get(i as usize).map(|c| Value::str(&c.to_string())).unwrap_or(Value::Undefined)
            }
            _ => Value::Undefined,
        }
    }

    fn items(&self) -> Vec<Value> {
        match self {
            Value::List(l) => l.as_ref().clone(),
            Value::Dict(d) => d.iter().map(|(k, _)| k.clone()).collect(),
            Value::Str(s) => s.chars().map(|c| Value::str(&c.to_string())).collect(),
            Value::Namespace(n) => n.borrow().iter().map(|(k, _)| Value::str(k)).collect(),
            _ => Vec::new(),
        }
    }

    fn to_json(&self, indent: Option<usize>, level: usize, sort: bool) -> String {
        let pad = |l: usize| indent.map(|n| format!("\n{}", " ".repeat(n * l))).unwrap_or_default();
        let sep = if indent.is_some() { "," } else { ", " };
        match self {
            Value::Undefined | Value::None => "null".into(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => py_float(*f),
            Value::Str(s) => json_string(s),
            Value::List(l) => {
                if l.is_empty() {
                    return "[]".into();
                }
                let inner: Vec<String> = l.iter().map(|v| format!("{}{}", pad(level + 1), v.to_json(indent, level + 1, sort))).collect();
                format!("[{}{}]", inner.join(sep), pad(level))
            }
            Value::Dict(d) => {
                if d.is_empty() {
                    return "{}".into();
                }
                let mut entries: Vec<&(Value, Value)> = d.iter().collect();
                if sort {
                    entries.sort_by_key(|a| a.0.render());
                }
                let inner: Vec<String> = entries.iter().map(|(k, v)| format!("{}{}: {}", pad(level + 1), json_string(&k.render()), v.to_json(indent, level + 1, sort))).collect();
                format!("{{{}{}}}", inner.join(sep), pad(level))
            }
            Value::Namespace(n) => {
                let d: Vec<(Value, Value)> = n.borrow().iter().map(|(k, v)| (Value::str(k), v.clone())).collect();
                Value::Dict(Rc::new(d)).to_json(indent, level, sort)
            }
            Value::Macro(_) | Value::Builtin(_) => "null".into(),
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn py_float(f: f64) -> String {
    if f.is_finite() && f == f.trunc() && f.abs() < 1e16 {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::None, Value::None) | (Value::Undefined, Value::Undefined) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::List(x), Value::List(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| equal(p, q)),
        _ => match (a.number(), b.number()) {
            (Some(x), Some(y)) if !matches!(a, Value::Bool(_)) || matches!(b, Value::Bool(_)) => x == y,
            _ => false,
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Syntax

#[derive(Debug, Clone)]
pub enum Expr {
    Literal(Value),
    Name(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    Call(Box<Expr>, Vec<Expr>, Vec<(String, Expr)>),
    Filter(Box<Expr>, String, Vec<Expr>, Vec<(String, Expr)>),
    Test(Box<Expr>, String, Vec<Expr>, bool),
    Unary(&'static str, Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

#[derive(Debug, Clone)]
pub enum Target {
    Name(String),
    Attr(String, String),
}

#[derive(Debug, Clone)]
pub enum Node {
    Text(String),
    Output(Expr),
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    For { names: Vec<String>, iter: Expr, filter: Option<Expr>, body: Vec<Node>, otherwise: Vec<Node> },
    Set(Target, Expr),
    SetBlock(String, Vec<Node>),
    Macro(String, Rc<MacroDef>),
    Break,
    Continue,
}

// ---- lexing the template into text and tags ----

#[derive(Debug)]
enum Piece {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn split(src: &str) -> Result<Vec<Piece>> {
    let mut out: Vec<Piece> = Vec::new();
    let b = src.as_bytes();
    let mut i = 0;
    let mut text = String::new();
    while i < b.len() {
        if b[i] == b'{' && i + 1 < b.len() && matches!(b[i + 1], b'{' | b'%' | b'#') {
            let kind = b[i + 1];
            let close = match kind {
                b'{' => "}}",
                b'%' => "%}",
                _ => "#}",
            };
            let mut start = i + 2;
            let strip_before = b.get(start) == Some(&b'-');
            let keep_before = b.get(start) == Some(&b'+');
            if strip_before || keep_before {
                start += 1;
            }
            let end = src[start..].find(close).map(|e| e + start).ok_or_else(|| Error::new("A chat-template tag is not closed"))?;
            let mut inner_end = end;
            let strip_after = end > start && b[end - 1] == b'-';
            if strip_after || (end > start && b[end - 1] == b'+') {
                inner_end -= 1;
            }
            // Whitespace control on the text before the tag.
            if strip_before {
                text = text.trim_end().to_string();
            } else if kind != b'{' && !keep_before {
                // lstrip_blocks: spaces and tabs from the start of the line up to a block tag.
                let line_start = text.rfind('\n').map(|p| p + 1).unwrap_or(0);
                let at_line_start = line_start > 0 || (out.is_empty() && !text.is_empty()) || (out.is_empty() && i == 0);
                if text[line_start..].chars().all(|c| c == ' ' || c == '\t') && at_line_start {
                    text.truncate(line_start);
                }
            }
            if !text.is_empty() {
                out.push(Piece::Text(std::mem::take(&mut text)));
            }
            let inner = src[start..inner_end].trim().to_string();
            match kind {
                b'{' => out.push(Piece::Expr(inner)),
                b'%' => out.push(Piece::Stmt(inner)),
                _ => {}
            }
            i = end + 2;
            // trim_blocks: the first newline after a block tag goes.
            if !strip_after && kind != b'{' && i < b.len() && b[i] == b'\n' {
                i += 1;
            } else if !strip_after && kind != b'{' && i + 1 < b.len() && b[i] == b'\r' && b[i + 1] == b'\n' {
                i += 2;
            }
            if strip_after {
                while i < b.len() && (b[i] as char).is_ascii_whitespace() {
                    i += 1;
                }
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        text.push(ch);
        i += ch.len_utf8();
    }
    if !text.is_empty() {
        out.push(Piece::Text(text));
    }
    Ok(out)
}

// ---- expression tokens ----

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

fn tokens(s: &str) -> Result<Vec<Tok>> {
    const OPS: [&str; 27] = ["//", "**", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ".", ",", ":", "|", "~", "+", "-", "*", "/", "%", "<", ">", "=", "!", "?"];
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '"' || c == '\'' {
            let mut v = String::new();
            i += 1;
            while i < chars.len() && chars[i] != c {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                    v.push(match chars[i] {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    });
                } else {
                    v.push(chars[i]);
                }
                i += 1;
            }
            i += 1;
            out.push(Tok::Str(v));
        } else if c.is_ascii_digit() {
            let st = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.' || chars[i] == '_') {
                if chars[i] == '.' && !(i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
                    break;
                }
                i += 1;
            }
            let t: String = chars[st..i].iter().filter(|c| **c != '_').collect();
            out.push(if t.contains('.') { Tok::Float(t.parse().unwrap_or(0.0)) } else { Tok::Int(t.parse().unwrap_or(0)) });
        } else if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(chars[st..i].iter().collect()));
        } else {
            let rest: String = chars[i..chars.len().min(i + 2)].iter().collect();
            let op = OPS.iter().find(|o| rest.starts_with(**o)).ok_or_else(|| Error::new(format!("Unexpected '{c}' in a chat template")))?;
            out.push(Tok::Op(op));
            i += op.chars().count();
        }
    }
    Ok(out)
}

struct P {
    t: Vec<Tok>,
    i: usize,
    /// Brackets and prefix operators open here.
    nested: usize,
    /// Height of the expression read last.
    height: usize,
}

impl P {
    fn new(t: Vec<Tok>) -> P {
        P { t, i: 0, nested: 0, height: 0 }
    }
    /// Read a part that is recursive, one level further in.
    fn deeper(&mut self, f: impl FnOnce(&mut P) -> Result<Expr>) -> Result<Expr> {
        self.nested += 1;
        if self.nested > MAX_NESTED {
            return Err(too_big("nests its expressions too deeply"));
        }
        let e = f(self);
        self.nested -= 1;
        e
    }
    /// The expression read last joins one of height `other` under a new node.
    fn join(&mut self, other: usize) -> Result<()> {
        self.height = self.height.max(other) + 1;
        if self.height > MAX_HEIGHT {
            return Err(too_big("has an expression that is too long"));
        }
        Ok(())
    }
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Some(Tok::Op(o)) if *o == op)
    }
    fn is_name(&self, n: &str) -> bool {
        matches!(self.peek(), Some(Tok::Name(x)) if x == n)
    }
    fn eat_op(&mut self, op: &str) -> bool {
        if self.is_op(op) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn eat_name(&mut self, n: &str) -> bool {
        if self.is_name(n) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_op(&mut self, op: &str) -> Result<()> {
        if self.eat_op(op) {
            Ok(())
        } else {
            Err(Error::new(format!("Expected '{op}' in a chat template, found {:?}", self.peek())))
        }
    }
    fn name(&mut self) -> Result<String> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Name(n)) => {
                self.i += 1;
                Ok(n)
            }
            other => Err(Error::new(format!("Expected a name in a chat template, found {other:?}"))),
        }
    }

    fn expr(&mut self) -> Result<Expr> {
        self.deeper(P::cond)
    }
    fn cond(&mut self) -> Result<Expr> {
        let e = self.or()?;
        if self.is_name("if") {
            self.i += 1;
            let h = self.height;
            let cond = self.or()?;
            self.join(h)?;
            let h = self.height;
            let other = if self.eat_name("else") { Some(Box::new(self.expr()?)) } else { None };
            self.join(h)?;
            return Ok(Expr::Cond(Box::new(cond), Box::new(e), other));
        }
        Ok(e)
    }
    fn or(&mut self) -> Result<Expr> {
        let mut e = self.and()?;
        while self.eat_name("or") {
            let h = self.height;
            let right = self.and()?;
            self.join(h)?;
            e = Expr::Binary("or", Box::new(e), Box::new(right));
        }
        Ok(e)
    }
    fn and(&mut self) -> Result<Expr> {
        let mut e = self.not()?;
        while self.eat_name("and") {
            let h = self.height;
            let right = self.not()?;
            self.join(h)?;
            e = Expr::Binary("and", Box::new(e), Box::new(right));
        }
        Ok(e)
    }
    fn not(&mut self) -> Result<Expr> {
        if self.eat_name("not") {
            let e = self.deeper(P::not)?;
            self.join(0)?;
            return Ok(Expr::Unary("not", Box::new(e)));
        }
        self.compare()
    }
    fn compare(&mut self) -> Result<Expr> {
        let mut e = self.concat()?;
        loop {
            let op = if self.eat_op("==") {
                "=="
            } else if self.eat_op("!=") {
                "!="
            } else if self.eat_op("<=") {
                "<="
            } else if self.eat_op(">=") {
                ">="
            } else if self.eat_op("<") {
                "<"
            } else if self.eat_op(">") {
                ">"
            } else if self.eat_name("in") {
                "in"
            } else if self.is_name("not") && matches!(self.t.get(self.i + 1), Some(Tok::Name(n)) if n == "in") {
                self.i += 2;
                "not in"
            } else if self.eat_name("is") {
                let negated = self.eat_name("not");
                let test = self.name()?;
                let mut args = Vec::new();
                let mut h = self.height;
                if self.eat_op("(") {
                    while !self.eat_op(")") {
                        args.push(self.expr()?);
                        h = h.max(self.height);
                        self.eat_op(",");
                    }
                } else if matches!(test.as_str(), "divisibleby" | "equalto" | "sameas") {
                    args.push(self.concat()?);
                }
                self.join(h)?;
                e = Expr::Test(Box::new(e), test, args, negated);
                continue;
            } else {
                break;
            };
            let h = self.height;
            let right = self.concat()?;
            self.join(h)?;
            e = Expr::Binary(op, Box::new(e), Box::new(right));
        }
        Ok(e)
    }
    fn concat(&mut self) -> Result<Expr> {
        let mut e = self.sum()?;
        while self.eat_op("~") {
            let h = self.height;
            let right = self.sum()?;
            self.join(h)?;
            e = Expr::Binary("~", Box::new(e), Box::new(right));
        }
        Ok(e)
    }
    fn sum(&mut self) -> Result<Expr> {
        let mut e = self.product()?;
        loop {
            if self.eat_op("+") {
                let h = self.height;
                let right = self.product()?;
                self.join(h)?;
                e = Expr::Binary("+", Box::new(e), Box::new(right));
            } else if self.eat_op("-") {
                let h = self.height;
                let right = self.product()?;
                self.join(h)?;
                e = Expr::Binary("-", Box::new(e), Box::new(right));
            } else {
                return Ok(e);
            }
        }
    }
    fn product(&mut self) -> Result<Expr> {
        let mut e = self.unary()?;
        loop {
            let op = if self.eat_op("*") {
                "*"
            } else if self.eat_op("//") {
                "//"
            } else if self.eat_op("/") {
                "/"
            } else if self.eat_op("%") {
                "%"
            } else {
                return Ok(e);
            };
            let h = self.height;
            let right = self.unary()?;
            self.join(h)?;
            e = Expr::Binary(op, Box::new(e), Box::new(right));
        }
    }
    fn unary(&mut self) -> Result<Expr> {
        if self.eat_op("-") {
            let e = self.deeper(P::unary)?;
            self.join(0)?;
            return Ok(Expr::Unary("-", Box::new(e)));
        }
        if self.eat_op("+") {
            return self.deeper(P::unary);
        }
        self.postfix()
    }
    fn args(&mut self) -> Result<(Vec<Expr>, Vec<(String, Expr)>)> {
        let mut pos = Vec::new();
        let mut kw = Vec::new();
        let mut tallest = 0;
        while !self.eat_op(")") {
            if let (Some(Tok::Name(n)), Some(Tok::Op("="))) = (self.t.get(self.i).cloned(), self.t.get(self.i + 1).cloned()) {
                self.i += 2;
                kw.push((n, self.expr()?));
            } else {
                pos.push(self.expr()?);
            }
            tallest = tallest.max(self.height);
            if !self.eat_op(",") {
                self.expect_op(")")?;
                break;
            }
        }
        self.height = tallest;
        Ok((pos, kw))
    }
    fn postfix(&mut self) -> Result<Expr> {
        let mut e = self.primary()?;
        loop {
            if self.eat_op(".") {
                let n = match self.t.get(self.i).cloned() {
                    Some(Tok::Name(n)) => n,
                    Some(Tok::Int(i)) => i.to_string(),
                    other => return Err(Error::new(format!("Expected an attribute, found {other:?}"))),
                };
                self.i += 1;
                self.join(0)?;
                e = Expr::Attr(Box::new(e), n);
            } else if self.eat_op("[") {
                let mut parts: Vec<Option<Expr>> = vec![None];
                let mut slice = false;
                let mut h = self.height;
                while !self.eat_op("]") {
                    if self.eat_op(":") {
                        slice = true;
                        parts.push(None);
                    } else {
                        *parts.last_mut().unwrap() = Some(self.expr()?);
                        h = h.max(self.height);
                    }
                }
                self.join(h)?;
                e = if slice {
                    let mut it = parts.into_iter();
                    let a = it.next().flatten().map(Box::new);
                    let b = it.next().flatten().map(Box::new);
                    let c = it.next().flatten().map(Box::new);
                    Expr::Slice(Box::new(e), a, b, c)
                } else {
                    Expr::Index(Box::new(e), Box::new(parts.into_iter().next().flatten().ok_or_else(|| Error::new("Empty index"))?))
                };
            } else if self.eat_op("(") {
                let h = self.height;
                let (pos, kw) = self.args()?;
                self.join(h)?;
                e = Expr::Call(Box::new(e), pos, kw);
            } else if self.eat_op("|") {
                let name = self.name()?;
                let h = self.height;
                let (pos, kw) = if self.eat_op("(") { self.args()? } else { (Vec::new(), Vec::new()) };
                self.join(h)?;
                e = Expr::Filter(Box::new(e), name, pos, kw);
            } else {
                return Ok(e);
            }
        }
    }
    fn primary(&mut self) -> Result<Expr> {
        let t = self.t.get(self.i).cloned().ok_or_else(|| Error::new("A chat-template expression ends too early"))?;
        self.i += 1;
        self.height = 1;
        Ok(match t {
            Tok::Str(mut s) => {
                // Adjacent strings join.
                while let Some(Tok::Str(more)) = self.peek().cloned() {
                    self.i += 1;
                    s.push_str(&more);
                }
                Expr::Literal(Value::str(&s))
            }
            Tok::Int(i) => Expr::Literal(Value::Int(i)),
            Tok::Float(f) => Expr::Literal(Value::Float(f)),
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => Expr::Literal(Value::Bool(true)),
                "false" | "False" => Expr::Literal(Value::Bool(false)),
                "none" | "None" => Expr::Literal(Value::None),
                _ => Expr::Name(n),
            },
            Tok::Op("(") => {
                let e = self.expr()?;
                if self.eat_op(",") {
                    let mut items = vec![e];
                    let mut h = self.height;
                    while !self.eat_op(")") {
                        items.push(self.expr()?);
                        h = h.max(self.height);
                        self.eat_op(",");
                    }
                    self.join(h)?;
                    return Ok(Expr::List(items));
                }
                self.expect_op(")")?;
                e
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                let mut h = 0;
                while !self.eat_op("]") {
                    items.push(self.expr()?);
                    h = h.max(self.height);
                    self.eat_op(",");
                }
                self.join(h)?;
                Expr::List(items)
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                let mut h = 0;
                while !self.eat_op("}") {
                    let k = self.expr()?;
                    h = h.max(self.height);
                    self.expect_op(":")?;
                    items.push((k, self.expr()?));
                    h = h.max(self.height);
                    self.eat_op(",");
                }
                self.join(h)?;
                Expr::Dict(items)
            }
            other => return Err(Error::new(format!("Unexpected {other:?} in a chat template"))),
        })
    }
}

fn parse_expr(s: &str) -> Result<Expr> {
    let mut p = P::new(tokens(s)?);
    let e = p.expr()?;
    if p.i < p.t.len() {
        return Err(Error::new(format!("Unexpected {:?} in '{s}'", p.t[p.i])));
    }
    Ok(e)
}

// ---- statements ----

struct Parser {
    pieces: Vec<Piece>,
    i: usize,
    /// Blocks open here.
    nested: usize,
}

impl Parser {
    /// Parse nodes until one of the `ends` tags; returns the nodes and the tag that ended them.
    fn block(&mut self, ends: &[&str]) -> Result<(Vec<Node>, String)> {
        self.nested += 1;
        if self.nested > MAX_NESTED {
            return Err(too_big("nests its blocks too deeply"));
        }
        let r = self.nodes_until(ends);
        self.nested -= 1;
        r
    }

    fn nodes_until(&mut self, ends: &[&str]) -> Result<(Vec<Node>, String)> {
        let mut nodes = Vec::new();
        while self.i < self.pieces.len() {
            let piece = std::mem::replace(&mut self.pieces[self.i], Piece::Text(String::new()));
            self.i += 1;
            match piece {
                Piece::Text(t) => nodes.push(Node::Text(t)),
                Piece::Expr(e) => nodes.push(Node::Output(parse_expr(&e)?)),
                Piece::Stmt(s) => {
                    let word = s.split_whitespace().next().unwrap_or("").to_string();
                    if ends.contains(&word.as_str()) {
                        return Ok((nodes, s));
                    }
                    let rest = s[word.len()..].trim().to_string();
                    match word.as_str() {
                        "if" => {
                            let mut branches = Vec::new();
                            let mut cond = parse_expr(&rest)?;
                            let mut otherwise = Vec::new();
                            loop {
                                let (body, end) = self.block(&["elif", "else", "endif"])?;
                                branches.push((cond, body));
                                let ew = end.split_whitespace().next().unwrap_or("");
                                if ew == "elif" {
                                    cond = parse_expr(end["elif".len()..].trim())?;
                                } else if ew == "else" {
                                    otherwise = self.block(&["endif"])?.0;
                                    break;
                                } else {
                                    break;
                                }
                            }
                            nodes.push(Node::If(branches, otherwise));
                        }
                        "for" => {
                            let (names, rest) = rest.split_once(" in ").ok_or_else(|| Error::new("A for loop needs 'in'"))?;
                            let names: Vec<String> = names.split(',').map(|n| n.trim().trim_matches(|c| c == '(' || c == ')').to_string()).collect();
                            // A trailing "if" filters the items; "recursive" is not supported.
                            let mut p = P::new(tokens(rest)?);
                            let iter = p.or()?;
                            let filter = if p.eat_name("if") { Some(p.expr()?) } else { None };
                            let (body, end) = self.block(&["else", "endfor"])?;
                            let otherwise = if end.starts_with("else") { self.block(&["endfor"])?.0 } else { Vec::new() };
                            nodes.push(Node::For { names, iter, filter, body, otherwise });
                        }
                        "set" => {
                            if let Some((target, value)) = split_assign(&rest) {
                                let target = match target.split_once('.') {
                                    Some((a, b)) => Target::Attr(a.trim().into(), b.trim().into()),
                                    None => Target::Name(target.trim().into()),
                                };
                                nodes.push(Node::Set(target, parse_expr(value)?));
                            } else {
                                let (body, _) = self.block(&["endset"])?;
                                nodes.push(Node::SetBlock(rest.trim().into(), body));
                            }
                        }
                        "macro" => {
                            let open = rest.find('(').ok_or_else(|| Error::new("A macro needs parameters"))?;
                            let name = rest[..open].trim().to_string();
                            let mut p = P::new(tokens(&rest[open + 1..])?);
                            let mut params = Vec::new();
                            while !p.eat_op(")") {
                                let n = p.name()?;
                                let default = if p.eat_op("=") { Some(p.expr()?) } else { None };
                                params.push((n, default));
                                p.eat_op(",");
                            }
                            let (body, _) = self.block(&["endmacro"])?;
                            nodes.push(Node::Macro(name, Rc::new(MacroDef { params, body })));
                        }
                        "break" => nodes.push(Node::Break),
                        "continue" => nodes.push(Node::Continue),
                        // Markers some templates use for training; they change nothing when rendering.
                        "generation" | "endgeneration" => {}
                        "filter" | "call" | "raw" | "with" => {
                            let end = format!("end{word}");
                            let (body, _) = self.block(&[end.as_str()])?;
                            nodes.extend(body);
                        }
                        other => return Err(Error::new(format!("The chat template uses '{{% {other} %}}', which is not supported"))),
                    }
                }
            }
        }
        if ends.is_empty() {
            Ok((nodes, String::new()))
        } else {
            Err(Error::new(format!("The chat template is missing {{% {} %}}", ends.last().unwrap())))
        }
    }
}

/// "a = b" (but not "a == b").
fn split_assign(s: &str) -> Option<(&str, &str)> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    for i in 0..b.len() {
        let c = b[i];
        if let Some(q) = quote {
            if c == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match c {
            b'\'' | b'"' => quote = Some(c),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { b[i - 1] } else { b' ' };
                let next = b.get(i + 1).copied().unwrap_or(b' ');
                if next != b'=' && !matches!(prev, b'=' | b'!' | b'<' | b'>') {
                    return Some((&s[..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Running

pub struct Template {
    nodes: Vec<Node>,
}

enum Flow {
    Normal,
    Break,
    Continue,
}

struct Env {
    scopes: Vec<HashMap<String, Value>>,
    running: usize,
    steps: usize,
    made: usize,
}

impl Env {
    /// Count `n` units of work.
    fn work(&mut self, n: usize) -> Result<()> {
        self.steps = self.steps.checked_sub(n).ok_or_else(|| too_big("takes too long to run"))?;
        Ok(())
    }

    /// Count `n` bytes of new text or lists.
    fn make(&mut self, n: usize) -> Result<()> {
        self.made = self.made.checked_sub(n).ok_or_else(|| too_big("makes more text than fits in a prompt"))?;
        Ok(())
    }

    fn enter(&mut self) -> Result<()> {
        self.running += 1;
        if self.running > MAX_RUNNING {
            return Err(too_big("calls itself or nests too deeply"));
        }
        self.work(1)
    }

    /// Walk a value before something recursive is done with it: an error when it is too deep, or
    /// (when parts are shared) too large written out. Returns (values, bytes of text) in it.
    fn measure(&mut self, v: &Value) -> Result<(usize, usize)> {
        let text = |v: &Value| if let Value::Str(s) = v { s.len() } else { 0 };
        if !matches!(v, Value::List(_) | Value::Dict(_) | Value::Namespace(_)) {
            return Ok((1, text(v)));
        }
        enum Item<'a> {
            Ref(&'a Value),
            Own(Value),
        }
        let (mut count, mut bytes) = (0usize, 0usize);
        let mut todo = vec![(Item::Ref(v), 0usize)];
        while let Some((item, depth)) = todo.pop() {
            count += 1;
            self.work(1)?;
            if depth > MAX_VALUE_DEPTH || todo.len() > 10_000_000 {
                return Err(too_big("builds a value that is too deep"));
            }
            match item {
                Item::Ref(v) => match v {
                    Value::List(l) => todo.extend(l.iter().map(|x| (Item::Ref(x), depth + 1))),
                    Value::Dict(d) => todo.extend(d.iter().flat_map(|(k, x)| [(Item::Ref(k), depth + 1), (Item::Ref(x), depth + 1)])),
                    Value::Namespace(n) => todo.extend(n.borrow().iter().map(|(_, x)| (Item::Own(x.clone()), depth + 1))),
                    other => bytes = bytes.saturating_add(text(other)),
                },
                Item::Own(v) => {
                    // Out of a namespace: its parts are taken one by one.
                    match &v {
                        Value::List(l) => todo.extend(l.iter().map(|x| (Item::Own(x.clone()), depth + 1))),
                        Value::Dict(d) => todo.extend(d.iter().flat_map(|(k, x)| [(Item::Own(k.clone()), depth + 1), (Item::Own(x.clone()), depth + 1)])),
                        Value::Namespace(n) => todo.extend(n.borrow().iter().map(|(_, x)| (Item::Own(x.clone()), depth + 1))),
                        other => bytes = bytes.saturating_add(text(other)),
                    }
                }
            }
        }
        Ok((count, bytes))
    }

    /// The text of a value, counted before it is made (escapes at most double it).
    fn render(&mut self, v: &Value) -> Result<String> {
        let (count, bytes) = self.measure(v)?;
        self.make(bytes.saturating_mul(2).saturating_add(count.saturating_mul(24)))?;
        Ok(v.render())
    }
    fn lookup(&self, n: &str) -> Value {
        for s in self.scopes.iter().rev() {
            if let Some(v) = s.get(n) {
                return v.clone();
            }
        }
        Value::Undefined
    }
    fn set(&mut self, n: &str, v: Value) {
        self.scopes.last_mut().unwrap().insert(n.to_string(), v);
    }
}

impl Template {
    pub fn parse(src: &str) -> Result<Template> {
        let mut p = Parser { pieces: split(src)?, i: 0, nested: 0 };
        let (nodes, _) = p.block(&[])?;
        Ok(Template { nodes })
    }

    pub fn render(&self, vars: &[(&str, Value)]) -> Result<String> {
        let mut env = Env { scopes: vec![vars.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()], running: 0, steps: MAX_STEPS, made: MAX_MADE };
        let mut out = String::new();
        exec(&self.nodes, &mut env, &mut out)?;
        Ok(out)
    }
}

fn exec(nodes: &[Node], env: &mut Env, out: &mut String) -> Result<Flow> {
    env.enter()?;
    let r = exec_nodes(nodes, env, out);
    env.running -= 1;
    r
}

fn exec_nodes(nodes: &[Node], env: &mut Env, out: &mut String) -> Result<Flow> {
    for n in nodes {
        env.work(1)?;
        match n {
            Node::Text(t) => {
                env.make(t.len())?;
                out.push_str(t);
            }
            Node::Output(e) => {
                let v = eval(e, env)?;
                out.push_str(&env.render(&v)?);
            }
            Node::If(branches, otherwise) => {
                let mut done = false;
                for (c, body) in branches {
                    if eval(c, env)?.truthy() {
                        done = true;
                        match exec(body, env, out)? {
                            Flow::Normal => {}
                            other => return Ok(other),
                        }
                        break;
                    }
                }
                if !done {
                    match exec(otherwise, env, out)? {
                        Flow::Normal => {}
                        other => return Ok(other),
                    }
                }
            }
            Node::For { names, iter, filter, body, otherwise } => {
                let source = eval(iter, env)?;
                env.work(size(&source))?;
                let mut items = source.items();
                if let (Value::Dict(d), true) = (&source, names.len() == 2) {
                    items = d.iter().map(|(k, v)| Value::List(Rc::new(vec![k.clone(), v.clone()]))).collect();
                }
                if let Some(f) = filter {
                    let mut kept = Vec::new();
                    for it in items {
                        env.scopes.push(HashMap::new());
                        bind(env, names, &it);
                        let keep = eval(f, env)?.truthy();
                        env.scopes.pop();
                        if keep {
                            kept.push(it);
                        }
                    }
                    items = kept;
                }
                if items.is_empty() {
                    exec(otherwise, env, out)?;
                    continue;
                }
                let n = items.len();
                env.scopes.push(HashMap::new());
                for (i, it) in items.iter().enumerate() {
                    bind(env, names, it);
                    let lp = vec![
                        (Value::str("index"), Value::Int(i as i64 + 1)),
                        (Value::str("index0"), Value::Int(i as i64)),
                        (Value::str("revindex"), Value::Int((n - i) as i64)),
                        (Value::str("revindex0"), Value::Int((n - i - 1) as i64)),
                        (Value::str("first"), Value::Bool(i == 0)),
                        (Value::str("last"), Value::Bool(i + 1 == n)),
                        (Value::str("length"), Value::Int(n as i64)),
                        (Value::str("previtem"), if i > 0 { items[i - 1].clone() } else { Value::Undefined }),
                        (Value::str("nextitem"), items.get(i + 1).cloned().unwrap_or(Value::Undefined)),
                    ];
                    env.set("loop", Value::Dict(Rc::new(lp)));
                    if let Flow::Break = exec(body, env, out)? { break }
                }
                env.scopes.pop();
            }
            Node::Set(target, e) => {
                let v = eval(e, env)?;
                if let Target::Attr(..) = target {
                    env.measure(&v)?;
                }
                match target {
                    Target::Name(name) => {
                        // "a, b = x" unpacks.
                        if name.contains(',') {
                            let names: Vec<String> = name.split(',').map(|s| s.trim().to_string()).collect();
                            bind(env, &names, &v);
                        } else {
                            env.set(name, v);
                        }
                    }
                    Target::Attr(obj, attr) => {
                        if let Value::Namespace(ns) = env.lookup(obj) {
                            let mut ns = ns.borrow_mut();
                            match ns.iter_mut().find(|(k, _)| k == attr) {
                                Some(slot) => slot.1 = v,
                                None => ns.push((attr.clone(), v)),
                            }
                        }
                    }
                }
            }
            Node::SetBlock(name, body) => {
                let mut s = String::new();
                exec(body, env, &mut s)?;
                env.set(name, Value::str(&s));
            }
            Node::Macro(name, def) => env.set(name, Value::Macro(def.clone())),
            Node::Break => return Ok(Flow::Break),
            Node::Continue => return Ok(Flow::Continue),
        }
    }
    Ok(Flow::Normal)
}

fn bind(env: &mut Env, names: &[String], v: &Value) {
    if names.len() == 1 {
        env.set(&names[0], v.clone());
    } else {
        let parts = v.items();
        for (i, n) in names.iter().enumerate() {
            env.set(n, parts.get(i).cloned().unwrap_or(Value::Undefined));
        }
    }
}

/// Items a value has when it is walked once.
fn size(v: &Value) -> usize {
    match v {
        Value::Str(s) => s.len(),
        Value::List(l) => l.len(),
        Value::Dict(d) => d.len(),
        _ => 1,
    }
}

fn eval(e: &Expr, env: &mut Env) -> Result<Value> {
    // Names and constants need no level of their own.
    if let Expr::Literal(v) = e {
        return Ok(v.clone());
    }
    env.enter()?;
    let v = eval_inner(e, env);
    env.running -= 1;
    v
}

/// A new list or dict, checked so that values never nest too deeply to be dropped or shown.
fn container(v: Value, env: &mut Env) -> Result<Value> {
    env.make(size(&v).saturating_mul(32))?;
    env.measure(&v)?;
    Ok(v)
}

fn eval_inner(e: &Expr, env: &mut Env) -> Result<Value> {
    Ok(match e {
        Expr::Literal(v) => v.clone(),
        Expr::Name(n) => match env.lookup(n) {
            Value::Undefined => match n.as_str() {
                "raise_exception" => Value::Builtin("raise_exception"),
                "strftime_now" => Value::Builtin("strftime_now"),
                "namespace" => Value::Builtin("namespace"),
                "range" => Value::Builtin("range"),
                "dict" => Value::Builtin("dict"),
                _ => Value::Undefined,
            },
            v => v,
        },
        Expr::List(items) => {
            let l = Value::List(Rc::new(items.iter().map(|x| eval(x, env)).collect::<Result<_>>()?));
            container(l, env)?
        }
        Expr::Dict(items) => {
            let d = Value::Dict(Rc::new(items.iter().map(|(k, v)| Ok((eval(k, env)?, eval(v, env)?))).collect::<Result<_>>()?));
            container(d, env)?
        }
        Expr::Attr(obj, name) => {
            let o = eval(obj, env)?;
            o.get(&Value::str(name))
        }
        Expr::Index(obj, idx) => {
            let o = eval(obj, env)?;
            let i = eval(idx, env)?;
            env.work(size(&o))?;
            o.get(&i)
        }
        Expr::Slice(obj, a, b, c) => {
            let o = eval(obj, env)?;
            let num = |x: &Option<Box<Expr>>, env: &mut Env| -> Result<Option<i64>> { Ok(match x { Some(x) => eval(x, env)?.number().map(|v| v as i64), None => None }) };
            let (a, b, c) = (num(a, env)?, num(b, env)?, num(c, env)?.unwrap_or(1));
            if c == 0 {
                return Err(too_big("takes a slice with step 0"));
            }
            // Text is cut as characters; its items as values would each be a string of their own.
            let chars: Vec<char> = if let Value::Str(s) = &o { s.chars().collect() } else { Vec::new() };
            let items = if let Value::Str(_) = &o { Vec::new() } else { o.items() };
            let n = items.len().max(chars.len()) as i64;
            env.work(n as usize)?;
            let fix = |v: i64| if v < 0 { (n + v).max(0) } else { v.min(n) };
            let picked: Vec<usize> = if c > 0 {
                let (s, e) = (a.map(fix).unwrap_or(0), b.map(fix).unwrap_or(n));
                (s..e).step_by(c as usize).map(|i| i as usize).collect()
            } else {
                let s = a.map(|v| if v < 0 { n + v } else { v.min(n - 1) }).unwrap_or(n - 1);
                let e = b.map(|v| if v < 0 { n + v } else { v }).unwrap_or(-1);
                let mut out = Vec::new();
                let mut i = s;
                while i > e && i >= 0 {
                    out.push(i as usize);
                    i = i.saturating_add(c);
                }
                out
            };
            if let Value::Str(_) = o {
                env.make(picked.len())?;
                Value::str(&picked.iter().map(|&i| chars[i]).collect::<String>())
            } else {
                env.make(picked.len() * 32)?;
                Value::List(Rc::new(picked.iter().map(|&i| items[i].clone()).collect()))
            }
        }
        Expr::Unary(op, x) => {
            let v = eval(x, env)?;
            match *op {
                "not" => Value::Bool(!v.truthy()),
                _ => match v {
                    Value::Int(i) => i.checked_neg().map(Value::Int).unwrap_or(Value::Float(-(i as f64))),
                    other => Value::Float(-other.number().unwrap_or(0.0)),
                },
            }
        }
        Expr::Binary(op, a, b) => {
            if *op == "and" {
                let x = eval(a, env)?;
                return if x.truthy() { eval(b, env) } else { Ok(x) };
            }
            if *op == "or" {
                let x = eval(a, env)?;
                return if x.truthy() { Ok(x) } else { eval(b, env) };
            }
            let (x, y) = (eval(a, env)?, eval(b, env)?);
            binary(op, &x, &y, env)?
        }
        Expr::Cond(c, a, b) => {
            if eval(c, env)?.truthy() {
                eval(a, env)?
            } else {
                match b {
                    Some(b) => eval(b, env)?,
                    None => Value::Undefined,
                }
            }
        }
        Expr::Test(x, name, args, negated) => {
            let v = eval(x, env)?;
            let args: Vec<Value> = args.iter().map(|a| eval(a, env)).collect::<Result<_>>()?;
            let r = match name.as_str() {
                "defined" => !matches!(v, Value::Undefined),
                "undefined" => matches!(v, Value::Undefined),
                "none" => matches!(v, Value::None),
                "string" => matches!(v, Value::Str(_)),
                "mapping" => matches!(v, Value::Dict(_) | Value::Namespace(_)),
                "sequence" | "iterable" => matches!(v, Value::List(_) | Value::Str(_) | Value::Dict(_)),
                "number" => matches!(v, Value::Int(_) | Value::Float(_)),
                "integer" => matches!(v, Value::Int(_)),
                "float" => matches!(v, Value::Float(_)),
                "boolean" => matches!(v, Value::Bool(_)),
                "true" => matches!(v, Value::Bool(true)),
                "false" => matches!(v, Value::Bool(false)),
                "callable" => matches!(v, Value::Macro(_) | Value::Builtin(_)),
                "equalto" | "eq" | "sameas" => args.first().is_some_and(|a| equal(&v, a)),
                "divisibleby" => args.first().and_then(|a| a.number()).is_some_and(|d| d != 0.0 && v.number().unwrap_or(0.0) % d == 0.0),
                "odd" => v.number().unwrap_or(0.0) as i64 % 2 == 1,
                "even" => v.number().unwrap_or(0.0) as i64 % 2 == 0,
                "lower" => v.as_str().is_some_and(|s| s == s.to_lowercase()),
                "upper" => v.as_str().is_some_and(|s| s == s.to_uppercase()),
                other => return Err(Error::new(format!("The chat template uses the test '{other}', which is not supported"))),
            };
            Value::Bool(r != *negated)
        }
        Expr::Call(f, pos, kw) => {
            let pos: Vec<Value> = pos.iter().map(|a| eval(a, env)).collect::<Result<_>>()?;
            let kw: Vec<(String, Value)> = kw.iter().map(|(k, a)| Ok((k.clone(), eval(a, env)?))).collect::<Result<_>>()?;
            if let Expr::Attr(obj, method) = f.as_ref() {
                let o = eval(obj, env)?;
                before_call(&o, method, &pos, &kw, env)?;
                if let Some(v) = call_method(&o, method, &pos, &kw)? {
                    env.make(size(&v).saturating_mul(if let Value::Str(_) = v { 1 } else { 32 }))?;
                    return Ok(v);
                }
            }
            if let Expr::Name(n) = f.as_ref() {
                match n.as_str() {
                    "raise_exception" => {
                        let why = pos.first().map(|v| env.render(v)).transpose()?.unwrap_or_default();
                        return Err(Error::new(format!("The chat template refused: {why}")));
                    }
                    "namespace" => return container(Value::Namespace(Rc::new(RefCell::new(kw))), env),
                    "dict" => return container(Value::Dict(Rc::new(kw.into_iter().map(|(k, v)| (Value::str(&k), v)).collect())), env),
                    "range" => {
                        let nums: Vec<i64> = pos.iter().map(|v| v.number().unwrap_or(0.0) as i64).collect();
                        let (a, b, s) = match nums.as_slice() {
                            [b] => (0, *b, 1),
                            [a, b] => (*a, *b, 1),
                            [a, b, s, ..] => (*a, *b, *s),
                            _ => (0, 0, 1),
                        };
                        let span = if s > 0 { b as i128 - a as i128 } else { a as i128 - b as i128 };
                        let count = if s == 0 || span <= 0 { 0 } else { (span as u128).div_ceil(s.unsigned_abs() as u128) as usize };
                        env.make(count.saturating_mul(32))?;
                        let out = (0..count as i64).map(|k| Value::Int((a as i128 + k as i128 * s as i128) as i64)).collect();
                        return Ok(Value::List(Rc::new(out)));
                    }
                    "strftime_now" => {
                        let f = pos.first().map(|v| env.render(v)).transpose()?.unwrap_or_default();
                        env.make(f.len().saturating_mul(5))?;
                        return Ok(Value::str(&strftime(&f)));
                    }
                    "len" => return Ok(Value::Int(pos.first().map(length).unwrap_or(0) as i64)),
                    _ => {}
                }
            }
            match eval(f, env)? {
                Value::Macro(def) => {
                    let mut scope = HashMap::new();
                    for (i, (name, default)) in def.params.iter().enumerate() {
                        let v = if let Some(v) = pos.get(i) {
                            v.clone()
                        } else if let Some((_, v)) = kw.iter().find(|(k, _)| k == name) {
                            v.clone()
                        } else if let Some(d) = default {
                            eval(d, env)?
                        } else {
                            Value::Undefined
                        };
                        scope.insert(name.clone(), v);
                    }
                    env.scopes.push(scope);
                    let mut s = String::new();
                    let r = exec(&def.body, env, &mut s);
                    env.scopes.pop();
                    r?;
                    Value::str(&s)
                }
                Value::Undefined => Value::Undefined,
                other => return Err(Error::new(format!("The chat template calls something that is not a function ({})", other.repr()))),
            }
        }
        Expr::Filter(x, name, pos, kw) => {
            let v = eval(x, env)?;
            let pos: Vec<Value> = pos.iter().map(|a| eval(a, env)).collect::<Result<_>>()?;
            let kw: Vec<(String, Value)> = kw.iter().map(|(k, a)| Ok((k.clone(), eval(a, env)?))).collect::<Result<_>>()?;
            before_call(&v, name, &pos, &kw, env)?;
            let out = filter(&v, name, &pos, &kw)?;
            env.make(size(&out).saturating_mul(if let Value::Str(_) = out { 1 } else { 32 }))?;
            out
        }
    })
}

fn length(v: &Value) -> usize {
    if let Value::Str(s) = v { s.chars().count() } else { v.items().len() }
}

/// Count what a filter or method is about to do, for the ones that can make much from little.
fn before_call(v: &Value, name: &str, pos: &[Value], kw: &[(String, Value)], env: &mut Env) -> Result<()> {
    // These only pick or count items: their cost is the number of items.
    if matches!(name, "length" | "count" | "first" | "last" | "list" | "reverse" | "items" | "keys" | "values" | "get" | "default" | "d" | "safe" | "e" | "escape" | "select" | "reject" | "startswith" | "endswith") && !(name == "count" && !pos.is_empty()) {
        return env.work(size(v));
    }
    let (count, bytes) = env.measure(v)?;
    let mut args = 0usize;
    for a in pos.iter().chain(kw.iter().map(|(_, a)| a)) {
        let (n, b) = env.measure(a)?;
        args = args.saturating_add(b).saturating_add(n.saturating_mul(24));
    }
    if name == "map" && pos.len() > 16 {
        return Err(too_big("maps a filter with too many arguments"));
    }
    let width = |a: Option<&Value>| a.and_then(|w| w.number()).map_or(0, |w| w as usize);
    env.work(bytes.saturating_add(args) / 16)?;
    let extra = match name {
        // At most one replacement for every character and one more.
        "replace" | "map" | "format" => match (v, pos.first(), pos.get(1)) {
            (Value::Str(s), Some(Value::Str(from)), Some(to)) if name == "replace" => {
                let found = if from.is_empty() { s.len() + 1 } else { s.matches(&**from).count() };
                found.saturating_mul(env.measure(to)?.1.saturating_add(8))
            }
            _ if name == "format" => args,
            _ => count.saturating_add(bytes).saturating_mul(args.saturating_add(1)),
        },
        // "x".join(list) and list | join("x").
        "join" => match (v, pos.first()) {
            (Value::Str(sep), Some(l)) => size(l).saturating_mul(sep.len()).saturating_add(args),
            (_, Some(sep)) => size(v).saturating_mul(env.measure(sep)?.1.saturating_add(8)),
            _ => 0,
        },
        "indent" => {
            let pad = width(pos.first()).max(4);
            let lines = if let Value::Str(s) = v { s.matches('\n').count() + 1 } else { bytes.saturating_add(count) };
            pad.saturating_add(lines.saturating_mul(pad))
        }
        "tojson" => {
            let pad = width(kwarg(kw, "indent").or(pos.first()));
            // Every value on a line of its own, indented by its depth.
            let deepest = MAX_VALUE_DEPTH.min(count);
            pad.saturating_mul(deepest).saturating_mul(count).saturating_add(bytes.saturating_mul(5))
        }
        "unique" => {
            env.work(size(v).saturating_mul(count))?;
            0
        }
        "selectattr" | "rejectattr" => {
            let list = pos.get(2).map_or(1, size);
            env.work(size(v).saturating_mul(list))?;
            0
        }
        // Splitting makes a value for every part.
        "split" | "rsplit" => {
            let sep = pos.first().and_then(|p| p.as_str());
            let parts = match (v, sep) {
                (Value::Str(s), Some("")) => s.len() + 2,
                (Value::Str(s), Some(sep)) => s.matches(sep).count() + 1,
                (Value::Str(s), None) => s.split_whitespace().count(),
                _ => 0,
            };
            parts.saturating_mul(32)
        }
        _ => 0,
    };
    // Values other than text are written out first.
    let shown = if let Value::Str(_) = v { bytes } else { bytes.saturating_mul(2).saturating_add(count.saturating_mul(24)) };
    env.make(extra.saturating_add(shown))
}

fn binary(op: &str, x: &Value, y: &Value, env: &mut Env) -> Result<Value> {
    // What the operator reads, and what it makes.
    let ((nx, bx), (ny, by)) = match op {
        "==" | "!=" | "in" | "not in" | "~" => (env.measure(x)?, env.measure(y)?),
        _ => ((1, size(x)), (1, size(y))),
    };
    if matches!(op, "in" | "not in") {
        env.work(ny.saturating_mul(nx))?;
    }
    match (op, x, y) {
        ("~", ..) => env.make(bx.saturating_add(by).saturating_mul(2).saturating_add((nx + ny) * 24))?,
        ("+", Value::Str(_), _) => env.make(bx.saturating_add(by))?,
        ("+", Value::List(_), _) => env.make(bx.saturating_add(by).saturating_mul(32))?,
        ("*", Value::Str(s), Value::Int(n)) => env.make(s.len().saturating_mul((*n).max(0) as usize))?,
        _ => {}
    }
    // Whole numbers that outgrow 64 bits go on as floats.
    let whole = |v: Option<i64>, f: f64| v.map(Value::Int).unwrap_or(Value::Float(f));
    Ok(match op {
        "==" => Value::Bool(equal(x, y)),
        "!=" => Value::Bool(!equal(x, y)),
        "<" | ">" | "<=" | ">=" => {
            let ord = match (x, y) {
                (Value::Str(a), Value::Str(b)) => a.cmp(b),
                _ => x.number().unwrap_or(0.0).partial_cmp(&y.number().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal),
            };
            Value::Bool(match op {
                "<" => ord.is_lt(),
                ">" => ord.is_gt(),
                "<=" => ord.is_le(),
                _ => ord.is_ge(),
            })
        }
        "in" | "not in" => {
            let found = match y {
                Value::Str(s) => s.contains(&*x.render()),
                Value::List(l) => l.iter().any(|v| equal(v, x)),
                Value::Dict(d) => d.iter().any(|(k, _)| equal(k, x)),
                Value::Namespace(n) => n.borrow().iter().any(|(k, _)| k.as_str() == x.render()),
                _ => false,
            };
            Value::Bool(found == (op == "in"))
        }
        "~" => Value::str(&format!("{}{}", x.render(), y.render())),
        "+" => match (x, y) {
            (Value::Str(a), Value::Str(b)) => Value::str(&format!("{a}{b}")),
            (Value::List(a), Value::List(b)) => Value::List(Rc::new(a.iter().chain(b.iter()).cloned().collect())),
            (Value::Int(a), Value::Int(b)) => whole(a.checked_add(*b), *a as f64 + *b as f64),
            _ => Value::Float(x.number().unwrap_or(0.0) + y.number().unwrap_or(0.0)),
        },
        "-" => match (x, y) {
            (Value::Int(a), Value::Int(b)) => whole(a.checked_sub(*b), *a as f64 - *b as f64),
            _ => Value::Float(x.number().unwrap_or(0.0) - y.number().unwrap_or(0.0)),
        },
        "*" => match (x, y) {
            (Value::Int(a), Value::Int(b)) => whole(a.checked_mul(*b), *a as f64 * *b as f64),
            (Value::Str(s), Value::Int(n)) => Value::str(&s.repeat((*n).max(0) as usize)),
            _ => Value::Float(x.number().unwrap_or(0.0) * y.number().unwrap_or(0.0)),
        },
        "/" => Value::Float(x.number().unwrap_or(0.0) / y.number().unwrap_or(1.0)),
        "//" => Value::Int((x.number().unwrap_or(0.0) / y.number().unwrap_or(1.0)).floor() as i64),
        "%" => match (x, y) {
            (Value::Int(a), Value::Int(b)) if *b != 0 => Value::Int(a.checked_rem_euclid(*b).unwrap_or(0)),
            _ => Value::Float(x.number().unwrap_or(0.0) % y.number().unwrap_or(1.0)),
        },
        other => return Err(Error::new(format!("Unknown operator {other}"))),
    })
}

fn kwarg<'a>(kw: &'a [(String, Value)], name: &str) -> Option<&'a Value> {
    kw.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn call_method(o: &Value, method: &str, pos: &[Value], kw: &[(String, Value)]) -> Result<Option<Value>> {
    let arg = |i: usize| pos.get(i).map(|v| v.render());
    Ok(Some(match (o, method) {
        (Value::Str(s), "strip") => Value::str(match arg(0) {
            Some(c) => s.trim_matches(|x| c.contains(x)),
            None => s.trim(),
        }),
        (Value::Str(s), "lstrip") => Value::str(match arg(0) {
            Some(c) => s.trim_start_matches(|x| c.contains(x)),
            None => s.trim_start(),
        }),
        (Value::Str(s), "rstrip") => Value::str(match arg(0) {
            Some(c) => s.trim_end_matches(|x| c.contains(x)),
            None => s.trim_end(),
        }),
        (Value::Str(s), "upper") => Value::str(&s.to_uppercase()),
        (Value::Str(s), "lower") => Value::str(&s.to_lowercase()),
        (Value::Str(s), "title") => Value::str(&title(s)),
        (Value::Str(s), "capitalize") => Value::str(&capitalize(s)),
        (Value::Str(s), "startswith") => Value::Bool(match pos.first() {
            Some(Value::List(l)) => l.iter().any(|p| s.starts_with(&*p.render())),
            Some(p) => s.starts_with(&*p.render()),
            None => false,
        }),
        (Value::Str(s), "endswith") => Value::Bool(match pos.first() {
            Some(Value::List(l)) => l.iter().any(|p| s.ends_with(&*p.render())),
            Some(p) => s.ends_with(&*p.render()),
            None => false,
        }),
        (Value::Str(s), "replace") => Value::str(&s.replace(&*arg(0).unwrap_or_default(), &arg(1).unwrap_or_default())),
        (Value::Str(s), "find") => Value::Int(s.find(&*arg(0).unwrap_or_default()).map(|i| s[..i].chars().count() as i64).unwrap_or(-1)),
        (Value::Str(s), "count") => Value::Int(s.matches(&*arg(0).unwrap_or_default()).count() as i64),
        (Value::Str(s), "join") => Value::str(&pos.first().map(|l| l.items().iter().map(|v| v.render()).collect::<Vec<_>>().join(s)).unwrap_or_default()),
        (Value::Str(s), "split") => {
            let max = pos.get(1).and_then(|v| v.number()).map(|v| v as i64).unwrap_or(-1);
            let parts: Vec<Value> = match arg(0) {
                Some(sep) if max >= 0 => s.splitn((max as usize).saturating_add(1), &*sep).map(Value::str).collect(),
                Some(sep) => s.split(&*sep).map(Value::str).collect(),
                None => s.split_whitespace().map(Value::str).collect(),
            };
            Value::List(Rc::new(parts))
        }
        (Value::Str(s), "rsplit") => {
            let max = pos.get(1).and_then(|v| v.number()).map(|v| v as i64).unwrap_or(-1);
            let sep = arg(0).unwrap_or_else(|| " ".into());
            let mut parts: Vec<Value> = if max >= 0 { s.rsplitn((max as usize).saturating_add(1), &*sep).map(Value::str).collect() } else { s.rsplit(&*sep).map(Value::str).collect() };
            parts.reverse();
            Value::List(Rc::new(parts))
        }
        (Value::Str(s), "format") => {
            let mut out = s.to_string();
            for p in pos {
                out = out.replacen("{}", &p.render(), 1);
            }
            Value::str(&out)
        }
        (Value::Dict(_), "items") => match o {
            Value::Dict(d) => Value::List(Rc::new(d.iter().map(|(k, v)| Value::List(Rc::new(vec![k.clone(), v.clone()]))).collect())),
            _ => unreachable!(),
        },
        (Value::Dict(d), "keys") => Value::List(Rc::new(d.iter().map(|(k, _)| k.clone()).collect())),
        (Value::Dict(d), "values") => Value::List(Rc::new(d.iter().map(|(_, v)| v.clone()).collect())),
        (Value::Dict(_), "get") => {
            let v = o.get(pos.first().unwrap_or(&Value::Undefined));
            if matches!(v, Value::Undefined) {
                pos.get(1).cloned().unwrap_or(Value::None)
            } else {
                v
            }
        }
        (Value::List(l), "index") => Value::Int(l.iter().position(|v| pos.first().is_some_and(|p| equal(v, p))).map(|i| i as i64).unwrap_or(-1)),
        (Value::List(l), "count") => Value::Int(l.iter().filter(|v| pos.first().is_some_and(|p| equal(v, p))).count() as i64),
        _ => {
            let _ = kw;
            return Ok(None);
        }
    }))
}

fn title(s: &str) -> String {
    let mut out = String::new();
    let mut up = true;
    for c in s.chars() {
        if up && c.is_alphabetic() {
            out.extend(c.to_uppercase());
            up = false;
        } else {
            out.extend(c.to_lowercase());
        }
        if !c.is_alphanumeric() {
            up = true;
        }
    }
    out
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn filter(v: &Value, name: &str, pos: &[Value], kw: &[(String, Value)]) -> Result<Value> {
    Ok(match name {
        "trim" => Value::str(v.render().trim()),
        "upper" => Value::str(&v.render().to_uppercase()),
        "lower" => Value::str(&v.render().to_lowercase()),
        "title" => Value::str(&title(&v.render())),
        "capitalize" => Value::str(&capitalize(&v.render())),
        "string" => Value::str(&v.render()),
        "safe" | "e" | "escape" => v.clone(),
        "length" | "count" => Value::Int(length(v) as i64),
        "first" => v.items().first().cloned().unwrap_or(Value::Undefined),
        "last" => v.items().last().cloned().unwrap_or(Value::Undefined),
        "list" => Value::List(Rc::new(v.items())),
        "reverse" => {
            let mut items = v.items();
            items.reverse();
            if let Value::Str(_) = v {
                Value::str(&items.iter().map(|x| x.render()).collect::<String>())
            } else {
                Value::List(Rc::new(items))
            }
        }
        "join" => {
            let sep = pos.first().map(|s| s.render()).unwrap_or_default();
            let attr = kwarg(kw, "attribute").map(|a| a.render());
            Value::str(&v.items().iter().map(|x| match &attr { Some(a) => x.get(&Value::str(a)).render(), None => x.render() }).collect::<Vec<_>>().join(&sep))
        }
        "default" | "d" => {
            let boolean = pos.get(1).is_some_and(|b| b.truthy()) || kwarg(kw, "boolean").is_some_and(|b| b.truthy());
            if matches!(v, Value::Undefined) || (boolean && !v.truthy()) {
                pos.first().cloned().unwrap_or(Value::str(""))
            } else {
                v.clone()
            }
        }
        "replace" => Value::str(&v.render().replace(&*pos.first().map(|p| p.render()).unwrap_or_default(), &pos.get(1).map(|p| p.render()).unwrap_or_default())),
        "tojson" => {
            let indent = kwarg(kw, "indent").or(pos.first()).and_then(|i| i.number()).map(|i| i as usize);
            let sort = kwarg(kw, "sort_keys").is_some_and(|s| s.truthy());
            Value::str(&v.to_json(indent, 0, sort))
        }
        "items" => match v {
            Value::Dict(d) => Value::List(Rc::new(d.iter().map(|(k, x)| Value::List(Rc::new(vec![k.clone(), x.clone()]))).collect())),
            _ => Value::List(Rc::new(Vec::new())),
        },
        "int" => Value::Int(match v {
            Value::Str(s) => s.trim().parse::<f64>().unwrap_or(0.0) as i64,
            other => other.number().unwrap_or(0.0) as i64,
        }),
        "float" => Value::Float(match v {
            Value::Str(s) => s.trim().parse().unwrap_or(0.0),
            other => other.number().unwrap_or(0.0),
        }),
        "abs" => match v {
            Value::Int(i) => Value::Int(i.saturating_abs()),
            other => Value::Float(other.number().unwrap_or(0.0).abs()),
        },
        "round" => {
            let digits = pos.first().and_then(|p| p.number()).unwrap_or(0.0) as i32;
            let m = 10f64.powi(digits);
            Value::Float((v.number().unwrap_or(0.0) * m).round() / m)
        }
        "unique" => {
            let mut out: Vec<Value> = Vec::new();
            for x in v.items() {
                if !out.iter().any(|y| equal(y, &x)) {
                    out.push(x);
                }
            }
            Value::List(Rc::new(out))
        }
        "sort" => {
            let mut items = v.items();
            let attr = kwarg(kw, "attribute").map(|a| a.render());
            let key = |x: &Value| match &attr {
                Some(a) => x.get(&Value::str(a)),
                None => x.clone(),
            };
            items.sort_by(|a, b| match (key(a), key(b)) {
                (Value::Str(x), Value::Str(y)) => x.cmp(&y),
                (x, y) => x.number().unwrap_or(0.0).partial_cmp(&y.number().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal),
            });
            if kwarg(kw, "reverse").is_some_and(|r| r.truthy()) {
                items.reverse();
            }
            Value::List(Rc::new(items))
        }
        "selectattr" | "rejectattr" => {
            let attr = pos.first().map(|a| a.render()).unwrap_or_default();
            let test = pos.get(1).map(|t| t.render());
            let arg = pos.get(2);
            let keep_if = name == "selectattr";
            let items: Vec<Value> = v
                .items()
                .into_iter()
                .filter(|x| {
                    let a = x.get(&Value::str(&attr));
                    let r = match test.as_deref() {
                        None => a.truthy(),
                        Some("defined") => !matches!(a, Value::Undefined),
                        Some("undefined") => matches!(a, Value::Undefined),
                        Some("none") => matches!(a, Value::None),
                        Some("equalto") | Some("eq") | Some("==") => arg.is_some_and(|b| equal(&a, b)),
                        Some("ne") | Some("!=") => arg.is_some_and(|b| !equal(&a, b)),
                        Some("in") => arg.is_some_and(|b| b.items().iter().any(|y| equal(y, &a))),
                        Some("string") => matches!(a, Value::Str(_)),
                        Some(_) => a.truthy(),
                    };
                    r == keep_if
                })
                .collect();
            Value::List(Rc::new(items))
        }
        "select" | "reject" => {
            let keep_if = name == "select";
            Value::List(Rc::new(v.items().into_iter().filter(|x| x.truthy() == keep_if).collect()))
        }
        "map" => {
            if let Some(attr) = kwarg(kw, "attribute") {
                let a = attr.render();
                Value::List(Rc::new(v.items().iter().map(|x| x.get(&Value::str(&a))).collect()))
            } else {
                let f = pos.first().map(|p| p.render()).unwrap_or_default();
                let rest: Vec<Value> = pos.iter().skip(1).cloned().collect();
                Value::List(Rc::new(v.items().iter().map(|x| filter(x, &f, &rest, &[])).collect::<Result<_>>()?))
            }
        }
        "indent" => {
            let width = pos.first().and_then(|w| w.number()).unwrap_or(4.0) as usize;
            let first = pos.get(1).is_some_and(|f| f.truthy()) || kwarg(kw, "first").is_some_and(|f| f.truthy());
            let pad = " ".repeat(width);
            let text = v.render();
            let lines: Vec<String> = text.split('\n').enumerate().map(|(i, l)| if (i > 0 || first) && !l.is_empty() { format!("{pad}{l}") } else { l.to_string() }).collect();
            Value::str(&lines.join("\n"))
        }
        "wordcount" => Value::Int(v.render().split_whitespace().count() as i64),
        "max" => v.items().into_iter().max_by(|a, b| a.number().unwrap_or(0.0).partial_cmp(&b.number().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(Value::Undefined),
        "min" => v.items().into_iter().min_by(|a, b| a.number().unwrap_or(0.0).partial_cmp(&b.number().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(Value::Undefined),
        "sum" => Value::Float(v.items().iter().map(|x| x.number().unwrap_or(0.0)).sum()),
        other => return Err(Error::new(format!("The chat template uses the filter '{other}', which is not supported"))),
    })
}

/// The few strftime codes templates use for "today's date".
fn strftime(fmt: &str) -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let days = secs.div_euclid(86400);
    // Civil date from days since 1970 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    fmt.replace("%Y", &y.to_string())
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%B", MONTHS[(m - 1) as usize])
        .replace("%b", &MONTHS[(m - 1) as usize][..3])
        .replace("%-d", &d.to_string())
}

// ---------------------------------------------------------------------------------------------
// Conversations

/// One turn of a conversation.
#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Turn a conversation into the model's prompt with its own chat template.
pub fn chat(template: &str, messages: &[Message], add_generation_prompt: bool, bos: &str, eos: &str, extra: &[(&str, Value)]) -> Result<String> {
    let t = Template::parse(template)?;
    let msgs = Value::List(Rc::new(
        messages.iter().map(|m| Value::Dict(Rc::new(vec![(Value::str("role"), Value::str(&m.role)), (Value::str("content"), Value::str(&m.content))]))).collect(),
    ));
    let mut vars: Vec<(&str, Value)> = vec![
        ("messages", msgs),
        ("add_generation_prompt", Value::Bool(add_generation_prompt)),
        ("bos_token", Value::str(bos)),
        ("eos_token", Value::str(eos)),
        ("tools", Value::None),
        ("documents", Value::None),
    ];
    vars.extend(extra.iter().cloned());
    t.render(&vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(src: &str) -> String {
        Template::parse(src).unwrap().render(&[]).unwrap()
    }

    #[test]
    fn basics() {
        assert_eq!(run("{{ 1 + 2 }}"), "3");
        assert_eq!(run("{% for x in [1, 2, 3] %}{{ x }}{% if not loop.last %},{% endif %}{% endfor %}"), "1,2,3");
        assert_eq!(run("{% set ns = namespace(a=1) %}{% for x in [1,2] %}{% set ns.a = ns.a + x %}{% endfor %}{{ ns.a }}"), "4");
        assert_eq!(run("{{ 'a b'.split(' ')[1] | upper }}"), "B");
        assert_eq!(run("{{ [1,2,3][::-1] | join('-') }}"), "3-2-1");
        assert_eq!(run("{{ {'k': 'v'} | tojson }}"), "{\"k\": \"v\"}");
        assert_eq!(run("{%- if x is defined -%}yes{%- else -%}no{%- endif -%}"), "no");
        assert_eq!(run("{% macro m(a, b='z') %}[{{ a }}{{ b }}]{% endmacro %}{{ m('x') }}"), "[xz]");
        assert_eq!(run("a\n  {% if true %}\nb\n  {% endif %}\nc"), "a\nb\nc");
        assert_eq!(run("{{ 'x' if false else 'y' }}"), "y");
        assert_eq!(run("{% for a, b in {'p': 1}.items() %}{{ a }}={{ b }}{% endfor %}"), "p=1");
    }

    fn fails(src: &str) -> String {
        Template::parse(src).and_then(|t| t.render(&[])).unwrap_err().to_string()
    }

    #[test]
    fn deep_templates_are_errors_not_crashes() {
        let n = 200_000;
        for src in [
            format!("{{{{ {}1{} }}}}", "(".repeat(n), ")".repeat(n)),
            format!("{{{{ {}1{} }}}}", "[".repeat(n), "]".repeat(n)),
            format!("{{{{ {}1 }}}}", "-".repeat(n)),
            format!("{{{{ {}1 }}}}", "+".repeat(n)),
            format!("{{{{ {}1 }}}}", "not ".repeat(n)),
            format!("{{{{ 1{} }}}}", " + 1".repeat(n)),
            format!("{{{{ x{} }}}}", ".a".repeat(n)),
            format!("{{{{ x{} }}}}", "[0]".repeat(n)),
            format!("{{{{ x{} }}}}", "|e".repeat(n)),
            format!("{{{{ x{} }}}}", " is defined".repeat(n)),
            format!("{{{{ 1{} }}}}", " if 1 else 1".repeat(n)),
            format!("{}{}", "{% if 1 %}".repeat(n), "{% endif %}".repeat(n)),
        ] {
            assert!(Template::parse(&src).is_err(), "{}", &src[..30]);
        }
        // At the limits, and still run.
        assert_eq!(run(&format!("{{{{ {}1{} }}}}", "(".repeat(60), ")".repeat(60))), "1");
        assert_eq!(run(&format!("{{{{ 1{} }}}}", " + 1".repeat(290))), "291");
        assert_eq!(run(&format!("{}x{}", "{% if 1 %}".repeat(60), "{% endif %}".repeat(60))), "x");
    }

    #[test]
    fn endless_and_exploding_templates_stop() {
        assert!(fails("{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}").contains("itself"));
        assert!(fails("{% for i in range(9000000000000000000) %}x{% endfor %}").contains("text"));
        assert!(fails("{{ 'x' * 9000000000000000000 }}").contains("text"));
        assert!(fails("{{ 'a\nb' | indent(9000000000000000000) }}").contains("text"));
        assert!(fails("{{ {'a': 1} | tojson(indent=9000000000000000000) }}").contains("text"));
        assert!(fails("{% set ns = namespace(s='xxxxxxxxxxxxxxxx') %}{% for i in range(60) %}{% set ns.s = ns.s + ns.s %}{% endfor %}").contains("text"));
        assert!(fails("{% set ns = namespace(l=[]) %}{% for i in range(100000) %}{% set ns.l = [ns.l] %}{% endfor %}").contains("deep"));
        // A value that shares its halves: 2^60 items when written out.
        assert!(!fails("{% set ns = namespace(l=[1]) %}{% for i in range(60) %}{% set ns.l = [ns.l, ns.l] %}{% endfor %}{{ ns.l }}").is_empty());
        assert!(fails("{% set ns = namespace(a=1) %}{% set ns.a = ns %}{{ ns | tojson }}").contains("deep"));
        assert!(fails("{{ 'abc'[::0] }}").contains("step 0"));
    }

    #[test]
    fn numbers_at_the_edge_do_not_overflow() {
        assert_eq!(run("{{ 9223372036854775807 + 1 }}"), "9223372036854776000");
        assert_eq!(run("{{ (-9223372036854775807 - 1) | abs }}"), "9223372036854775807");
        assert_eq!(run("{{ -(-9223372036854775807 - 1) }}"), "9223372036854776000");
        assert_eq!(run("{{ (-9223372036854775807 - 1) % -1 }}"), "0");
        assert_eq!(run("{{ range(-9223372036854775807, 9223372036854775807, 9223372036854775807) | length }}"), "3");
        assert_eq!(run("{{ range(5, 0, -2) | list }}"), "[5, 3, 1]");
        assert_eq!(run("{{ 'héllo'[1:3] }}{{ 'abc'[::-1] }}{{ [1,2,3][1:] }}{{ 'héllo' | length }}"), "élcba[2, 3]5");
    }

    #[test]
    fn a_long_conversation_fits_the_limits() {
        let t = "{% for m in messages %}{% if messages | length > 1 and m.role in ['user', 'assistant'] %}<{{ m.role }}>{{ m.content | trim | replace('a', 'b') }}{% endif %}{% endfor %}";
        let messages: Vec<Message> = (0..1000).map(|i| Message { role: if i % 2 == 0 { "user" } else { "assistant" }.into(), content: "a ".repeat(10_000) }).collect();
        assert_eq!(chat(t, &messages, true, "", "", &[]).unwrap().len(), 500 * (6 + 11) + 1000 * 19_999);
    }
}
