//! The step language: algorithms as data. A user entry in `<settings>/algorithms/*.json` carries a
//! `dsl` program that runs on the input array `a` (length `n`) with the variables `target` and
//! `k`, without recompiling the app.
//!
//! ```text
//! let x = 0            assign (also `x = …`)
//! a[i] = e             write an element (counted, snapshotted)
//! b = new(n)           a second array (also shown)
//! swap i j             swap a[i] and a[j] (counted, snapshotted)
//! if c / else / end    while c / end    for i = s to e / end (e exclusive; `downto` inclusive)
//! break                leave the innermost loop
//! mark i j …           highlight indices in the next snapshot
//! step "words"         a snapshot with a note
//! return e             the result (the array is returned too)
//! ```
//! Expressions: numbers, variables, `a[e]`, `b[e]`, `+ - * / %`, `< <= > >= == !=` (a comparison
//! that reads an array element counts as a comparison), `and or not`, `min max abs floor sqrt
//! len`. Each statement counts one operation; a run stops after the tracer's budget.

use super::{Entry, Frame, Imp, Input, Kind, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Str(String),
    Op(String),
}

#[derive(Debug, Clone, PartialEq)]
struct SpTok {
    tok: Tok,
    space_before: bool,
    space_after: bool,
}

fn lex(s: &str) -> Result<Vec<SpTok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut v: Vec<SpTok> = Vec::new();
    let mut saw_space = false;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            saw_space = true;
            i += 1;
        } else if ch == '#' {
            break;
        } else {
            let space_before = saw_space;
            saw_space = false;
            let tok = if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                let st = i;
                while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                    i += 1;
                }
                let t: String = c[st..i].iter().collect();
                Tok::Num(t.parse().map_err(|_| format!("bad number {t}"))?)
            } else if ch.is_alphabetic() || ch == '_' {
                let st = i;
                while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                    i += 1;
                }
                Tok::Id(c[st..i].iter().collect())
            } else if ch == '"' {
                let st = i + 1;
                i += 1;
                while i < c.len() && c[i] != '"' {
                    i += 1;
                }
                let s = c[st..i.min(c.len())].iter().collect();
                i += 1;
                Tok::Str(s)
            } else {
                let two: String = c[i..(i + 2).min(c.len())].iter().collect();
                if ["<=", ">=", "==", "!="].contains(&two.as_str()) {
                    i += 2;
                    Tok::Op(two)
                } else if "+-*/%<>()[],=".contains(ch) {
                    i += 1;
                    Tok::Op(ch.to_string())
                } else {
                    return Err(format!("unexpected character '{ch}'"));
                }
            };
            let space_after = c.get(i).is_some_and(|ch| ch.is_whitespace());
            v.push(SpTok { tok, space_before, space_after });
        }
    }
    Ok(v)
}

#[derive(Debug, Clone)]
enum Ex {
    Num(f64),
    Var(String),
    Idx(String, Box<Ex>),
    Bin(String, Box<Ex>, Box<Ex>),
    Not(Box<Ex>),
    Neg(Box<Ex>),
    Call(String, Vec<Ex>),
}

struct P<'a> {
    t: &'a [SpTok],
    i: usize,
    split_unary_minus: bool,
    depth: usize,
}

impl P<'_> {
    fn peek_op(&self, o: &str) -> bool {
        matches!(self.t.get(self.i).map(|s| &s.tok), Some(Tok::Op(x)) if x == o)
    }
    fn peek_id(&self, o: &str) -> bool {
        matches!(self.t.get(self.i).map(|s| &s.tok), Some(Tok::Id(x)) if x == o)
    }
    fn eat(&mut self, o: &str) -> Result<(), String> {
        if self.peek_op(o) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{o}'"))
        }
    }
    fn expr(&mut self) -> Result<Ex, String> {
        if self.depth >= 128 {
            return Err("expression nesting depth limit exceeded".into());
        }
        self.depth += 1;
        let res = (|| {
            let mut l = self.and()?;
            while self.peek_id("or") {
                self.i += 1;
                l = Ex::Bin("or".into(), Box::new(l), Box::new(self.and()?));
            }
            Ok(l)
        })();
        self.depth -= 1;
        res
    }
    fn and(&mut self) -> Result<Ex, String> {
        let mut l = self.not()?;
        while self.peek_id("and") {
            self.i += 1;
            l = Ex::Bin("and".into(), Box::new(l), Box::new(self.not()?));
        }
        Ok(l)
    }
    fn not(&mut self) -> Result<Ex, String> {
        if self.peek_id("not") {
            self.i += 1;
            return Ok(Ex::Not(Box::new(self.not()?)));
        }
        self.cmp()
    }
    fn cmp(&mut self) -> Result<Ex, String> {
        let l = self.add()?;
        for o in ["<=", ">=", "==", "!=", "<", ">"] {
            if self.peek_op(o) {
                self.i += 1;
                return Ok(Ex::Bin(o.into(), Box::new(l), Box::new(self.add()?)));
            }
        }
        Ok(l)
    }
    fn add(&mut self) -> Result<Ex, String> {
        let mut l = self.mul()?;
        while self.peek_op("+") || self.peek_op("-") {
            if self.split_unary_minus && self.peek_op("-") {
                let sp = &self.t[self.i];
                // In space-separated argument lists (e.g. `mark a -1`), a `-` preceded by whitespace
                // and attached directly to the next token starts the next unary argument.
                if sp.space_before && !sp.space_after {
                    break;
                }
            }
            let o = if self.peek_op("+") { "+" } else { "-" };
            self.i += 1;
            l = Ex::Bin(o.into(), Box::new(l), Box::new(self.mul()?));
        }
        Ok(l)
    }
    fn mul(&mut self) -> Result<Ex, String> {
        let mut l = self.un()?;
        while self.peek_op("*") || self.peek_op("/") || self.peek_op("%") {
            let o = match &self.t[self.i].tok {
                Tok::Op(o) => o.clone(),
                _ => unreachable!(),
            };
            self.i += 1;
            l = Ex::Bin(o, Box::new(l), Box::new(self.un()?));
        }
        Ok(l)
    }
    fn un(&mut self) -> Result<Ex, String> {
        if self.peek_op("-") {
            self.i += 1;
            return Ok(Ex::Neg(Box::new(self.un()?)));
        }
        self.atom()
    }
    fn atom(&mut self) -> Result<Ex, String> {
        match self.t.get(self.i).map(|s| s.tok.clone()) {
            Some(Tok::Num(x)) => {
                self.i += 1;
                Ok(Ex::Num(x))
            }
            Some(Tok::Id(id)) => {
                self.i += 1;
                let attached = self.t.get(self.i).is_some_and(|s| !s.space_before);
                if self.peek_op("[") && attached {
                    self.i += 1;
                    let saved = self.split_unary_minus;
                    self.split_unary_minus = false;
                    let e = self.expr()?;
                    self.split_unary_minus = saved;
                    self.eat("]")?;
                    Ok(Ex::Idx(id, Box::new(e)))
                } else if self.peek_op("(") && attached {
                    self.i += 1;
                    let saved = self.split_unary_minus;
                    self.split_unary_minus = false;
                    let mut args = Vec::new();
                    if !self.peek_op(")") {
                        args.push(self.expr()?);
                        while self.peek_op(",") {
                            self.i += 1;
                            args.push(self.expr()?);
                        }
                    }
                    self.split_unary_minus = saved;
                    self.eat(")")?;
                    Ok(Ex::Call(id, args))
                } else {
                    Ok(Ex::Var(id))
                }
            }
            Some(Tok::Op(o)) if o == "(" => {
                self.i += 1;
                let saved = self.split_unary_minus;
                self.split_unary_minus = false;
                let e = self.expr()?;
                self.split_unary_minus = saved;
                self.eat(")")?;
                Ok(e)
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

#[derive(Debug, Clone)]
enum St {
    Let(String, Ex),
    SetIdx(String, Ex, Ex),
    Swap(Ex, Ex),
    If(Ex, Vec<St>, Vec<St>),
    While(Ex, Vec<St>),
    For(String, Ex, Ex, bool, Vec<St>),
    Break,
    Mark(Vec<Ex>),
    Step(String),
    Return(Ex),
}

fn expr_of(toks: &[SpTok]) -> Result<Ex, String> {
    let mut p = P { t: toks, i: 0, split_unary_minus: false, depth: 0 };
    let e = p.expr()?;
    if p.i != toks.len() {
        return Err("extra words after the expression".into());
    }
    Ok(e)
}

/// Expressions written one after another ("j j+1", "a -1", "a (b)", or comma-separated "a, -1").
fn exprs(toks: &[SpTok]) -> Result<Vec<Ex>, String> {
    // Support explicit top-level comma delimiters first.
    let mut depth = 0i32;
    let mut commas = Vec::new();
    for (idx, s) in toks.iter().enumerate() {
        match &s.tok {
            Tok::Op(o) if o == "(" || o == "[" => depth += 1,
            Tok::Op(o) if o == ")" || o == "]" => depth -= 1,
            Tok::Op(o) if o == "," && depth == 0 => commas.push(idx),
            _ => {}
        }
    }
    if !commas.is_empty() {
        let mut out = Vec::with_capacity(commas.len() + 1);
        let mut start = 0;
        for c in commas {
            out.push(expr_of(&toks[start..c])?);
            start = c + 1;
        }
        out.push(expr_of(&toks[start..])?);
        return Ok(out);
    }
    let mut p = P { t: toks, i: 0, split_unary_minus: true, depth: 0 };
    let mut out = Vec::new();
    while p.i < toks.len() {
        let before = p.i;
        let e = p.expr().map_err(|_| "cannot read the expressions".to_string())?;
        if p.i == before {
            return Err("cannot read the expressions".into());
        }
        out.push(e);
    }
    Ok(out)
}

/// Parse lines into a block, stopping at `end` / `else` (returned as the terminator).
fn block(lines: &[(usize, Vec<SpTok>)], i: &mut usize) -> Result<(Vec<St>, Option<String>), String> {
    let mut out = Vec::new();
    while *i < lines.len() {
        let (ln, t) = &lines[*i];
        *i += 1;
        let err = |m: String| format!("line {ln}: {m}");
        let head = match t.first().map(|s| &s.tok) {
            Some(Tok::Id(h)) => h.as_str(),
            _ => return Err(err("a line starts with a word".into())),
        };
        match head {
            "end" | "else" => return Ok((out, Some(head.to_string()))),
            "let" => {
                let Some(Tok::Id(v)) = t.get(1).map(|s| &s.tok) else { return Err(err("let needs a name".into())) };
                if t.get(2).map(|s| &s.tok) != Some(&Tok::Op("=".into())) {
                    return Err(err("let x = …".into()));
                }
                out.push(St::Let(v.clone(), expr_of(&t[3..]).map_err(err)?));
            }
            "swap" => {
                let rest = &t[1..];
                // Accept both `swap i j` and `swap a i j` (only treat leading `a` as the optional
                // array name when the remaining tokens parse as two index expressions; otherwise
                // keep `a` as an index variable, e.g. `swap a (b)`).
                let v = if rest.first().map(|s| &s.tok) == Some(&Tok::Id("a".into())) {
                    match exprs(&rest[1..]) {
                        Ok(two) if two.len() == 2 => two,
                        _ => exprs(rest).map_err(err)?,
                    }
                } else {
                    exprs(rest).map_err(err)?
                };
                let done = if v.len() == 2 { Some(St::Swap(v[0].clone(), v[1].clone())) } else { None };
                out.push(done.ok_or_else(|| err("swap i j".into()))?);
            }
            "if" => {
                let c = expr_of(&t[1..]).map_err(err)?;
                let (yes, term) = block(lines, i)?;
                let no = if term.as_deref() == Some("else") {
                    let (no, term) = block(lines, i)?;
                    if term.as_deref() != Some("end") {
                        return Err(err("if without end".into()));
                    }
                    no
                } else if term.as_deref() == Some("end") {
                    Vec::new()
                } else {
                    return Err(err("if without end".into()));
                };
                out.push(St::If(c, yes, no));
            }
            "while" => {
                let c = expr_of(&t[1..]).map_err(err)?;
                let (body, term) = block(lines, i)?;
                if term.as_deref() != Some("end") {
                    return Err(err("while without end".into()));
                }
                out.push(St::While(c, body));
            }
            "for" => {
                let Some(Tok::Id(v)) = t.get(1).map(|s| &s.tok) else { return Err(err("for i = s to e".into())) };
                let to = t
                    .iter()
                    .position(|x| x.tok == Tok::Id("to".into()) || x.tok == Tok::Id("downto".into()))
                    .ok_or_else(|| err("for needs to/downto".into()))?;
                let down = t[to].tok == Tok::Id("downto".into());
                let s = expr_of(&t[3..to]).map_err(err)?;
                let e = expr_of(&t[to + 1..]).map_err(err)?;
                let (body, term) = block(lines, i)?;
                if term.as_deref() != Some("end") {
                    return Err(err("for without end".into()));
                }
                out.push(St::For(v.clone(), s, e, down, body));
            }
            "break" => out.push(St::Break),
            "mark" => {
                let v = exprs(&t[1..]).map_err(err)?;
                out.push(St::Mark(v));
            }
            "step" => out.push(St::Step(match t.get(1).map(|s| &s.tok) {
                Some(Tok::Str(s)) => s.clone(),
                _ => String::new(),
            })),
            "return" => out.push(St::Return(expr_of(&t[1..]).map_err(err)?)),
            _ => {
                // x = e  or  a[e] = e
                if let Some(eq) = t.iter().position(|x| x.tok == Tok::Op("=".into())) {
                    if eq == 1 {
                        out.push(St::Let(head.to_string(), expr_of(&t[2..]).map_err(err)?));
                    } else if t.get(1).map(|s| &s.tok) == Some(&Tok::Op("[".into())) && t.get(eq - 1).map(|s| &s.tok) == Some(&Tok::Op("]".into())) {
                        out.push(St::SetIdx(head.to_string(), expr_of(&t[2..eq - 1]).map_err(err)?, expr_of(&t[eq + 1..]).map_err(err)?));
                    } else {
                        return Err(err("cannot read this assignment".into()));
                    }
                } else {
                    return Err(err(format!("unknown statement '{head}'")));
                }
            }
        }
    }
    Ok((out, None))
}

pub fn parse(src: &str) -> Result<(), String> {
    prog(src).map(|_| ())
}

fn prog(src: &str) -> Result<Vec<St>, String> {
    let mut lines = Vec::new();
    for (k, l) in src.lines().enumerate() {
        let t = lex(l).map_err(|e| format!("line {}: {e}", k + 1))?;
        if !t.is_empty() {
            lines.push((k + 1, t));
        }
    }
    let mut i = 0;
    let (b, term) = block(&lines, &mut i)?;
    if let Some(t) = term {
        return Err(format!("unexpected {t}"));
    }
    Ok(b)
}

struct M<'a> {
    vars: Vec<(String, f64)>,
    arrs: Vec<(String, Vec<f64>)>,
    t: &'a mut Tracer,
    marks: Vec<usize>,
    ret: Option<f64>,
    brk: bool,
}

impl M<'_> {
    fn var(&self, k: &str) -> Result<f64, String> {
        if k == "n" {
            return Ok(self.arrs[0].1.len() as f64);
        }
        self.vars.iter().rev().find(|v| v.0 == k).map(|v| v.1).ok_or_else(|| format!("unknown variable {k}"))
    }
    fn setv(&mut self, k: &str, x: f64) {
        if let Some(v) = self.vars.iter_mut().find(|v| v.0 == k) {
            v.1 = x;
        } else {
            self.vars.push((k.into(), x));
        }
    }
    fn arr(&mut self, k: &str) -> Result<&mut Vec<f64>, String> {
        self.arrs.iter_mut().find(|v| v.0 == k).map(|v| &mut v.1).ok_or_else(|| format!("unknown array {k}"))
    }
    fn index(&mut self, k: &str, e: &Ex) -> Result<usize, String> {
        let i = self.ev(e)?;
        let len = self.arr(k)?.len();
        if i < 0.0 || i as usize >= len || i.fract() != 0.0 {
            return Err(format!("{k}[{i}] is outside 0..{len}"));
        }
        Ok(i as usize)
    }
    fn reads(e: &Ex) -> bool {
        match e {
            Ex::Idx(..) => true,
            Ex::Bin(_, a, b) => Self::reads(a) || Self::reads(b),
            Ex::Not(a) | Ex::Neg(a) => Self::reads(a),
            Ex::Call(_, v) => v.iter().any(Self::reads),
            _ => false,
        }
    }
    fn ev(&mut self, e: &Ex) -> Result<f64, String> {
        Ok(match e {
            Ex::Num(x) => *x,
            Ex::Var(v) => match v.as_str() {
                "true" => 1.0,
                "false" => 0.0,
                _ => self.var(v)?,
            },
            Ex::Idx(a, i) => {
                let k = self.index(a, i)?;
                self.t.read();
                self.arr(a)?[k]
            }
            Ex::Neg(a) => -self.ev(a)?,
            Ex::Not(a) => (self.ev(a)? == 0.0) as i32 as f64,
            Ex::Call(f, args) => {
                if f == "len" || f == "new" {
                    if let Some(Ex::Var(a)) = args.first() {
                        if f == "len" {
                            return Ok(self.arr(a)?.len() as f64);
                        }
                    }
                }
                let v: Vec<f64> = args.iter().map(|a| self.ev(a)).collect::<Result<_, _>>()?;
                match (f.as_str(), v.as_slice()) {
                    ("min", [x, y]) => x.min(*y),
                    ("max", [x, y]) => x.max(*y),
                    ("abs", [x]) => x.abs(),
                    ("floor", [x]) => x.floor(),
                    ("sqrt", [x]) => {
                        if *x < 0.0 {
                            return Err("sqrt of negative number".into());
                        }
                        x.sqrt()
                    }
                    _ => return Err(format!("unknown function {f}/{}", v.len())),
                }
            }
            Ex::Bin(o, a, b) => {
                if o == "and" {
                    return Ok((self.ev(a)? != 0.0 && self.ev(b)? != 0.0) as i32 as f64);
                }
                if o == "or" {
                    return Ok((self.ev(a)? != 0.0 || self.ev(b)? != 0.0) as i32 as f64);
                }
                let (x, y) = (self.ev(a)?, self.ev(b)?);
                let cmp = ["<", "<=", ">", ">=", "==", "!="].contains(&o.as_str());
                if cmp && (Self::reads(a) || Self::reads(b)) {
                    self.t.cmp();
                }
                match o.as_str() {
                    "+" => x + y,
                    "-" => x - y,
                    "*" => x * y,
                    "/" => {
                        if y == 0.0 {
                            return Err("division by zero".into());
                        }
                        x / y
                    }
                    "%" => {
                        if y == 0.0 {
                            return Err("modulo by zero".into());
                        }
                        x % y
                    }
                    "<" => (x < y) as i32 as f64,
                    "<=" => (x <= y) as i32 as f64,
                    ">" => (x > y) as i32 as f64,
                    ">=" => (x >= y) as i32 as f64,
                    "==" => (x == y) as i32 as f64,
                    _ => (x != y) as i32 as f64,
                }
            }
        })
    }
    fn snap(&mut self, note: String, sel: Vec<usize>) {
        let v = &self.arrs[0].1;
        let hi = std::mem::take(&mut self.marks);
        self.t.lazy(|| note, || Frame::Array { v: v.clone(), hi, sel, range: None });
    }
    fn exec(&mut self, b: &[St]) -> Result<(), String> {
        for s in b {
            if self.ret.is_some() || self.brk {
                return Ok(());
            }
            self.t.op(1);
            if self.t.over() {
                return Err("stopped: the operation budget ran out (an endless loop?)".into());
            }
            match s {
                St::Let(v, e) => {
                    if let Ex::Call(f, args) = e {
                        if f == "new" {
                            let n = self.ev(args.first().ok_or("new(size)")?)?.max(0.0) as usize;
                            const MAX_TOTAL_DSL_ELEMS: usize = 2_000_000;
                            let existing_other: usize = self.arrs.iter().filter(|a| a.0 != *v).map(|a| a.1.len()).sum();
                            if n > MAX_TOTAL_DSL_ELEMS || existing_other.saturating_add(n) > MAX_TOTAL_DSL_ELEMS {
                                return Err("array memory budget exceeded".into());
                            }
                            if let Some(a) = self.arrs.iter_mut().find(|a| a.0 == *v) {
                                a.1 = vec![0.0; n];
                            } else {
                                self.arrs.push((v.clone(), vec![0.0; n]));
                            }
                            continue;
                        }
                    }
                    let x = self.ev(e)?;
                    self.setv(v, x);
                }
                St::SetIdx(a, i, e) => {
                    let k = self.index(a, i)?;
                    let x = self.ev(e)?;
                    self.arr(a)?[k] = x;
                    self.t.write();
                    if a == "a" {
                        self.snap(format!("a[{k}] = {x}"), vec![k]);
                    }
                }
                St::Swap(i, j) => {
                    let (x, y) = (self.index("a", i)?, self.index("a", j)?);
                    self.arrs[0].1.swap(x, y);
                    self.t.swap();
                    self.snap(format!("swap {x} and {y}"), vec![x, y]);
                }
                St::If(c, y, n) => {
                    if self.ev(c)? != 0.0 {
                        self.exec(y)?;
                    } else {
                        self.exec(n)?;
                    }
                }
                St::While(c, body) => {
                    while self.ev(c)? != 0.0 {
                        self.exec(body)?;
                        if self.brk {
                            self.brk = false;
                            break;
                        }
                        if self.ret.is_some() {
                            break;
                        }
                        self.t.op(1);
                        if self.t.over() {
                            return Err("stopped: the operation budget ran out (an endless loop?)".into());
                        }
                    }
                }
                St::For(v, s, e, down, body) => {
                    let (s, e) = (self.ev(s)?, self.ev(e)?);
                    if !s.is_finite() || !e.is_finite() {
                        return Err("for-loop bounds must be finite".into());
                    }
                    let max_iters = self.t.budget.min(10_000_000);
                    let mut iters = 0u64;
                    let mut x = s;
                    while if *down { x >= e } else { x < e } {
                        iters += 1;
                        if iters > max_iters {
                            return Err("stopped: for-loop exceeded iteration limit".into());
                        }
                        self.setv(v, x);
                        self.exec(body)?;
                        if self.brk {
                            self.brk = false;
                            break;
                        }
                        if self.ret.is_some() {
                            break;
                        }
                        let next = self.var(v)? + if *down { -1.0 } else { 1.0 };
                        if !next.is_finite() || next == x {
                            return Err("stopped: for-loop counter lost floating-point precision".into());
                        }
                        x = next;
                        self.t.op(1);
                        if self.t.over() {
                            return Err("stopped: the operation budget ran out".into());
                        }
                    }
                }
                St::Break => self.brk = true,
                St::Mark(v) => {
                    let mut m = Vec::new();
                    for e in v {
                        m.push(self.ev(e)?.max(0.0) as usize);
                    }
                    self.marks = m;
                }
                St::Step(note) => {
                    let n = note.clone();
                    self.snap(n, Vec::new());
                }
                St::Return(e) => self.ret = Some(self.ev(e)?),
            }
        }
        Ok(())
    }
}

pub fn run(src: &str, i: &Input, t: &mut Tracer) -> Res {
    let p = prog(src)?;
    t.step("input", Frame::arr(&i.nums, &[], &[]));
    let mut m = M { vars: vec![("target".into(), i.target), ("k".into(), i.k as f64)], arrs: vec![("a".into(), i.nums.clone())], t, marks: Vec::new(), ret: None, brk: false };
    for (k, v) in &i.params {
        m.vars.push((k.clone(), *v));
    }
    m.exec(&p)?;
    let a = m.arrs[0].1.clone();
    m.t.step("done", Frame::arr(&a, &[], &[]));
    let mut o = obj! { "array" => super::nums_json(&a) };
    if let Some(r) = m.ret {
        o.insert("result", r);
    } else if a.windows(2).all(|w| w[0] <= w[1]) {
        // Emit "sorted" only when no scalar result was returned and the array is actually sorted.
        o.insert("sorted", super::nums_json(&a));
    }
    Ok(o)
}

fn list(j: &Json, k: &str) -> Vec<String> {
    match j.get(k) {
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// Entries from a JSON file: `{"algorithms": [ … ]}` or a single entry object. Each needs `id`,
/// `name`; `dsl` makes it runnable (otherwise it is listed as not implemented).
pub fn entries_from_json(text: &str, source: &str) -> Result<Vec<Entry>, String> {
    let j = Json::parse(text).map_err(|e| e.to_string())?;
    let items: Vec<Json> = match j.get("algorithms").and_then(Json::as_array) {
        Some(a) => a.to_vec(),
        None => vec![j],
    };
    let mut out = Vec::new();
    for x in items {
        let s = |k: &str| x.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let id = s("id");
        if id.is_empty() || s("name").is_empty() {
            return Err("every algorithm needs an id and a name".into());
        }
        let about = list(&x, "about");
        let imp = match x.get("dsl").and_then(Json::as_str) {
            Some(p) => {
                parse(p).map_err(|e| format!("{id}: {e}"))?;
                Imp::Dsl(p.to_string())
            }
            None => Imp::Stub,
        };
        let mut family = s("family");
        if !super::FAMILIES.contains(&family.as_str()) {
            family = "user".into();
        }
        let time = if s("time").is_empty() { "n".to_string() } else { s("time") };
        out.push(Entry {
            id: id.clone(),
            name: s("name"),
            aliases: list(&x, "aliases"),
            family,
            problem: if s("problem").is_empty() { "user".into() } else { s("problem") },
            about: [about.first().cloned().unwrap_or_else(|| s("name")), about.get(1).cloned().unwrap_or_default(), about.get(2).cloned().unwrap_or_default()],
            time,
            worst: s("worst"),
            space: if s("space").is_empty() { "?".into() } else { s("space") },
            params: x
                .get("params")
                .and_then(Json::as_array)
                .map(|a| a.iter().map(|p| super::Param { name: p.get("name").and_then(Json::as_str).unwrap_or("p").into(), default: p.get("default").and_then(Json::as_f64).unwrap_or(0.0), min: p.get("min").and_then(Json::as_f64).unwrap_or(0.0), max: p.get("max").and_then(Json::as_f64).unwrap_or(100.0), about: p.get("about").and_then(Json::as_str).unwrap_or("").into() }).collect())
                .unwrap_or_default(),
            shape: Shape::parse(&s("input")).unwrap_or(Shape::Nums),
            kind: Kind::parse(&s("kind")).unwrap_or(Kind::Array),
            refs: list(&x, "refs"),
            related: Vec::new(),
            eq: s("equation"),
            imp,
            source: source.into(),
            example: x.get("example").map(|e| (e.get("input").cloned().unwrap_or(Json::Null), e.get("output").cloned().unwrap_or(Json::Null))),
        });
    }
    Ok(out)
}

/// Runs an entry's example and compares the result (`result`, or the array for a list).
pub fn check_example(x: &Entry) -> Result<(), String> {
    let Some((inp, want)) = &x.example else { return Ok(()) };
    let r = super::run(x, &Input::from_json(inp), 0);
    let got = r.out?;
    let ok = match want {
        Json::Array(_) => got.get("array") == Some(want) || got.get("sorted") == Some(want) || {
            let a = |j: &Json| j.as_array().map(|v| v.iter().filter_map(Json::as_f64).collect::<Vec<_>>());
            got.get("array").and_then(a) == a(want)
        },
        w => got.get("result").and_then(Json::as_f64) == w.as_f64(),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{}: expected {}, got {}", x.id, want.to_compact(), got.to_compact()))
    }
}

/// Step-language samples shipped with the app (the same path user entries take).
pub const SAMPLES: &str = r#"{"algorithms": [
 {"id": "dsl-bubble-sort", "name": "Bubble sort (step language)", "family": "sorting", "problem": "sort", "input": "numbers", "kind": "array", "time": "n^2", "space": "1",
  "about": ["Bubble sort written in the step language, as a user would add it.", "Shows that an algorithm can be added as data: this program is read when the app starts."],
  "dsl": "for i = 0 to n - 1\n  for j = 0 to n - 1 - i\n    mark j j+1\n    if a[j+1] < a[j]\n      swap j j+1\n    end\n  end\nend",
  "example": {"input": {"nums": [5, 1, 4, 2, 8]}, "output": [1, 2, 4, 5, 8]}},
 {"id": "dsl-insertion-sort", "name": "Insertion sort (step language)", "family": "sorting", "problem": "sort", "input": "numbers", "kind": "array", "time": "n^2", "space": "1",
  "about": ["Insertion sort in the step language."],
  "dsl": "for i = 1 to n\n  let j = i\n  while j > 0 and a[j] < a[j-1]\n    swap j j-1\n    j = j - 1\n  end\nend",
  "example": {"input": {"nums": [3, 2, 1, 0]}, "output": [0, 1, 2, 3]}},
 {"id": "dsl-linear-max", "name": "Maximum (step language)", "family": "searching", "problem": "maximum", "input": "numbers", "kind": "array", "time": "n", "space": "1",
  "about": ["The largest number, found by looking at each one."],
  "dsl": "let m = a[0]\nfor i = 1 to n\n  mark i\n  if a[i] > m\n    m = a[i]\n    step \"new maximum\"\n  end\nend\nreturn m",
  "example": {"input": {"nums": [3, 9, 2, 7]}, "output": 9}},
 {"id": "dsl-counting-sort", "name": "Counting sort (step language)", "family": "sorting", "problem": "sort", "input": "numbers", "kind": "array", "time": "n + k", "space": "k",
  "about": ["Counting sort with a second array, for whole numbers 0..999."],
  "dsl": "let m = 0\nfor i = 0 to n\n  m = max(m, a[i])\nend\nc = new(m + 1)\nfor i = 0 to n\n  c[a[i]] = c[a[i]] + 1\nend\nlet p = 0\nfor v = 0 to m + 1\n  while c[v] > 0\n    a[p] = v\n    p = p + 1\n    c[v] = c[v] - 1\n  end\nend",
  "example": {"input": {"nums": [3, 0, 2, 3, 1]}, "output": [0, 1, 2, 3, 3]}},
 {"id": "dsl-binary-search", "name": "Binary search (step language)", "family": "searching", "problem": "search sorted", "input": "numbers", "kind": "array", "time": "log n", "space": "1",
  "about": ["Binary search for target in a sorted list; returns the index or -1."],
  "dsl": "let lo = 0\nlet hi = n\nwhile lo < hi\n  let m = floor((lo + hi) / 2)\n  mark m\n  step \"look\"\n  if a[m] < target\n    lo = m + 1\n  else\n    hi = m\n  end\nend\nif lo < n\n  if a[lo] == target\n    return lo\n  end\nend\nreturn -1",
  "example": {"input": {"nums": [1, 3, 5, 7, 9], "target": 7}, "output": 3}}
]}"#;

pub fn samples() -> Vec<Entry> {
    entries_from_json(SAMPLES, "built-in (step language)").unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_pass_their_examples() {
        let s = samples();
        assert_eq!(s.len(), 5);
        for x in &s {
            check_example(x).unwrap();
        }
    }

    #[test]
    fn errors_are_reported() {
        assert!(parse("if 1\nlet x = 2").is_err());
        assert!(parse("frobnicate").is_err());
        let mut t = Tracer::new(10);
        t.budget = 10_000;
        assert!(run("while 1\n let x = 1\nend", &Input::default(), &mut t).is_err());
        let mut t = Tracer::new(10);
        assert!(run("a[5] = 1", &Input::nums(&[1.0]), &mut t).is_err());
        // Zero-division guards on / and %.
        let mut t = Tracer::new(10);
        assert!(run("return 1 / 0", &Input::nums(&[1.0]), &mut t).is_err());
        let mut t = Tracer::new(10);
        assert!(run("return 5 % 0", &Input::nums(&[1.0]), &mut t).is_err());
        // Float precision loss in for-loop terminates cleanly with Err.
        let mut t = Tracer::new(10);
        assert!(run("for i = 100000000000000000 to 100000000000000010\n  let x = i\nend", &Input::nums(&[1.0]), &mut t).is_err());
        // Argument delimiter parsing: `mark a -1` and `swap a (b)`.
        assert!(parse("let x = 0\nmark x -1\nstep \"m\"").is_ok());
        let mut t = Tracer::new(10);
        let out = run("let x = 0\nlet y = 1\nswap x (y)", &Input::nums(&[10.0, 20.0]), &mut t).unwrap();
        assert_eq!(out.get("array").and_then(Json::as_array).unwrap()[0].as_f64(), Some(20.0));
        // Unsorted array with scalar return must NOT emit "sorted".
        let mut t = Tracer::new(10);
        let out = run("return a[0]", &Input::nums(&[9.0, 1.0, 5.0]), &mut t).unwrap();
        assert!(out.get("sorted").is_none());
    }
}
