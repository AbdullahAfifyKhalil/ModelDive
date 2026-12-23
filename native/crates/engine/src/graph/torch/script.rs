//! TorchScript archives (`torch.jit.save`): the forward code recorded in the file, run here.
//!
//! The archive keeps each class's code in the restricted Python that TorchScript prints
//! (`code/__torch__/…py`). This reads that code — classes, their constants and methods, plain
//! functions — and interprets `forward()` symbolically: tensors are names in a graph being built,
//! everything else (ints, lists, flags, strings, submodules) is a value. Branches must be decidable
//! from constants (training is off; checks whose answer needs a shape are taken as passing), and
//! tensor operations map onto the graph's operators. Anything outside that subset is refused with
//! the line it stopped at, rather than guessed.

use std::collections::HashMap;

use super::{finish, Builder, Guess, How, TorchInfo};
use crate::graph::{Network, Port, Tensor};
use modeldive_core::{bail, obj, Error, Json, Result, Source};

// ---------------------------------------------------------------------------------------------
// Syntax

#[derive(Debug, Clone)]
enum Expr {
    Name(String),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Attr(Box<Expr>, String),
    Call(Box<Expr>, Vec<Expr>, Vec<(String, Expr)>),
    Index(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Neg(Box<Expr>),
}

#[derive(Debug, Clone)]
enum Stmt {
    Assign(Vec<String>, Expr),
    Expr(Expr),
    Return(Option<Expr>),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    For(String, Expr, Vec<Stmt>),
    Pass,
}

#[derive(Debug, Clone)]
struct Func {
    params: Vec<(String, Option<Expr>)>,
    body: Vec<Stmt>,
}

#[derive(Debug, Default)]
struct Class {
    consts: HashMap<String, Expr>,
    methods: HashMap<String, Func>,
}

#[derive(Default)]
struct Code {
    classes: HashMap<String, Class>,
    funcs: HashMap<String, Func>,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Id(String),
    Int(i64),
    Float(f64),
    Str(String),
    P(char),
}

fn tokens(s: &str) -> Result<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_alphabetic() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Id(c[st..i].iter().collect()));
        } else if ch.is_ascii_digit() {
            let st = i;
            let mut float = false;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || c[i] == 'e' || c[i] == 'E' || ((c[i] == '-' || c[i] == '+') && (c[i - 1] == 'e' || c[i - 1] == 'E'))) {
                float |= !c[i].is_ascii_digit();
                i += 1;
            }
            let t: String = c[st..i].iter().collect();
            out.push(if float { Tok::Float(t.parse().map_err(|_| Error::new(format!("bad number {t}")))?) } else { Tok::Int(t.parse().map_err(|_| Error::new(format!("bad number {t}")))?) });
        } else if ch == '"' || ch == '\'' {
            let mut t = String::new();
            i += 1;
            while i < c.len() && c[i] != ch {
                if c[i] == '\\' && i + 1 < c.len() {
                    i += 1;
                    t.push(match c[i] {
                        'n' => '\n',
                        't' => '\t',
                        o => o,
                    });
                } else {
                    t.push(c[i]);
                }
                i += 1;
            }
            i += 1;
            out.push(Tok::Str(t));
        } else {
            out.push(Tok::P(ch));
            i += 1;
        }
    }
    Ok(out)
}

/// Brackets and prefix operators inside each other, and blocks inside each other. The code is
/// written by PyTorch, which keeps intermediate values in variables.
const MAX_NESTED: usize = 100;
/// Height of one expression, counting chains such as `a.b.c(d).e`.
const MAX_HEIGHT: usize = 300;
/// Statements and expressions being run inside each other.
const MAX_RUNNING: usize = 400;
/// Statements, expressions and list items in one run of forward().
const MAX_STEPS: usize = 20_000_000;

struct Parser {
    t: Vec<Tok>,
    i: usize,
    nested: usize,
    /// Height of the expression read last.
    height: usize,
}

impl Parser {
    /// The expression read last joins one of height `other` under a new node.
    fn join(&mut self, other: usize) -> Result<()> {
        self.height = self.height.max(other) + 1;
        if self.height > MAX_HEIGHT {
            bail!("the scripted code has an expression that is too long");
        }
        Ok(())
    }
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn eat(&mut self, ch: char) -> bool {
        if self.peek() == Some(&Tok::P(ch)) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, ch: char) -> Result<()> {
        if self.eat(ch) {
            Ok(())
        } else {
            bail!("expected '{ch}' at {:?}", self.peek())
        }
    }
    fn expr(&mut self) -> Result<Expr> {
        self.nested += 1;
        if self.nested > MAX_NESTED {
            bail!("the scripted code nests its expressions too deeply");
        }
        let e = self.chain();
        self.nested -= 1;
        e
    }
    fn chain(&mut self) -> Result<Expr> {
        if self.peek() == Some(&Tok::Id("not".into())) {
            self.i += 1;
            let e = self.expr()?;
            self.join(0)?;
            return Ok(Expr::Not(Box::new(e)));
        }
        if self.eat('-') {
            let e = self.expr()?;
            self.join(0)?;
            return Ok(Expr::Neg(Box::new(e)));
        }
        let mut e = self.primary()?;
        loop {
            if self.eat('.') {
                match self.peek().cloned() {
                    Some(Tok::Id(n)) => {
                        self.i += 1;
                        self.join(0)?;
                        e = Expr::Attr(Box::new(e), n);
                    }
                    other => bail!("expected a name after '.', got {other:?}"),
                }
            } else if self.eat('(') {
                let h = self.height;
                let (args, kw) = self.args(')')?;
                self.join(h)?;
                e = Expr::Call(Box::new(e), args, kw);
            } else if self.eat('[') {
                let h = self.height;
                let ix = self.expr()?;
                self.join(h)?;
                self.expect(']')?;
                e = Expr::Index(Box::new(e), Box::new(ix));
            } else {
                return Ok(e);
            }
        }
    }
    fn args(&mut self, close: char) -> Result<(Vec<Expr>, Vec<(String, Expr)>)> {
        let (mut args, mut kw) = (Vec::new(), Vec::new());
        // The tallest argument counts for the whole list.
        let mut tallest = 0;
        loop {
            if self.eat(close) {
                self.height = tallest;
                return Ok((args, kw));
            }
            if let (Some(Tok::Id(n)), Some(Tok::P('='))) = (self.t.get(self.i).cloned(), self.t.get(self.i + 1).cloned()) {
                if self.t.get(self.i + 2) != Some(&Tok::P('=')) {
                    self.i += 2;
                    kw.push((n, self.expr()?));
                    tallest = tallest.max(self.height);
                    self.eat(',');
                    continue;
                }
            }
            args.push(self.expr()?);
            tallest = tallest.max(self.height);
            if !self.eat(',') {
                self.expect(close)?;
                self.height = tallest;
                return Ok((args, kw));
            }
        }
    }
    fn primary(&mut self) -> Result<Expr> {
        let Some(t) = self.peek().cloned() else { bail!("unexpected end of line") };
        self.i += 1;
        self.height = 1;
        Ok(match t {
            Tok::Id(n) => Expr::Name(n),
            Tok::Int(v) => Expr::Int(v),
            Tok::Float(v) => Expr::Float(v),
            Tok::Str(s) => Expr::Str(s),
            Tok::P('(') => {
                let (items, _) = self.args(')')?;
                if items.len() == 1 && !matches!(self.t.get(self.i - 2), Some(Tok::P(','))) {
                    items.into_iter().next().unwrap()
                } else {
                    self.join(0)?;
                    Expr::Tuple(items)
                }
            }
            Tok::P('[') => {
                let items = self.args(']')?.0;
                self.join(0)?;
                Expr::List(items)
            }
            other => bail!("unexpected {other:?}"),
        })
    }
}

fn parse_expr(s: &str) -> Result<Expr> {
    let mut p = Parser { t: tokens(s)?, i: 0, nested: 0, height: 0 };
    let e = p.expr()?;
    if p.i != p.t.len() {
        bail!("could not read `{s}`");
    }
    Ok(e)
}

/// Split at commas outside brackets and strings.
fn split_top(s: &str, sep: char) -> Vec<String> {
    let (mut depth, mut quote, mut cur, mut out) = (0i32, None::<char>, String::new(), Vec::new());
    for ch in s.chars() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                c if c == sep && depth == 0 => {
                    out.push(std::mem::take(&mut cur));
                    continue;
                }
                _ => {}
            },
        }
        cur.push(ch);
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// The position of an assignment '=' at the top level (not ==, <=, >=, !=).
fn assign_at(s: &str) -> Option<usize> {
    let b: Vec<char> = s.chars().collect();
    let (mut depth, mut quote) = (0i32, None::<char>);
    let mut byte = 0;
    for (i, &ch) in b.iter().enumerate() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                }
            }
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '(' | '[' => depth += 1,
                ')' | ']' => depth -= 1,
                '=' if depth == 0 && b.get(i + 1) != Some(&'=') && !matches!(b.get(i.wrapping_sub(1)), Some('=') | Some('<') | Some('>') | Some('!')) => return Some(byte),
                _ => {}
            },
        }
        byte += ch.len_utf8();
    }
    None
}

/// Logical lines (brackets joined) with their indentation.
fn logical_lines(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut pending: Option<(usize, String)> = None;
    let mut depth = 0i32;
    for raw in text.lines() {
        if raw.trim().is_empty() || raw.trim_start().starts_with('#') {
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        for ch in raw.chars() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
        }
        match &mut pending {
            Some((_, s)) => {
                s.push(' ');
                s.push_str(raw.trim());
            }
            None => pending = Some((indent, raw.trim().to_string())),
        }
        if depth <= 0 {
            depth = 0;
            out.push(pending.take().unwrap());
        }
    }
    if let Some(p) = pending {
        out.push(p);
    }
    out
}

fn block(lines: &[(usize, String)], at: &mut usize, indent: usize, nested: usize) -> Result<Vec<Stmt>> {
    if nested > MAX_NESTED {
        bail!("the scripted code nests its blocks too deeply");
    }
    let mut out = Vec::new();
    while *at < lines.len() && lines[*at].0 >= indent {
        let (ind, line) = &lines[*at];
        if *ind > indent {
            bail!("unexpected indentation at `{line}`");
        }
        *at += 1;
        let inner = |at: &mut usize, further: usize| -> Result<Vec<Stmt>> {
            let next = lines.get(*at).map_or(indent + 1, |l| l.0);
            if next <= indent {
                return Ok(Vec::new());
            }
            block(lines, at, next, nested + further)
        };
        if line == "pass" {
            out.push(Stmt::Pass);
        } else if line == "return" {
            out.push(Stmt::Return(None));
        } else if let Some(r) = line.strip_prefix("return ") {
            out.push(Stmt::Return(Some(parse_expr(r)?)));
        } else if let Some(c) = line.strip_prefix("if ").and_then(|c| c.strip_suffix(':')) {
            // The chain's branches in order; "elif" is an if inside the else of the one before.
            let mut branches = vec![(parse_expr(c)?, inner(at, 1)?)];
            let mut other = Vec::new();
            while *at < lines.len() && lines[*at].0 == indent {
                let next = &lines[*at].1;
                if let Some(c) = next.strip_prefix("elif ").and_then(|c| c.strip_suffix(':')) {
                    if nested + branches.len() >= MAX_NESTED {
                        bail!("the scripted code has too many elif branches");
                    }
                    *at += 1;
                    branches.push((parse_expr(c)?, inner(at, branches.len() + 1)?));
                    continue;
                }
                if next == "else:" {
                    *at += 1;
                    other = inner(at, branches.len())?;
                }
                break;
            }
            while let Some((cond, then)) = branches.pop() {
                other = vec![Stmt::If(cond, then, other)];
            }
            out.append(&mut other);
        } else if let Some(f) = line.strip_prefix("for ").and_then(|c| c.strip_suffix(':')) {
            let (var, it) = f.split_once(" in ").ok_or_else(|| Error::new(format!("cannot read `{line}`")))?;
            let body = inner(at, 1)?;
            out.push(Stmt::For(var.trim().to_string(), parse_expr(it)?, body));
        } else if let Some(eq) = assign_at(line) {
            let lhs = &line[..eq];
            let names: Vec<String> = split_top(lhs, ',').iter().map(|n| n.split(':').next().unwrap_or("").trim().to_string()).filter(|n| !n.is_empty()).collect();
            out.push(Stmt::Assign(names, parse_expr(line[eq + 1..].trim())?));
        } else {
            out.push(Stmt::Expr(parse_expr(line)?));
        }
    }
    Ok(out)
}

fn parse_def(header: &str) -> Result<(String, Vec<(String, Option<Expr>)>)> {
    let h = header.strip_prefix("def ").unwrap_or(header);
    let open = h.find('(').ok_or_else(|| Error::new(format!("cannot read `{header}`")))?;
    let name = h[..open].trim().to_string();
    let close = h.rfind(')').filter(|&c| c > open).ok_or_else(|| Error::new(format!("cannot read `{header}`")))?;
    let mut params = Vec::new();
    for p in split_top(&h[open + 1..close], ',') {
        let (decl, default) = match assign_at(&p) {
            Some(eq) => (p[..eq].to_string(), Some(parse_expr(p[eq + 1..].trim())?)),
            None => (p.clone(), None),
        };
        let pname = decl.split(':').next().unwrap_or("").trim().to_string();
        if !pname.is_empty() {
            params.push((pname, default));
        }
    }
    Ok((name, params))
}

fn read_code(files: &Json) -> Result<Code> {
    let mut code = Code::default();
    for (file, text) in files.as_object().into_iter().flatten() {
        let Some(text) = text.as_str() else { continue };
        let module = file.trim_end_matches(".py").replace('/', ".");
        let lines = logical_lines(text);
        let mut at = 0;
        while at < lines.len() {
            let (ind, line) = &lines[at];
            if *ind != 0 {
                at += 1;
                continue;
            }
            if let Some(c) = line.strip_prefix("class ") {
                let name = c.split(['(', ':']).next().unwrap_or("").trim().to_string();
                at += 1;
                let mut class = Class::default();
                let body_indent = lines.get(at).map_or(2, |l| l.0);
                while at < lines.len() && lines[at].0 >= body_indent && body_indent > 0 {
                    let (ind, l) = &lines[at];
                    if *ind > body_indent {
                        at += 1;
                        continue;
                    }
                    if l.starts_with("def ") {
                        let (fname, params) = parse_def(l.trim_end_matches(':'))?;
                        at += 1;
                        let ind2 = lines.get(at).map_or(body_indent + 2, |x| x.0);
                        let body = block(&lines, &mut at, ind2, 0)?;
                        class.methods.insert(fname, Func { params, body });
                        continue;
                    }
                    // `name : Final[int] = 8` — a constant of the class.
                    if let (Some(eq), Some(colon)) = (assign_at(l), l.find(" : ")) {
                        if colon < eq {
                            let k = l[..colon].trim().to_string();
                            if let Ok(e) = parse_expr(l[eq + 1..].trim()) {
                                class.consts.insert(k, e);
                            }
                        }
                    }
                    at += 1;
                }
                code.classes.insert(format!("{module}.{name}"), class);
            } else if line.starts_with("def ") {
                let (fname, params) = parse_def(line.trim_end_matches(':'))?;
                at += 1;
                let ind2 = lines.get(at).map_or(2, |x| x.0);
                let body = block(&lines, &mut at, ind2, 0)?;
                code.funcs.insert(format!("{module}.{fname}"), Func { params, body });
            } else {
                at += 1;
            }
        }
    }
    Ok(code)
}

// ---------------------------------------------------------------------------------------------
// Running forward()

#[derive(Debug, Clone)]
enum Val {
    /// A tensor: its value name in the graph, with its rank when known.
    T(String, Option<usize>),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    None,
    List(Vec<Val>),
    /// A submodule: its attribute path and class.
    Module(String, String),
    /// A dotted name (torch.conv2d, __torch__.torch.nn.functional.relu).
    Path(String),
    /// Something only a shape could answer (dim(), size()): comparisons with it are false.
    Unknown,
}

enum Flow {
    Next,
    Return(Val),
}

struct Run<'a, 'b> {
    code: &'a Code,
    tree: &'a Json,
    b: &'a mut Builder<'b>,
    tensors: std::collections::HashSet<String>,
    count: usize,
    input: String,
    /// The input's (rank, channels or features), from the first operation that reads it.
    port: Option<(usize, usize)>,
    depth: usize,
    ops: usize,
    running: usize,
    steps: usize,
}

/// How many values a value holds, and how deep they nest.
fn measure(v: &Val) -> (usize, usize) {
    match v {
        Val::List(l) => l.iter().map(measure).fold((1, 1), |a, b| (a.0.saturating_add(b.0), a.1.max(b.1 + 1))),
        Val::Str(s) => (1 + s.len() / 64, 0),
        _ => (1, 0),
    }
}

fn as_ints(v: &Val) -> Option<Vec<i64>> {
    match v {
        Val::Int(i) => Some(vec![*i]),
        Val::List(l) => l.iter().map(|x| if let Val::Int(i) = x { Some(*i) } else { None }).collect(),
        _ => None,
    }
}

fn num(v: &Val) -> Option<f64> {
    match v {
        Val::Int(i) => Some(*i as f64),
        Val::Float(f) => Some(*f),
        Val::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    }
}

fn truth(v: &Val) -> bool {
    match v {
        Val::Bool(b) => *b,
        Val::Int(i) => *i != 0,
        Val::Float(f) => *f != 0.0,
        Val::Str(s) => !s.is_empty(),
        Val::List(l) => !l.is_empty(),
        Val::None | Val::Unknown => false,
        _ => true,
    }
}

impl Run<'_, '_> {
    /// Count `n` units of work. Lists are copied by value, so a copy counts all of its items.
    fn work(&mut self, n: usize) -> Result<()> {
        self.steps = self.steps.checked_sub(n).ok_or_else(|| Error::new("the scripted forward() takes too many steps to follow"))?;
        Ok(())
    }

    fn fresh(&mut self, op: &str) -> String {
        self.count += 1;
        format!("{op}_{}", self.count)
    }

    fn node(&mut self, op: &str, inputs: &[&str], attrs: Json) -> String {
        let out = self.fresh(op);
        self.b.node(op, &out, inputs, &[&out], attrs);
        self.ops += 1;
        out
    }

    fn constant(&mut self, v: f32) -> String {
        let n = self.fresh("const");
        self.b.put(&n, Tensor::scalar(v))
    }

    /// The JSON of a module by attribute path.
    fn module_json(&self, path: &str) -> Option<&Json> {
        let mut j = self.tree;
        for part in path.split('.').filter(|p| !p.is_empty()) {
            j = j.get(part)?;
        }
        Some(j)
    }

    fn attr(&mut self, path: &str, class: &str, name: &str) -> Result<Val> {
        let full = if path.is_empty() { name.to_string() } else { format!("{path}.{name}") };
        if let Some(j) = self.module_json(path).and_then(|m| m.get(name)) {
            if let Some(c) = j.get("__class__").and_then(Json::as_str) {
                return Ok(Val::Module(full, c.to_string()));
            }
        }
        if self.tensors.contains(&full) {
            let n = self.b.keep(&full)?;
            let rank = self.b.read(&full).ok().map(|t| t.shape.len());
            return Ok(Val::T(n, rank));
        }
        if let Some(j) = self.module_json(path).and_then(|m| m.get(name)) {
            return Ok(json_val(j));
        }
        if let Some(e) = self.code.classes.get(class).and_then(|c| c.consts.get(name)).cloned() {
            return self.eval(&e, &mut HashMap::new());
        }
        // A declared but absent attribute (an Optional bias of None, a hook list).
        Ok(Val::None)
    }

    fn call_func(&mut self, f: &Func, args: Vec<Val>, kw: Vec<(String, Val)>, this: Option<Val>) -> Result<Val> {
        self.depth += 1;
        if self.depth > 64 {
            bail!("the scripted code calls itself too deeply");
        }
        let mut env: HashMap<String, Val> = HashMap::new();
        let mut args = args.into_iter();
        for (k, (p, default)) in f.params.iter().enumerate() {
            let v = if k == 0 && this.is_some() {
                this.clone().unwrap()
            } else if let Some(v) = args.next() {
                v
            } else if let Some((_, v)) = kw.iter().find(|(n, _)| n == p) {
                v.clone()
            } else if let Some(d) = default {
                self.eval(d, &mut HashMap::new())?
            } else {
                Val::None
            };
            env.insert(p.clone(), v);
        }
        let r = match self.exec(&f.body, &mut env)? {
            Flow::Return(v) => v,
            Flow::Next => Val::None,
        };
        self.depth -= 1;
        Ok(r)
    }

    fn exec(&mut self, body: &[Stmt], env: &mut HashMap<String, Val>) -> Result<Flow> {
        self.running += 1;
        if self.running > MAX_RUNNING {
            bail!("the scripted code nests too deeply");
        }
        let r = self.exec_all(body, env);
        self.running -= 1;
        r
    }

    fn exec_all(&mut self, body: &[Stmt], env: &mut HashMap<String, Val>) -> Result<Flow> {
        for s in body {
            self.work(1)?;
            match s {
                Stmt::Pass => {}
                Stmt::Expr(e) => {
                    self.eval(e, env)?;
                }
                Stmt::Return(e) => return Ok(Flow::Return(match e {
                    Some(e) => self.eval(e, env)?,
                    None => Val::None,
                })),
                Stmt::Assign(names, e) => {
                    let v = self.eval(e, env)?;
                    if names.len() == 1 {
                        env.insert(names[0].clone(), v);
                    } else {
                        let Val::List(items) = v else { bail!("cannot unpack into {names:?}") };
                        for (n, v) in names.iter().zip(items) {
                            env.insert(n.clone(), v);
                        }
                    }
                }
                Stmt::If(c, a, b) => {
                    let v = self.eval(c, env)?;
                    let take_a = match v {
                        Val::Unknown => match (raises(a), raises(b)) {
                            (false, true) => true,
                            (true, false) => false,
                            _ => bail!("a branch of the scripted forward() depends on a tensor's shape"),
                        },
                        v => truth(&v),
                    };
                    if let Flow::Return(v) = self.exec(if take_a { a } else { b }, env)? {
                        return Ok(Flow::Return(v));
                    }
                }
                Stmt::For(var, it, b) => {
                    let items = match self.eval(it, env)? {
                        Val::List(l) => l,
                        _ => bail!("a loop over something that is not a list or a constant range"),
                    };
                    for v in items {
                        env.insert(var.clone(), v);
                        if let Flow::Return(v) = self.exec(b, env)? {
                            return Ok(Flow::Return(v));
                        }
                    }
                }
            }
        }
        Ok(Flow::Next)
    }

    fn eval(&mut self, e: &Expr, env: &mut HashMap<String, Val>) -> Result<Val> {
        self.running += 1;
        if self.running > MAX_RUNNING {
            bail!("the scripted code nests too deeply");
        }
        self.work(1)?;
        let v = self.eval_inner(e, env)?;
        self.running -= 1;
        if let Val::List(_) = v {
            let (items, depth) = measure(&v);
            if depth > MAX_NESTED {
                bail!("the scripted code builds lists nested too deeply");
            }
            self.work(items)?;
        }
        Ok(v)
    }

    fn eval_inner(&mut self, e: &Expr, env: &mut HashMap<String, Val>) -> Result<Val> {
        Ok(match e {
            Expr::Int(i) => Val::Int(*i),
            Expr::Float(f) => Val::Float(*f),
            Expr::Str(s) => Val::Str(s.clone()),
            Expr::Name(n) => match n.as_str() {
                "True" => Val::Bool(true),
                "False" => Val::Bool(false),
                "None" => Val::None,
                _ => match env.get(n) {
                    Some(v) => v.clone(),
                    None => Val::Path(n.clone()),
                },
            },
            Expr::List(items) | Expr::Tuple(items) => Val::List(items.iter().map(|x| self.eval(x, env)).collect::<Result<_>>()?),
            Expr::Not(x) => match self.eval(x, env)? {
                Val::Unknown => Val::Unknown,
                v => Val::Bool(!truth(&v)),
            },
            Expr::Neg(x) => match self.eval(x, env)? {
                Val::Int(i) => Val::Int(i.saturating_neg()),
                Val::Float(f) => Val::Float(-f),
                _ => bail!("cannot negate that"),
            },
            Expr::Attr(o, name) => match self.eval(o, env)? {
                Val::Path(p) if p.len() > 10_000 => bail!("a name in the scripted code is too long"),
                Val::Path(p) => Val::Path(format!("{p}.{name}")),
                Val::Module(path, class) => self.attr(&path, &class, name)?,
                other => bail!("no attribute {name} on {other:?}"),
            },
            Expr::Index(o, ix) => {
                let (o, ix) = (self.eval(o, env)?, self.eval(ix, env)?);
                match (o, ix) {
                    (Val::List(l), Val::Int(i)) => {
                        let i = if i < 0 { (l.len() as i64).saturating_add(i) } else { i };
                        l.get(i as usize).cloned().unwrap_or(Val::Unknown)
                    }
                    _ => Val::Unknown,
                }
            }
            Expr::Call(callee, args, kw) => {
                // Method calls on modules: (conv).forward(x, ), (self)._conv_forward(…).
                if let Expr::Attr(o, m) = &**callee {
                    if let Val::Module(path, class) = self.eval(o, env)? {
                        let args: Vec<Val> = args.iter().map(|a| self.eval(a, env)).collect::<Result<_>>()?;
                        let kw: Vec<(String, Val)> = kw.iter().map(|(k, v)| Ok((k.clone(), self.eval(v, env)?))).collect::<Result<_>>()?;
                        let f = self.code.classes.get(&class).and_then(|c| c.methods.get(m)).cloned().ok_or_else(|| Error::new(format!("the code of {class}.{m} is not in the archive")))?;
                        return self.call_func(&f, args, kw, Some(Val::Module(path, class)));
                    }
                }
                let f = self.eval(callee, env)?;
                let args: Vec<Val> = args.iter().map(|a| self.eval(a, env)).collect::<Result<_>>()?;
                let kw: Vec<(String, Val)> = kw.iter().map(|(k, v)| Ok((k.clone(), self.eval(v, env)?))).collect::<Result<_>>()?;
                match f {
                    Val::Path(p) => {
                        if let Some(func) = self.code.funcs.get(&p).cloned() {
                            return self.call_func(&func, args, kw, None);
                        }
                        self.builtin(&p, args, kw)?
                    }
                    other => bail!("cannot call {other:?}"),
                }
            }
        })
    }

    fn tensor(&mut self, v: &Val) -> Result<String> {
        match v {
            Val::T(n, _) => Ok(n.clone()),
            Val::Int(_) | Val::Float(_) | Val::Bool(_) => Ok(self.constant(num(v).unwrap() as f32)),
            other => bail!("expected a tensor, got {other:?}"),
        }
    }

    fn rank(v: &Val) -> Option<usize> {
        if let Val::T(_, r) = v { *r } else { None }
    }

    /// The first operation on the network's input fixes its shape.
    fn note_input(&mut self, x: &Val, rank: usize, width: usize) {
        if let Val::T(n, _) = x {
            if *n == self.input && self.port.is_none() {
                self.port = Some((rank, width));
            }
        }
    }

    fn builtin(&mut self, p: &str, a: Vec<Val>, kw: Vec<(String, Val)>) -> Result<Val> {
        let arg = |i: usize, k: &str| -> Val { a.get(i).cloned().or_else(|| kw.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())).unwrap_or(Val::None) };
        let same = |v: &Val, r: Option<usize>| -> Val { if let Val::T(n, _) = v { Val::T(n.clone(), r) } else { v.clone() } };
        let name = p.strip_prefix("torch.").unwrap_or(p);
        let t = |s: &mut Self, op: &str, x: &Val, attrs: Json| -> Result<Val> {
            let n = s.tensor(x)?;
            let r = Self::rank(x);
            Ok(Val::T(s.node(op, &[&n], attrs), r))
        };
        Ok(match name {
            "annotate" | "unchecked_cast" => arg(1, ""),
            "uninitialized" => Val::None,
            "getattr" => match (arg(0, ""), arg(1, "")) {
                (Val::Module(path, class), Val::Str(n)) => self.attr(&path, &class, &n)?,
                _ => Val::Unknown,
            },
            "isinstance" | "dim" | "size" | "numel" => Val::Unknown,
            "range" => {
                let v: Vec<i64> = a.iter().filter_map(|x| num(x).map(|f| f as i64)).collect();
                let (lo, hi, st) = match v.as_slice() {
                    [h] => (0, *h, 1),
                    [l, h] => (*l, *h, 1),
                    [l, h, s] => (*l, *h, *s),
                    _ => return Ok(Val::Unknown),
                };
                if st == 0 || (hi as i128 - lo as i128) / st as i128 > 100_000 {
                    bail!("an unbounded loop");
                }
                Val::List((0i128..).map(|k| lo as i128 + k * st as i128).take_while(|&x| if st > 0 { x < hi as i128 } else { x > hi as i128 }).map(|x| Val::Int(x as i64)).collect())
            }
            "len" => match arg(0, "") {
                Val::List(l) => Val::Int(l.len() as i64),
                _ => Val::Unknown,
            },
            "int" => num(&arg(0, "")).map_or(Val::Unknown, |f| Val::Int(f as i64)),
            "float" => num(&arg(0, "")).map_or(Val::Unknown, Val::Float),
            "format" | "str" => Val::Str(String::new()),
            "warn" | "print" => Val::None,
            "ops.prim.RaiseException" => {
                let msg = if let Val::Str(s) = arg(0, "") { s } else { String::new() };
                bail!("the scripted forward() raises an error here{}", if msg.is_empty() { String::new() } else { format!(": {msg}") })
            }
            "__is__" => Val::Bool(matches!((arg(0, ""), arg(1, "")), (Val::None, Val::None))),
            "__isnot__" => Val::Bool(!matches!((arg(0, ""), arg(1, "")), (Val::None, Val::None))),
            "eq" | "ne" | "lt" | "le" | "gt" | "ge" if !matches!(arg(0, ""), Val::T(..)) && !matches!(arg(1, ""), Val::T(..)) => {
                let (x, y) = (arg(0, ""), arg(1, ""));
                let r = match (&x, &y) {
                    (Val::Str(s), Val::Str(u)) => match name {
                        "eq" => Some(s == u),
                        "ne" => Some(s != u),
                        _ => None,
                    },
                    _ => match (num(&x), num(&y)) {
                        (Some(x), Some(y)) => Some(match name {
                            "eq" => x == y,
                            "ne" => x != y,
                            "lt" => x < y,
                            "le" => x <= y,
                            "gt" => x > y,
                            _ => x >= y,
                        }),
                        _ => None,
                    },
                };
                // Shape checks we cannot answer stay unknown; `if` then takes the branch that
                // does not raise.
                r.map_or(Val::Unknown, Val::Bool)
            }
            "add" | "sub" | "mul" | "div" | "add_" | "mul_" | "true_divide" if !matches!(arg(0, ""), Val::T(..)) && !matches!(arg(1, ""), Val::T(..)) => {
                let (x, y) = (num(&arg(0, "")), num(&arg(1, "")));
                match (x, y, &arg(0, "")) {
                    (Some(x), Some(y), first) => {
                        let v = match name.trim_end_matches('_') {
                            "add" => x + y,
                            "sub" => x - y,
                            "mul" => x * y,
                            _ => x / y,
                        };
                        if matches!(first, Val::Int(_)) && matches!(arg(1, ""), Val::Int(_)) && !name.contains("div") { Val::Int(v as i64) } else { Val::Float(v) }
                    }
                    _ => Val::Unknown,
                }
            }
            "add" | "sub" | "mul" | "div" | "add_" | "mul_" | "true_divide" | "maximum" | "minimum" | "pow" => {
                let (x, y) = (arg(0, ""), arg(1, ""));
                if let Some(alpha) = num(&arg(2, "alpha")).filter(|&al| al != 1.0) {
                    let _ = alpha;
                    bail!("{name} with alpha is not supported");
                }
                let op = match name.trim_end_matches('_') {
                    "add" => "Add",
                    "sub" => "Sub",
                    "mul" => "Mul",
                    "maximum" => "Max",
                    "minimum" => "Min",
                    "pow" => "Pow",
                    _ => "Div",
                };
                let (xn, yn) = (self.tensor(&x)?, self.tensor(&y)?);
                let r = Self::rank(&x).max(Self::rank(&y));
                Val::T(self.node(op, &[&xn, &yn], Json::object()), r)
            }
            "neg" => t(self, "Neg", &arg(0, ""), Json::object())?,
            "relu" | "relu_" => t(self, "Relu", &arg(0, ""), Json::object())?,
            "sigmoid" | "sigmoid_" => t(self, "Sigmoid", &arg(0, ""), Json::object())?,
            "tanh" | "tanh_" => t(self, "Tanh", &arg(0, ""), Json::object())?,
            "exp" => t(self, "Exp", &arg(0, ""), Json::object())?,
            "sqrt" => t(self, "Sqrt", &arg(0, ""), Json::object())?,
            "silu" | "silu_" => t(self, "Swish", &arg(0, ""), Json::object())?,
            "hardswish" | "hardswish_" => t(self, "HardSwish", &arg(0, ""), Json::object())?,
            "hardsigmoid" | "hardsigmoid_" => t(self, "HardSigmoid", &arg(0, ""), obj! { "alpha" => 1.0 / 6.0, "beta" => 0.5 })?,
            "mish" => t(self, "Mish", &arg(0, ""), Json::object())?,
            "softplus" => t(self, "Softplus", &arg(0, ""), Json::object())?,
            "gelu" => {
                let approx = if let Val::Str(s) = arg(1, "approximate") { s } else { "none".into() };
                t(self, "Gelu", &arg(0, ""), obj! { "approximate" => approx.as_str() })?
            }
            "leaky_relu" | "leaky_relu_" => t(self, "LeakyRelu", &arg(0, ""), obj! { "alpha" => num(&arg(1, "negative_slope")).unwrap_or(0.01) })?,
            "elu" | "elu_" => t(self, "Elu", &arg(0, ""), obj! { "alpha" => num(&arg(1, "alpha")).unwrap_or(1.0) })?,
            "hardtanh" | "hardtanh_" | "clamp" | "clip" => {
                let x = arg(0, "");
                let xn = self.tensor(&x)?;
                let lo = num(&arg(1, "min")).map(|v| self.constant(v as f32)).unwrap_or_default();
                let hi = num(&arg(2, "max")).map(|v| self.constant(v as f32)).unwrap_or_default();
                Val::T(self.node("Clip", &[&xn, &lo, &hi], Json::object()), Self::rank(&x))
            }
            "softmax" | "log_softmax" => {
                let op = if name == "softmax" { "Softmax" } else { "LogSoftmax" };
                t(self, op, &arg(0, ""), obj! { "axis" => num(&arg(1, "dim")).unwrap_or(-1.0) as i64 })?
            }
            "dropout" | "dropout_" | "feature_dropout" | "alpha_dropout" | "contiguous" | "clone" | "detach" => arg(0, ""),
            "conv1d" | "conv2d" | "conv3d" | "_convolution" | "conv_transpose1d" | "conv_transpose2d" | "conv_transpose3d" => {
                let (x, w, bias) = (arg(0, "input"), arg(1, "weight"), arg(2, "bias"));
                let Val::T(wn, Some(wr)) = &w else { bail!("{name}: the weight is not a stored tensor") };
                let spatial = wr - 2;
                let wshape = self.b.read(wn).map(|t| t.shape).unwrap_or_default();
                let transposed = name.starts_with("conv_transpose") || (name == "_convolution" && truth(&arg(6, "transposed")));
                let groups = if name == "_convolution" { num(&arg(8, "groups")) } else if transposed { num(&arg(6, "groups")) } else { num(&arg(6, "groups")) }.unwrap_or(1.0) as i64;
                let fit = |v: Option<Vec<i64>>, d: i64| -> Vec<i64> {
                    match v {
                        Some(v) if v.len() == spatial => v,
                        Some(v) if v.len() == 1 => vec![v[0]; spatial],
                        _ => vec![d; spatial],
                    }
                };
                let stride = fit(as_ints(&arg(3, "stride")), 1);
                let pad_v = arg(4, "padding");
                let (dil, outpad) = if name == "_convolution" {
                    (fit(as_ints(&arg(5, "dilation")), 1), fit(as_ints(&arg(7, "output_padding")), 0))
                } else if transposed {
                    (fit(as_ints(&arg(7, "dilation")), 1), fit(as_ints(&arg(5, "output_padding")), 0))
                } else {
                    (fit(as_ints(&arg(5, "dilation")), 1), vec![0; spatial])
                };
                let kernel: Vec<i64> = wshape.iter().skip(2).map(|&v| v as i64).collect();
                let mut attrs = obj! { "kernel_shape" => kernel, "strides" => stride, "dilations" => dil, "group" => groups };
                match &pad_v {
                    Val::Str(s) if s == "same" => attrs.insert("auto_pad", "SAME_UPPER"),
                    Val::Str(_) => attrs.insert("auto_pad", "VALID"),
                    v => {
                        let p = fit(as_ints(v), 0);
                        attrs.insert("pads", p.iter().chain(p.iter()).copied().collect::<Vec<i64>>());
                    }
                }
                if transposed {
                    attrs.insert("output_padding", outpad);
                }
                let width = if transposed { wshape.first().copied().unwrap_or(1) } else { wshape.get(1).copied().unwrap_or(1) * groups as usize };
                self.note_input(&x, spatial + 2, width);
                let xn = self.tensor(&x)?;
                let bn = if let Val::T(n, _) = &bias { n.clone() } else { String::new() };
                let out = self.fresh(if transposed { "ConvTranspose" } else { "Conv" });
                self.b.node(if transposed { "ConvTranspose" } else { "Conv" }, &out, &[&xn, wn, &bn], &[&out], attrs);
                self.ops += 1;
                Val::T(out, Some(spatial + 2))
            }
            "batch_norm" | "instance_norm" => {
                if name == "batch_norm" && truth(&arg(5, "training")) {
                    bail!("batch_norm in training mode");
                }
                let x = arg(0, "input");
                let (w, b, m, v) = (arg(1, "weight"), arg(2, "bias"), arg(3, "running_mean"), arg(4, "running_var"));
                let eps = num(&arg(7, "eps")).unwrap_or(1e-5);
                let xn = self.tensor(&x)?;
                let names: Vec<String> = [w, b, m, v].iter().map(|t| if let Val::T(n, _) = t { n.clone() } else { String::new() }).collect();
                if names.iter().any(String::is_empty) {
                    bail!("{name} without running statistics or affine weights is not supported");
                }
                let r = Self::rank(&x);
                Val::T(self.node("BatchNormalization", &[&xn, &names[0], &names[1], &names[2], &names[3]], obj! { "epsilon" => eps }), r)
            }
            "layer_norm" => {
                let x = arg(0, "input");
                let dims = as_ints(&arg(1, "normalized_shape")).map_or(1, |v| v.len().max(1));
                let (w, b) = (arg(2, "weight"), arg(3, "bias"));
                let xn = self.tensor(&x)?;
                let wn = if let Val::T(n, _) = &w { n.clone() } else { String::new() };
                let bn = if let Val::T(n, _) = &b { n.clone() } else { String::new() };
                let eps = num(&arg(4, "eps")).unwrap_or(1e-5);
                Val::T(self.node("LayerNormalization", &[&xn, &wn, &bn], obj! { "axis" => -(dims as i64), "epsilon" => eps }), Self::rank(&x))
            }
            "linear" => {
                let (x, w, bias) = (arg(0, "input"), arg(1, "weight"), arg(2, "bias"));
                let Val::T(wn, _) = &w else { bail!("linear: the weight is not a stored tensor") };
                let wt = self.b.read(wn)?;
                let (o, f) = (wt.shape[0], wt.shape[1]);
                self.note_input(&x, 2, f);
                let mut tr = vec![0f32; o * f];
                for r in 0..o {
                    for c in 0..f {
                        tr[c * o + r] = wt.data[r * f + c];
                    }
                }
                let tn = self.fresh("weight_t");
                let tn = self.b.put(&tn, Tensor::new(vec![f, o], tr));
                let xn = self.tensor(&x)?;
                let mm = self.node("MatMul", &[&xn, &tn], Json::object());
                match &bias {
                    Val::T(bn, _) => Val::T(self.node("Add", &[&mm, bn], Json::object()), Self::rank(&x)),
                    _ => Val::T(mm, Self::rank(&x)),
                }
            }
            "matmul" | "mm" | "bmm" => {
                let (x, y) = (arg(0, ""), arg(1, ""));
                let (xn, yn) = (self.tensor(&x)?, self.tensor(&y)?);
                Val::T(self.node("MatMul", &[&xn, &yn], Json::object()), Self::rank(&x))
            }
            "cat" | "concat" => {
                let Val::List(items) = arg(0, "tensors") else { bail!("cat of something that is not a list") };
                let names: Vec<String> = items.iter().map(|t| self.tensor(t)).collect::<Result<_>>()?;
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let r = items.first().and_then(Self::rank);
                Val::T(self.node("Concat", &refs, obj! { "axis" => num(&arg(1, "dim")).unwrap_or(0.0) as i64 }), r)
            }
            "flatten" => {
                let x = arg(0, "input");
                let start = num(&arg(1, "start_dim")).unwrap_or(0.0) as i64;
                let end = num(&arg(2, "end_dim")).unwrap_or(-1.0) as i64;
                if end != -1 {
                    bail!("flatten with end_dim {end} is not supported");
                }
                same(&t(self, "Flatten", &x, obj! { "axis" => start })?, Some(start.max(0) as usize + 1))
            }
            "reshape" | "view" => {
                let x = arg(0, "");
                let Some(shape) = as_ints(&arg(1, "shape")) else { bail!("{name} to a shape computed at run time is not supported") };
                let xn = self.tensor(&x)?;
                let sn = self.fresh("shape");
                let sn = self.b.put(&sn, Tensor::new(vec![shape.len()], shape.iter().map(|&v| v as f32).collect()));
                Val::T(self.node("Reshape", &[&xn, &sn], Json::object()), Some(shape.len()))
            }
            "permute" => {
                let x = arg(0, "");
                let Some(perm) = as_ints(&arg(1, "dims")) else { bail!("permute needs constant dims") };
                let r = perm.len();
                same(&t(self, "Transpose", &x, obj! { "perm" => perm })?, Some(r))
            }
            "transpose" => {
                let x = arg(0, "");
                let Some(r) = Self::rank(&x) else { bail!("transpose of a tensor of unknown rank") };
                let ax = |v: f64| if v < 0.0 { (r as i64 + v as i64) as usize } else { v as usize };
                let (d0, d1) = (ax(num(&arg(1, "")).unwrap_or(0.0)), ax(num(&arg(2, "")).unwrap_or(1.0)));
                let mut perm: Vec<i64> = (0..r as i64).collect();
                perm.swap(d0, d1);
                t(self, "Transpose", &x, obj! { "perm" => perm })?
            }
            "unsqueeze" => {
                let x = arg(0, "");
                let d = num(&arg(1, "dim")).unwrap_or(0.0) as i64;
                same(&t(self, "Unsqueeze", &x, obj! { "axes" => vec![d] })?, Self::rank(&x).map(|r| r + 1))
            }
            "squeeze" => {
                let x = arg(0, "");
                match num(&arg(1, "dim")) {
                    Some(d) => same(&t(self, "Squeeze", &x, obj! { "axes" => vec![d as i64] })?, Self::rank(&x).map(|r| r - 1)),
                    None => same(&t(self, "Squeeze", &x, Json::object())?, None),
                }
            }
            "mean" | "sum" | "amax" => {
                let x = arg(0, "");
                let Some(dims) = as_ints(&arg(1, "dim")) else { bail!("{name} over all values is not supported") };
                let keep = truth(&arg(2, "keepdim"));
                let op = match name {
                    "mean" => "ReduceMean",
                    "sum" => "ReduceSum",
                    _ => "ReduceMax",
                };
                let r = Self::rank(&x).map(|r| if keep { r } else { r - dims.len() });
                same(&t(self, op, &x, obj! { "axes" => dims, "keepdims" => keep as i64 })?, r)
            }
            "max_pool1d" | "max_pool2d" | "max_pool3d" | "avg_pool1d" | "avg_pool2d" | "avg_pool3d" => {
                let n = name.chars().rev().nth(1).and_then(|c| c.to_digit(10)).unwrap_or(2) as usize;
                let x = arg(0, "input");
                let fit = |v: Option<Vec<i64>>, d: Vec<i64>| -> Vec<i64> {
                    match v {
                        Some(v) if v.len() == n => v,
                        Some(v) if v.len() == 1 => vec![v[0]; n],
                        _ => d,
                    }
                };
                let k = fit(as_ints(&arg(1, "kernel_size")), vec![1; n]);
                let s = fit(as_ints(&arg(2, "stride")), k.clone());
                let pd = fit(as_ints(&arg(3, "padding")), vec![0; n]);
                let mut attrs = obj! { "kernel_shape" => k, "strides" => s, "pads" => pd.iter().chain(pd.iter()).copied().collect::<Vec<i64>>() };
                if name.starts_with("max") {
                    attrs.insert("dilations", fit(as_ints(&arg(4, "dilation")), vec![1; n]));
                    attrs.insert("ceil_mode", truth(&arg(5, "ceil_mode")) as i64);
                    t(self, "MaxPool", &x, attrs)?
                } else {
                    attrs.insert("ceil_mode", truth(&arg(4, "ceil_mode")) as i64);
                    attrs.insert("count_include_pad", (!matches!(arg(5, "count_include_pad"), Val::Bool(false))) as i64);
                    t(self, "AveragePool", &x, attrs)?
                }
            }
            "adaptive_avg_pool1d" | "adaptive_avg_pool2d" | "adaptive_avg_pool3d" | "adaptive_max_pool1d" | "adaptive_max_pool2d" | "adaptive_max_pool3d" => {
                let x = arg(0, "input");
                let max = name.contains("max");
                let size = as_ints(&arg(1, "output_size")).unwrap_or_default();
                let v = if size.iter().all(|&v| v == 1) {
                    t(self, if max { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, Json::object())?
                } else {
                    t(self, "AdaptivePool", &x, obj! { "output_size" => size, "max" => max as i64 })?
                };
                // torch.adaptive_max_pool2d returns (values, indices).
                if max { Val::List(vec![v, Val::Unknown]) } else { v }
            }
            "pixel_shuffle" => t(self, "DepthToSpace", &arg(0, ""), obj! { "blocksize" => num(&arg(1, "")).unwrap_or(2.0) as i64, "mode" => "CRD" })?,
            "list" => arg(0, ""),
            _ => bail!("the scripted forward() uses {p}, which is not supported yet"),
        })
    }
}

/// Whether a branch raises (an error check).
fn raises(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Expr(Expr::Call(f, _, _)) => matches!(&**f, Expr::Attr(o, n) if n == "RaiseException" && matches!(&**o, Expr::Attr(_, p) if p == "prim")),
        Stmt::If(_, a, b) => raises(a) && raises(b),
        _ => false,
    })
}

fn json_val(j: &Json) -> Val {
    match j {
        Json::Int(i) => Val::Int(*i),
        Json::Float(f) => Val::Float(*f),
        Json::Bool(b) => Val::Bool(*b),
        Json::Null => Val::None,
        Json::Array(a) => Val::List(a.iter().map(json_val).collect()),
        other => other.as_str().map_or(Val::Unknown, |s| Val::Str(s.to_string())),
    }
}

/// The network of a TorchScript archive, from its recorded forward().
pub(super) fn build(source: &dyn Source) -> Result<Network> {
    let meta = source.metadata();
    let files = meta.get("torchscript_code").ok_or_else(|| Error::new("no TorchScript code in the file"))?;
    let tree = meta.get("torchscript_modules").cloned().unwrap_or_else(Json::object);
    let root = tree.get("__class__").and_then(Json::as_str).ok_or_else(|| Error::new("the TorchScript archive names no model class"))?.to_string();
    let code = read_code(files)?;
    let forward = code.classes.get(&root).and_then(|c| c.methods.get("forward")).cloned().ok_or_else(|| Error::new(format!("{root} has no forward() in the archive")))?;
    if forward.params.len() != 2 {
        bail!("{root}.forward() takes {} inputs; only one tensor input is supported", forward.params.len().saturating_sub(1));
    }
    let mut b = Builder { source, weights: HashMap::new(), nodes: Vec::new() };
    let tensors = source.tensors().iter().map(|t| t.name.clone()).collect();
    let input = "input".to_string();
    let (last, port, ops) = {
        let mut run = Run { code: &code, tree: &tree, b: &mut b, tensors, count: 0, input: input.clone(), port: None, depth: 0, ops: 0, running: 0, steps: MAX_STEPS };
        let out = run.call_func(&forward, vec![Val::T(input.clone(), None)], Vec::new(), Some(Val::Module(String::new(), root.clone())))?;
        let last = match out {
            Val::T(n, _) => n,
            Val::List(l) => match l.into_iter().next() {
                Some(Val::T(n, _)) => n,
                _ => bail!("{root}.forward() returns no tensor"),
            },
            _ => bail!("{root}.forward() returns no tensor"),
        };
        (last, run.port, run.ops)
    };
    let (rank, width) = port.ok_or_else(|| Error::new("cannot tell the input's shape from the first operation on it"))?;
    let mut dims = vec![Some(1), Some(width)];
    dims.extend(std::iter::repeat_n(None, rank.saturating_sub(2)));
    let name = match rank {
        3 => "signal",
        4 => "image",
        5 => "clip",
        _ => "input",
    };
    // The graph calls its input "input"; rename it to the port's name.
    for n in b.nodes.iter_mut() {
        for i in n.inputs.iter_mut() {
            if *i == input {
                *i = name.to_string();
            }
        }
    }
    let mut info = TorchInfo::default();
    info.guesses.push(Guess { what: "layer order", value: "TorchScript forward() code".into(), how: How::Recorded });
    let mut net = finish(b, vec![Port { name: name.into(), dims, integer: false }], last, String::new(), None)?;
    if rank > 2 {
        let c = width;
        let mut sizes: Vec<usize> = if c == 1 { vec![28, 32, 64, 96, 128, 224, 256] } else { vec![224, 32, 64, 96, 128, 256, 28] };
        if rank == 5 {
            sizes = vec![16, 32];
        }
        let mut fitted = None;
        for s in sizes {
            let shape: Vec<usize> = (0..rank).map(|i| if i == 0 { 1 } else if i == 1 { c } else { s }).collect();
            let feeds = vec![(net.inputs[0].name.clone(), Tensor::new(shape.clone(), vec![0.0; shape.iter().product()]))];
            if net.run(feeds, &mut |_| crate::graph::Flow::Continue).is_ok() {
                fitted = Some(s);
                break;
            }
        }
        let s = fitted.ok_or_else(|| Error::new("No input size makes the scripted model's layers fit together"))?;
        for d in net.inputs[0].dims.iter_mut().skip(2) {
            *d = Some(s);
        }
        info.guesses.push(Guess { what: "input size", value: format!("{s}"), how: How::Inferred });
    }
    net.origin = format!("TorchScript archive: its recorded forward() ({ops} operations); {}", super::describe(&info.guesses));
    net.torch = Some(info);
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::TensorInfo;

    struct Script(Json);

    impl Source for Script {
        fn format(&self) -> String {
            "pytorch".into()
        }
        fn path(&self) -> &std::path::Path {
            std::path::Path::new("m.pt")
        }
        fn tensors(&self) -> &[TensorInfo] {
            &[]
        }
        fn metadata(&self) -> Json {
            self.0.clone()
        }
        fn read_range(&self, name: &str, _: u64, _: u64) -> Result<Vec<f32>> {
            bail!("no tensor {name}")
        }
    }

    /// Build the network of a module whose forward() is `body` (indented by four).
    fn forward(body: &str) -> Result<Network> {
        let code = format!("class M(Module):\n  def forward(self: __torch__.M,\n    x: Tensor) -> Tensor:\n{body}");
        build(&Script(obj! { "torchscript_code" => obj! { "__torch__.py" => code }, "torchscript_modules" => obj! { "__class__" => "__torch__.M" } }))
    }

    fn fails(body: &str) -> String {
        forward(body).err().unwrap_or_else(|| panic!("{} was accepted", &body[..body.len().min(60)])).to_string()
    }

    #[test]
    fn deep_code_is_refused_not_followed() {
        let n = 200_000;
        for (open, close) in [("(", ")"), ("[", "]"), ("-", ""), ("not ", ""), ("f(", ")")] {
            assert!(fails(&format!("    return {}x{}\n", open.repeat(n), close.repeat(n))).contains("too deeply"), "{open}");
        }
        for link in [".a", "(x)", "[0]"] {
            assert!(fails(&format!("    return x{}\n", link.repeat(n))).contains("too long"), "{link}");
        }
        let nested: String = (0..3000).map(|i| format!("{}if True:\n", " ".repeat(4 + i))).collect();
        assert!(fails(&nested).contains("too deeply"));
        assert!(fails(&format!("    if False:\n      pass\n{}", "    elif False:\n      pass\n".repeat(n))).contains("elif"));
        assert!(parse_def("def )(").is_err());
        // Within the limits.
        assert!(parse_expr(&format!("{}1{}", "(".repeat(90), ")".repeat(90))).is_ok());
    }

    #[test]
    fn loops_that_never_end_or_only_grow_are_refused() {
        assert!(fails("    for i in range(-9223372036854775807, 9223372036854775807):\n      pass\n    return x\n").contains("unbounded"));
        assert!(fails("    for i in range(100000):\n      for j in range(100000):\n        pass\n    return x\n").contains("too many steps"));
        assert!(fails("    y = [x]\n    for i in range(60):\n      y = [y, y]\n    return x\n").contains("too"));
        assert!(fails("    y = [x]\n    for i in range(5000):\n      y = [y]\n    return x\n").contains("nested too deeply"));
        // The method calls itself without an end.
        assert!(!fails("    return (self).forward(x, )\n").is_empty());
    }

    #[test]
    fn if_elif_else_chains_take_one_branch() {
        let chain = |a: &str, b: &str, c: &str| {
            let body = format!("    if {a}:\n      y = torch.relu(x)\n    elif {b}:\n      y = torch.tanh(x)\n    elif {c}:\n      y = torch.sigmoid(x)\n    else:\n      y = torch.neg(x)\n    z = torch.relu(y)\n    return z\n");
            let code = format!("def forward(self, x):\n{body}");
            let lines = logical_lines(&code);
            let body = block(&lines, &mut 1, 4, 0).unwrap();
            assert_eq!(body.len(), 3);
            let mut at = &body[0];
            while let Stmt::If(cond, then, other) = at {
                match cond {
                    Expr::Name(n) if n == "True" => {
                        at = &then[0];
                    }
                    _ => at = &other[0],
                }
            }
            let Stmt::Assign(_, Expr::Call(f, _, _)) = at else { panic!() };
            let Expr::Attr(_, name) = &**f else { panic!() };
            name.clone()
        };
        assert_eq!(chain("True", "False", "False"), "relu");
        assert_eq!(chain("False", "True", "True"), "tanh");
        assert_eq!(chain("False", "False", "True"), "sigmoid");
        assert_eq!(chain("False", "False", "False"), "neg");
    }
}
