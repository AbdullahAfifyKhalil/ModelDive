//! Reads Python source: lines and indentation into tokens, tokens into statements.

use super::{PyErr, Res};
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Name(String),
    Int(i128),
    Float(f64),
    Str(String),
    /// An f-string, still raw: the text between the quotes (escapes not yet read when `raw`).
    FStr(String, bool),
    Op(&'static str),
    Newline,
    Indent,
    Dedent,
    End,
}

#[derive(Debug, Clone)]
pub enum Ex {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(Rc<str>),
    Name(Rc<str>),
    List(Vec<Ex>),
    Tuple(Vec<Ex>),
    Set(Vec<Ex>),
    Dict(Vec<(Ex, Ex)>),
    Star(Box<Ex>),
    Bin(&'static str, Box<Ex>, Box<Ex>),
    Neg(Box<Ex>),
    Pos(Box<Ex>),
    Inv(Box<Ex>),
    Not(Box<Ex>),
    And(Box<Ex>, Box<Ex>),
    Or(Box<Ex>, Box<Ex>),
    Cmp(Box<Ex>, Vec<(&'static str, Ex)>),
    If(Box<Ex>, Box<Ex>, Box<Ex>),
    Call(Box<Ex>, Vec<Ex>, Vec<(Rc<str>, Ex)>),
    Attr(Box<Ex>, Rc<str>),
    Index(Box<Ex>, Box<Ex>),
    Slice(Box<Ex>, [Option<Box<Ex>>; 3]),
    Lambda(Rc<Def>),
    /// kind ('l', 's', 'd', 'g'), element, value (dict), and the `for … in … if …` parts.
    Comp(char, Box<Ex>, Option<Box<Ex>>, Vec<For>),
    FStr(Vec<Part>),
}
#[derive(Debug, Clone)]
pub struct For {
    pub to: Ex,
    pub from: Ex,
    pub ifs: Vec<Ex>,
}
#[derive(Debug, Clone)]
pub enum Part {
    Text(String),
    /// The value, `!r`, the format after `:`, and the source when it was written `{x=}`.
    Val(Ex, bool, Vec<Part>, Option<String>),
}
#[derive(Debug)]
pub struct Def {
    pub name: Rc<str>,
    pub args: Vec<(Rc<str>, Option<Ex>)>,
    pub rest: Option<Rc<str>>,
    pub body: Vec<St>,
    /// Names the body assigns: they belong to the function.
    pub own: Vec<Rc<str>>,
}
#[derive(Debug)]
pub struct St {
    pub line: usize,
    pub kind: Do,
}
#[derive(Debug)]
pub enum Do {
    Expr(Ex),
    Assign(Vec<Ex>, Ex),
    Aug(Ex, &'static str, Ex),
    If(Vec<(usize, Ex, Vec<St>)>, Vec<St>),
    While(Ex, Vec<St>, Vec<St>),
    For(Ex, Ex, Vec<St>, Vec<St>),
    Def(Rc<Def>),
    Return(Option<Ex>),
    Try(Vec<St>, Vec<Catch>, Vec<St>, Vec<St>),
    Raise(Option<Ex>),
    Assert(Ex, Option<Ex>),
    Import(Vec<(String, Rc<str>)>),
    From(String, Vec<(String, Rc<str>)>),
    Global(Vec<Rc<str>>),
    Del(Vec<Ex>),
    Break,
    Continue,
    Pass,
}
#[derive(Debug)]
pub struct Catch {
    pub kinds: Vec<String>,
    pub to: Option<Rc<str>>,
    pub body: Vec<St>,
}

pub fn syntax<T>(line: usize, msg: impl Into<String>) -> Res<T> {
    Err(PyErr { kind: "SyntaxError".into(), msg: msg.into(), line })
}

const OPS: &[&str] = &[
    "**=", "//=", ">>=", "<<=", "...", "**", "//", "==", "!=", "<=", ">=", "->", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", ":=", "<<", ">>", "+", "-", "*", "/", "%", "<", ">", "=", "(", ")", "[", "]", "{", "}", ",", ":",
    ".", ";", "|", "&", "^", "~", "@",
];
pub const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not",
    "or", "pass", "raise", "return", "try", "while", "with", "yield",
];

fn escapes(s: &[char], line: usize) -> Res<String> {
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        if s[i] != '\\' || i + 1 >= s.len() {
            out.push(s[i]);
            i += 1;
            continue;
        }
        i += 2;
        match s[i - 1] {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            '0' => out.push('\0'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            '\n' => {}
            k @ ('x' | 'u' | 'U') => {
                let n = match k { 'x' => 2, 'u' => 4, _ => 8 };
                let hex: String = s[i..(i + n).min(s.len())].iter().collect();
                let Some(ch) = (hex.len() == n).then(|| u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32)).flatten() else { return syntax(line, "truncated escape in the text") };
                out.push(ch);
                i += n;
            }
            o => {
                out.push('\\');
                out.push(o);
            }
        }
    }
    Ok(out)
}

pub fn tokens(src: &str) -> Res<Vec<(Tok, usize)>> {
    let s: Vec<char> = src.replace("\r\n", "\n").replace('\r', "\n").chars().collect();
    let (mut out, mut i, mut line) = (Vec::new(), 0usize, 1usize);
    let mut dents = vec![0usize];
    let mut open: Vec<(char, usize)> = Vec::new();
    let mut fresh = true;
    while i < s.len() {
        if fresh && open.is_empty() {
            let mut w = 0;
            while i < s.len() && (s[i] == ' ' || s[i] == '\t') {
                w = if s[i] == '\t' { w / 8 * 8 + 8 } else { w + 1 };
                i += 1;
            }
            if i >= s.len() {
                break;
            }
            if s[i] == '\n' || s[i] == '#' {
                while i < s.len() && s[i] != '\n' {
                    i += 1;
                }
                i += 1;
                line += 1;
                continue;
            }
            if w > *dents.last().unwrap_or(&0) {
                dents.push(w);
                out.push((Tok::Indent, line));
            }
            while w < *dents.last().unwrap_or(&0) {
                dents.pop();
                out.push((Tok::Dedent, line));
                if w > *dents.last().unwrap_or(&0) {
                    return Err(PyErr { kind: "IndentationError".into(), msg: "unindent does not match any outer indentation level".into(), line });
                }
            }
            fresh = false;
        }
        let ch = s[i];
        if ch == '\n' {
            if open.is_empty() {
                out.push((Tok::Newline, line));
                fresh = true;
            }
            line += 1;
            i += 1;
        } else if ch.is_whitespace() {
            i += 1;
        } else if ch == '#' {
            while i < s.len() && s[i] != '\n' {
                i += 1;
            }
        } else if ch == '\\' && s.get(i + 1) == Some(&'\n') {
            i += 2;
            line += 1;
        } else if ch.is_ascii_digit() || (ch == '.' && s.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let a = i;
            if ch == '0' && s.get(i + 1).is_some_and(|c| "xXbBoO".contains(*c)) {
                let base = match s[i + 1].to_ascii_lowercase() { 'x' => 16, 'b' => 2, _ => 8 };
                i += 2;
                while i < s.len() && (s[i].is_ascii_alphanumeric() || s[i] == '_') {
                    i += 1;
                }
                let d: String = s[a + 2..i].iter().filter(|c| **c != '_').collect();
                match i128::from_str_radix(&d, base) {
                    Ok(v) => out.push((Tok::Int(v), line)),
                    Err(_) => return syntax(line, "invalid number"),
                }
                continue;
            }
            let mut float = false;
            while i < s.len() {
                let c = s[i];
                if c.is_ascii_digit() || c == '_' {
                    i += 1;
                } else if c == '.' && !float {
                    float = true;
                    i += 1;
                } else if (c == 'e' || c == 'E') && s.get(i + 1).is_some_and(|n| n.is_ascii_digit() || ((*n == '-' || *n == '+') && s.get(i + 2).is_some_and(char::is_ascii_digit))) {
                    float = true;
                    i += 2;
                } else {
                    break;
                }
            }
            if i < s.len() && (s[i].is_alphabetic() || s[i] == '_') {
                return syntax(line, "invalid decimal literal");
            }
            let d: String = s[a..i].iter().filter(|c| **c != '_').collect();
            if !float && d.len() > 1 && d.starts_with('0') && d.bytes().any(|b| b != b'0') {
                return syntax(line, "leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers");
            }
            out.push((if float { Tok::Float(d.parse().unwrap_or(0.0)) } else { match d.parse() { Ok(v) => Tok::Int(v), Err(_) => return syntax(line, "this whole number is too big for the Code lab") } }, line));
        } else if ch.is_alphabetic() || ch == '_' || ch == '"' || ch == '\'' {
            let a = i;
            while i < s.len() && (s[i].is_alphanumeric() || s[i] == '_') {
                i += 1;
            }
            let word: String = s[a..i].iter().collect();
            let quote = s.get(i).copied().filter(|c| *c == '"' || *c == '\'');
            let low = word.to_ascii_lowercase();
            if let Some(q) = quote.filter(|_| ["", "f", "r", "b", "u", "fr", "rf"].contains(&low.as_str())) {
                if low == "b" {
                    return syntax(line, "bytes are not part of the Code lab");
                }
                let from = line;
                let long = s.get(i + 1) == Some(&q) && s.get(i + 2) == Some(&q);
                i += if long { 3 } else { 1 };
                let b = i;
                loop {
                    match s.get(i) {
                        None => return syntax(from, if long { "unterminated triple-quoted string literal".to_string() } else { format!("unterminated string literal (detected at line {from})") }),
                        Some('\n') if !long => return syntax(from, format!("unterminated string literal (detected at line {from})")),
                        Some('\\') => {
                            if s.get(i + 1) == Some(&'\n') {
                                line += 1;
                            }
                            i += 2;
                        }
                        Some(c) if *c == q && (!long || (s.get(i + 1) == Some(&q) && s.get(i + 2) == Some(&q))) => break,
                        Some(c) => {
                            if *c == '\n' {
                                line += 1;
                            }
                            i += 1;
                        }
                    }
                }
                let body = &s[b..i];
                i += if long { 3 } else { 1 };
                let raw = low.contains('r');
                out.push((if low.contains('f') { Tok::FStr(body.iter().collect(), raw) } else if raw { Tok::Str(body.iter().collect()) } else { Tok::Str(escapes(body, from)?) }, from));
            } else {
                out.push((Tok::Name(word), line));
            }
        } else if ch == '!' && s.get(i + 1) != Some(&'=') {
            return syntax(line, "invalid syntax");
        } else {
            let Some(op) = OPS.iter().find(|o| o.chars().enumerate().all(|(k, c)| s.get(i + k) == Some(&c))) else {
                return syntax(line, format!("invalid character '{ch}' (U+{:04X})", ch as u32));
            };
            match *op {
                "(" | "[" | "{" => open.push((ch, line)),
                ")" | "]" | "}" => match open.pop() {
                    None => return syntax(line, format!("unmatched '{ch}'")),
                    Some((o, _)) if !matches!((o, ch), ('(', ')') | ('[', ']') | ('{', '}')) => return syntax(line, format!("closing parenthesis '{ch}' does not match opening parenthesis '{o}'")),
                    _ => {}
                },
                _ => {}
            }
            out.push((Tok::Op(op), line));
            i += op.len();
        }
    }
    if let Some((o, l)) = open.last() {
        return syntax(*l, format!("'{o}' was never closed"));
    }
    if !fresh {
        out.push((Tok::Newline, line));
    }
    for _ in 1..dents.len() {
        out.push((Tok::Dedent, line));
    }
    out.push((Tok::End, line));
    Ok(out)
}

pub struct Parser {
    t: Vec<(Tok, usize)>,
    i: usize,
    deep: usize,
    in_def: bool,
    in_loop: bool,
}

pub fn program(src: &str) -> Res<Vec<St>> {
    let mut p = Parser { t: tokens(src)?, i: 0, deep: 0, in_def: false, in_loop: false };
    let mut out = Vec::new();
    while p.peek() != &Tok::End {
        p.statement(&mut out)?;
    }
    Ok(out)
}

/// Every name a block assigns (not inside inner functions).
fn assigned(b: &[St], own: &mut Vec<Rc<str>>, not: &mut Vec<Rc<str>>) {
    fn to(e: &Ex, own: &mut Vec<Rc<str>>) {
        match e {
            Ex::Name(n) if !own.contains(n) => own.push(n.clone()),
            Ex::Tuple(v) | Ex::List(v) => v.iter().for_each(|e| to(e, own)),
            Ex::Star(e) => to(e, own),
            _ => {}
        }
    }
    for s in b {
        match &s.kind {
            Do::Assign(v, _) => v.iter().for_each(|e| to(e, own)),
            Do::Aug(e, _, _) => to(e, own),
            Do::If(v, e) => {
                v.iter().for_each(|x| assigned(&x.2, own, not));
                assigned(e, own, not);
            }
            Do::While(_, a, e) => {
                assigned(a, own, not);
                assigned(e, own, not);
            }
            Do::For(t, _, a, e) => {
                to(t, own);
                assigned(a, own, not);
                assigned(e, own, not);
            }
            Do::Def(d) => to(&Ex::Name(d.name.clone()), own),
            Do::Try(a, c, e, f) => {
                for x in [a, e, f] {
                    assigned(x, own, not);
                }
                for x in c {
                    if let Some(n) = &x.to {
                        to(&Ex::Name(n.clone()), own);
                    }
                    assigned(&x.body, own, not);
                }
            }
            Do::Import(v) | Do::From(_, v) => v.iter().for_each(|x| to(&Ex::Name(x.1.clone()), own)),
            Do::Global(v) => not.extend(v.iter().cloned()),
            _ => {}
        }
    }
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.t[self.i.min(self.t.len() - 1)].0
    }
    fn line(&self) -> usize {
        self.t[self.i.min(self.t.len() - 1)].1
    }
    fn is(&self, op: &str) -> bool {
        match self.peek() {
            Tok::Op(o) => *o == op,
            Tok::Name(n) => n == op,
            _ => false,
        }
    }
    fn eat(&mut self, op: &str) -> bool {
        let y = self.is(op);
        self.i += usize::from(y);
        y
    }
    fn wrong<T>(&self) -> Res<T> {
        let before = self.i.checked_sub(1).map(|i| &self.t[i].0);
        // Two values side by side: most often a comma or a quote is missing.
        let value = |t: &Tok| matches!(t, Tok::Name(n) if !KEYWORDS.contains(&n.as_str())) || matches!(t, Tok::Int(_) | Tok::Float(_) | Tok::Str(_) | Tok::FStr(..));
        if before.is_some_and(value) && value(self.peek()) {
            return syntax(self.line(), "invalid syntax. Perhaps you forgot a comma?");
        }
        if matches!(self.peek(), Tok::Indent) {
            return Err(PyErr { kind: "IndentationError".into(), msg: "unexpected indent".into(), line: self.line() });
        }
        syntax(self.line(), "invalid syntax")
    }
    fn need(&mut self, op: &str) -> Res<()> {
        if self.eat(op) {
            return Ok(());
        }
        if self.is("=") && (op == ":" || op == ")") {
            return syntax(self.line(), "invalid syntax. Maybe you meant '==' instead of '='?");
        }
        if op == ":" && matches!(self.peek(), Tok::Newline) {
            return syntax(self.line(), "expected ':'");
        }
        self.wrong()
    }
    fn name(&mut self) -> Res<Rc<str>> {
        match self.peek() {
            Tok::Name(n) if !KEYWORDS.contains(&n.as_str()) => {
                let n: Rc<str> = n.as_str().into();
                self.i += 1;
                Ok(n)
            }
            _ => self.wrong(),
        }
    }

    // ---- statements ----

    fn block(&mut self, after: &str) -> Res<Vec<St>> {
        let line = self.line();
        self.need(":")?;
        let mut out = Vec::new();
        if self.peek() != &Tok::Newline {
            self.simple(&mut out)?;
            return Ok(out);
        }
        self.i += 1;
        if self.peek() != &Tok::Indent {
            return Err(PyErr { kind: "IndentationError".into(), msg: format!("expected an indented block after {after} on line {line}"), line: self.line() });
        }
        self.i += 1;
        self.deep += 1;
        if self.deep > 40 {
            return syntax(line, "too many blocks inside each other");
        }
        while self.peek() != &Tok::Dedent {
            if self.peek() == &Tok::End {
                break;
            }
            self.statement(&mut out)?;
        }
        self.deep -= 1;
        self.i += 1;
        Ok(out)
    }

    fn looped(&mut self, after: &str) -> Res<Vec<St>> {
        let was = std::mem::replace(&mut self.in_loop, true);
        let b = self.block(after);
        self.in_loop = was;
        b
    }

    fn statement(&mut self, out: &mut Vec<St>) -> Res<()> {
        let line = self.line();
        let word = match self.peek() {
            Tok::Name(n) => n.clone(),
            Tok::Op("@") => return syntax(line, "decorators are not part of the Code lab"),
            Tok::Indent => return self.wrong(),
            _ => String::new(),
        };
        let kind = match word.as_str() {
            "if" => {
                self.i += 1;
                let mut arms = vec![(line, self.expr()?, self.block("'if' statement")?)];
                let mut rest = Vec::new();
                loop {
                    let l = self.line();
                    if self.eat("elif") {
                        arms.push((l, self.expr()?, self.block("'elif' statement")?));
                    } else if self.eat("else") {
                        rest = self.block("'else' statement")?;
                        break;
                    } else {
                        break;
                    }
                }
                Do::If(arms, rest)
            }
            "while" => {
                self.i += 1;
                let e = self.expr()?;
                let b = self.looped("'while' statement")?;
                Do::While(e, b, if self.eat("else") { self.block("'else' statement")? } else { Vec::new() })
            }
            "for" => {
                self.i += 1;
                let to = self.targets()?;
                self.need("in")?;
                let from = self.exprs()?;
                let b = self.looped("'for' statement")?;
                Do::For(to, from, b, if self.eat("else") { self.block("'else' statement")? } else { Vec::new() })
            }
            "def" => {
                self.i += 1;
                let name = self.name()?;
                self.need("(")?;
                let (args, rest) = self.params(")")?;
                self.need(")")?;
                if self.eat("->") {
                    self.expr()?;
                }
                let was = (std::mem::replace(&mut self.in_def, true), std::mem::replace(&mut self.in_loop, false));
                let body = self.block("function definition");
                (self.in_def, self.in_loop) = was;
                Do::Def(Rc::new(self.def(name, args, rest, body?)))
            }
            "try" => {
                self.i += 1;
                let body = self.block("'try' statement")?;
                let (mut c, mut e, mut f) = (Vec::new(), Vec::new(), Vec::new());
                while self.eat("except") {
                    let mut kinds = Vec::new();
                    let mut to = None;
                    if !self.is(":") {
                        let many = self.eat("(");
                        loop {
                            kinds.push(self.name()?.to_string());
                            if !(many && self.eat(",")) {
                                break;
                            }
                        }
                        if many {
                            self.need(")")?;
                        }
                        if self.eat("as") {
                            to = Some(self.name()?);
                        }
                    }
                    c.push(Catch { kinds, to, body: self.block("'except' statement")? });
                }
                if self.eat("else") {
                    e = self.block("'else' statement")?;
                }
                if self.eat("finally") {
                    f = self.block("'finally' statement")?;
                } else if c.is_empty() {
                    return syntax(self.line(), "expected 'except' or 'finally' block");
                }
                Do::Try(body, c, e, f)
            }
            "class" => return syntax(line, "classes are not part of the Code lab"),
            "with" => return syntax(line, "'with' is not part of the Code lab: programs here do not open files"),
            "async" | "await" | "yield" | "nonlocal" => return syntax(line, format!("'{word}' is not part of the Code lab")),
            "elif" | "else" | "except" | "finally" => return self.wrong(),
            _ => return self.simple(out),
        };
        out.push(St { line, kind });
        Ok(())
    }

    fn def(&self, name: Rc<str>, args: Vec<(Rc<str>, Option<Ex>)>, rest: Option<Rc<str>>, body: Vec<St>) -> Def {
        let (mut own, mut not) = (args.iter().map(|a| a.0.clone()).chain(rest.clone()).collect(), Vec::new());
        assigned(&body, &mut own, &mut not);
        own.retain(|n| !not.contains(n));
        Def { name, args, rest, body, own }
    }

    #[allow(clippy::type_complexity)]
    fn params(&mut self, end: &str) -> Res<(Vec<(Rc<str>, Option<Ex>)>, Option<Rc<str>>)> {
        let (mut args, mut rest) = (Vec::<(Rc<str>, Option<Ex>)>::new(), None);
        while !self.is(end) {
            if self.is("**") {
                return syntax(self.line(), "'**' arguments are not part of the Code lab");
            }
            if self.eat("*") {
                rest = Some(self.name()?);
            } else {
                let n = self.name()?;
                if end == ")" && self.eat(":") {
                    self.expr()?;
                }
                let d = if self.eat("=") { Some(self.expr()?) } else { None };
                if d.is_none() && args.last().is_some_and(|a| a.1.is_some()) {
                    return syntax(self.line(), "parameter without a default follows parameter with a default");
                }
                if args.iter().any(|a| a.0 == n) {
                    return syntax(self.line(), format!("duplicate argument '{n}' in function definition"));
                }
                args.push((n, d));
            }
            if !self.eat(",") {
                break;
            }
        }
        Ok((args, rest))
    }

    fn simple(&mut self, out: &mut Vec<St>) -> Res<()> {
        loop {
            let line = self.line();
            let kind = self.small()?;
            out.push(St { line, kind });
            if self.eat(";") {
                if self.peek() == &Tok::Newline {
                    self.i += 1;
                    return Ok(());
                }
                continue;
            }
            return match self.peek() {
                Tok::Newline => {
                    self.i += 1;
                    Ok(())
                }
                Tok::End => Ok(()),
                _ => self.wrong(),
            };
        }
    }

    fn small(&mut self) -> Res<Do> {
        let line = self.line();
        let word = if let Tok::Name(n) = self.peek() { n.clone() } else { String::new() };
        let done = |p: &Parser| matches!(p.peek(), Tok::Newline | Tok::End) || p.is(";");
        match word.as_str() {
            "pass" => {
                self.i += 1;
                return Ok(Do::Pass);
            }
            "break" | "continue" => {
                self.i += 1;
                if !self.in_loop {
                    return syntax(line, if word == "break" { "'break' outside loop" } else { "'continue' not properly in loop" });
                }
                return Ok(if word == "break" { Do::Break } else { Do::Continue });
            }
            "return" => {
                self.i += 1;
                if !self.in_def {
                    return syntax(line, "'return' outside function");
                }
                return Ok(Do::Return(if done(self) { None } else { Some(self.exprs()?) }));
            }
            "raise" => {
                self.i += 1;
                return Ok(Do::Raise(if done(self) { None } else { Some(self.expr()?) }));
            }
            "assert" => {
                self.i += 1;
                let e = self.expr()?;
                return Ok(Do::Assert(e, if self.eat(",") { Some(self.expr()?) } else { None }));
            }
            "global" => {
                self.i += 1;
                let mut v = vec![self.name()?];
                while self.eat(",") {
                    v.push(self.name()?);
                }
                return Ok(Do::Global(v));
            }
            "del" => {
                self.i += 1;
                let mut v = vec![self.postfix()?];
                while self.eat(",") {
                    v.push(self.postfix()?);
                }
                return Ok(Do::Del(v));
            }
            "import" | "from" => {
                self.i += 1;
                let module = self.dotted()?;
                if word == "import" {
                    let mut v = Vec::new();
                    let mut m = module;
                    loop {
                        let to = if self.eat("as") { self.name()? } else { m.as_str().into() };
                        v.push((m, to));
                        if !self.eat(",") {
                            return Ok(Do::Import(v));
                        }
                        m = self.dotted()?;
                    }
                }
                self.need("import")?;
                if self.is("*") {
                    return syntax(line, "import the names you need instead of '*'");
                }
                let many = self.eat("(");
                let mut v = Vec::new();
                loop {
                    let n = self.name()?;
                    v.push((n.to_string(), if self.eat("as") { self.name()? } else { n }));
                    if !self.eat(",") {
                        break;
                    }
                }
                if many {
                    self.need(")")?;
                }
                return Ok(Do::From(module, v));
            }
            "print" if matches!(self.t.get(self.i + 1).map(|t| &t.0), Some(Tok::Str(_) | Tok::Int(_) | Tok::FStr(..))) => {
                return syntax(line, "Missing parentheses in call to 'print'. Did you mean print(...)?");
            }
            _ => {}
        }
        let first = self.exprs()?;
        if self.eat(":") {
            // A note about the type: read and left aside.
            self.expr()?;
            if !self.is("=") {
                return Ok(Do::Pass);
            }
        }
        if self.is("=") {
            let mut v = vec![first];
            while self.eat("=") {
                v.push(self.exprs()?);
            }
            let last = v.pop().unwrap_or(Ex::None);
            for e in &v {
                self.target(e, line)?;
            }
            return Ok(Do::Assign(v, last));
        }
        if let Tok::Op(o) = self.peek() {
            const AUG: [(&str, &str); 11] = [("+=", "+"), ("-=", "-"), ("*=", "*"), ("/=", "/"), ("//=", "//"), ("%=", "%"), ("**=", "**"), ("|=", "|"), ("&=", "&"), ("^=", "^"), (">>=", ">>")];
            if let Some((_, op)) = AUG.iter().find(|a| a.0 == *o) {
                self.i += 1;
                if !matches!(first, Ex::Name(_) | Ex::Index(..)) {
                    return syntax(line, "this cannot be changed with an operator like +=");
                }
                return Ok(Do::Aug(first, op, self.exprs()?));
            }
        }
        Ok(Do::Expr(first))
    }

    fn dotted(&mut self) -> Res<String> {
        let mut s = self.name()?.to_string();
        while self.eat(".") {
            s = format!("{s}.{}", self.name()?);
        }
        Ok(s)
    }

    fn target(&self, e: &Ex, line: usize) -> Res<()> {
        match e {
            Ex::Name(_) | Ex::Index(..) | Ex::Slice(..) => Ok(()),
            Ex::Tuple(v) | Ex::List(v) => v.iter().try_for_each(|e| self.target(e, line)),
            Ex::Star(e) => self.target(e, line),
            Ex::Attr(..) => syntax(line, "setting a field with '.' is not part of the Code lab"),
            Ex::Call(..) => syntax(line, "cannot assign to function call here. Maybe you meant '==' instead of '='?"),
            Ex::Int(_) | Ex::Float(_) | Ex::Str(_) | Ex::FStr(_) => syntax(line, "cannot assign to literal here. Maybe you meant '==' instead of '='?"),
            Ex::Bool(_) | Ex::None => syntax(line, "cannot assign to True, False or None"),
            _ => syntax(line, "cannot assign to expression here. Maybe you meant '==' instead of '='?"),
        }
    }
    /// What stands between `for` and `in`.
    fn targets(&mut self) -> Res<Ex> {
        let line = self.line();
        let one = |p: &mut Parser| if p.eat("*") { Ok(Ex::Star(Box::new(p.postfix()?))) } else { p.postfix() };
        let first = one(self)?;
        let e = if self.is(",") {
            let mut v = vec![first];
            while self.eat(",") {
                if self.is("in") {
                    break;
                }
                v.push(one(self)?);
            }
            Ex::Tuple(v)
        } else {
            first
        };
        self.target(&e, line)?;
        Ok(e)
    }

    // ---- expressions, weakest first ----

    /// One value, or several with commas (a tuple).
    fn exprs(&mut self) -> Res<Ex> {
        let first = self.starred()?;
        if !self.is(",") {
            return Ok(first);
        }
        let mut v = vec![first];
        while self.eat(",") {
            if matches!(self.peek(), Tok::Newline | Tok::End) || self.is("=") || self.is(")") || self.is(":") {
                break;
            }
            v.push(self.starred()?);
        }
        Ok(Ex::Tuple(v))
    }
    fn starred(&mut self) -> Res<Ex> {
        if self.eat("*") { Ok(Ex::Star(Box::new(self.unary()?))) } else { self.expr() }
    }
    pub fn expr(&mut self) -> Res<Ex> {
        self.deep += 1;
        if self.deep > 90 {
            return syntax(self.line(), "too many brackets inside each other");
        }
        let e = self.expr_inner();
        self.deep -= 1;
        e
    }
    fn expr_inner(&mut self) -> Res<Ex> {
        if self.eat("lambda") {
            let (args, rest) = self.params(":")?;
            self.need(":")?;
            let line = self.line();
            let e = self.expr()?;
            return Ok(Ex::Lambda(Rc::new(self.def("<lambda>".into(), args, rest, vec![St { line, kind: Do::Return(Some(e)) }]))));
        }
        let a = self.or()?;
        if self.is(":=") {
            return syntax(self.line(), "':=' is not part of the Code lab");
        }
        if self.eat("if") {
            let q = self.or()?;
            if !self.eat("else") {
                return syntax(self.line(), "expected 'else' after 'if' expression");
            }
            return Ok(Ex::If(Box::new(q), Box::new(a), Box::new(self.expr()?)));
        }
        Ok(a)
    }
    fn or(&mut self) -> Res<Ex> {
        let mut a = self.and()?;
        while self.eat("or") {
            a = Ex::Or(Box::new(a), Box::new(self.and()?));
        }
        Ok(a)
    }
    fn and(&mut self) -> Res<Ex> {
        let mut a = self.not()?;
        while self.eat("and") {
            a = Ex::And(Box::new(a), Box::new(self.not()?));
        }
        Ok(a)
    }
    fn not(&mut self) -> Res<Ex> {
        let mut n = 0;
        while self.eat("not") {
            n += 1;
        }
        let mut e = self.compare()?;
        for _ in 0..n {
            e = Ex::Not(Box::new(e));
        }
        Ok(e)
    }
    fn compare(&mut self) -> Res<Ex> {
        let a = self.binary(0)?;
        let mut v = Vec::new();
        loop {
            let op = match self.peek() {
                Tok::Op(o @ ("==" | "!=" | "<" | ">" | "<=" | ">=")) => *o,
                Tok::Name(n) if n == "in" => "in",
                Tok::Name(n) if n == "not" && matches!(self.t.get(self.i + 1).map(|t| &t.0), Some(Tok::Name(m)) if m == "in") => {
                    self.i += 1;
                    "not in"
                }
                Tok::Name(n) if n == "is" => {
                    if matches!(self.t.get(self.i + 1).map(|t| &t.0), Some(Tok::Name(m)) if m == "not") {
                        self.i += 1;
                        "is not"
                    } else {
                        "is"
                    }
                }
                _ => break,
            };
            self.i += 1;
            v.push((op, self.binary(0)?));
        }
        Ok(if v.is_empty() { a } else { Ex::Cmp(Box::new(a), v) })
    }
    fn binary(&mut self, level: usize) -> Res<Ex> {
        const L: [&[&str]; 6] = [&["|"], &["^"], &["&"], &["<<", ">>"], &["+", "-"], &["*", "/", "//", "%"]];
        if level == L.len() {
            return self.unary();
        }
        let mut a = self.binary(level + 1)?;
        while let Tok::Op(o) = *self.peek() {
            if !L[level].contains(&o) {
                break;
            }
            self.i += 1;
            a = Ex::Bin(o, Box::new(a), Box::new(self.binary(level + 1)?));
        }
        Ok(a)
    }
    fn unary(&mut self) -> Res<Ex> {
        let mut signs = Vec::new();
        while let Tok::Op(o @ ("-" | "+" | "~")) = *self.peek() {
            signs.push(o);
            self.i += 1;
        }
        let a = self.postfix()?;
        let mut e = if self.eat("**") { Ex::Bin("**", Box::new(a), Box::new(self.unary()?)) } else { a };
        for s in signs.into_iter().rev() {
            let b = Box::new(e);
            e = match s { "-" => Ex::Neg(b), "+" => Ex::Pos(b), _ => Ex::Inv(b) };
        }
        Ok(e)
    }
    fn postfix(&mut self) -> Res<Ex> {
        let mut e = self.atom()?;
        loop {
            if self.eat("(") {
                let (mut a, mut k) = (Vec::new(), Vec::new());
                while !self.is(")") {
                    if self.is("**") {
                        return syntax(self.line(), "'**' arguments are not part of the Code lab");
                    }
                    let named = matches!((self.peek(), self.t.get(self.i + 1).map(|t| &t.0)), (Tok::Name(n), Some(Tok::Op("="))) if !KEYWORDS.contains(&n.as_str()));
                    if named {
                        let n = self.name()?;
                        self.i += 1;
                        k.push((n, self.expr()?));
                    } else {
                        let v = self.starred()?;
                        if self.is("for") {
                            a.push(Ex::Comp('g', Box::new(v), None, self.fors()?));
                        } else {
                            if !k.is_empty() {
                                return syntax(self.line(), "positional argument follows keyword argument");
                            }
                            a.push(v);
                        }
                    }
                    if !self.eat(",") {
                        break;
                    }
                }
                self.need(")")?;
                e = Ex::Call(Box::new(e), a, k);
            } else if self.eat("[") {
                let mut p: [Option<Box<Ex>>; 3] = [None, None, None];
                let (mut n, mut cut) = (0, false);
                loop {
                    if self.eat(":") {
                        cut = true;
                        n += 1;
                        if n > 2 {
                            return self.wrong();
                        }
                    } else if self.is("]") {
                        break;
                    } else if p[n].is_none() {
                        p[n] = Some(Box::new(if cut { self.expr()? } else { self.exprs()? }));
                    } else {
                        return self.wrong();
                    }
                }
                self.need("]")?;
                e = if cut {
                    Ex::Slice(Box::new(e), p)
                } else {
                    match p[0].take() {
                        Some(i) => Ex::Index(Box::new(e), i),
                        None => return self.wrong(),
                    }
                };
            } else if self.eat(".") {
                let n = self.name()?;
                e = Ex::Attr(Box::new(e), n);
            } else {
                return Ok(e);
            }
        }
    }
    fn fors(&mut self) -> Res<Vec<For>> {
        let mut out = Vec::new();
        while self.eat("for") {
            let to = self.targets()?;
            self.need("in")?;
            let from = self.or()?;
            let mut ifs = Vec::new();
            while self.eat("if") {
                ifs.push(self.or()?);
            }
            out.push(For { to, from, ifs });
        }
        Ok(out)
    }
    fn atom(&mut self) -> Res<Ex> {
        let line = self.line();
        match self.peek().clone() {
            Tok::Int(v) => {
                self.i += 1;
                Ok(Ex::Int(v))
            }
            Tok::Float(v) => {
                self.i += 1;
                Ok(Ex::Float(v))
            }
            Tok::Str(_) | Tok::FStr(..) => {
                // Texts side by side are one text.
                let mut parts: Vec<Part> = Vec::new();
                let mut plain = true;
                loop {
                    match self.peek().clone() {
                        Tok::Str(s) => parts.push(Part::Text(s)),
                        Tok::FStr(s, raw) => {
                            plain = false;
                            parts.extend(fstring(&s.chars().collect::<Vec<_>>(), raw, line, 0)?);
                        }
                        _ => break,
                    }
                    self.i += 1;
                }
                if plain {
                    let s: String = parts.iter().map(|p| if let Part::Text(t) = p { t.as_str() } else { "" }).collect();
                    return Ok(Ex::Str(s.into()));
                }
                Ok(Ex::FStr(parts))
            }
            Tok::Name(n) => match n.as_str() {
                "True" | "False" => {
                    self.i += 1;
                    Ok(Ex::Bool(n == "True"))
                }
                "None" => {
                    self.i += 1;
                    Ok(Ex::None)
                }
                _ => Ok(Ex::Name(self.name()?)),
            },
            Tok::Op("(") => {
                self.i += 1;
                if self.eat(")") {
                    return Ok(Ex::Tuple(Vec::new()));
                }
                let e = self.exprs()?;
                let e = if self.is("for") { Ex::Comp('g', Box::new(e), None, self.fors()?) } else { e };
                self.need(")")?;
                Ok(e)
            }
            Tok::Op("[") => {
                self.i += 1;
                let mut v = Vec::new();
                while !self.is("]") {
                    v.push(self.starred()?);
                    if self.is("for") && v.len() == 1 {
                        let c = Ex::Comp('l', Box::new(v.remove(0)), None, self.fors()?);
                        self.need("]")?;
                        return Ok(c);
                    }
                    if !self.eat(",") {
                        break;
                    }
                }
                self.need("]")?;
                Ok(Ex::List(v))
            }
            Tok::Op("{") => {
                self.i += 1;
                let (mut d, mut s) = (Vec::new(), Vec::new());
                while !self.is("}") {
                    let k = self.starred()?;
                    if self.eat(":") {
                        let v = self.expr()?;
                        if self.is("for") && d.is_empty() {
                            let c = Ex::Comp('d', Box::new(k), Some(Box::new(v)), self.fors()?);
                            self.need("}")?;
                            return Ok(c);
                        }
                        d.push((k, v));
                    } else {
                        if self.is("for") && s.is_empty() {
                            let c = Ex::Comp('s', Box::new(k), None, self.fors()?);
                            self.need("}")?;
                            return Ok(c);
                        }
                        s.push(k);
                    }
                    if !d.is_empty() && !s.is_empty() {
                        return syntax(self.line(), "':' expected after dictionary key");
                    }
                    if !self.eat(",") {
                        break;
                    }
                }
                self.need("}")?;
                Ok(if s.is_empty() { Ex::Dict(d) } else { Ex::Set(s) })
            }
            _ => self.wrong(),
        }
    }
}

/// `text {value:format} text` into its parts.
fn fstring(s: &[char], raw: bool, line: usize, deep: usize) -> Res<Vec<Part>> {
    if deep > 3 {
        return syntax(line, "f-string: expressions nested too deeply");
    }
    let mut out = Vec::new();
    let mut text = Vec::new();
    let mut i = 0;
    let flush = |t: &mut Vec<char>, out: &mut Vec<Part>| -> Res<()> {
        if !t.is_empty() {
            out.push(Part::Text(if raw { t.iter().collect() } else { escapes(t, line)? }));
            t.clear();
        }
        Ok(())
    };
    while i < s.len() {
        match s[i] {
            '{' if s.get(i + 1) == Some(&'{') => {
                text.push('{');
                i += 2;
            }
            '}' if s.get(i + 1) == Some(&'}') => {
                text.push('}');
                i += 2;
            }
            '}' => return syntax(line, "f-string: single '}' is not allowed"),
            '{' => {
                flush(&mut text, &mut out)?;
                let a = i + 1;
                let (mut depth, mut j, mut quote) = (0, a, None);
                // The end of the value: `}`, `:` or `!r` outside brackets and quotes.
                while j < s.len() {
                    match (quote, s[j]) {
                        (Some(q), c) => {
                            if c == q {
                                quote = None;
                            }
                        }
                        (None, c @ ('"' | '\'')) => quote = Some(c),
                        (None, '(' | '[' | '{') => depth += 1,
                        (None, ')' | ']') => depth -= 1,
                        (None, '}') if depth > 0 => depth -= 1,
                        (None, '}' | ':') if depth == 0 => break,
                        (None, '!') if depth == 0 && s.get(j + 1) != Some(&'=') => break,
                        _ => {}
                    }
                    j += 1;
                }
                if j >= s.len() {
                    return syntax(line, "f-string: expecting '}'");
                }
                let mut src: String = s[a..j].iter().collect();
                let trimmed = src.trim_end();
                let shown = (trimmed.ends_with('=') && !trimmed.ends_with("==") && !trimmed.ends_with("!=") && !trimmed.ends_with("<=") && !trimmed.ends_with(">=")).then(|| src.clone());
                if shown.is_some() {
                    src = trimmed[..trimmed.len() - 1].to_string();
                }
                if src.trim().is_empty() {
                    return syntax(line, "f-string: valid expression required before '}'");
                }
                let t = tokens(&format!("({src})")).map_err(|e| PyErr { line, ..e })?.into_iter().map(|t| (t.0, line)).collect();
                let mut p = Parser { t, i: 0, deep: 0, in_def: false, in_loop: false };
                let e = p.expr()?;
                if !matches!(p.peek(), Tok::Newline | Tok::End) {
                    return p.wrong();
                }
                let mut repr = shown.is_some();
                if s[j] == '!' {
                    match s.get(j + 1) {
                        Some('r') => repr = true,
                        Some('s') => repr = false,
                        _ => return syntax(line, "f-string: invalid conversion character"),
                    }
                    j += 2;
                }
                let mut fmt = Vec::new();
                if s.get(j) == Some(&':') {
                    let b = j + 1;
                    let mut depth = 0;
                    j = b;
                    while j < s.len() && (s[j] != '}' || depth > 0) {
                        depth += match s[j] { '{' => 1, '}' => -1, _ => 0 };
                        j += 1;
                    }
                    fmt = fstring(&s[b..j.min(s.len())], raw, line, deep + 1)?;
                }
                if s.get(j) != Some(&'}') {
                    return syntax(line, "f-string: expecting '}'");
                }
                out.push(Part::Val(e, repr && fmt.is_empty(), fmt, shown));
                i = j + 1;
            }
            '\\' if !raw && i + 1 < s.len() => {
                text.extend([s[i], s[i + 1]]);
                i += 2;
            }
            ch => {
                text.push(ch);
                i += 1;
            }
        }
    }
    flush(&mut text, &mut out)?;
    Ok(out)
}

impl Parser {
    /// One expression, alone.
    pub fn one(src: &str) -> Res<Ex> {
        let mut p = Parser { t: tokens(src)?, i: 0, deep: 0, in_def: false, in_loop: false };
        let e = p.exprs()?;
        if matches!(p.peek(), Tok::Newline | Tok::End) { Ok(e) } else { p.wrong() }
    }
}
