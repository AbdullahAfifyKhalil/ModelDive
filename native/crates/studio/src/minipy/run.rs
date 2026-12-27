//! Runs a program: statements, expressions, calls, errors, and the record of its steps.

use super::calls::{kind, len_of, num, Num, Rng};
use super::parse::{self, Def, Do, Ex, For, Part, St};
use super::{err, text, Env, Func, Key, Opts, Outcome, PyErr, Res, Step, Table, Val, HALT};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::time::Instant;

const MOST_STEPS: usize = 800;
const MOST_TEXT: usize = 200_000;
const DEEPEST: usize = 1000;
/// Values one list may hold, and values all lists together may be made of.
const LONGEST: usize = 3_000_000;
const MOST_VALUES: usize = 40_000_000;

pub(super) struct Machine {
    pub globals: Rc<Env>,
    pub out: String,
    pub inputs: std::collections::VecDeque<String>,
    pub rng: Rng,
    ran: u64,
    made: usize,
    line: usize,
    calls: Vec<(Rc<str>, usize)>,
    back: Vec<(String, usize)>,
    handling: Vec<PyErr>,
    steps: Option<Vec<Step>>,
    cut: bool,
    began: Instant,
    limit: f64,
    opts: Opts,
}

pub(super) enum Flow {
    On,
    Break,
    Continue,
    Return(Val),
}

/// Reads the values of something one after the other.
pub(super) enum It {
    List(Rc<RefCell<Vec<Val>>>, usize),
    Vals(std::vec::IntoIter<Val>),
    Range(i128, i128, i128),
    Table(Rc<RefCell<Table>>, usize, usize),
    Once(Rc<(&'static str, Vec<Val>, Option<Cell<usize>>)>, usize),
}

impl It {
    pub fn next(&mut self) -> Res<Option<Val>> {
        Ok(match self {
            It::List(l, i) => {
                *i += 1;
                l.borrow().get(*i - 1).cloned()
            }
            It::Vals(v) => v.next(),
            It::Range(a, b, s) => {
                if (*s > 0 && *a >= *b) || (*s < 0 && *a <= *b) {
                    return Ok(None);
                }
                let v = *a;
                *a = a.saturating_add(*s);
                Some(Val::Int(v))
            }
            It::Table(d, i, n) => {
                let d = d.borrow();
                if d.len() != *n {
                    return err("RuntimeError", "dictionary changed size during iteration");
                }
                while d.rows.get(*i).is_some_and(Option::is_none) {
                    *i += 1;
                }
                *i += 1;
                d.rows.get(*i - 1).and_then(|r| r.as_ref().map(|r| r.0.clone()))
            }
            It::Once(v, i) => {
                // Shared: what one reader took is gone for the next.
                let at = v.2.as_ref().map_or(*i, Cell::get);
                *i = at + 1;
                if let Some(c) = &v.2 {
                    c.set(at + 1);
                }
                v.1.get(at).cloned()
            }
        })
    }
}

pub(super) fn items(name: &'static str, v: Vec<Val>, once: bool) -> Val {
    Val::Items(Rc::new((name, v, once.then(|| Cell::new(0)))))
}
pub(super) fn list(v: Vec<Val>) -> Val {
    Val::List(Rc::new(RefCell::new(v)))
}

impl Env {
    fn new(def: Option<Rc<Def>>, up: Option<Rc<Env>>, comp: bool) -> Rc<Env> {
        Rc::new(Env { vars: RefCell::default(), def, up, comp })
    }
    fn get(&self, n: &str) -> Option<Val> {
        self.vars.borrow().iter().find(|v| &*v.0 == n).map(|v| v.1.clone())
    }
    fn put(&self, n: &Rc<str>, v: Val) {
        let mut vars = self.vars.borrow_mut();
        match vars.iter_mut().find(|x| x.0 == *n) {
            Some(x) => {
                // The old value is let go after the borrow ends.
                let old = std::mem::replace(&mut x.1, v);
                drop(vars);
                drop(old);
            }
            None => vars.push((n.clone(), v)),
        }
    }
}

pub(super) fn program(src: &str, opts: &Opts) -> Outcome {
    let began = Instant::now();
    let globals = Env::new(None, None, false);
    globals.put(&"__name__".into(), Val::Str("__main__".into()));
    let mut m = Machine {
        globals: globals.clone(),
        out: String::new(),
        inputs: opts.inputs.iter().cloned().collect(),
        rng: Rng::from_clock(),
        ran: 0,
        made: 0,
        line: 0,
        calls: Vec::new(),
        back: Vec::new(),
        handling: Vec::new(),
        steps: opts.watch.then(Vec::new),
        cut: false,
        began,
        limit: if opts.seconds > 0.0 { opts.seconds } else { 10.0 },
        opts: opts.clone(),
    };
    let mut o = Outcome::default();
    match parse::program(src) {
        Err(e) => o.err = Some(e),
        Ok(code) => {
            match m.block(&code, &globals) {
                Err(e) if e.kind == "SystemExit" => {}
                Err(e) => o.err = Some(e),
                Ok(_) => {}
            }
            o.back = std::mem::take(&mut m.back);
            // The last picture: everything ran.
            if o.err.is_none() {
                m.record(0, &globals);
            }
            o.steps = m.steps.take().unwrap_or_default();
            o.vars = globals.vars.borrow().iter().filter(|v| shown(v)).map(|(n, v)| (n.to_string(), kind(v).to_string(), text::repr(v, 400))).collect();
            if o.err.is_none() {
                let printed = m.out.len();
                for q in &opts.asks {
                    m.began = Instant::now();
                    m.ran = 0;
                    o.answers.push(parse::Parser::one(q).and_then(|e| m.eval(&e, &globals)).map(|v| text::repr(&v, 2000)));
                }
                m.out.truncate(printed);
            }
            // Functions hold the program's names and those hold the functions: let go by hand.
            let all = std::mem::take(&mut *globals.vars.borrow_mut());
            drop(all);
        }
    }
    o.out = std::mem::take(&mut m.out);
    o.cut = m.cut;
    o.ran = m.ran;
    o.seconds = began.elapsed().as_secs_f64();
    o
}

fn shown(v: &(Rc<str>, Val)) -> bool {
    &*v.0 != "__name__" && !matches!(v.1, Val::Func(_) | Val::Builtin(_) | Val::Module(_) | Val::Method(..))
}

impl Machine {
    /// `n` more values were made at once.
    pub fn room(&mut self, n: usize) -> Res<()> {
        self.made = self.made.saturating_add(if n > 64 { n } else { 0 });
        if n > LONGEST || self.made > MOST_VALUES {
            return err("MemoryError", "this program makes more values than the Code lab holds");
        }
        Ok(())
    }
    fn tick(&mut self) -> Res<()> {
        self.ran += 1;
        if self.ran.is_multiple_of(2048) {
            if self.opts.stop.load(Ordering::Relaxed) {
                return err(HALT, "stopped");
            }
            if self.began.elapsed().as_secs_f64() > self.limit {
                return err(HALT, "time");
            }
        }
        Ok(())
    }
    pub fn say(&mut self, s: &str) -> Res<()> {
        if self.out.len() + s.len() > MOST_TEXT {
            let left = MOST_TEXT.saturating_sub(self.out.len());
            self.out.extend(s.chars().take(left / 4));
            return err(HALT, "text");
        }
        self.out.push_str(s);
        Ok(())
    }
    fn record(&mut self, line: usize, env: &Rc<Env>) {
        let Some(steps) = &mut self.steps else { return };
        if steps.len() >= MOST_STEPS {
            self.cut = true;
            return;
        }
        let vars = env.vars.borrow().iter().filter(|v| shown(v)).take(24).map(|(n, v)| (n.to_string(), text::repr(v, 120))).collect();
        steps.push(Step { line, inside: self.calls.last().map_or(String::new(), |c| c.0.to_string()), vars, printed: self.out.len() });
    }

    fn block(&mut self, b: &[St], env: &Rc<Env>) -> Res<Flow> {
        for s in b {
            self.line = s.line;
            // `while` and `for` record each round themselves.
            if self.steps.is_some() && !matches!(s.kind, Do::While(..) | Do::For(..)) {
                self.record(s.line, env);
            }
            let r = self.tick().and_then(|()| self.statement(s, env)).map_err(|e| PyErr { line: if e.line == 0 { self.line } else { e.line }, ..e })?;
            if !matches!(r, Flow::On) {
                return Ok(r);
            }
        }
        Ok(Flow::On)
    }

    fn statement(&mut self, s: &St, env: &Rc<Env>) -> Res<Flow> {
        match &s.kind {
            Do::Expr(e) => {
                self.eval(e, env)?;
            }
            Do::Assign(to, e) => {
                let v = self.eval(e, env)?;
                for t in to {
                    self.assign(t, v.clone(), env)?;
                }
            }
            Do::Aug(to, op, e) => match to {
                Ex::Index(o, i) => {
                    let (o, i) = (self.eval(o, env)?, self.eval(i, env)?);
                    let was = self.index(&o, &i)?;
                    let by = self.eval(e, env)?;
                    let v = self.aug(op, was, by)?;
                    self.put(&o, &i, v)?;
                }
                _ => {
                    let was = self.eval(to, env)?;
                    let by = self.eval(e, env)?;
                    let v = self.aug(op, was, by)?;
                    self.assign(to, v, env)?;
                }
            },
            Do::If(arms, rest) => {
                for (k, (line, q, b)) in arms.iter().enumerate() {
                    self.line = *line;
                    if k > 0 {
                        self.record(*line, env);
                    }
                    if self.truth(q, env)? {
                        return self.block(b, env);
                    }
                }
                return self.block(rest, env);
            }
            Do::While(q, b, rest) => loop {
                self.line = s.line;
                self.record(s.line, env);
                self.tick()?;
                if !self.truth(q, env)? {
                    return self.block(rest, env);
                }
                match self.block(b, env)? {
                    Flow::Break => break,
                    r @ Flow::Return(_) => return Ok(r),
                    _ => {}
                }
            },
            Do::For(to, from, b, rest) => {
                self.record(s.line, env);
                let v = self.eval(from, env)?;
                let mut it = self.iter(&v)?;
                loop {
                    self.line = s.line;
                    let Some(v) = it.next()? else { return self.block(rest, env) };
                    self.assign(to, v, env)?;
                    match self.block(b, env)? {
                        Flow::Break => break,
                        r @ Flow::Return(_) => return Ok(r),
                        _ => {}
                    }
                    self.tick()?;
                    self.record(s.line, env);
                }
            }
            Do::Def(d) => {
                let f = self.func(d, env)?;
                self.set(&d.name, f, env);
            }
            Do::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e, env)?,
                    None => Val::None,
                };
                return Ok(Flow::Return(v));
            }
            Do::Try(body, catches, rest, last) => {
                let depth = self.calls.len();
                let r = match self.block(body, env) {
                    Err(e) if e.kind != HALT => match catches.iter().find(|c| c.kinds.is_empty() || c.kinds.iter().any(|k| fits(&e.kind, k))) {
                        Some(c) => {
                            self.calls.truncate(depth);
                            self.back.clear();
                            if let Some(n) = &c.to {
                                self.set(n, Val::Exc(Rc::new((e.kind.clone(), e.msg.clone()))), env);
                            }
                            self.handling.push(e);
                            let r = self.block(&c.body, env);
                            self.handling.pop();
                            if let Some(n) = &c.to {
                                self.forget(n, env);
                            }
                            r
                        }
                        None => Err(e),
                    },
                    Ok(Flow::On) => self.block(rest, env),
                    r => r,
                };
                if r.as_ref().is_err_and(|e| e.kind == HALT) {
                    return r;
                }
                // What `finally` itself returns or raises wins over what came before.
                let line = self.line;
                match self.block(last, env)? {
                    Flow::On => {
                        self.line = line;
                        return r;
                    }
                    f => return Ok(f),
                }
            }
            Do::Raise(e) => {
                let Some(e) = e else {
                    return match self.handling.last() {
                        Some(e) => Err(e.clone()),
                        None => err("RuntimeError", "No active exception to reraise"),
                    };
                };
                return match self.eval(e, env)? {
                    Val::Exc(x) => err(&x.0, x.1.clone()),
                    Val::Builtin(n) if super::calls::is_error(n) => err(n, ""),
                    _ => err("TypeError", "exceptions must derive from BaseException"),
                };
            }
            Do::Assert(q, m) => {
                if !self.truth(q, env)? {
                    let m = match m {
                        Some(m) => text::plain(&self.eval(m, env)?),
                        None => String::new(),
                    };
                    return err("AssertionError", m);
                }
            }
            Do::Import(v) => {
                for (m, to) in v {
                    let m = super::calls::module(m)?;
                    self.set(to, Val::Module(m), env);
                }
            }
            Do::From(m, v) => {
                let m = super::calls::module(m)?;
                for (n, to) in v {
                    let Some(x) = super::calls::member(m, n) else { return err("ImportError", format!("cannot import name '{n}' from '{m}'")) };
                    self.set(to, x, env);
                }
            }
            Do::Del(v) => {
                for e in v {
                    match e {
                        Ex::Name(n) => {
                            self.name(n, env)?;
                            self.forget(n, env);
                        }
                        Ex::Index(o, i) => {
                            let (o, i) = (self.eval(o, env)?, self.eval(i, env)?);
                            self.take(&o, &i)?;
                        }
                        Ex::Slice(o, p) => {
                            let o = self.eval(o, env)?;
                            let Val::List(l) = &o else { return err("TypeError", format!("'{}' object does not support item deletion", kind(&o))) };
                            let at = self.cut(p, l.borrow().len(), env)?;
                            let mut i = 0;
                            let gone: std::collections::HashSet<usize> = at.into_iter().collect();
                            l.borrow_mut().retain(|_| {
                                i += 1;
                                !gone.contains(&(i - 1))
                            });
                        }
                        _ => return err("SyntaxError", "this cannot be deleted"),
                    }
                }
            }
            Do::Break => return Ok(Flow::Break),
            Do::Continue => return Ok(Flow::Continue),
            Do::Global(_) | Do::Pass => {}
        }
        Ok(Flow::On)
    }

    // ---- names ----

    fn name(&mut self, n: &Rc<str>, env: &Rc<Env>) -> Res<Val> {
        let mut e = env;
        loop {
            if let Some(v) = e.get(n) {
                return Ok(v);
            }
            if e.def.as_ref().is_some_and(|d| d.own.contains(n)) {
                return err("UnboundLocalError", format!("cannot access local variable '{n}' where it is not associated with a value"));
            }
            match &e.up {
                Some(up) => e = up,
                None => break,
            }
        }
        if let Some(b) = super::calls::builtin(n) {
            return Ok(b);
        }
        let mut near: Vec<String> = super::calls::names().map(String::from).collect();
        let mut e = Some(env);
        while let Some(x) = e {
            near.extend(x.vars.borrow().iter().map(|v| v.0.to_string()));
            e = x.up.as_ref();
        }
        if super::calls::module(n).is_ok() {
            return err("NameError", format!("name '{n}' is not defined. Did you forget to import '{n}'?"));
        }
        let hint = super::calls::nearest(n, near.iter().map(String::as_str)).map_or(String::new(), |m| format!(". Did you mean: '{m}'?"));
        err("NameError", format!("name '{n}' is not defined{hint}"))
    }
    fn set(&mut self, n: &Rc<str>, v: Val, env: &Rc<Env>) {
        if env.comp || env.def.as_ref().is_some_and(|d| d.own.contains(n)) { env.put(n, v) } else { self.globals.put(n, v) }
    }
    fn forget(&mut self, n: &Rc<str>, env: &Rc<Env>) {
        let e = if env.def.as_ref().is_some_and(|d| d.own.contains(n)) { env } else { &self.globals };
        let old: Vec<_> = {
            let mut v = e.vars.borrow_mut();
            let at = v.iter().position(|x| x.0 == *n);
            at.map(|i| v.remove(i)).into_iter().collect()
        };
        drop(old);
    }

    pub fn assign(&mut self, to: &Ex, v: Val, env: &Rc<Env>) -> Res<()> {
        match to {
            Ex::Name(n) => self.set(n, v, env),
            Ex::Index(o, i) => {
                let (o, i) = (self.eval(o, env)?, self.eval(i, env)?);
                self.put(&o, &i, v)?;
            }
            Ex::Slice(o, p) => {
                let o = self.eval(o, env)?;
                let Val::List(l) = &o else { return err("TypeError", format!("'{}' object does not support item assignment", kind(&o))) };
                let new = self.collect(&v)?;
                let n = l.borrow().len();
                let at = self.cut(p, n, env)?;
                if p[2].is_none() {
                    // The place of an empty cut is where it begins.
                    let a = match (&p[0], at.first()) {
                        (_, Some(a)) => *a,
                        (Some(e), None) => match self.eval(e, env)? {
                            Val::Int(i) => (if i < 0 { i + n as i128 } else { i }).clamp(0, n as i128) as usize,
                            _ => 0,
                        },
                        _ => 0,
                    };
                    self.room(n + new.len())?;
                    let old: Vec<Val> = l.borrow_mut().splice(a..a + at.len(), new).collect();
                    drop(old);
                } else if at.len() == new.len() {
                    for (i, v) in at.into_iter().zip(new) {
                        l.borrow_mut()[i] = v;
                    }
                } else {
                    return err("ValueError", format!("attempt to assign sequence of size {} to extended slice of size {}", new.len(), at.len()));
                }
            }
            Ex::Tuple(t) | Ex::List(t) => {
                let v = match self.iter(&v) {
                    Ok(_) => self.collect(&v)?,
                    Err(_) => return err("TypeError", format!("cannot unpack non-iterable {} object", kind(&v))),
                };
                let star = t.iter().position(|e| matches!(e, Ex::Star(_)));
                let need = t.len() - usize::from(star.is_some());
                if v.len() < need {
                    return err("ValueError", format!("not enough values to unpack (expected {}{need}, got {})", if star.is_some() { "at least " } else { "" }, v.len()));
                }
                if star.is_none() && v.len() > need {
                    return err("ValueError", format!("too many values to unpack (expected {need})"));
                }
                let many = v.len() - need;
                let mut it = v.into_iter();
                for e in t {
                    match e {
                        Ex::Star(e) => {
                            let v = it.by_ref().take(many).collect();
                            self.assign(e, list(v), env)?;
                        }
                        e => {
                            let v = it.next().unwrap_or(Val::None);
                            self.assign(e, v, env)?;
                        }
                    }
                }
            }
            _ => return err("SyntaxError", "cannot assign here"),
        }
        Ok(())
    }

    // ---- expressions ----

    fn truth(&mut self, e: &Ex, env: &Rc<Env>) -> Res<bool> {
        Ok(is_true(&self.eval(e, env)?))
    }

    pub fn eval(&mut self, e: &Ex, env: &Rc<Env>) -> Res<Val> {
        Ok(match e {
            Ex::None => Val::None,
            Ex::Bool(b) => Val::Bool(*b),
            Ex::Int(i) => Val::Int(*i),
            Ex::Float(f) => Val::Float(*f),
            Ex::Str(s) => Val::Str(s.clone()),
            Ex::Name(n) => self.name(n, env)?,
            Ex::List(v) => list(self.many(v, env)?),
            Ex::Tuple(v) => Val::Tuple(self.many(v, env)?.into()),
            Ex::Set(v) => {
                let v = self.many(v, env)?;
                self.set_of(v)?
            }
            Ex::Dict(v) => {
                let mut t = Table::default();
                for (k, v) in v {
                    let k = self.eval(k, env)?;
                    let v = self.eval(v, env)?;
                    t.put(key(&k)?, k, v);
                }
                Val::Dict(Rc::new(RefCell::new(t)))
            }
            Ex::Star(_) => return err("SyntaxError", "can't use starred expression here"),
            Ex::Bin(op, a, b) => {
                let a = self.eval(a, env)?;
                let b = self.eval(b, env)?;
                self.bin(op, &a, &b)?
            }
            Ex::Neg(a) => match self.eval(a, env)? {
                Val::Float(f) => Val::Float(-f),
                v => match num(&v) {
                    Some(Num::I(i)) => Val::Int(i.checked_neg().map_or_else(big, Ok)?),
                    _ => return err("TypeError", format!("bad operand type for unary -: '{}'", kind(&v))),
                },
            },
            Ex::Pos(a) => match self.eval(a, env)? {
                Val::Bool(b) => Val::Int(b.into()),
                v @ (Val::Int(_) | Val::Float(_)) => v,
                v => return err("TypeError", format!("bad operand type for unary +: '{}'", kind(&v))),
            },
            Ex::Inv(a) => match self.eval(a, env)? {
                Val::Int(i) => Val::Int(!i),
                Val::Bool(b) => Val::Int(!i128::from(b)),
                v => return err("TypeError", format!("bad operand type for unary ~: '{}'", kind(&v))),
            },
            Ex::Not(a) => Val::Bool(!self.truth(a, env)?),
            Ex::And(a, b) => {
                let a = self.eval(a, env)?;
                if is_true(&a) { self.eval(b, env)? } else { a }
            }
            Ex::Or(a, b) => {
                let a = self.eval(a, env)?;
                if is_true(&a) { a } else { self.eval(b, env)? }
            }
            Ex::Cmp(a, v) => {
                let mut a = self.eval(a, env)?;
                for (op, b) in v {
                    let b = self.eval(b, env)?;
                    if !self.compare(op, &a, &b)? {
                        return Ok(Val::Bool(false));
                    }
                    a = b;
                }
                Val::Bool(true)
            }
            Ex::If(q, a, b) => {
                if self.truth(q, env)? {
                    self.eval(a, env)?
                } else {
                    self.eval(b, env)?
                }
            }
            Ex::Call(f, a, k) => {
                self.tick()?;
                // `a.b(…)`: no need to make the method a value first.
                let (on, f) = match &**f {
                    Ex::Attr(o, n) => match self.eval(o, env)? {
                        Val::Module(m) => (None, self.attr(&Val::Module(m), n)?),
                        o => (Some((o, n)), Val::None),
                    },
                    f => (None, self.eval(f, env)?),
                };
                let args = self.many(a, env)?;
                let mut named = Vec::with_capacity(k.len());
                for (n, e) in k {
                    named.push((n.clone(), self.eval(e, env)?));
                }
                match on {
                    Some((o, n)) => self.method(&o, n, args, named)?,
                    None => self.call(&f, args, named)?,
                }
            }
            Ex::Attr(o, n) => {
                let o = self.eval(o, env)?;
                self.attr(&o, n)?
            }
            Ex::Index(o, i) => {
                let o = self.eval(o, env)?;
                let i = self.eval(i, env)?;
                self.index(&o, &i)?
            }
            Ex::Slice(o, p) => {
                let o = self.eval(o, env)?;
                match &o {
                    Val::List(l) => {
                        let at = self.cut(p, l.borrow().len(), env)?;
                        self.room(at.len())?;
                        let l = l.borrow();
                        list(at.into_iter().filter_map(|i| l.get(i).cloned()).collect())
                    }
                    Val::Tuple(t) => Val::Tuple(self.cut(p, t.len(), env)?.into_iter().map(|i| t[i].clone()).collect()),
                    Val::Str(s) => {
                        let c: Vec<char> = s.chars().collect();
                        self.room(c.len() / 16)?;
                        Val::Str(self.cut(p, c.len(), env)?.into_iter().map(|i| c[i]).collect::<String>().into())
                    }
                    Val::Range(a, _, s) => {
                        let at = self.cut(p, len_of(&o).unwrap_or(0), env)?;
                        let step = if at.len() > 1 { (at[1] as i128 - at[0] as i128) * s } else { *s };
                        let from = at.first().map_or(*a, |i| a + *i as i128 * s);
                        Val::Range(from, from + step * at.len() as i128, step)
                    }
                    _ => return err("TypeError", format!("'{}' object is not subscriptable", kind(&o))),
                }
            }
            Ex::Lambda(d) => self.func(d, env)?,
            Ex::Comp(k, e, v, fors) => {
                let inner = Env::new(None, Some(env.clone()), true);
                let (mut out, mut t) = (Vec::new(), Table::default());
                self.comp(*k, e, v.as_deref(), fors, env, &inner, &mut out, &mut t)?;
                match k {
                    'l' => list(out),
                    'g' => items("generator", out, true),
                    's' => Val::Set(Rc::new(RefCell::new(t))),
                    _ => Val::Dict(Rc::new(RefCell::new(t))),
                }
            }
            Ex::FStr(parts) => Val::Str(self.fstring(parts, env)?.into()),
        })
    }

    fn fstring(&mut self, parts: &[Part], env: &Rc<Env>) -> Res<String> {
        let mut s = String::new();
        for p in parts {
            match p {
                Part::Text(t) => s.push_str(t),
                Part::Val(e, repr, fmt, src) => {
                    if let Some(src) = src {
                        s.push_str(src);
                    }
                    let v = self.eval(e, env)?;
                    if *repr {
                        s.push_str(&text::repr(&v, usize::MAX));
                    } else {
                        let f = self.fstring(fmt, env)?;
                        s.push_str(&text::format(&v, &f)?);
                    }
                }
            }
        }
        Ok(s)
    }

    #[allow(clippy::too_many_arguments)]
    fn comp(&mut self, k: char, e: &Ex, v: Option<&Ex>, fors: &[For], outer: &Rc<Env>, env: &Rc<Env>, out: &mut Vec<Val>, t: &mut Table) -> Res<()> {
        let Some((f, rest)) = fors.split_first() else {
            let a = self.eval(e, env)?;
            match (k, v) {
                ('l' | 'g', _) => {
                    out.push(a);
                    if out.len() > LONGEST {
                        return self.room(out.len());
                    }
                }
                (_, v) => {
                    let v = match v {
                        Some(v) => self.eval(v, env)?,
                        None => Val::None,
                    };
                    t.put(key(&a)?, a, v);
                }
            }
            return Ok(());
        };
        let from = self.eval(&f.from, outer)?;
        let mut it = self.iter(&from)?;
        'next: while let Some(x) = it.next()? {
            self.tick()?;
            self.assign(&f.to, x, env)?;
            for q in &f.ifs {
                if !self.truth(q, env)? {
                    continue 'next;
                }
            }
            self.comp(k, e, v, rest, env, env, out, t)?;
        }
        Ok(())
    }

    fn many(&mut self, v: &[Ex], env: &Rc<Env>) -> Res<Vec<Val>> {
        let mut out = Vec::with_capacity(v.len());
        for e in v {
            match e {
                Ex::Star(e) => {
                    let v = self.eval(e, env)?;
                    out.extend(self.collect(&v)?);
                }
                e => out.push(self.eval(e, env)?),
            }
        }
        Ok(out)
    }

    // ---- calls ----

    fn func(&mut self, d: &Rc<Def>, env: &Rc<Env>) -> Res<Val> {
        let mut defaults = Vec::new();
        for (_, e) in &d.args {
            defaults.push(match e {
                Some(e) => Some(self.eval(e, env)?),
                None => None,
            });
        }
        Ok(Val::Func(Rc::new(Func { def: d.clone(), defaults, env: env.clone() })))
    }

    pub fn call(&mut self, f: &Val, args: Vec<Val>, named: Vec<(Rc<str>, Val)>) -> Res<Val> {
        match f {
            Val::Func(f) => self.enter(f, args, named),
            Val::Builtin(n) => self.builtin(n, args, named),
            Val::Method(o, n) => match (&**o, args.split_first()) {
                // `str.lower` as a function: the first value is the text.
                (Val::Builtin(_), Some((o, rest))) => self.method(o, n, rest.to_vec(), named),
                (o, _) => self.method(o, n, args, named),
            },
            _ => err("TypeError", format!("'{}' object is not callable", kind(f))),
        }
    }

    fn enter(&mut self, f: &Rc<Func>, args: Vec<Val>, named: Vec<(Rc<str>, Val)>) -> Res<Val> {
        let d = &f.def;
        let name = &d.name;
        if self.calls.len() >= DEEPEST - 10 {
            return err("RecursionError", "maximum recursion depth exceeded");
        }
        let (given, most) = (args.len(), d.args.len());
        let mut slots: Vec<Option<Val>> = vec![None; most];
        let mut rest = Vec::new();
        for (i, a) in args.into_iter().enumerate() {
            if i < most {
                slots[i] = Some(a);
            } else {
                rest.push(a);
            }
        }
        if !rest.is_empty() && d.rest.is_none() {
            let least = f.defaults.iter().filter(|d| d.is_none()).count();
            let takes = if least < most { format!("from {least} to {most} positional arguments") } else { format!("{most} positional argument{}", if most == 1 { "" } else { "s" }) };
            return err("TypeError", format!("{name}() takes {takes} but {given} {} given", if given == 1 { "was" } else { "were" }));
        }
        for (n, v) in named {
            match d.args.iter().position(|a| a.0 == n) {
                Some(i) if slots[i].is_some() => return err("TypeError", format!("{name}() got multiple values for argument '{n}'")),
                Some(i) => slots[i] = Some(v),
                None => return err("TypeError", format!("{name}() got an unexpected keyword argument '{n}'")),
            }
        }
        let missing: Vec<String> = (0..most).filter(|&i| slots[i].is_none() && f.defaults[i].is_none()).map(|i| format!("'{}'", d.args[i].0)).collect();
        if let Some((last, first)) = missing.split_last() {
            let all = match first.len() {
                0 => last.clone(),
                1 => format!("{} and {last}", first[0]),
                _ => format!("{}, and {last}", first.join(", ")),
            };
            return err("TypeError", format!("{name}() missing {} required positional argument{}: {all}", missing.len(), if missing.len() == 1 { "" } else { "s" }));
        }
        let env = Env::new(Some(d.clone()), Some(f.env.clone()), false);
        {
            let mut vars = env.vars.borrow_mut();
            for (i, s) in slots.into_iter().enumerate() {
                vars.push((d.args[i].0.clone(), s.or_else(|| f.defaults[i].clone()).unwrap_or(Val::None)));
            }
            if let Some(r) = &d.rest {
                vars.push((r.clone(), Val::Tuple(rest.into())));
            }
        }
        let line = self.line;
        self.calls.push((name.clone(), line));
        let r = self.block(&d.body, &env);
        self.calls.pop();
        match r {
            Ok(r) => {
                self.line = line;
                Ok(if let Flow::Return(v) = r { v } else { Val::None })
            }
            Err(e) => {
                if self.back.len() < 40 {
                    self.back.insert(0, (name.to_string(), line));
                }
                Err(e)
            }
        }
    }

    // ---- reading and changing values ----

    pub fn iter(&mut self, v: &Val) -> Res<It> {
        Ok(match v {
            Val::List(l) => It::List(l.clone(), 0),
            Val::Tuple(t) => It::Vals(t.iter().cloned().collect::<Vec<_>>().into_iter()),
            Val::Str(s) => {
                self.room(s.len() / 4)?;
                It::Vals(s.chars().map(|c| Val::Str(c.encode_utf8(&mut [0; 4]).into())).collect::<Vec<_>>().into_iter())
            }
            Val::Dict(d) => It::Table(d.clone(), 0, d.borrow().len()),
            Val::Set(_) => It::Vals(super::calls::members(v).into_iter()),
            Val::Range(a, b, s) => It::Range(*a, *b, *s),
            Val::Items(i) => It::Once(i.clone(), 0),
            _ => return err("TypeError", format!("'{}' object is not iterable", kind(v))),
        })
    }
    /// All its values.
    pub fn collect(&mut self, v: &Val) -> Res<Vec<Val>> {
        if let Some(n) = len_of(v) {
            self.room(n)?;
        }
        if let Val::List(l) = v {
            return Ok(l.borrow().clone());
        }
        let mut it = self.iter(v)?;
        let mut out = Vec::new();
        while let Some(x) = it.next()? {
            out.push(x);
        }
        Ok(out)
    }
    pub fn set_of(&mut self, v: Vec<Val>) -> Res<Val> {
        let mut t = Table::default();
        for x in v {
            t.put(key(&x)?, x, Val::None);
        }
        Ok(Val::Set(Rc::new(RefCell::new(t))))
    }

    fn spot(o: &Val, i: &Val, n: usize) -> Res<usize> {
        let name = kind(o);
        let Some(Num::I(k)) = num(i) else {
            return err("TypeError", if name == "str" { format!("string indices must be integers, not '{}'", kind(i)) } else { format!("{name} indices must be integers or slices, not {}", kind(i)) });
        };
        let at = if k < 0 { k + n as i128 } else { k };
        if at < 0 || at >= n as i128 {
            return err("IndexError", format!("{} index out of range", if name == "str" { "string" } else { name }));
        }
        Ok(at as usize)
    }

    pub fn index(&mut self, o: &Val, i: &Val) -> Res<Val> {
        match o {
            Val::List(l) => {
                let l = l.borrow();
                Ok(l[Self::spot(o, i, l.len())?].clone())
            }
            Val::Tuple(t) => Ok(t[Self::spot(o, i, t.len())?].clone()),
            Val::Str(s) => {
                let at = Self::spot(o, i, if s.is_ascii() { s.len() } else { s.chars().count() })?;
                let c = if s.is_ascii() { s.as_bytes()[at] as char } else { s.chars().nth(at).unwrap_or(' ') };
                Ok(Val::Str(c.encode_utf8(&mut [0; 4]).into()))
            }
            Val::Range(a, _, s) => {
                let n = len_of(o).unwrap_or(0);
                let at = Self::spot(&Val::Range(0, 0, 1), i, n).map_err(|e| PyErr { msg: e.msg.replace("range index", "range object index"), ..e })?;
                Ok(Val::Int(a + at as i128 * s))
            }
            Val::Dict(d) => match d.borrow().get(&key(i)?) {
                Some(v) => Ok(v.clone()),
                None => err("KeyError", text::repr(i, 300)),
            },
            _ => err("TypeError", format!("'{}' object is not subscriptable", kind(o))),
        }
    }
    fn put(&mut self, o: &Val, i: &Val, v: Val) -> Res<()> {
        match o {
            Val::List(l) => {
                let n = l.borrow().len();
                let at = Self::spot(o, i, n).map_err(|e| PyErr { msg: e.msg.replace("list index", "list assignment index"), ..e })?;
                let old = std::mem::replace(&mut l.borrow_mut()[at], v);
                drop(old);
                Ok(())
            }
            Val::Dict(d) => {
                let k = key(i)?;
                d.borrow_mut().put(k, i.clone(), v);
                Ok(())
            }
            _ => err("TypeError", format!("'{}' object does not support item assignment", kind(o))),
        }
    }
    fn take(&mut self, o: &Val, i: &Val) -> Res<()> {
        match o {
            Val::List(l) => {
                let n = l.borrow().len();
                let at = Self::spot(o, i, n).map_err(|e| PyErr { msg: e.msg.replace("list index", "list assignment index"), ..e })?;
                let old = l.borrow_mut().remove(at);
                drop(old);
                Ok(())
            }
            Val::Dict(d) => {
                let k = key(i)?;
                let old = d.borrow_mut().remove(&k);
                if old.is_some() { Ok(()) } else { err("KeyError", text::repr(i, 300)) }
            }
            _ => err("TypeError", format!("'{}' object doesn't support item deletion", kind(o))),
        }
    }
    /// The places `[a:b:c]` stands for, in a row of `n`.
    fn cut(&mut self, p: &[Option<Box<Ex>>; 3], n: usize, env: &Rc<Env>) -> Res<Vec<usize>> {
        let mut at = [None; 3];
        for (i, e) in p.iter().enumerate() {
            if let Some(e) = e {
                let v = self.eval(e, env)?;
                at[i] = match (&v, num(&v)) {
                    (Val::None, _) => None,
                    (_, Some(Num::I(k))) => Some(k),
                    _ => return err("TypeError", "slice indices must be integers or None or have an __index__ method"),
                };
            }
        }
        let n = n as i128;
        let step = at[2].unwrap_or(1);
        if step == 0 {
            return err("ValueError", "slice step cannot be zero");
        }
        let (lo, hi) = if step > 0 { (0, n) } else { (-1, n - 1) };
        let fix = |v: Option<i128>, none: i128| v.map_or(none, |v| (if v < 0 { v.saturating_add(n) } else { v }).clamp(lo, hi));
        let (a, b) = if step > 0 { (fix(at[0], 0), fix(at[1], n)) } else { (fix(at[0], n - 1), at[1].map_or(-1, |_| fix(at[1], -1))) };
        let mut out = Vec::new();
        let mut i = a;
        while (step > 0 && i < b) || (step < 0 && i > b) {
            out.push(i as usize);
            i = i.saturating_add(step);
        }
        Ok(out)
    }

    // ---- operators ----

    fn aug(&mut self, op: &'static str, a: Val, b: Val) -> Res<Val> {
        match (&a, op, &b) {
            // The same list grows: every name for it sees that.
            (Val::List(l), "+", _) => {
                let more = self.collect(&b)?;
                self.room(l.borrow().len() + more.len())?;
                l.borrow_mut().extend(more);
                Ok(a)
            }
            (Val::Set(x), "|" | "-" | "&" | "^", Val::Set(_)) => {
                let Val::Set(new) = self.bin(op, &a, &b)? else { return Ok(a) };
                let new = new.take();
                let old = x.replace(new);
                drop(old);
                Ok(a)
            }
            _ => match self.bin(op, &a, &b) {
                Err(e) if e.msg.starts_with("unsupported operand") => Err(PyErr { msg: e.msg.replacen(&format!("for {op}:"), &format!("for {op}=:"), 1), ..e }),
                r => r,
            },
        }
    }

    pub fn bin(&mut self, op: &'static str, a: &Val, b: &Val) -> Res<Val> {
        if let (Some(x), Some(y)) = (num(a), num(b)) {
            if let (Val::Bool(x), Val::Bool(y), "&" | "|" | "^") = (a, b, op) {
                return Ok(Val::Bool(match op { "&" => x & y, "|" => x | y, _ => x ^ y }));
            }
            return arithmetic(op, x, y).unwrap_or_else(|| unsupported(op, a, b));
        }
        match (op, a, b) {
            ("+", Val::Str(x), Val::Str(y)) => {
                self.room((x.len() + y.len()) / 16)?;
                Ok(Val::Str(format!("{x}{y}").into()))
            }
            ("+", Val::List(x), Val::List(y)) => {
                self.room(x.borrow().len() + y.borrow().len())?;
                Ok(list(x.borrow().iter().chain(y.borrow().iter()).cloned().collect()))
            }
            ("+", Val::Tuple(x), Val::Tuple(y)) => {
                self.room(x.len() + y.len())?;
                Ok(Val::Tuple(x.iter().chain(y.iter()).cloned().collect()))
            }
            ("+", Val::Str(_) | Val::List(_) | Val::Tuple(_), _) => err("TypeError", format!("can only concatenate {0} (not \"{1}\") to {0}", kind(a), kind(b))),
            ("*", Val::Str(_) | Val::List(_) | Val::Tuple(_), _) | ("*", _, Val::Str(_) | Val::List(_) | Val::Tuple(_)) => {
                let (row, n) = if matches!(a, Val::Str(_) | Val::List(_) | Val::Tuple(_)) { (a, b) } else { (b, a) };
                let Some(Num::I(n)) = num(n) else { return err("TypeError", format!("can't multiply sequence by non-int of type '{}'", kind(n))) };
                let n = usize::try_from(n.max(0)).unwrap_or(usize::MAX);
                match row {
                    Val::Str(s) => {
                        self.room(s.len().saturating_mul(n) / 16)?;
                        Ok(Val::Str(s.repeat(n).into()))
                    }
                    Val::List(l) => {
                        let l = l.borrow();
                        self.room(l.len().saturating_mul(n))?;
                        Ok(list(if l.is_empty() { Vec::new() } else { std::iter::repeat_n(&*l, n).flatten().cloned().collect() }))
                    }
                    Val::Tuple(l) => {
                        self.room(l.len().saturating_mul(n))?;
                        Ok(Val::Tuple(if l.is_empty() { Vec::new() } else { std::iter::repeat_n(l, n).flat_map(|l| l.iter()).cloned().collect() }.into()))
                    }
                    _ => unsupported(op, a, b),
                }
            }
            ("%", Val::Str(s), _) => {
                let v = if let Val::Tuple(t) = b { t.to_vec() } else { vec![b.clone()] };
                Ok(Val::Str(super::calls::percent(s, &v)?.into()))
            }
            ("|" | "&" | "-" | "^", Val::Set(x), Val::Set(y)) => {
                let (x, y) = (x.borrow(), y.borrow());
                let mut t = Table::default();
                for (v, _) in x.iter() {
                    let k = key(v)?;
                    let there = y.get(&k).is_some();
                    if match op { "|" => true, "&" => there, _ => !there } {
                        t.put(k, v.clone(), Val::None);
                    }
                }
                if matches!(op, "|" | "^") {
                    for (v, _) in y.iter() {
                        let k = key(v)?;
                        if op == "|" || x.get(&k).is_none() {
                            t.put(k, v.clone(), Val::None);
                        }
                    }
                }
                Ok(Val::Set(Rc::new(RefCell::new(t))))
            }
            ("|", Val::Dict(x), Val::Dict(y)) => {
                let mut t = Table::default();
                for (k, v) in x.borrow().iter().chain(y.borrow().iter()) {
                    t.put(key(k)?, k.clone(), v.clone());
                }
                Ok(Val::Dict(Rc::new(RefCell::new(t))))
            }
            _ => unsupported(op, a, b),
        }
    }

    pub fn compare(&mut self, op: &str, a: &Val, b: &Val) -> Res<bool> {
        Ok(match op {
            "==" => same(a, b, 0),
            "!=" => !same(a, b, 0),
            "is" => one(a, b),
            "is not" => !one(a, b),
            "in" => self.has(b, a)?,
            "not in" => !self.has(b, a)?,
            _ => {
                if let (Val::Set(x), Val::Set(y)) = (a, b) {
                    let (x, y) = if op.starts_with('<') { (x.borrow(), y.borrow()) } else { (y.borrow(), x.borrow()) };
                    return Ok(x.at.keys().all(|k| y.at.contains_key(k)) && (op.ends_with('=') || x.len() < y.len()));
                }
                match order(a, b, op, 0)? {
                    None => false,
                    Some(o) => match op {
                        "<" => o.is_lt(),
                        ">" => o.is_gt(),
                        "<=" => o.is_le(),
                        _ => o.is_ge(),
                    },
                }
            }
        })
    }
    fn has(&mut self, row: &Val, v: &Val) -> Res<bool> {
        match row {
            Val::Str(s) => match v {
                Val::Str(v) => Ok(s.contains(&**v)),
                _ => err("TypeError", format!("'in <string>' requires string as left operand, not {}", kind(v))),
            },
            Val::Dict(d) | Val::Set(d) => Ok(d.borrow().get(&key(v)?).is_some()),
            Val::List(l) => Ok(l.borrow().iter().any(|x| same(x, v, 0))),
            Val::Range(a, b, s) => Ok(match num(v) {
                Some(Num::I(i)) => (i - a) % s == 0 && if *s > 0 { i >= *a && i < *b } else { i <= *a && i > *b },
                Some(Num::F(f)) => f.fract() == 0.0 && self.has(row, &Val::Int(f as i128))?,
                None => false,
            }),
            _ => {
                let Ok(mut it) = self.iter(row) else { return err("TypeError", format!("argument of type '{}' is not iterable", kind(row))) };
                while let Some(x) = it.next()? {
                    if same(&x, v, 0) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }
}

pub(super) fn big<T>() -> Res<T> {
    err("OverflowError", "this whole number is too big for the Code lab")
}
fn unsupported<T>(op: &str, a: &Val, b: &Val) -> Res<T> {
    let op = if op == "**" { "** or pow()" } else { op };
    err("TypeError", format!("unsupported operand type(s) for {op}: '{}' and '{}'", kind(a), kind(b)))
}
fn whole(v: Option<i128>) -> Res<Val> {
    v.map_or_else(big, |v| Ok(Val::Int(v)))
}
pub(super) fn floor_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    Some(if a % b != 0 && (a < 0) != (b < 0) { q - 1 } else { q })
}
pub(super) fn floor_mod(a: i128, b: i128) -> i128 {
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r + b } else { r }
}
pub(super) fn float_mod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != (b < 0.0) {
        r + b
    } else if r == 0.0 {
        0f64.copysign(b)
    } else {
        r
    }
}

/// `None`: these two do not fit the operator.
pub(super) fn arithmetic(op: &str, a: Num, b: Num) -> Option<Res<Val>> {
    let zero = |m: &str| Some(err("ZeroDivisionError", m));
    if let (Num::I(a), Num::I(b)) = (a, b) {
        return Some(match op {
            "+" => whole(a.checked_add(b)),
            "-" => whole(a.checked_sub(b)),
            "*" => whole(a.checked_mul(b)),
            "/" if b == 0 => return zero("division by zero"),
            "/" => Ok(Val::Float(a as f64 / b as f64)),
            "//" if b == 0 => return zero("integer division or modulo by zero"),
            "%" if b == 0 => return zero("integer modulo by zero"),
            "//" => whole(floor_div(a, b)),
            "%" => Ok(Val::Int(floor_mod(a, b))),
            "**" if b >= 0 => match a {
                0 | 1 => Ok(Val::Int(if b == 0 { 1 } else { a })),
                -1 => Ok(Val::Int(if b % 2 == 0 { 1 } else { -1 })),
                _ => whole(u32::try_from(b).ok().and_then(|b| a.checked_pow(b))),
            },
            "**" if a == 0 => return zero("0.0 cannot be raised to a negative power"),
            "**" => Ok(Val::Float((a as f64).powf(b as f64))),
            "&" => Ok(Val::Int(a & b)),
            "|" => Ok(Val::Int(a | b)),
            "^" => Ok(Val::Int(a ^ b)),
            "<<" | ">>" if b < 0 => err("ValueError", "negative shift count"),
            "<<" => whole(u32::try_from(b).ok().and_then(|b| 2i128.checked_pow(b)).and_then(|p| a.checked_mul(p)).or((a == 0).then_some(0))),
            ">>" => Ok(Val::Int(a >> b.min(127))),
            _ => return None,
        });
    }
    let (a, b) = (a.real(), b.real());
    Some(Ok(Val::Float(match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" if b == 0.0 => return zero("float division by zero"),
        "//" if b == 0.0 => return zero("float floor division by zero"),
        "%" if b == 0.0 => return zero("float modulo"),
        "/" => a / b,
        "//" => {
            // As CPython: from the remainder, so that 1 // 0.1 is 9.
            let m = float_mod(a, b);
            let d = (a - m) / b;
            let f = d.floor();
            if d == 0.0 { 0f64.copysign(a / b) } else if d - f > 0.5 { f + 1.0 } else { f }
        }
        "%" => float_mod(a, b),
        "**" => {
            if a == 0.0 && b < 0.0 {
                return zero("0.0 cannot be raised to a negative power");
            }
            if a < 0.0 && b.fract() != 0.0 && b.is_finite() {
                return Some(err("ValueError", "a root of a negative number is not a plain number; the Code lab has no complex numbers"));
            }
            let r = a.powf(b);
            if r.is_infinite() && a.is_finite() && b.is_finite() {
                return Some(err("OverflowError", "(34, 'Numerical result out of range')"));
            }
            r
        }
        _ => return None,
    })))
}

pub(super) fn is_true(v: &Val) -> bool {
    match v {
        Val::None => false,
        Val::Bool(b) => *b,
        Val::Int(i) => *i != 0,
        Val::Float(f) => *f != 0.0,
        Val::Items(i) if i.2.is_some() => true,
        v => len_of(v) != Some(0),
    }
}

pub(super) fn same(a: &Val, b: &Val, deep: usize) -> bool {
    if deep > 200 {
        return false;
    }
    if let (Some(a), Some(b)) = (num(a), num(b)) {
        return match (a, b) {
            (Num::I(a), Num::I(b)) => a == b,
            (a, b) => a.real() == b.real(),
        };
    }
    let row = |a: &[Val], b: &[Val]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b, deep + 1));
    match (a, b) {
        (Val::Str(a), Val::Str(b)) => a == b,
        (Val::List(x), Val::List(y)) => Rc::ptr_eq(x, y) || row(&x.borrow(), &y.borrow()),
        (Val::Tuple(x), Val::Tuple(y)) => row(x, y),
        (Val::Dict(x), Val::Dict(y)) => Rc::ptr_eq(x, y) || {
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.at.keys().all(|k| matches!((x.get(k), y.get(k)), (Some(a), Some(b)) if same(a, b, deep + 1)))
        },
        (Val::Set(x), Val::Set(y)) => Rc::ptr_eq(x, y) || {
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.at.keys().all(|k| y.at.contains_key(k))
        },
        (Val::Range(..), Val::Range(..)) => {
            let (n, m) = (len_of(a), len_of(b));
            let (Val::Range(a, _, s), Val::Range(c, _, t)) = (a, b) else { return false };
            n == m && (n == Some(0) || (a == c && (n == Some(1) || s == t)))
        }
        (Val::Items(x), Val::Items(y)) => Rc::ptr_eq(x, y) || (x.0 == y.0 && x.2.is_none() && row(&x.1, &y.1)),
        _ => one(a, b),
    }
}
/// `is`.
fn one(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::None, Val::None) => true,
        (Val::Bool(a), Val::Bool(b)) => a == b,
        // Python keeps small whole numbers and short texts once.
        (Val::Int(a), Val::Int(b)) => a == b,
        (Val::Str(a), Val::Str(b)) => a == b,
        (Val::List(a), Val::List(b)) => Rc::ptr_eq(a, b),
        (Val::Tuple(a), Val::Tuple(b)) => Rc::ptr_eq(a, b),
        (Val::Dict(a), Val::Dict(b)) | (Val::Set(a), Val::Set(b)) => Rc::ptr_eq(a, b),
        (Val::Func(a), Val::Func(b)) => Rc::ptr_eq(a, b),
        (Val::Items(a), Val::Items(b)) => Rc::ptr_eq(a, b),
        (Val::Exc(a), Val::Exc(b)) => Rc::ptr_eq(a, b),
        (Val::Builtin(a), Val::Builtin(b)) | (Val::Module(a), Val::Module(b)) => a == b,
        _ => false,
    }
}
/// Which comes first; `None` for "not a number".
pub(super) fn order(a: &Val, b: &Val, op: &str, deep: usize) -> Res<Option<std::cmp::Ordering>> {
    if let (Some(a), Some(b)) = (num(a), num(b)) {
        return Ok(match (a, b) {
            (Num::I(a), Num::I(b)) => Some(a.cmp(&b)),
            (a, b) => a.real().partial_cmp(&b.real()),
        });
    }
    if let (Val::Str(a), Val::Str(b)) = (a, b) {
        return Ok(Some(a.cmp(b)));
    }
    let rows = match (a, b) {
        (Val::List(a), Val::List(b)) => Some((a.borrow().clone(), b.borrow().clone())),
        (Val::Tuple(a), Val::Tuple(b)) => Some((a.to_vec(), b.to_vec())),
        _ => None,
    };
    if let Some((x, y)) = rows.filter(|_| deep < 100) {
        for (a, b) in x.iter().zip(&y) {
            if !same(a, b, 0) {
                return order(a, b, op, deep + 1);
            }
        }
        return Ok(Some(x.len().cmp(&y.len())));
    }
    err("TypeError", format!("'{op}' not supported between instances of '{}' and '{}'", kind(a), kind(b)))
}

pub(super) fn key(v: &Val) -> Res<Key> {
    Ok(match v {
        Val::None => Key::None,
        Val::Bool(b) => Key::Int((*b).into()),
        Val::Int(i) => Key::Int(*i),
        Val::Float(f) if f.fract() == 0.0 && f.abs() < 1e30 => Key::Int(*f as i128),
        Val::Float(f) => Key::Float(f.to_bits()),
        Val::Str(s) => Key::Str(s.clone()),
        Val::Tuple(t) => Key::Tuple(t.iter().map(key).collect::<Res<_>>()?),
        Val::Builtin(n) | Val::Module(n) => Key::Name(n),
        Val::Func(f) => Key::At(Rc::as_ptr(f) as usize),
        Val::Range(a, b, s) => Key::Tuple(vec![Key::Name("range"), Key::Int(*a), Key::Int(*b), Key::Int(*s)]),
        _ => return err("TypeError", format!("unhashable type: '{}'", kind(v))),
    })
}

/// Does `except wanted` catch an error of this kind?
fn fits(kind: &str, wanted: &str) -> bool {
    match wanted {
        "BaseException" => true,
        "Exception" => kind != "SystemExit",
        "ArithmeticError" => matches!(kind, "ArithmeticError" | "ZeroDivisionError" | "OverflowError"),
        "LookupError" => matches!(kind, "LookupError" | "IndexError" | "KeyError"),
        "NameError" => matches!(kind, "NameError" | "UnboundLocalError"),
        "RuntimeError" => matches!(kind, "RuntimeError" | "RecursionError"),
        "ImportError" => matches!(kind, "ImportError" | "ModuleNotFoundError"),
        w => w == kind,
    }
}
