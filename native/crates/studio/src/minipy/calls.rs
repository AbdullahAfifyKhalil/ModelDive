//! What comes with the language: the built-in functions, the methods of texts, lists, dicts and
//! sets, and the modules `math`, `random` and `statistics`.

use super::run::{big, floor_div, floor_mod, is_true, items, key, list, order, same, Machine};
use super::{err, text, Key, Res, Table, Val};
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Copy)]
pub(super) enum Num {
    I(i128),
    F(f64),
}
impl Num {
    pub fn real(self) -> f64 {
        match self {
            Num::I(i) => i as f64,
            Num::F(f) => f,
        }
    }
}
pub(super) fn num(v: &Val) -> Option<Num> {
    match v {
        Val::Int(i) => Some(Num::I(*i)),
        Val::Bool(b) => Some(Num::I((*b).into())),
        Val::Float(f) => Some(Num::F(*f)),
        _ => None,
    }
}

pub(super) fn kind(v: &Val) -> &'static str {
    match v {
        Val::None => "NoneType",
        Val::Bool(_) => "bool",
        Val::Int(_) => "int",
        Val::Float(_) => "float",
        Val::Str(_) => "str",
        Val::List(_) => "list",
        Val::Tuple(_) => "tuple",
        Val::Dict(_) => "dict",
        Val::Set(_) => "set",
        Val::Range(..) => "range",
        Val::Items(i) => i.0,
        Val::Func(_) => "function",
        Val::Builtin(n) if is_class(n) => "type",
        Val::Builtin(_) | Val::Method(..) => "builtin_function_or_method",
        Val::Module(_) => "module",
        Val::Exc(e) => ERRORS.iter().find(|n| **n == e.0).copied().unwrap_or("Exception"),
    }
}
/// How many values it has, if it can say.
pub(super) fn len_of(v: &Val) -> Option<usize> {
    Some(match v {
        Val::Str(s) => if s.is_ascii() { s.len() } else { s.chars().count() },
        Val::List(l) => l.borrow().len(),
        Val::Tuple(t) => t.len(),
        Val::Dict(d) | Val::Set(d) => d.borrow().len(),
        Val::Range(a, b, s) => {
            let n = if *s > 0 { (b - a + s - 1).max(0) / s } else { (a - b - s - 1).max(0) / -s };
            usize::try_from(n).unwrap_or(usize::MAX)
        }
        Val::Items(i) if i.2.is_none() => i.1.len(),
        _ => return None,
    })
}
/// The members of a set. Whole numbers come in their order, as Python mostly gives them.
pub(super) fn members(v: &Val) -> Vec<Val> {
    let Val::Set(s) = v else { return Vec::new() };
    let mut v: Vec<Val> = s.borrow().iter().map(|r| r.0.clone()).collect();
    if v.iter().all(|x| matches!(x, Val::Int(i) if *i >= 0)) {
        v.sort_by_key(|x| if let Val::Int(i) = x { *i } else { 0 });
    }
    v
}

const CLASSES: [&str; 9] = ["int", "float", "str", "bool", "list", "tuple", "dict", "set", "range"];
const FUNCTIONS: [&str; 41] = [
    "print", "len", "input", "abs", "min", "max", "sum", "sorted", "reversed", "enumerate", "zip", "map", "filter", "round", "any", "all", "type", "isinstance", "ord", "chr", "divmod", "pow", "repr", "format", "next", "iter", "bin", "hex",
    "oct", "callable", "exit", "quit", "hash", "open", "eval", "exec", "help", "dir", "vars", "id", "object",
];
const ERRORS: [&str; 24] = [
    "Exception", "BaseException", "ValueError", "TypeError", "NameError", "UnboundLocalError", "IndexError", "KeyError", "LookupError", "ZeroDivisionError", "ArithmeticError", "OverflowError", "AttributeError", "RuntimeError", "RecursionError",
    "ImportError", "ModuleNotFoundError", "AssertionError", "StopIteration", "EOFError", "MemoryError", "NotImplementedError", "SyntaxError", "SystemExit",
];
const MATH: [&str; 34] = [
    "pi", "e", "tau", "inf", "nan", "sqrt", "exp", "log", "log2", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "floor", "ceil", "trunc", "fabs", "pow", "hypot", "dist", "factorial", "gcd", "comb", "isnan",
    "isinf", "isclose", "prod",
];
const RANDOM: [&str; 11] = ["seed", "random", "randint", "randrange", "uniform", "choice", "choices", "shuffle", "sample", "gauss", "normalvariate"];
const STATISTICS: [&str; 7] = ["mean", "median", "mode", "stdev", "pstdev", "variance", "pvariance"];

pub(super) fn is_class(n: &str) -> bool {
    CLASSES.contains(&n) || is_error(n)
}
pub(super) fn is_error(n: &str) -> bool {
    ERRORS.contains(&n)
}
pub(super) fn names() -> impl Iterator<Item = &'static str> {
    CLASSES.into_iter().chain(FUNCTIONS).chain(ERRORS)
}
pub(super) fn builtin(n: &str) -> Option<Val> {
    names().find(|x| *x == n).map(Val::Builtin)
}
pub(super) fn module(n: &str) -> Res<&'static str> {
    match ["math", "random", "statistics"].into_iter().find(|m| *m == n) {
        Some(m) => Ok(m),
        None => err("ModuleNotFoundError", format!("No module named '{n}'")),
    }
}
fn inside(m: &str) -> &'static [&'static str] {
    match m {
        "math" => &MATH,
        "random" => &RANDOM,
        _ => &STATISTICS,
    }
}
/// A function of a module goes by "module.name", so that `call` finds it.
pub(super) fn member(m: &'static str, n: &str) -> Option<Val> {
    use std::f64::consts as c;
    let n = *inside(m).iter().find(|x| **x == n)?;
    Some(match (m, n) {
        ("math", "pi") => Val::Float(c::PI),
        ("math", "e") => Val::Float(c::E),
        ("math", "tau") => Val::Float(c::TAU),
        ("math", "inf") => Val::Float(f64::INFINITY),
        ("math", "nan") => Val::Float(f64::NAN),
        _ => Val::Method(Box::new(Val::Module(m)), n.into()),
    })
}

/// The name that was probably meant.
pub(super) fn nearest<'a>(n: &str, all: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let a: Vec<char> = n.chars().collect();
    let far = |b: &str| {
        let b: Vec<char> = b.chars().collect();
        if a.len().abs_diff(b.len()) > 2 {
            return 9;
        }
        let mut row: Vec<usize> = (0..=b.len()).collect();
        let mut above = row.clone();
        for i in 1..=a.len() {
            let mut now = vec![i; b.len() + 1];
            for j in 1..=b.len() {
                now[j] = (row[j] + 1).min(now[j - 1] + 1).min(row[j - 1] + usize::from(a[i - 1] != b[j - 1]));
                // Two letters the wrong way round are one slip.
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    now[j] = now[j].min(above[j - 2] + 1);
                }
            }
            above = std::mem::replace(&mut row, now);
        }
        row[b.len()]
    };
    let most = match a.len() { 0..=2 => 1, 3..=5 => 1, _ => 2 };
    all.map(|b| (far(b), b)).filter(|(d, b)| *d > 0 && *d <= most && *d < b.chars().count()).min_by_key(|x| x.0).map(|x| x.1)
}

const STR: &[&str] = &[
    "upper", "lower", "title", "capitalize", "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "join", "replace", "startswith", "endswith", "find", "rfind", "index", "rindex", "count", "isdigit", "isalpha", "isalnum", "isspace",
    "isupper", "islower", "isnumeric", "isdecimal", "swapcase", "casefold", "center", "ljust", "rjust", "zfill", "format", "partition", "rpartition", "removeprefix", "removesuffix",
];
const LIST: &[&str] = &["append", "extend", "insert", "remove", "pop", "clear", "index", "count", "sort", "reverse", "copy"];
const DICT: &[&str] = &["get", "keys", "values", "items", "pop", "popitem", "update", "setdefault", "clear", "copy"];
const SET: &[&str] = &["add", "remove", "discard", "pop", "clear", "copy", "update", "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset", "isdisjoint"];
fn methods(kind: &str) -> &'static [&'static str] {
    match kind {
        "str" => STR,
        "list" => LIST,
        "dict" => DICT,
        "set" => SET,
        "tuple" => &["index", "count"],
        "int" => &["bit_length"],
        "float" => &["is_integer"],
        _ => &[],
    }
}

/// 1 for the methods that take exactly one value.
fn one_only(n: &str) -> u8 {
    u8::from(matches!(n, "append" | "extend" | "remove" | "add" | "discard" | "join" | "removeprefix" | "removesuffix"))
}

type Named = Vec<(Rc<str>, Val)>;

/// The arguments of a call to something built in.
struct Args<'a> {
    name: &'a str,
    v: Vec<Val>,
    named: Named,
}
impl Args<'_> {
    fn named(&mut self, n: &str) -> Option<Val> {
        self.named.iter().position(|x| &*x.0 == n).map(|i| self.named.remove(i).1)
    }
    /// The one at `i`, or the one called `n`.
    fn or(&mut self, i: usize, n: &str) -> Option<Val> {
        self.v.get(i).cloned().or_else(|| self.named(n))
    }
    fn count(&self, lo: usize, hi: usize) -> Res<()> {
        let n = self.v.len();
        let name = self.name;
        if let Some((k, _)) = self.named.first() {
            return err("TypeError", format!("{name}() got an unexpected keyword argument '{k}'"));
        }
        if n < lo || n > hi {
            let s = |k: usize| if k == 1 { "" } else { "s" };
            return err("TypeError", if lo == hi {
                if lo == 1 { format!("{name}() takes exactly one argument ({n} given)") } else { format!("{name} expected {lo} argument{}, got {n}", s(lo)) }
            } else if n < lo {
                format!("{name} expected at least {lo} argument{}, got {n}", s(lo))
            } else {
                format!("{name} expected at most {hi} argument{}, got {n}", s(hi))
            });
        }
        Ok(())
    }
    fn int(&self, i: usize) -> Res<i128> {
        match self.v.get(i).map(|v| (num(v), kind(v))) {
            Some((Some(Num::I(i)), _)) => Ok(i),
            Some((_, k)) => err("TypeError", format!("'{k}' object cannot be interpreted as an integer")),
            None => err("TypeError", format!("{}() is missing an argument", self.name)),
        }
    }
    fn real(&self, i: usize) -> Res<f64> {
        match self.v.get(i).map(|v| (num(v), kind(v))) {
            Some((Some(n), _)) => Ok(n.real()),
            Some((_, k)) => err("TypeError", format!("must be real number, not {k}")),
            None => err("TypeError", format!("{}() is missing an argument", self.name)),
        }
    }
    fn text(&self, i: usize) -> Res<Rc<str>> {
        match self.v.get(i) {
            Some(Val::Str(s)) => Ok(s.clone()),
            Some(v) => err("TypeError", format!("{}() argument must be str, not {}", self.name, kind(v))),
            None => err("TypeError", format!("{}() is missing an argument", self.name)),
        }
    }
}

fn str_val(s: impl Into<Rc<str>>) -> Val {
    Val::Str(s.into())
}
fn int(n: usize) -> Val {
    Val::Int(n as i128)
}

/// Merge sort: keeps equal values in their order, and an error in a comparison ends it.
fn sort(v: Vec<(Val, Val)>) -> Res<Vec<(Val, Val)>> {
    if v.len() < 2 {
        return Ok(v);
    }
    let mut a = v;
    let b = sort(a.split_off(a.len() / 2))?;
    let a = sort(a)?;
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
    while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
        out.extend(if order(&y.0, &x.0, "<", 0)?.is_some_and(std::cmp::Ordering::is_lt) { b.next() } else { a.next() });
    }
    out.extend(a);
    out.extend(b);
    Ok(out)
}

impl Machine {
    pub fn attr(&mut self, o: &Val, n: &Rc<str>) -> Res<Val> {
        match o {
            Val::Module(m) => match member(m, n) {
                Some(v) => return Ok(v),
                None => {
                    let hint = nearest(n, inside(m).iter().copied()).map_or(String::new(), |x| format!(". Did you mean: '{x}'?"));
                    return err("AttributeError", format!("module '{m}' has no attribute '{n}'{hint}"));
                }
            },
            Val::Exc(e) if &**n == "args" => return Ok(Val::Tuple(if e.1.is_empty() { Vec::new() } else { vec![str_val(e.1.as_str())] }.into())),
            Val::Func(f) if &**n == "__name__" => return Ok(Val::Str(f.def.name.clone())),
            Val::Builtin(b) if &**n == "__name__" => return Ok(str_val(*b)),
            Val::Builtin(b) if methods(b).contains(&&**n) => return Ok(Val::Method(Box::new(o.clone()), n.clone())),
            Val::Builtin(b) if is_class(b) => return err("AttributeError", format!("type object '{b}' has no attribute '{n}'")),
            _ => {}
        }
        if methods(kind(o)).contains(&&**n) {
            return Ok(Val::Method(Box::new(o.clone()), n.clone()));
        }
        let hint = nearest(n, methods(kind(o)).iter().copied()).map_or(String::new(), |x| format!(". Did you mean: '{x}'?"));
        err("AttributeError", format!("'{}' object has no attribute '{n}'{hint}", kind(o)))
    }

    /// Sort by `key=` and `reverse=`.
    fn sorted(&mut self, v: Vec<Val>, a: &mut Args) -> Res<Vec<Val>> {
        let by = a.named("key").filter(|k| !matches!(k, Val::None));
        let back = a.named("reverse").is_some_and(|v| is_true(&v));
        let mut rows = Vec::with_capacity(v.len());
        for x in v {
            rows.push(match &by {
                Some(f) => (self.call(f, vec![x.clone()], Vec::new())?, x),
                None => (x.clone(), x),
            });
        }
        // Backwards twice: equal values stay in their order.
        if back {
            rows.reverse();
        }
        let mut rows = sort(rows)?;
        if back {
            rows.reverse();
        }
        Ok(rows.into_iter().map(|r| r.1).collect())
    }

    pub fn method(&mut self, o: &Val, n: &Rc<str>, args: Vec<Val>, named: Named) -> Res<Val> {
        if let Val::Module(m) = o {
            return self.of_module(m, n, args, named);
        }
        if matches!(o, Val::Builtin(_)) || !methods(kind(o)).contains(&&**n) {
            let f = self.attr(o, n)?;
            return self.call(&f, args, named);
        }
        let mut a = Args { name: n, v: args, named };
        // Said as Python says it: "list.append() takes exactly one argument (0 given)".
        if let (1, true, true) = (one_only(n), a.v.len() != 1, a.named.is_empty()) {
            return err("TypeError", format!("{}.{n}() takes exactly one argument ({} given)", kind(o), a.v.len()));
        }
        match o {
            Val::Str(s) => self.of_text(s, &mut a),
            Val::List(l) => self.of_list(l, &mut a),
            Val::Dict(d) => self.of_dict(d, &mut a),
            Val::Set(s) => self.of_set(o, s, &mut a),
            Val::Tuple(t) => {
                a.count(1, 1)?;
                match a.name {
                    "count" => Ok(int(t.iter().filter(|x| same(x, &a.v[0], 0)).count())),
                    _ => t.iter().position(|x| same(x, &a.v[0], 0)).map_or_else(|| err("ValueError", "tuple.index(x): x not in tuple"), |i| Ok(int(i))),
                }
            }
            Val::Float(f) => Ok(Val::Bool(f.fract() == 0.0)),
            Val::Int(i) => Ok(Val::Int((128 - i.unsigned_abs().leading_zeros()).into())),
            _ => err("AttributeError", format!("'{}' object has no attribute '{n}'", kind(o))),
        }
    }

    fn of_text(&mut self, s: &Rc<str>, a: &mut Args) -> Res<Val> {
        let every = |f: fn(char) -> bool| Val::Bool(!s.is_empty() && s.chars().all(f));
        let n = a.name;
        Ok(match n {
            "upper" | "lower" | "title" | "capitalize" | "swapcase" | "casefold" | "isdigit" | "isalpha" | "isalnum" | "isspace" | "isupper" | "islower" | "isnumeric" | "isdecimal" => {
                a.count(0, 0)?;
                let first = |w: &str| {
                    let mut c = w.chars();
                    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c.flat_map(char::to_lowercase)).collect::<String>())
                };
                match n {
                    "upper" => str_val(s.to_uppercase()),
                    "lower" | "casefold" => str_val(s.to_lowercase()),
                    "capitalize" => str_val(first(s)),
                    "swapcase" => str_val(s.chars().flat_map(|c| if c.is_uppercase() { c.to_lowercase().collect::<Vec<_>>() } else { c.to_uppercase().collect() }).collect::<String>()),
                    "title" => {
                        let (mut out, mut word) = (String::new(), false);
                        for c in s.chars() {
                            if word { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
                            word = c.is_alphabetic();
                        }
                        str_val(out)
                    }
                    "isdigit" | "isdecimal" | "isnumeric" => every(char::is_numeric),
                    "isalpha" => every(char::is_alphabetic),
                    "isalnum" => every(char::is_alphanumeric),
                    "isspace" => every(char::is_whitespace),
                    _ => {
                        let up = n == "isupper";
                        Val::Bool(s.chars().any(|c| if up { c.is_uppercase() } else { c.is_lowercase() }) && !s.chars().any(|c| if up { c.is_lowercase() } else { c.is_uppercase() }))
                    }
                }
            }
            "strip" | "lstrip" | "rstrip" => {
                a.count(0, 1)?;
                let set: Option<Vec<char>> = match a.v.first() {
                    None | Some(Val::None) => None,
                    _ => Some(a.text(0)?.chars().collect()),
                };
                let gone = |c: char| set.as_ref().map_or(c.is_whitespace(), |s| s.contains(&c));
                str_val(match n { "strip" => s.trim_matches(gone), "lstrip" => s.trim_start_matches(gone), _ => s.trim_end_matches(gone) })
            }
            "split" | "rsplit" => {
                let most = a.or(1, "maxsplit").and_then(|v| if let Val::Int(i) = v { usize::try_from(i).ok() } else { None });
                let by = match a.or(0, "sep") {
                    None | Some(Val::None) => None,
                    Some(Val::Str(s)) if s.is_empty() => return err("ValueError", "empty separator"),
                    Some(Val::Str(s)) => Some(s),
                    Some(v) => return err("TypeError", format!("must be str or None, not {}", kind(&v))),
                };
                self.room(s.len() / 2)?;
                let back = n == "rsplit";
                let parts: Vec<String> = match (by, most) {
                    (None, None) => s.split_whitespace().map(String::from).collect(),
                    (Some(b), None) => s.split(&*b).map(String::from).collect(),
                    (Some(b), Some(k)) if back => {
                        let mut v: Vec<String> = s.rsplitn(k + 1, &*b).map(String::from).collect();
                        v.reverse();
                        v
                    }
                    (Some(b), Some(k)) => s.splitn(k + 1, &*b).map(String::from).collect(),
                    (None, Some(k)) => {
                        let (mut v, mut rest) = (Vec::new(), s.trim());
                        while v.len() < k && !rest.is_empty() {
                            let cut = if back { rest.rfind(char::is_whitespace) } else { rest.find(char::is_whitespace) };
                            let Some(i) = cut else { break };
                            if back {
                                v.push(rest[i..].trim_start().to_string());
                                rest = rest[..i].trim_end();
                            } else {
                                v.push(rest[..i].to_string());
                                rest = rest[i..].trim_start();
                            }
                        }
                        if !rest.is_empty() {
                            v.push(rest.to_string());
                        }
                        if back {
                            v.reverse();
                        }
                        v
                    }
                };
                list(parts.into_iter().map(str_val).collect())
            }
            "splitlines" => list(s.lines().map(str_val).collect()),
            "join" => {
                a.count(1, 1)?;
                let v = match self.iter(&a.v[0]) {
                    Ok(_) => self.collect(&a.v[0])?,
                    Err(_) => return err("TypeError", "can only join an iterable"),
                };
                let mut out = String::new();
                for (i, x) in v.iter().enumerate() {
                    let Val::Str(x) = x else { return err("TypeError", format!("sequence item {i}: expected str instance, {} found", kind(x))) };
                    if i > 0 {
                        out.push_str(s);
                    }
                    out.push_str(x);
                }
                self.room(out.len() / 16)?;
                str_val(out)
            }
            "replace" => {
                a.count(2, 3)?;
                let (x, y) = (a.text(0)?, a.text(1)?);
                let hits = if x.is_empty() { s.len() + 1 } else { s.matches(&*x).count() };
                self.room((s.len() + hits.saturating_mul(y.len())) / 16)?;
                str_val(match a.v.get(2) {
                    Some(_) => match usize::try_from(a.int(2)?) {
                        Ok(k) => s.replacen(&*x, &y, k),
                        Err(_) => s.replace(&*x, &y),
                    },
                    None => s.replace(&*x, &y),
                })
            }
            "startswith" | "endswith" => {
                a.count(1, 1)?;
                let hit = |x: &str| if n == "startswith" { s.starts_with(x) } else { s.ends_with(x) };
                Val::Bool(match &a.v[0] {
                    Val::Str(x) => hit(x),
                    Val::Tuple(t) => t.iter().any(|x| matches!(x, Val::Str(x) if hit(x))),
                    v => return err("TypeError", format!("{n} first arg must be str or a tuple of str, not {}", kind(v))),
                })
            }
            "find" | "rfind" | "index" | "rindex" => {
                a.count(1, 2)?;
                let x = a.text(0)?;
                let from = if a.v.len() > 1 { a.int(1)? } else { 0 };
                let from = usize::try_from(if from < 0 { (from + len_of(&Val::Str(s.clone())).unwrap_or(0) as i128).max(0) } else { from }).unwrap_or(usize::MAX);
                let at = s.char_indices().map(|c| c.0).chain([s.len()]).nth(from);
                let hit = at.and_then(|b| if n.starts_with('r') { s[b..].rfind(&*x) } else { s[b..].find(&*x) }.map(|i| s[..b + i].chars().count()));
                match hit {
                    Some(i) => int(i),
                    None if n.ends_with("find") => Val::Int(-1),
                    None => return err("ValueError", "substring not found"),
                }
            }
            "count" => {
                a.count(1, 1)?;
                let x = a.text(0)?;
                int(if x.is_empty() { s.chars().count() + 1 } else { s.matches(&*x).count() })
            }
            "center" | "ljust" | "rjust" | "zfill" => {
                a.count(1, 2)?;
                let w = usize::try_from(a.int(0)?.max(0)).unwrap_or(usize::MAX);
                self.room(w / 16)?;
                let fill = if a.v.len() > 1 { a.text(1)?.to_string() } else if n == "zfill" { "0".into() } else { " ".into() };
                if fill.chars().count() != 1 {
                    return err("TypeError", "The fill character must be exactly one character long");
                }
                let gap = w.saturating_sub(s.chars().count());
                let f = |k: usize| fill.repeat(k);
                str_val(match n {
                    "ljust" => format!("{s}{}", f(gap)),
                    "rjust" => format!("{}{s}", f(gap)),
                    "zfill" => {
                        let sign = usize::from(s.starts_with(['-', '+']));
                        format!("{}{}{}", &s[..sign], f(gap), &s[sign..])
                    }
                    _ => {
                        // As CPython shares out an odd gap.
                        let left = gap / 2 + (gap & w & 1);
                        format!("{}{s}{}", f(left), f(gap - left))
                    }
                })
            }
            "partition" | "rpartition" => {
                a.count(1, 1)?;
                let x = a.text(0)?;
                if x.is_empty() {
                    return err("ValueError", "empty separator");
                }
                let hit = if n == "partition" { s.split_once(&*x) } else { s.rsplit_once(&*x) };
                let v = match hit {
                    Some((p, q)) => [p, &x, q].map(str_val),
                    None if n == "partition" => [s, "", ""].map(str_val),
                    None => ["", "", s].map(str_val),
                };
                Val::Tuple(v.into())
            }
            "removeprefix" => str_val(s.strip_prefix(&*a.text(0)?).unwrap_or(s)),
            "removesuffix" => str_val(s.strip_suffix(&*a.text(0)?).unwrap_or(s)),
            _ => {
                let v = std::mem::take(&mut a.v);
                let named = std::mem::take(&mut a.named);
                str_val(self.filled(s, &v, &named)?)
            }
        })
    }

    /// `"{} {name:.2f}".format(…)`.
    fn filled(&mut self, s: &str, v: &[Val], named: &Named) -> Res<String> {
        let c: Vec<char> = s.chars().collect();
        let (mut out, mut i, mut auto) = (String::new(), 0, 0);
        while i < c.len() {
            match c[i] {
                x @ ('{' | '}') if c.get(i + 1) == Some(&x) => {
                    out.push(x);
                    i += 2;
                }
                '}' => return err("ValueError", "Single '}' encountered in format string"),
                '{' => {
                    let Some(n) = c[i..].iter().position(|x| *x == '}') else { return err("ValueError", "expected '}' before end of string") };
                    let part: String = c[i + 1..i + n].iter().collect();
                    let (name, spec) = part.split_once(':').unwrap_or((&part, ""));
                    let (name, repr) = name.strip_suffix("!r").map_or((name, false), |n| (n, true));
                    let x = if let Ok(k) = name.parse::<usize>() {
                        v.get(k)
                    } else if name.is_empty() {
                        auto += 1;
                        v.get(auto - 1)
                    } else {
                        match named.iter().find(|x| &*x.0 == name) {
                            Some(x) => Some(&x.1),
                            None => return err("KeyError", format!("'{name}'")),
                        }
                    };
                    let Some(x) = x else { return err("IndexError", "Replacement index out of range for positional args tuple") };
                    out.push_str(&if repr { text::repr(x, usize::MAX) } else { text::format(x, spec)? });
                    i += n + 1;
                }
                x => {
                    out.push(x);
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    fn of_list(&mut self, l: &Rc<RefCell<Vec<Val>>>, a: &mut Args) -> Res<Val> {
        let n = l.borrow().len();
        Ok(match a.name {
            "append" => {
                a.count(1, 1)?;
                if n > 1_000_000 {
                    self.room(n)?;
                }
                l.borrow_mut().push(a.v.remove(0));
                Val::None
            }
            "extend" => {
                a.count(1, 1)?;
                let v = self.collect(&a.v[0])?;
                self.room(n + v.len())?;
                l.borrow_mut().extend(v);
                Val::None
            }
            "insert" => {
                a.count(2, 2)?;
                let i = a.int(0)?;
                let at = (if i < 0 { i + n as i128 } else { i }).clamp(0, n as i128) as usize;
                l.borrow_mut().insert(at, a.v.remove(1));
                Val::None
            }
            "remove" => {
                a.count(1, 1)?;
                let at = l.borrow().iter().position(|x| same(x, &a.v[0], 0));
                let Some(i) = at else { return err("ValueError", "list.remove(x): x not in list") };
                let old = l.borrow_mut().remove(i);
                drop(old);
                Val::None
            }
            "pop" => {
                a.count(0, 1)?;
                if n == 0 {
                    return err("IndexError", "pop from empty list");
                }
                let i = if a.v.is_empty() { -1 } else { a.int(0)? };
                let at = if i < 0 { i + n as i128 } else { i };
                if at < 0 || at >= n as i128 {
                    return err("IndexError", "pop index out of range");
                }
                let v = l.borrow_mut().remove(at as usize);
                v
            }
            "clear" => {
                a.count(0, 0)?;
                let old = l.take();
                drop(old);
                Val::None
            }
            "index" => {
                a.count(1, 2)?;
                let from = if a.v.len() > 1 { usize::try_from(a.int(1)?).unwrap_or(0) } else { 0 };
                let at = l.borrow().iter().skip(from).position(|x| same(x, &a.v[0], 0));
                match at {
                    Some(i) => int(i + from),
                    None => return err("ValueError", format!("{} is not in list", text::repr(&a.v[0], 200))),
                }
            }
            "count" => {
                a.count(1, 1)?;
                int(l.borrow().iter().filter(|x| same(x, &a.v[0], 0)).count())
            }
            "sort" => {
                let v = l.borrow().clone();
                let v = self.sorted(v, a)?;
                a.count(0, 0)?;
                let old = l.replace(v);
                drop(old);
                Val::None
            }
            "reverse" => {
                a.count(0, 0)?;
                l.borrow_mut().reverse();
                Val::None
            }
            _ => {
                a.count(0, 0)?;
                self.room(n)?;
                list(l.borrow().clone())
            }
        })
    }

    fn of_dict(&mut self, d: &Rc<RefCell<Table>>, a: &mut Args) -> Res<Val> {
        Ok(match a.name {
            "get" => {
                a.count(1, 2)?;
                let v = d.borrow().get(&key(&a.v[0])?).cloned();
                v.or_else(|| a.v.get(1).cloned()).unwrap_or(Val::None)
            }
            "keys" => {
                a.count(0, 0)?;
                items("dict_keys", d.borrow().iter().map(|r| r.0.clone()).collect(), false)
            }
            "values" => {
                a.count(0, 0)?;
                items("dict_values", d.borrow().iter().map(|r| r.1.clone()).collect(), false)
            }
            "items" => {
                a.count(0, 0)?;
                items("dict_items", d.borrow().iter().map(|(k, v)| Val::Tuple([k.clone(), v.clone()].into())).collect(), false)
            }
            "pop" => {
                a.count(1, 2)?;
                let k = key(&a.v[0])?;
                let v = d.borrow_mut().remove(&k).map(|r| r.1);
                match v.or_else(|| a.v.get(1).cloned()) {
                    Some(v) => v,
                    None => return err("KeyError", text::repr(&a.v[0], 200)),
                }
            }
            "popitem" => {
                let last = d.borrow().iter().next_back().map(|r| r.0.clone());
                let Some(k) = last else { return err("KeyError", "'popitem(): dictionary is empty'") };
                let k = key(&k)?;
                let r = d.borrow_mut().remove(&k);
                r.map_or(Val::None, |(k, v)| Val::Tuple([k, v].into()))
            }
            "update" => {
                let named = std::mem::take(&mut a.named);
                a.count(0, 1)?;
                if let Some(v) = a.v.first() {
                    let more = self.table(v)?;
                    for (k, v) in more.iter() {
                        d.borrow_mut().put(key(k)?, k.clone(), v.clone());
                    }
                }
                for (k, v) in named {
                    d.borrow_mut().put(Key::Str(k.clone()), Val::Str(k), v);
                }
                Val::None
            }
            "setdefault" => {
                a.count(1, 2)?;
                let k = key(&a.v[0])?;
                let was = d.borrow().get(&k).cloned();
                match was {
                    Some(v) => v,
                    None => {
                        let v = a.v.get(1).cloned().unwrap_or(Val::None);
                        d.borrow_mut().put(k, a.v[0].clone(), v.clone());
                        v
                    }
                }
            }
            "clear" => {
                let old = d.take();
                drop(old);
                Val::None
            }
            _ => Val::Dict(Rc::new(RefCell::new(self.table(&Val::Dict(d.clone()))?))),
        })
    }

    /// `dict(v)`: another dict, or pairs.
    fn table(&mut self, v: &Val) -> Res<Table> {
        let mut t = Table::default();
        if let Val::Dict(d) = v {
            self.room(d.borrow().len())?;
            for (k, v) in d.borrow().iter() {
                t.put(key(k)?, k.clone(), v.clone());
            }
            return Ok(t);
        }
        for (i, p) in self.collect(v)?.into_iter().enumerate() {
            let p = match self.iter(&p) {
                Ok(_) => self.collect(&p)?,
                Err(_) => return err("TypeError", format!("cannot convert dictionary update sequence element #{i} to a sequence")),
            };
            let [k, v] = &p[..] else { return err("ValueError", format!("dictionary update sequence element #{i} has length {}; 2 is required", p.len())) };
            t.put(key(k)?, k.clone(), v.clone());
        }
        Ok(t)
    }

    fn of_set(&mut self, o: &Val, s: &Rc<RefCell<Table>>, a: &mut Args) -> Res<Val> {
        let with = |m: &mut Machine, a: &Args, op: &'static str| -> Res<Val> {
            let mut now = o.clone();
            for v in &a.v {
                let v = m.collect(v)?;
                let v = m.set_of(v)?;
                now = m.bin(op, &now, &v)?;
            }
            Ok(now)
        };
        Ok(match a.name {
            "add" => {
                a.count(1, 1)?;
                let k = key(&a.v[0])?;
                s.borrow_mut().put(k, a.v.remove(0), Val::None);
                Val::None
            }
            "remove" | "discard" => {
                a.count(1, 1)?;
                let k = key(&a.v[0])?;
                let old = s.borrow_mut().remove(&k);
                if old.is_none() && a.name == "remove" {
                    return err("KeyError", text::repr(&a.v[0], 200));
                }
                Val::None
            }
            "pop" => {
                let Some(v) = members(o).into_iter().next() else { return err("KeyError", "'pop from an empty set'") };
                let k = key(&v)?;
                s.borrow_mut().remove(&k);
                v
            }
            "clear" => {
                let old = s.take();
                drop(old);
                Val::None
            }
            "copy" => self.set_of(members(o))?,
            "update" => {
                for v in std::mem::take(&mut a.v) {
                    for x in self.collect(&v)? {
                        let k = key(&x)?;
                        s.borrow_mut().put(k, x, Val::None);
                    }
                }
                Val::None
            }
            "union" => with(self, a, "|")?,
            "intersection" => with(self, a, "&")?,
            "difference" => with(self, a, "-")?,
            "symmetric_difference" => with(self, a, "^")?,
            n => {
                a.count(1, 1)?;
                let v = self.collect(&a.v[0])?;
                let v = self.set_of(v)?;
                Val::Bool(match n {
                    "issubset" => self.compare("<=", o, &v)?,
                    "issuperset" => self.compare(">=", o, &v)?,
                    _ => matches!(self.bin("&", o, &v)?, Val::Set(s) if s.borrow().len() == 0),
                })
            }
        })
    }

    pub fn builtin(&mut self, n: &'static str, args: Vec<Val>, named: Named) -> Res<Val> {
        let mut a = Args { name: n, v: args, named };
        if is_error(n) {
            return Ok(Val::Exc(Rc::new((n.into(), match &a.v[..] {
                [] => String::new(),
                [v] if n == "KeyError" => text::repr(v, 500),
                [v] => text::plain(v),
                v => text::repr(&Val::Tuple(v.into()), 500),
            }))));
        }
        Ok(match n {
            "print" => {
                let mut words = [" ".to_string(), "\n".to_string()];
                for (w, k) in words.iter_mut().zip(["sep", "end"]) {
                    match a.named(k) {
                        Some(Val::Str(s)) => *w = s.to_string(),
                        None | Some(Val::None) => {}
                        Some(v) => return err("TypeError", format!("{k} must be None or a string, not {}", kind(&v))),
                    }
                }
                a.named("flush");
                a.count(0, usize::MAX)?;
                let mut s = String::new();
                for (i, v) in a.v.iter().enumerate() {
                    if i > 0 {
                        s.push_str(&words[0]);
                    }
                    s.push_str(&text::plain(v));
                    if s.len() > 300_000 {
                        break;
                    }
                }
                s.push_str(&words[1]);
                self.say(&s)?;
                Val::None
            }
            "input" => {
                a.count(0, 1)?;
                if let Some(v) = a.v.first() {
                    self.say(&text::plain(v))?;
                }
                let Some(s) = self.inputs.pop_front() else { return err("EOFError", "EOF when reading a line") };
                self.say(&format!("{s}\n"))?;
                str_val(s)
            }
            "len" => {
                a.count(1, 1)?;
                match len_of(&a.v[0]) {
                    Some(n) => int(n),
                    None => return err("TypeError", format!("object of type '{}' has no len()", kind(&a.v[0]))),
                }
            }
            "range" => {
                a.count(1, 3)?;
                let (x, y, s) = match a.v.len() { 1 => (0, a.int(0)?, 1), 2 => (a.int(0)?, a.int(1)?, 1), _ => (a.int(0)?, a.int(1)?, a.int(2)?) };
                if s == 0 {
                    return err("ValueError", "range() arg 3 must not be zero");
                }
                let most = i128::MAX / 8;
                if x.abs() > most || y.abs() > most || s.abs() > most {
                    return big();
                }
                Val::Range(x, y, s)
            }
            "int" => {
                a.count(0, 2)?;
                match a.v.first() {
                    None => Val::Int(0),
                    Some(Val::Str(s)) => {
                        let base = if a.v.len() > 1 { a.int(1)? } else { 10 };
                        let t = s.trim().replace('_', "").to_lowercase();
                        let t = match base { 2 => t.replacen("0b", "", 1), 8 => t.replacen("0o", "", 1), 16 => t.replacen("0x", "", 1), _ => t };
                        match u32::try_from(base).ok().filter(|b| (2..=36).contains(b)).map(|b| i128::from_str_radix(&t, b)) {
                            Some(Ok(v)) => Val::Int(v),
                            Some(Err(e)) if matches!(e.kind(), std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow) => return big(),
                            None => return err("ValueError", "int() base must be >= 2 and <= 36, or 0"),
                            _ => return err("ValueError", format!("invalid literal for int() with base {base}: {}", text::repr(&a.v[0], 200))),
                        }
                    }
                    Some(v) => match num(v) {
                        Some(Num::I(i)) => Val::Int(i),
                        Some(Num::F(f)) => cut(f)?,
                        None => return err("TypeError", format!("int() argument must be a string, a bytes-like object or a real number, not '{}'", kind(v))),
                    },
                }
            }
            "float" => {
                a.count(0, 1)?;
                match a.v.first() {
                    None => Val::Float(0.0),
                    Some(Val::Str(s)) => {
                        let t = s.trim().replace('_', "");
                        // Rust also reads words like "infinity", as Python does.
                        match t.parse::<f64>() {
                            Ok(f) => Val::Float(f),
                            Err(_) => return err("ValueError", format!("could not convert string to float: {}", text::repr(&a.v[0], 200))),
                        }
                    }
                    Some(v) => match num(v) {
                        Some(n) => Val::Float(n.real()),
                        None => return err("TypeError", format!("float() argument must be a string or a real number, not '{}'", kind(v))),
                    },
                }
            }
            "str" => {
                a.count(0, 1)?;
                match a.v.first() {
                    Some(v @ Val::Str(_)) => v.clone(),
                    v => str_val(v.map_or(String::new(), text::plain)),
                }
            }
            "bool" => {
                a.count(0, 1)?;
                Val::Bool(a.v.first().is_some_and(is_true))
            }
            "list" | "tuple" | "set" => {
                a.count(0, 1)?;
                let v = match a.v.first() {
                    Some(v) => self.collect(v)?,
                    None => Vec::new(),
                };
                match n { "list" => list(v), "tuple" => Val::Tuple(v.into()), _ => self.set_of(v)? }
            }
            "dict" => {
                let named = std::mem::take(&mut a.named);
                a.count(0, 1)?;
                let mut t = match a.v.first() {
                    Some(v) => self.table(v)?,
                    None => Table::default(),
                };
                for (k, v) in named {
                    t.put(Key::Str(k.clone()), Val::Str(k), v);
                }
                Val::Dict(Rc::new(RefCell::new(t)))
            }
            "abs" => {
                a.count(1, 1)?;
                match num(&a.v[0]) {
                    Some(Num::I(i)) => i.checked_abs().map_or_else(big, |i| Ok(Val::Int(i)))?,
                    Some(Num::F(f)) => Val::Float(f.abs()),
                    None => return err("TypeError", format!("bad operand type for abs(): '{}'", kind(&a.v[0]))),
                }
            }
            "min" | "max" => {
                let by = a.named("key").filter(|k| !matches!(k, Val::None));
                let none = a.named("default");
                a.count(1, usize::MAX)?;
                let v = if a.v.len() == 1 { self.collect(&a.v[0])? } else { std::mem::take(&mut a.v) };
                let mut best: Option<(Val, Val)> = None;
                for x in v {
                    let k = match &by {
                        Some(f) => self.call(f, vec![x.clone()], Vec::new())?,
                        None => x.clone(),
                    };
                    let better = match &best {
                        None => true,
                        Some((b, _)) => order(&k, b, if n == "min" { "<" } else { ">" }, 0)?.is_some_and(|o| if n == "min" { o.is_lt() } else { o.is_gt() }),
                    };
                    if better {
                        best = Some((k, x));
                    }
                }
                match best.map(|b| b.1).or(none) {
                    Some(v) => v,
                    None => return err("ValueError", format!("{n}() iterable argument is empty")),
                }
            }
            "sum" => {
                let from = a.or(1, "start");
                a.count(1, 2)?;
                let v = self.collect(&a.v[0])?;
                let from = from.unwrap_or(Val::Int(0));
                if matches!(from, Val::Str(_)) {
                    return err("TypeError", "sum() can't sum strings [use ''.join(seq) instead]");
                }
                self.sum(v, from)?
            }
            "sorted" => {
                if a.v.is_empty() {
                    a.count(1, 1)?;
                }
                let v = self.collect(&a.v[0])?;
                let v = self.sorted(v, &mut a)?;
                a.count(1, 1)?;
                list(v)
            }
            "reversed" => {
                a.count(1, 1)?;
                if matches!(a.v[0], Val::Set(_)) || len_of(&a.v[0]).is_none() {
                    return err("TypeError", format!("'{}' object is not reversible", kind(&a.v[0])));
                }
                let mut v = self.collect(&a.v[0])?;
                v.reverse();
                items("reversed", v, true)
            }
            "enumerate" => {
                let from = match a.or(1, "start") {
                    Some(Val::Int(i)) => i,
                    None => 0,
                    Some(v) => return err("TypeError", format!("'{}' object cannot be interpreted as an integer", kind(&v))),
                };
                a.count(1, 2)?;
                let v = self.collect(&a.v[0])?;
                items("enumerate", v.into_iter().enumerate().map(|(i, x)| Val::Tuple([Val::Int(from + i as i128), x].into())).collect(), true)
            }
            "zip" => {
                let strict = a.named("strict").is_some_and(|v| is_true(&v));
                a.count(0, usize::MAX)?;
                let mut v = Vec::new();
                for x in &a.v {
                    v.push(self.collect(x)?);
                }
                let k = v.iter().map(Vec::len).min().unwrap_or(0);
                if strict && v.iter().any(|x| x.len() != k) {
                    return err("ValueError", "zip() arguments have different lengths");
                }
                items("zip", (0..k).map(|i| Val::Tuple(v.iter().map(|x| x[i].clone()).collect())).collect(), true)
            }
            "map" | "filter" => {
                a.count(2, if n == "map" { usize::MAX } else { 2 })?;
                let f = a.v.remove(0);
                let mut v = Vec::new();
                for x in &a.v {
                    v.push(self.collect(x)?);
                }
                let k = v.iter().map(Vec::len).min().unwrap_or(0);
                let mut out = Vec::with_capacity(k);
                for i in 0..k {
                    let x: Vec<Val> = v.iter().map(|x| x[i].clone()).collect();
                    let one = x[0].clone();
                    let y = if matches!(f, Val::None) { one.clone() } else { self.call(&f, x, Vec::new())? };
                    if n == "map" {
                        out.push(y);
                    } else if is_true(&y) {
                        out.push(one);
                    }
                }
                items(if n == "map" { "map" } else { "filter" }, out, true)
            }
            "round" => {
                let k = a.or(1, "ndigits").filter(|v| !matches!(v, Val::None));
                a.count(1, 2)?;
                let places = match &k {
                    None => None,
                    Some(Val::Int(i)) => Some(i32::try_from(*i).unwrap_or(if *i > 0 { 400 } else { -400 })),
                    Some(v) => return err("TypeError", format!("'{}' object cannot be interpreted as an integer", kind(v))),
                };
                match (num(&a.v[0]), places) {
                    (Some(Num::I(i)), None | Some(0..)) => Val::Int(i),
                    (Some(Num::I(i)), Some(k)) => match 10i128.checked_pow(k.unsigned_abs()) {
                        Some(p) => {
                            let (q, r) = (floor_div(i, p).unwrap_or(0), floor_mod(i, p));
                            Val::Int((if r * 2 > p || (r * 2 == p && q % 2 != 0) { q + 1 } else { q }) * p)
                        }
                        None => Val::Int(0),
                    },
                    (Some(Num::F(f)), None) => cut(f.round_ties_even())?,
                    (Some(Num::F(f)), Some(k)) if !f.is_finite() || k > 300 => Val::Float(f),
                    (Some(Num::F(f)), Some(k @ 0..)) => Val::Float(format!("{f:.*}", k as usize).parse().unwrap_or(f)),
                    (Some(Num::F(f)), Some(k)) => {
                        let p = 10f64.powi(-k);
                        Val::Float(if p.is_finite() { (f / p).round_ties_even() * p } else { 0.0 })
                    }
                    _ => return err("TypeError", format!("type {} doesn't define __round__ method", kind(&a.v[0]))),
                }
            }
            "any" | "all" => {
                a.count(1, 1)?;
                let v = self.collect(&a.v[0])?;
                Val::Bool(if n == "any" { v.iter().any(is_true) } else { v.iter().all(is_true) })
            }
            "type" => {
                a.count(1, 1)?;
                match builtin(kind(&a.v[0])) {
                    Some(v) => v,
                    None => str_val(format!("<class '{}'>", kind(&a.v[0]))),
                }
            }
            "isinstance" => {
                a.count(2, 2)?;
                let is = |c: &Val| match c {
                    Val::Builtin("object") => true,
                    Val::Builtin("int") => matches!(a.v[0], Val::Int(_) | Val::Bool(_)),
                    Val::Builtin("Exception") => matches!(a.v[0], Val::Exc(_)),
                    Val::Builtin(c) => kind(&a.v[0]) == *c,
                    _ => false,
                };
                match &a.v[1] {
                    Val::Tuple(t) => Val::Bool(t.iter().any(is)),
                    c @ Val::Builtin(k) if is_class(k) || *k == "object" => Val::Bool(is(c)),
                    _ => return err("TypeError", "isinstance() arg 2 must be a type, a tuple of types, or a union"),
                }
            }
            "ord" => {
                a.count(1, 1)?;
                let s = a.text(0)?;
                let mut c = s.chars();
                match (c.next(), c.next()) {
                    (Some(c), None) => Val::Int((c as u32).into()),
                    _ => return err("TypeError", format!("ord() expected a character, but string of length {} found", s.chars().count())),
                }
            }
            "chr" => {
                a.count(1, 1)?;
                match u32::try_from(a.int(0)?).ok().and_then(char::from_u32) {
                    Some(c) => str_val(c.to_string()),
                    None => return err("ValueError", "chr() arg not in range(0x110000)"),
                }
            }
            "divmod" => {
                a.count(2, 2)?;
                let (x, y) = (a.v[0].clone(), a.v[1].clone());
                Val::Tuple([self.bin("//", &x, &y)?, self.bin("%", &x, &y)?].into())
            }
            "pow" => {
                a.count(2, 3)?;
                if a.v.len() == 3 {
                    let (mut b, mut e, m) = (a.int(0)?, a.int(1)?, a.int(2)?);
                    if m == 0 || e < 0 || m.abs() > 1 << 62 {
                        return err("ValueError", "pow() with three arguments needs small whole numbers here");
                    }
                    let mut r = 1 % m;
                    b = floor_mod(b, m);
                    while e > 0 {
                        if e & 1 == 1 {
                            r = floor_mod(r * b, m);
                        }
                        b = floor_mod(b * b, m);
                        e >>= 1;
                    }
                    return Ok(Val::Int(r));
                }
                let (x, y) = (a.v[0].clone(), a.v[1].clone());
                self.bin("**", &x, &y)?
            }
            "repr" => {
                a.count(1, 1)?;
                str_val(text::repr(&a.v[0], usize::MAX))
            }
            "format" => {
                a.count(1, 2)?;
                let f = if a.v.len() > 1 { a.text(1)? } else { "".into() };
                str_val(text::format(&a.v[0], &f)?)
            }
            "iter" => {
                a.count(1, 1)?;
                match &a.v[0] {
                    v @ Val::Items(i) if i.2.is_some() => v.clone(),
                    v => {
                        let v = self.collect(v)?;
                        items("iterator", v, true)
                    }
                }
            }
            "next" => {
                a.count(1, 2)?;
                let Val::Items(i) = &a.v[0] else { return err("TypeError", format!("'{}' object is not an iterator", kind(&a.v[0]))) };
                if i.2.is_none() {
                    return err("TypeError", format!("'{}' object is not an iterator", kind(&a.v[0])));
                }
                match self.iter(&a.v[0])?.next()?.or_else(|| a.v.get(1).cloned()) {
                    Some(v) => v,
                    None => return err("StopIteration", ""),
                }
            }
            "bin" | "hex" | "oct" => {
                a.count(1, 1)?;
                let f = match n { "bin" => "#b", "hex" => "#x", _ => "#o" };
                str_val(text::format(&Val::Int(a.int(0)?), f)?)
            }
            "callable" => {
                a.count(1, 1)?;
                Val::Bool(matches!(a.v[0], Val::Func(_) | Val::Builtin(_) | Val::Method(..)))
            }
            "exit" | "quit" => return err("SystemExit", ""),
            _ => return err("RuntimeError", format!("{n}() is not part of the Code lab")),
        })
    }

    fn sum(&mut self, v: Vec<Val>, from: Val) -> Res<Val> {
        let mut now = from;
        let mut it = v.into_iter().peekable();
        // Whole numbers first; from the first float on, the lost small parts are added at the end.
        while let (Val::Int(_) | Val::Bool(_), Some(Val::Int(_) | Val::Bool(_))) = (&now, it.peek()) {
            if let Some(x) = it.next() {
                now = self.bin("+", &now, &x)?;
            }
        }
        if let (Some(n), Some(Val::Float(_) | Val::Int(_) | Val::Bool(_))) = (num(&now), it.peek()) {
            if matches!(it.peek(), Some(Val::Float(_))) || matches!(now, Val::Float(_)) {
                let (mut hi, mut lo) = (n.real(), 0.0);
                while let Some(x) = it.peek().and_then(num) {
                    let x = x.real();
                    let t: f64 = hi + x;
                    lo += if hi.abs() >= x.abs() { (hi - t) + x } else { (x - t) + hi };
                    hi = t;
                    it.next();
                }
                now = Val::Float(if lo.is_finite() { hi + lo } else { hi });
            }
        }
        for x in it {
            now = self.bin("+", &now, &x)?;
        }
        Ok(now)
    }

    fn of_module(&mut self, m: &str, n: &str, args: Vec<Val>, named: Named) -> Res<Val> {
        let mut a = Args { name: n, v: args, named };
        match m {
            "math" => self.math(&mut a),
            "random" => self.random(&mut a),
            _ => {
                a.count(1, 1)?;
                let v = self.collect(&a.v[0])?;
                self.statistics(n, v)
            }
        }
    }

    fn math(&mut self, a: &mut Args) -> Res<Val> {
        let domain = || err("ValueError", "math domain error");
        Ok(match a.name {
            "log" => {
                a.count(1, 2)?;
                let x = a.real(0)?;
                if x <= 0.0 {
                    return domain();
                }
                if a.v.len() == 1 {
                    Val::Float(x.ln())
                } else {
                    let b = a.real(1)?.ln();
                    if b == 0.0 {
                        return err("ZeroDivisionError", "float division by zero");
                    }
                    Val::Float(x.ln() / b)
                }
            }
            "atan2" | "pow" => {
                a.count(2, 2)?;
                let (x, y) = (a.real(0)?, a.real(1)?);
                Val::Float(if a.name == "pow" { x.powf(y) } else { x.atan2(y) })
            }
            "hypot" => {
                let mut s = 0.0;
                for i in 0..a.v.len() {
                    s += a.real(i)?.powi(2);
                }
                Val::Float(if a.v.len() == 2 { a.real(0)?.hypot(a.real(1)?) } else { s.sqrt() })
            }
            "dist" => {
                a.count(2, 2)?;
                let (x, y) = (self.collect(&a.v[0])?, self.collect(&a.v[1])?);
                if x.len() != y.len() {
                    return err("ValueError", "both points must have the same number of dimensions");
                }
                let mut d = Vec::new();
                for (x, y) in x.iter().zip(&y) {
                    let (Some(x), Some(y)) = (num(x), num(y)) else { return err("TypeError", "must be real number") };
                    d.push(x.real() - y.real());
                }
                Val::Float(if let [x, y] = d[..] { x.hypot(y) } else { d.iter().map(|x| x * x).sum::<f64>().sqrt() })
            }
            "gcd" => {
                let mut g = 0i128;
                for i in 0..a.v.len() {
                    let mut b = a.int(i)?.abs();
                    while b != 0 {
                        (g, b) = (b, g % b);
                    }
                }
                Val::Int(g)
            }
            "comb" => {
                a.count(2, 2)?;
                let (n, k) = (a.int(0)?, a.int(1)?);
                if n < 0 || k < 0 {
                    return err("ValueError", "n must be a non-negative integer");
                }
                let mut r = 1i128;
                for i in 0..k.min(n - k).max(0) {
                    r = match r.checked_mul(n - i) {
                        Some(r) => r / (i + 1),
                        None => return big(),
                    };
                }
                Val::Int(if k > n { 0 } else { r })
            }
            "prod" => {
                a.count(1, 1)?;
                let mut now = Val::Int(1);
                for x in self.collect(&a.v[0])? {
                    now = self.bin("*", &now, &x)?;
                }
                now
            }
            "isclose" => {
                let mut opt = |n: &str, or: f64| a.named(n).and_then(|v| num(&v)).map_or(or, Num::real);
                let (rel, abs) = (opt("rel_tol", 1e-9), opt("abs_tol", 0.0));
                a.count(2, 2)?;
                let (x, y) = (a.real(0)?, a.real(1)?);
                Val::Bool(x == y || (x - y).abs() <= (rel * x.abs().max(y.abs())).max(abs))
            }
            n => {
                a.count(1, 1)?;
                if let ("floor" | "ceil" | "trunc", Some(Num::I(i))) = (n, num(&a.v[0])) {
                    return Ok(Val::Int(i));
                }
                if n == "factorial" {
                    let k = a.int(0)?;
                    if k < 0 {
                        return err("ValueError", "factorial() not defined for negative values");
                    }
                    let mut r = 1i128;
                    for i in 1..=k {
                        r = match r.checked_mul(i) {
                            Some(r) => r,
                            None => return big(),
                        };
                    }
                    return Ok(Val::Int(r));
                }
                let x = a.real(0)?;
                let y = match n {
                    "sqrt" if x < 0.0 => return domain(),
                    "log2" | "log10" if x <= 0.0 => return domain(),
                    "asin" | "acos" if x.abs() > 1.0 => return domain(),
                    "floor" => return cut(x.floor()),
                    "ceil" => return cut(x.ceil()),
                    "trunc" => return cut(x),
                    "isnan" => return Ok(Val::Bool(x.is_nan())),
                    "isinf" => return Ok(Val::Bool(x.is_infinite())),
                    "sqrt" => x.sqrt(),
                    "exp" => x.exp(),
                    "log2" => x.log2(),
                    "log10" => x.log10(),
                    "sin" => x.sin(),
                    "cos" => x.cos(),
                    "tan" => x.tan(),
                    "asin" => x.asin(),
                    "acos" => x.acos(),
                    "atan" => x.atan(),
                    "sinh" => x.sinh(),
                    "cosh" => x.cosh(),
                    "tanh" => x.tanh(),
                    _ => x.abs(),
                };
                if y.is_infinite() && x.is_finite() {
                    return err("OverflowError", "math range error");
                }
                Val::Float(y)
            }
        })
    }

    fn random(&mut self, a: &mut Args) -> Res<Val> {
        let k = a.or(usize::MAX, "k").or_else(|| (a.name == "sample").then(|| a.v.get(1).cloned()).flatten());
        let weights = if a.name == "choices" { a.or(1, "weights") } else { None };
        a.count(0, 3)?;
        Ok(match a.name {
            "seed" => {
                self.rng = match a.v.first() {
                    None | Some(Val::None) => Rng::from_clock(),
                    _ => Rng::new(a.int(0)?.unsigned_abs()),
                };
                Val::None
            }
            "random" => Val::Float(self.rng.real()),
            "uniform" => {
                let (x, y) = (a.real(0)?, a.real(1)?);
                Val::Float(x + (y - x) * self.rng.real())
            }
            "gauss" | "normalvariate" => {
                let (mu, s) = (if a.v.is_empty() { 0.0 } else { a.real(0)? }, if a.v.len() < 2 { 1.0 } else { a.real(1)? });
                let z = if a.name == "gauss" { self.rng.gauss() } else { self.rng.normal() };
                Val::Float(mu + z * s)
            }
            "randint" | "randrange" => {
                let (lo, hi, step) = match (a.name, a.v.len()) {
                    ("randint", _) => (a.int(0)?, a.int(1)? + 1, 1),
                    (_, 1) => (0, a.int(0)?, 1),
                    (_, 2) => (a.int(0)?, a.int(1)?, 1),
                    _ => (a.int(0)?, a.int(1)?, a.int(2)?),
                };
                let n = if step == 0 { 0 } else { len_of(&Val::Range(lo, hi, step)).unwrap_or(0) };
                if n == 0 {
                    return err("ValueError", format!("empty range for randrange() ({lo}, {hi}, {})", hi - lo));
                }
                Val::Int(lo + self.rng.below(n as u64) as i128 * step)
            }
            "shuffle" => {
                let Some(Val::List(l)) = a.v.first() else { return err("TypeError", "shuffle() needs a list") };
                let mut l = l.borrow_mut();
                for i in (1..l.len()).rev() {
                    let j = self.rng.below(i as u64 + 1) as usize;
                    l.swap(i, j);
                }
                Val::None
            }
            n => {
                let Some(row) = a.v.first().cloned() else { return err("TypeError", format!("{n}() is missing an argument")) };
                if matches!(row, Val::Set(_) | Val::Dict(_)) || len_of(&row).is_none() {
                    return err("TypeError", format!("'{}' object is not subscriptable", kind(&row)));
                }
                let mut v = self.collect(&row)?;
                let many = match k {
                    Some(Val::Int(k)) => usize::try_from(k).unwrap_or(0),
                    _ => 1,
                };
                self.room(many)?;
                match n {
                    "choice" | "choices" if v.is_empty() => return err("IndexError", "Cannot choose from an empty sequence"),
                    "choice" => v.swap_remove(self.rng.below(v.len() as u64) as usize),
                    "choices" => {
                        let mut sums = Vec::new();
                        if let Some(w) = weights.filter(|w| !matches!(w, Val::None)) {
                            let mut s = 0.0;
                            for w in self.collect(&w)? {
                                s += num(&w).map_or(0.0, Num::real);
                                sums.push(s);
                            }
                            if sums.len() != v.len() {
                                return err("ValueError", "The number of weights does not match the population");
                            }
                            if s <= 0.0 {
                                return err("ValueError", "Total of weights must be greater than zero");
                            }
                        }
                        list((0..many).map(|_| {
                            let r = self.rng.real();
                            let i = match sums.last() {
                                Some(all) => sums.partition_point(|s| *s <= r * all),
                                None => (r * v.len() as f64) as usize,
                            };
                            v[i.min(v.len() - 1)].clone()
                        }).collect())
                    }
                    _ => {
                        if many > v.len() {
                            return err("ValueError", "Sample larger than population or is negative");
                        }
                        list(self.rng.sample(v.len(), many).into_iter().map(|i| v[i].clone()).collect())
                    }
                }
            }
        })
    }

    fn statistics(&mut self, n: &str, v: Vec<Val>) -> Res<Val> {
        let bad = |m: String| err("ValueError", m);
        if n == "mode" {
            let mut t = Table::default();
            for x in &v {
                let k = key(x)?;
                let c = if let Some(Val::Int(c)) = t.get(&k) { *c } else { 0 };
                t.put(k, x.clone(), Val::Int(c + 1));
            }
            let mut best = (0, Val::None);
            for (k, c) in t.iter() {
                if let Val::Int(c) = c {
                    if *c > best.0 {
                        best = (*c, k.clone());
                    }
                }
            }
            return if v.is_empty() { bad("no mode for empty data".into()) } else { Ok(best.1) };
        }
        if v.is_empty() {
            return bad(match n { "median" => "no median for empty data".into(), "mean" => "mean requires at least one data point".into(), _ => format!("{n} requires at least one data point") });
        }
        let mut x = Vec::new();
        for a in &v {
            let Some(a) = num(a) else { return err("TypeError", format!("can't convert type '{}' to numerator/denominator", kind(a))) };
            x.push(a.real());
        }
        let whole = v.iter().all(|x| matches!(x, Val::Int(_) | Val::Bool(_)));
        // Python gives a whole number back when whole numbers have a whole answer.
        let give = |r: f64| if whole && r.fract() == 0.0 { Val::Int(r as i128) } else { Val::Float(r) };
        let k = x.len() as f64;
        if n == "median" {
            let mut s = v.clone();
            s = sort(s.into_iter().map(|a| (a, Val::None)).collect())?.into_iter().map(|a| a.0).collect();
            let m = s.len() / 2;
            if s.len() % 2 == 1 {
                return Ok(s[m].clone());
            }
            let two = self.bin("+", &s[m - 1], &s[m])?;
            return self.bin("/", &two, &Val::Int(2));
        }
        let mean = share(&x, k);
        if n == "mean" {
            return Ok(give(mean));
        }
        let all = !n.starts_with('p');
        if all && x.len() < 2 {
            return bad(format!("{n} requires at least two data points"));
        }
        let var = share(&x.iter().map(|a| (a - mean) * (a - mean)).collect::<Vec<_>>(), k - f64::from(u8::from(all)));
        Ok(if n.ends_with("stdev") { Val::Float(var.sqrt()) } else { give(var) })
    }
}

/// The sum of `v` over `k`, with the parts that rounding loses kept to the end.
fn share(v: &[f64], k: f64) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0);
    for x in v {
        let t = hi + x;
        lo += if hi.abs() >= x.abs() { (hi - t) + x } else { (x - t) + hi };
        hi = t;
    }
    let q = (hi + lo) / k;
    q + ((-q).mul_add(k, hi) + lo) / k
}

fn cut(f: f64) -> Res<Val> {
    if f.is_nan() {
        return err("ValueError", "cannot convert float NaN to integer");
    }
    if f.is_infinite() {
        return err("OverflowError", "cannot convert float infinity to integer");
    }
    if f.abs() > 1e38 {
        return big();
    }
    Ok(Val::Int(f.trunc() as i128))
}

/// `"%s is %.2f" % (…)`.
pub(super) fn percent(s: &str, v: &[Val]) -> Res<String> {
    let c: Vec<char> = s.chars().collect();
    let (mut out, mut i, mut at) = (String::new(), 0, 0);
    while i < c.len() {
        if c[i] != '%' {
            out.push(c[i]);
            i += 1;
            continue;
        }
        i += 1;
        if c.get(i) == Some(&'%') {
            out.push('%');
            i += 1;
            continue;
        }
        let a = i;
        while c.get(i).is_some_and(|x| x.is_ascii_digit() || "+-. #".contains(*x)) {
            i += 1;
        }
        let flags: String = c[a..i].iter().collect();
        let Some(t) = c.get(i) else { return err("ValueError", "incomplete format") };
        i += 1;
        let Some(x) = v.get(at) else { return err("TypeError", "not enough arguments for format string") };
        at += 1;
        let left = flags.contains('-');
        let spec = format!("{}{}", if left { "<" } else { ">" }, flags.replace('-', ""));
        let whole = |f: f64| cut(f);
        out.push_str(&match t {
            's' => text::format(&str_val(text::plain(x)), &spec)?,
            'r' => text::format(&str_val(text::repr(x, usize::MAX)), &spec)?,
            'd' | 'i' | 'x' | 'f' | 'e' | 'g' | 'F' | 'E' | 'G' => {
                let Some(k) = num(x) else {
                    return err("TypeError", if "di".contains(*t) { format!("%{t} format: a real number is required, not {}", kind(x)) } else { format!("must be real number, not {}", kind(x)) });
                };
                let spec = if left { spec } else { spec.replacen('>', "", 1) };
                match t {
                    'd' | 'i' => text::format(&whole(k.real()).map(|w| if let Num::I(i) = k { Val::Int(i) } else { w })?, &format!("{spec}d"))?,
                    'x' => text::format(x, &format!("{spec}x"))?,
                    t => text::format(&Val::Float(k.real()), &format!("{spec}{t}"))?,
                }
            }
            t => return err("ValueError", format!("unsupported format character '{t}' (0x{:x}) at index {}", *t as u32, i - 1)),
        });
    }
    if at < v.len() && !matches!(v, [Val::Dict(_)]) {
        return err("TypeError", "not all arguments converted during string formatting");
    }
    Ok(out)
}

/// The random numbers of Python: the same seed gives the same numbers.
pub(super) struct Rng {
    s: [u32; 624],
    at: usize,
    spare: Option<f64>,
}
impl Rng {
    pub fn from_clock() -> Rng {
        Rng::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos()))
    }
    fn new(seed: u128) -> Rng {
        let mut keys: Vec<u32> = (0..4).map(|i| (seed >> (32 * i)) as u32).collect();
        while keys.len() > 1 && keys.last() == Some(&0) {
            keys.pop();
        }
        let mut s = [0u32; 624];
        s[0] = 19_650_218;
        for i in 1..624 {
            s[i] = 1_812_433_253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        let (mut i, mut j) = (1, 0);
        for _ in 0..624.max(keys.len()) {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_664_525)).wrapping_add(keys[j]).wrapping_add(j as u32);
            i += 1;
            j = (j + 1) % keys.len();
            if i == 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        s[0] = 0x8000_0000;
        Rng { s, at: 624, spare: None }
    }
    fn word(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = (self.s[i] & 0x8000_0000) | (self.s[(i + 1) % 624] & 0x7fff_ffff);
                self.s[i] = self.s[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.s[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
    fn real(&mut self) -> f64 {
        let (a, b) = (self.word() >> 5, self.word() >> 6);
        (f64::from(a) * 67_108_864.0 + f64::from(b)) / 9_007_199_254_740_992.0
    }
    fn below(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        loop {
            let r = if k <= 32 {
                u64::from(self.word() >> (32 - k))
            } else {
                let lo = u64::from(self.word());
                lo | u64::from(self.word() >> (64 - k)) << 32
            };
            if r < n {
                return r;
            }
        }
    }
    fn gauss(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let x = self.real() * std::f64::consts::TAU;
        let g = (-2.0 * (1.0 - self.real()).ln()).sqrt();
        self.spare = Some(x.sin() * g);
        x.cos() * g
    }
    fn normal(&mut self) -> f64 {
        let magic = 4.0 * (-0.5f64).exp() / 2f64.sqrt();
        loop {
            let a = self.real();
            let b = 1.0 - self.real();
            let z = magic * (a - 0.5) / b;
            if z * z / 4.0 <= -b.ln() {
                return z;
            }
        }
    }
    /// `k` different places of `n`.
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut most = 21usize;
        if k > 5 {
            most += 4usize.pow(((k * 3) as f64).log(4.0).ceil() as u32);
        }
        let mut out = Vec::with_capacity(k);
        if n <= most {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.below((n - i) as u64) as usize;
                out.push(pool[j]);
                pool[j] = pool[n - i - 1];
            }
        } else {
            let mut seen = std::collections::HashSet::new();
            while out.len() < k {
                let j = self.below(n as u64) as usize;
                if seen.insert(j) {
                    out.push(j);
                }
            }
        }
        out
    }
}

