//! A small expression language for filters and derived columns, evaluated column-wise and
//! translated to pandas for the exported script.
//!
//! `age >= 18 and (city == "Cairo" or not isnull(score))`, `price * qty`, `log1p(income)`,
//! `contains(title, "sale")`, `year(date) == 2024`. Column names with spaces go in backticks.
//! Comparisons with a missing value are false (`!=` true), as in pandas.

use super::frame::{parse_time, Data, Frame};
use crate::{bail, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Str(String),
    Bool(bool),
    Null,
    Col(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(String, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Col(String),
    Op(String),
    LParen,
    RParen,
    Comma,
}

fn lex(s: &str) -> Result<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let st = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || c[i] == 'e' || c[i] == 'E' || ((c[i] == '-' || c[i] == '+') && matches!(c[i - 1], 'e' | 'E'))) {
                i += 1;
            }
            let t: String = c[st..i].iter().collect();
            out.push(Tok::Num(t.parse().map_err(|_| crate::Error::new(format!("Bad number {t}")))?));
        } else if ch == '"' || ch == '\'' {
            let q = ch;
            i += 1;
            let mut t = String::new();
            while i < c.len() && c[i] != q {
                if c[i] == '\\' && i + 1 < c.len() {
                    i += 1;
                }
                t.push(c[i]);
                i += 1;
            }
            if i >= c.len() {
                bail!("A text in the expression has no closing quote");
            }
            i += 1;
            out.push(Tok::Str(t));
        } else if ch == '`' {
            i += 1;
            let st = i;
            while i < c.len() && c[i] != '`' {
                i += 1;
            }
            out.push(Tok::Col(c[st..i].iter().collect()));
            i += 1;
        } else if ch.is_alphabetic() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_' || c[i] == '.') {
                i += 1;
            }
            out.push(Tok::Ident(c[st..i].iter().collect()));
        } else if ch == '(' {
            out.push(Tok::LParen);
            i += 1;
        } else if ch == ')' {
            out.push(Tok::RParen);
            i += 1;
        } else if ch == ',' {
            out.push(Tok::Comma);
            i += 1;
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            if ["==", "!=", "<=", ">=", "&&", "||"].contains(&two.as_str()) {
                out.push(Tok::Op(match two.as_str() {
                    "&&" => "and".into(),
                    "||" => "or".into(),
                    t => t.into(),
                }));
                i += 2;
            } else if "+-*/%<>=!&|~".contains(ch) {
                out.push(Tok::Op(match ch {
                    '=' => "==".into(),
                    '!' | '~' => "not".into(),
                    '&' => "and".into(),
                    '|' => "or".into(),
                    c => c.to_string(),
                }));
                i += 1;
            } else {
                bail!("Unexpected character '{ch}' in the expression");
            }
        }
    }
    Ok(out)
}

struct P {
    t: Vec<Tok>,
    i: usize,
}

impl P {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn is_word(&self, w: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(x)) if x.eq_ignore_ascii_case(w)) || matches!(self.peek(), Some(Tok::Op(x)) if x == w)
    }
    fn or(&mut self) -> Result<Expr> {
        let mut a = self.and()?;
        while self.is_word("or") {
            self.i += 1;
            a = Expr::Bin("or".into(), Box::new(a), Box::new(self.and()?));
        }
        Ok(a)
    }
    fn and(&mut self) -> Result<Expr> {
        let mut a = self.not()?;
        while self.is_word("and") {
            self.i += 1;
            a = Expr::Bin("and".into(), Box::new(a), Box::new(self.not()?));
        }
        Ok(a)
    }
    fn not(&mut self) -> Result<Expr> {
        if self.is_word("not") {
            self.i += 1;
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        self.cmp()
    }
    fn cmp(&mut self) -> Result<Expr> {
        let a = self.add()?;
        if let Some(Tok::Op(o)) = self.peek() {
            if ["==", "!=", "<", "<=", ">", ">="].contains(&o.as_str()) {
                let o = o.clone();
                self.i += 1;
                return Ok(Expr::Bin(o, Box::new(a), Box::new(self.add()?)));
            }
        }
        Ok(a)
    }
    fn add(&mut self) -> Result<Expr> {
        let mut a = self.mul()?;
        while let Some(Tok::Op(o)) = self.peek() {
            if o != "+" && o != "-" {
                break;
            }
            let o = o.clone();
            self.i += 1;
            a = Expr::Bin(o, Box::new(a), Box::new(self.mul()?));
        }
        Ok(a)
    }
    fn mul(&mut self) -> Result<Expr> {
        let mut a = self.unary()?;
        while let Some(Tok::Op(o)) = self.peek() {
            if o != "*" && o != "/" && o != "%" {
                break;
            }
            let o = o.clone();
            self.i += 1;
            a = Expr::Bin(o, Box::new(a), Box::new(self.unary()?));
        }
        Ok(a)
    }
    fn unary(&mut self) -> Result<Expr> {
        if matches!(self.peek(), Some(Tok::Op(o)) if o == "-") {
            self.i += 1;
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        self.primary()
    }
    fn primary(&mut self) -> Result<Expr> {
        let Some(t) = self.peek().cloned() else { bail!("The expression ends too early") };
        self.i += 1;
        Ok(match t {
            Tok::Num(v) => Expr::Num(v),
            Tok::Str(s) => Expr::Str(s),
            Tok::Col(c) => Expr::Col(c),
            Tok::LParen => {
                let e = self.or()?;
                if self.peek() != Some(&Tok::RParen) {
                    bail!("Missing ')' in the expression");
                }
                self.i += 1;
                e
            }
            Tok::Ident(w) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.i += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.or()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.i += 1;
                                continue;
                            }
                            break;
                        }
                    }
                    if self.peek() != Some(&Tok::RParen) {
                        bail!("Missing ')' after the arguments of {w}");
                    }
                    self.i += 1;
                    let f = w.to_ascii_lowercase();
                    if !FUNCTIONS.contains(&f.as_str()) {
                        bail!("Unknown function {w} (known: {})", FUNCTIONS.join(", "));
                    }
                    Expr::Call(f, args)
                } else {
                    match w.as_str() {
                        "true" | "True" => Expr::Bool(true),
                        "false" | "False" => Expr::Bool(false),
                        "null" | "None" | "NaN" | "nan" => Expr::Null,
                        _ => Expr::Col(w),
                    }
                }
            }
            other => bail!("Unexpected {other:?} in the expression"),
        })
    }
}

pub const FUNCTIONS: &[&str] = &["isnull", "notnull", "contains", "startswith", "endswith", "lower", "upper", "len", "abs", "log", "log1p", "sqrt", "exp", "round", "year", "month", "day", "hour", "weekday", "min", "max"];

pub fn parse(s: &str) -> Result<Expr> {
    let t = lex(s)?;
    if t.is_empty() {
        bail!("The expression is empty");
    }
    let mut p = P { t, i: 0 };
    let e = p.or()?;
    if p.i != p.t.len() {
        bail!("Unexpected text after the expression: {:?}", p.t[p.i]);
    }
    Ok(e)
}

/// Columns the expression reads.
pub fn columns(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Col(c) => {
            if !out.contains(c) {
                out.push(c.clone())
            }
        }
        Expr::Neg(a) | Expr::Not(a) => columns(a, out),
        Expr::Bin(_, a, b) => {
            columns(a, out);
            columns(b, out)
        }
        Expr::Call(_, args) => args.iter().for_each(|a| columns(a, out)),
        _ => {}
    }
}

/// A value per row.
#[derive(Debug, Clone)]
pub enum V {
    Num(Vec<f64>),
    Str(Vec<Option<String>>),
    Bool(Vec<Option<bool>>),
    Time(Vec<f64>),
}

impl V {
    pub fn into_data(self) -> Data {
        match self {
            V::Num(v) => Data::Num(v),
            V::Str(v) => Data::Str(v),
            V::Bool(v) => Data::Bool(v),
            V::Time(v) => Data::Time(v),
        }
    }
    fn nums(&self) -> Vec<f64> {
        match self {
            V::Num(v) | V::Time(v) => v.clone(),
            V::Bool(v) => v.iter().map(|b| b.map_or(f64::NAN, |b| b as u8 as f64)).collect(),
            V::Str(v) => v.iter().map(|s| s.as_deref().and_then(|s| s.trim().parse().ok()).unwrap_or(f64::NAN)).collect(),
        }
    }
    fn strs(&self) -> Vec<Option<String>> {
        match self {
            V::Str(v) => v.clone(),
            other => other.clone().into_data().to_text(),
        }
    }
    pub fn truthy(&self) -> Vec<bool> {
        match self {
            V::Bool(v) => v.iter().map(|b| b.unwrap_or(false)).collect(),
            V::Num(v) | V::Time(v) => v.iter().map(|x| !x.is_nan() && *x != 0.0).collect(),
            V::Str(v) => v.iter().map(|s| s.as_deref().is_some_and(|s| !s.is_empty())).collect(),
        }
    }
    fn nulls(&self) -> Vec<bool> {
        match self {
            V::Num(v) | V::Time(v) => v.iter().map(|x| x.is_nan()).collect(),
            V::Str(v) => v.iter().map(|s| s.is_none()).collect(),
            V::Bool(v) => v.iter().map(|s| s.is_none()).collect(),
        }
    }
}

pub fn eval(e: &Expr, f: &Frame) -> Result<V> {
    let n = f.rows();
    Ok(match e {
        Expr::Num(x) => V::Num(vec![*x; n]),
        Expr::Str(s) => V::Str(vec![Some(s.clone()); n]),
        Expr::Bool(b) => V::Bool(vec![Some(*b); n]),
        Expr::Null => V::Num(vec![f64::NAN; n]),
        Expr::Col(c) => match &f.col(c)?.data {
            Data::Num(v) => V::Num(v.clone()),
            Data::Time(v) => V::Time(v.clone()),
            Data::Str(v) => V::Str(v.clone()),
            Data::Bool(v) => V::Bool(v.clone()),
        },
        Expr::Neg(a) => V::Num(eval(a, f)?.nums().into_iter().map(|x| -x).collect()),
        Expr::Not(a) => V::Bool(eval(a, f)?.truthy().into_iter().map(|b| Some(!b)).collect()),
        Expr::Bin(op, a, b) => {
            let (x, y) = (eval(a, f)?, eval(b, f)?);
            match op.as_str() {
                "and" | "or" => {
                    let (p, q) = (x.truthy(), y.truthy());
                    V::Bool(p.iter().zip(&q).map(|(a, b)| Some(if op == "and" { *a && *b } else { *a || *b })).collect())
                }
                "+" if matches!(x, V::Str(_)) && matches!(y, V::Str(_)) => {
                    V::Str(x.strs().into_iter().zip(y.strs()).map(|(a, b)| Some(format!("{}{}", a?, b?))).collect())
                }
                "+" | "-" | "*" | "/" | "%" => {
                    let (p, q) = (x.nums(), y.nums());
                    V::Num(
                        p.iter()
                            .zip(&q)
                            .map(|(a, b)| match op.as_str() {
                                "+" => a + b,
                                "-" => a - b,
                                "*" => a * b,
                                "/" => a / b,
                                _ => a - b * (a / b).floor(),
                            })
                            .collect(),
                    )
                }
                _ => compare(op, &x, &y),
            }
        }
        Expr::Call(name, args) => call(name, args, f)?,
    })
}

fn compare(op: &str, x: &V, y: &V) -> V {
    let (nx, ny) = (x.nulls(), y.nulls());
    let order: Vec<Option<std::cmp::Ordering>> = match (x, y) {
        (V::Str(a), V::Str(b)) => a.iter().zip(b).map(|(p, q)| Some(p.as_deref()?.cmp(q.as_deref()?))).collect(),
        (V::Time(t), V::Str(s)) => t.iter().zip(s).map(|(p, q)| p.partial_cmp(&parse_time(q.as_deref()?, false)?)).collect(),
        (V::Str(s), V::Time(t)) => s.iter().zip(t).map(|(q, p)| parse_time(q.as_deref()?, false)?.partial_cmp(p)).collect(),
        (V::Str(_), _) | (_, V::Str(_)) => {
            let (a, b) = (x.strs(), y.strs());
            let (pa, pb) = (x.nums(), y.nums());
            a.iter().zip(&b).zip(pa.iter().zip(&pb)).map(|((p, q), (u, v))| if u.is_nan() || v.is_nan() { Some(p.as_deref()?.cmp(q.as_deref()?)) } else { u.partial_cmp(v) }).collect()
        }
        _ => {
            let (a, b) = (x.nums(), y.nums());
            a.iter().zip(&b).map(|(p, q)| p.partial_cmp(q)).collect()
        }
    };
    use std::cmp::Ordering::*;
    V::Bool(
        order
            .iter()
            .zip(nx.iter().zip(&ny))
            .map(|(o, (a, b))| {
                if *a || *b || o.is_none() {
                    return Some(op == "!=");
                }
                let o = o.unwrap();
                Some(match op {
                    "==" => o == Equal,
                    "!=" => o != Equal,
                    "<" => o == Less,
                    "<=" => o != Greater,
                    ">" => o == Greater,
                    _ => o != Less,
                })
            })
            .collect(),
    )
}

fn call(name: &str, args: &[Expr], f: &Frame) -> Result<V> {
    let arg = |i: usize| -> Result<V> {
        match args.get(i) {
            Some(a) => eval(a, f),
            None => bail!("{name} needs {} argument(s)", i + 1),
        }
    };
    let lit = |i: usize| -> String {
        match args.get(i) {
            Some(Expr::Str(s)) => s.clone(),
            Some(Expr::Num(x)) => format!("{x}"),
            _ => String::new(),
        }
    };
    let num1 = |g: fn(f64) -> f64| -> Result<V> { Ok(V::Num(arg(0)?.nums().into_iter().map(g).collect())) };
    let date = |g: fn(i64, i64, i64, f64) -> f64| -> Result<V> {
        let v = arg(0)?;
        let t = match v {
            V::Time(t) => t,
            V::Str(s) => s.iter().map(|x| x.as_deref().and_then(|x| parse_time(x, false)).unwrap_or(f64::NAN)).collect(),
            other => other.nums(),
        };
        Ok(V::Num(
            t.iter()
                .map(|&t| {
                    if t.is_nan() {
                        return f64::NAN;
                    }
                    let days = (t / 86_400.0).floor() as i64;
                    let (y, m, d) = super::frame::civil_from_days(days);
                    g(y, m, d, t - days as f64 * 86_400.0)
                })
                .collect(),
        ))
    };
    Ok(match name {
        "isnull" => V::Bool(arg(0)?.nulls().into_iter().map(Some).collect()),
        "notnull" => V::Bool(arg(0)?.nulls().into_iter().map(|b| Some(!b)).collect()),
        "contains" | "startswith" | "endswith" => {
            let needle = lit(1);
            V::Bool(
                arg(0)?
                    .strs()
                    .iter()
                    .map(|s| {
                        Some(s.as_deref().is_some_and(|s| match name {
                            "contains" => s.contains(&needle),
                            "startswith" => s.starts_with(&needle),
                            _ => s.ends_with(&needle),
                        }))
                    })
                    .collect(),
            )
        }
        "lower" => V::Str(arg(0)?.strs().into_iter().map(|s| s.map(|s| s.to_lowercase())).collect()),
        "upper" => V::Str(arg(0)?.strs().into_iter().map(|s| s.map(|s| s.to_uppercase())).collect()),
        "len" => V::Num(arg(0)?.strs().iter().map(|s| s.as_deref().map_or(f64::NAN, |s| s.chars().count() as f64)).collect()),
        "abs" => num1(f64::abs)?,
        "log" => num1(f64::ln)?,
        "log1p" => num1(f64::ln_1p)?,
        "sqrt" => num1(f64::sqrt)?,
        "exp" => num1(f64::exp)?,
        "round" => {
            let d: i32 = lit(1).parse::<f64>().unwrap_or(0.0) as i32;
            let p = 10f64.powi(d);
            // NumPy rounds half to even.
            V::Num(arg(0)?.nums().into_iter().map(|x| round_half_even(x * p) / p).collect())
        }
        "min" | "max" => {
            let (a, b) = (arg(0)?.nums(), arg(1)?.nums());
            V::Num(a.iter().zip(&b).map(|(x, y)| if name == "min" { x.min(*y) } else { x.max(*y) }).collect())
        }
        "year" => date(|y, _, _, _| y as f64)?,
        "month" => date(|_, m, _, _| m as f64)?,
        "day" => date(|_, _, d, _| d as f64)?,
        "hour" => date(|_, _, _, s| (s / 3600.0).floor())?,
        "weekday" => date(|y, m, d, _| ((super::frame::days_from_civil(y, m, d) + 3).rem_euclid(7)) as f64)?,
        _ => bail!("Unknown function {name}"),
    })
}

pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// The expression as pandas code over a DataFrame named `df`.
pub fn to_pandas(e: &Expr) -> String {
    match e {
        Expr::Num(x) => super::recipe::py_num(*x),
        Expr::Str(s) => super::recipe::py_str(s),
        Expr::Bool(b) => if *b { "True".into() } else { "False".into() },
        Expr::Null => "np.nan".into(),
        Expr::Col(c) => format!("df[{}]", super::recipe::py_str(c)),
        Expr::Neg(a) => format!("(-{})", to_pandas(a)),
        Expr::Not(a) => format!("(~({}).astype(bool))", to_pandas(a)),
        Expr::Bin(op, a, b) => {
            let o = match op.as_str() {
                "and" => "&",
                "or" => "|",
                o => o,
            };
            format!("({} {o} {})", to_pandas(a), to_pandas(b))
        }
        Expr::Call(name, args) => {
            let a = |i: usize| args.get(i).map(to_pandas).unwrap_or_default();
            match name.as_str() {
                "isnull" => format!("{}.isna()", a(0)),
                "notnull" => format!("{}.notna()", a(0)),
                "contains" => format!("{}.astype('string').str.contains({}, regex=False).fillna(False).astype(bool)", a(0), a(1)),
                "startswith" | "endswith" => format!("{}.astype('string').str.{name}({}).fillna(False).astype(bool)", a(0), a(1)),
                "lower" | "upper" => format!("{}.str.{name}()", a(0)),
                "len" => format!("{}.str.len()", a(0)),
                "abs" => format!("{}.abs()", a(0)),
                "log" | "log1p" | "sqrt" | "exp" => format!("np.{name}({})", a(0)),
                "round" => format!("{}.round({})", a(0), args.get(1).map(to_pandas).unwrap_or("0".into())),
                "min" => format!("np.minimum({}, {})", a(0), a(1)),
                "max" => format!("np.maximum({}, {})", a(0), a(1)),
                "year" | "month" | "day" | "hour" => format!("pd.to_datetime({}).dt.{name}", a(0)),
                "weekday" => format!("pd.to_datetime({}).dt.dayofweek", a(0)),
                _ => name.clone(),
            }
        }
    }
}
