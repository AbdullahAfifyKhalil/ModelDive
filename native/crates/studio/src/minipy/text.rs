//! How values are written: `repr`, `str` and format specs.

use super::{err, Res, Val};

/// A float as Python writes it: the shortest digits that read back the same.
pub fn float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{x:e}");
    let (m, p) = e.split_once('e').unwrap_or((&e, "0"));
    let p: i32 = p.parse().unwrap_or(0);
    if (-4..16).contains(&p) {
        let s = format!("{x}");
        if s.contains('.') { s } else { s + ".0" }
    } else {
        format!("{m}{}", power(p))
    }
}
fn power(p: i32) -> String {
    format!("e{}{:02}", if p < 0 { '-' } else { '+' }, p.abs())
}

fn quoted(s: &str, out: &mut String) {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 32 || c as u32 == 127 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
}

/// `repr(v)`; stops soon after `cap` bytes.
pub fn repr(v: &Val, cap: usize) -> String {
    let mut s = String::new();
    write(v, cap, 0, &mut s);
    s
}
/// `str(v)`.
pub fn plain(v: &Val) -> String {
    match v {
        Val::Str(s) => s.to_string(),
        Val::Exc(e) => if e.0 == "KeyError" && e.1.is_empty() { String::new() } else { e.1.clone() },
        v => repr(v, usize::MAX),
    }
}

fn write(v: &Val, cap: usize, deep: usize, out: &mut String) {
    use std::fmt::Write;
    if deep > 60 {
        return out.push_str("...");
    }
    let row = |a: &str, z: &str, items: &mut dyn Iterator<Item = (Option<Val>, Val)>, out: &mut String| {
        out.push_str(a);
        for (i, (k, v)) in items.enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            if out.len() > cap {
                out.push('…');
                break;
            }
            if let Some(k) = k {
                write(&k, cap, deep + 1, out);
                out.push_str(": ");
            }
            write(&v, cap, deep + 1, out);
        }
        out.push_str(z);
    };
    match v {
        Val::None => out.push_str("None"),
        Val::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Val::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Val::Float(f) => out.push_str(&float(*f)),
        Val::Str(s) if s.len() > cap => quoted(&s.chars().take(cap).chain(['…']).collect::<String>(), out),
        Val::Str(s) => quoted(s, out),
        Val::List(l) => row("[", "]", &mut l.borrow().iter().map(|v| (None, v.clone())), out),
        Val::Tuple(t) => row("(", if t.len() == 1 { ",)" } else { ")" }, &mut t.iter().map(|v| (None, v.clone())), out),
        Val::Dict(d) => row("{", "}", &mut d.borrow().iter().map(|(k, v)| (Some(k.clone()), v.clone())), out),
        Val::Set(s) if s.borrow().len() == 0 => out.push_str("set()"),
        Val::Set(_) => row("{", "}", &mut super::calls::members(v).into_iter().map(|v| (None, v)), out),
        Val::Range(a, b, 1) => {
            let _ = write!(out, "range({a}, {b})");
        }
        Val::Range(a, b, s) => {
            let _ = write!(out, "range({a}, {b}, {s})");
        }
        Val::Items(i) if i.0.starts_with("dict_") => {
            out.push_str(i.0);
            row("([", "])", &mut i.1.iter().map(|v| (None, v.clone())), out);
        }
        Val::Items(i) => {
            let _ = write!(out, "<{} object>", i.0);
        }
        Val::Func(f) => {
            let _ = write!(out, "<function {}>", f.def.name);
        }
        Val::Builtin(n) if super::calls::is_class(n) => {
            let _ = write!(out, "<class '{n}'>");
        }
        Val::Builtin(n) => {
            let _ = write!(out, "<built-in function {n}>");
        }
        Val::Method(v, n) => {
            let _ = write!(out, "<built-in method {n} of {} object>", super::calls::kind(v));
        }
        Val::Module(n) => {
            let _ = write!(out, "<module '{n}'>");
        }
        Val::Exc(e) => {
            out.push_str(&e.0);
            out.push('(');
            if !e.1.is_empty() {
                if e.0 == "KeyError" { out.push_str(&e.1) } else { quoted(&e.1, out) }
            }
            out.push(')');
        }
    }
}

fn group(digits: &str, by: char, n: usize) -> String {
    let d: Vec<char> = digits.chars().collect();
    let mut s = String::new();
    for (i, c) in d.iter().enumerate() {
        if i > 0 && (d.len() - i).is_multiple_of(n) {
            s.push(by);
        }
        s.push(*c);
    }
    s
}

/// `format(x, ".{p}g")` without a sign: digits as needed, an exponent for the very large and small.
fn general(x: f64, p: usize, keep: bool, point: bool) -> String {
    let p = p.max(1);
    if x == 0.0 {
        return if point { "0.0".into() } else { "0".into() };
    }
    let e = format!("{:.*e}", p - 1, x);
    let (m, k) = e.split_once('e').unwrap_or((&e, "0"));
    let k: i32 = k.parse().unwrap_or(0);
    let trim = |s: &str| if keep || !s.contains('.') { s.to_string() } else { s.trim_end_matches('0').trim_end_matches('.').to_string() };
    if (-4..p as i32 - i32::from(point)).contains(&k) {
        let s = trim(&format!("{:.*}", (p as i32 - 1 - k).max(0) as usize, x));
        if point && !s.contains('.') { s + ".0" } else { s }
    } else {
        trim(m) + &power(k)
    }
}

/// `format(v, spec)`.
pub fn format(v: &Val, spec: &str) -> Res<String> {
    if spec.is_empty() {
        return Ok(plain(v));
    }
    let c: Vec<char> = spec.chars().collect();
    let bad = || err("ValueError", format!("Invalid format specifier '{spec}' for object of type '{}'", super::calls::kind(v)));
    let mut i = 0;
    let (mut fill, mut align) = (' ', None);
    if c.len() > 1 && "<>=^".contains(c[1]) {
        (fill, align) = (c[0], Some(c[1]));
        i = 2;
    } else if "<>=^".contains(c[0]) {
        align = Some(c[0]);
        i = 1;
    }
    let take = |set: &str, i: &mut usize| c.get(*i).copied().filter(|x| set.contains(*x)).inspect(|_| *i += 1);
    let sign = take("+- ", &mut i);
    let alt = take("#", &mut i).is_some();
    if c.get(i) == Some(&'0') && align.is_none() {
        (fill, align) = ('0', Some('='));
    }
    let number = |i: &mut usize| -> Option<usize> {
        let a = *i;
        while c.get(*i).is_some_and(char::is_ascii_digit) {
            *i += 1;
        }
        c[a..*i].iter().collect::<String>().parse().ok()
    };
    let width = number(&mut i).unwrap_or(0);
    let by = c.get(i).copied().filter(|x| ",_".contains(*x)).inspect(|_| i += 1);
    let mut prec = None;
    if c.get(i) == Some(&'.') {
        i += 1;
        prec = number(&mut i);
        if prec.is_none() {
            return err("ValueError", "Format specifier missing precision");
        }
    }
    if width > 10_000 || prec.is_some_and(|p| p > 1000) {
        return err("ValueError", "Too many decimal digits in format string");
    }
    let ty = c.get(i).copied().inspect(|_| i += 1);
    if i < c.len() {
        return bad();
    }
    let unknown = |t: char| err("ValueError", format!("Unknown format code '{t}' for object of type '{}'", super::calls::kind(v)));
    let pad = |s: String, align: char| {
        let n = width.saturating_sub(s.chars().count());
        let f = |k: usize| fill.to_string().repeat(k);
        match align {
            '<' => s + &f(n),
            '^' => f(n / 2) + &s + &f(n - n / 2),
            '=' => {
                let at = s.find(|c: char| !"+- ".contains(c)).unwrap_or(0);
                format!("{}{}{}", &s[..at], f(n), &s[at..])
            }
            _ => f(n) + &s,
        }
    };
    let signed = |neg: bool, body: String| match (neg, sign) {
        (true, _) => format!("-{body}"),
        (_, Some(s @ ('+' | ' '))) => format!("{s}{body}"),
        _ => body,
    };
    let whole = match v {
        Val::Int(n) => Some(*n),
        Val::Bool(b) if ty.is_some() => Some(i128::from(*b)),
        _ => None,
    };
    if let (Some(n), None | Some('d' | 'n' | 'x' | 'X' | 'b' | 'o' | 'c')) = (whole, ty) {
        if ty == Some('c') {
            let Some(ch) = u32::try_from(n).ok().and_then(char::from_u32) else { return err("OverflowError", "%c arg not in range(0x110000)") };
            return Ok(pad(ch.to_string(), align.unwrap_or('<')));
        }
        if prec.is_some() {
            return err("ValueError", "Precision not allowed in integer format specifier");
        }
        let a = n.unsigned_abs();
        let (d, pre, k) = match ty {
            Some('x') => (format!("{a:x}"), "0x", 4),
            Some('X') => (format!("{a:X}"), "0X", 4),
            Some('b') => (format!("{a:b}"), "0b", 4),
            Some('o') => (format!("{a:o}"), "0o", 4),
            _ => (a.to_string(), "", 3),
        };
        let d = by.map_or(d.clone(), |b| group(&d, b, k));
        return Ok(pad(signed(n < 0, if alt { format!("{pre}{d}") } else { d }), align.unwrap_or('>')));
    }
    let real = match v {
        Val::Float(f) => Some(*f),
        _ => whole.map(|n| n as f64),
    };
    if let Some(x) = real {
        let a = x.abs();
        let low = ty.map(|t| t.to_ascii_lowercase());
        let mut s = if !a.is_finite() {
            float(a) + if low == Some('%') { "%" } else { "" }
        } else {
            match low {
                Some('f') => format!("{:.*}", prec.unwrap_or(6), a),
                Some('e') => {
                    let e = format!("{:.*e}", prec.unwrap_or(6), a);
                    let (m, k) = e.split_once('e').unwrap_or((&e, "0"));
                    format!("{m}{}", power(k.parse().unwrap_or(0)))
                }
                Some('%') => format!("{:.*}%", prec.unwrap_or(6), a * 100.0),
                Some('g' | 'n') => general(a, prec.unwrap_or(6), alt, false),
                None => prec.map_or_else(|| float(a), |p| general(a, p, false, true)),
                Some(_) => return unknown(ty.unwrap_or(' ')),
            }
        };
        if ty.is_some_and(char::is_uppercase) {
            s = s.to_uppercase();
        }
        if let Some(b) = by {
            let at = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
            s = group(&s[..at], b, 3) + &s[at..];
        }
        return Ok(pad(signed(x.is_sign_negative() && !x.is_nan(), s), align.unwrap_or('>')));
    }
    match v {
        Val::Str(_) | Val::Bool(_) => {
            if let Some(t) = ty.filter(|t| *t != 's') {
                return unknown(t);
            }
            if align == Some('=') && fill != '0' {
                return err("ValueError", "'=' alignment not allowed in string format specifier");
            }
            let s = plain(v);
            let s = prec.map_or(s.clone(), |p| s.chars().take(p).collect());
            Ok(pad(s, align.filter(|a| *a != '=').unwrap_or('<')))
        }
        _ => err("TypeError", format!("unsupported format string passed to {}.__format__", super::calls::kind(v))),
    }
}
