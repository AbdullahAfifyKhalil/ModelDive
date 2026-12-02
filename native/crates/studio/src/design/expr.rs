//! A small arithmetic language for the block registry: the shapes, weights, FLOPs and checks of a
//! block are written as formulas over its input dimensions and parameters
//! (`out*c*k*k + out`, `(h + 2*pad - k)/stride + 1`, `d % heads == 0`).
//!
//! Numbers, names, `+ - * / % ^`, comparisons (`== != < <= > >=`, 1 or 0), `&& ||`, `!`,
//! `cond ? a : b`, and the functions `min max ceil floor round log2 ln sqrt abs`. Division is real
//! division; shapes use `floor` where PyTorch floors (`fdiv(a, b)` is floor division).

use std::collections::HashMap;

pub type Vars = HashMap<String, f64>;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(&'static str),
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    const OPS: [&str; 22] = ["==", "!=", "<=", ">=", "&&", "||", "+", "-", "*", "/", "%", "^", "<", ">", "(", ")", ",", "?", ":", "!", "[", "]"];
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit()) {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.' || ((b[i] == b'e' || b[i] == b'E') && i + 1 < b.len() && ((b[i + 1] as char).is_ascii_digit() || b[i + 1] == b'-'))) {
                if (b[i] == b'e' || b[i] == b'E') && b[i + 1] == b'-' {
                    i += 1;
                }
                i += 1;
            }
            out.push(Tok::Num(s[st..i].parse().map_err(|_| format!("bad number {:?}", &s[st..i]))?));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Name(s[st..i].to_string()));
        } else if let Some(op) = OPS.iter().find(|o| s[i..].starts_with(**o)) {
            out.push(Tok::Op(op));
            i += op.len();
        } else {
            return Err(format!("unexpected {c:?} in {s:?}"));
        }
    }
    Ok(out)
}

struct P<'a> {
    t: Vec<Tok>,
    i: usize,
    vars: &'a dyn Fn(&str) -> Option<f64>,
}

fn truth(v: f64) -> bool {
    v != 0.0 && !v.is_nan()
}

impl P<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn eat(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn ternary(&mut self) -> Result<f64, String> {
        let c = self.or()?;
        if self.eat("?") {
            let a = self.ternary()?;
            if !self.eat(":") {
                return Err("expected ':'".into());
            }
            let b = self.ternary()?;
            return Ok(if truth(c) { a } else { b });
        }
        Ok(c)
    }
    fn or(&mut self) -> Result<f64, String> {
        let mut a = self.and()?;
        while self.eat("||") {
            let b = self.and()?;
            a = (truth(a) || truth(b)) as i32 as f64;
        }
        Ok(a)
    }
    fn and(&mut self) -> Result<f64, String> {
        let mut a = self.cmp()?;
        while self.eat("&&") {
            let b = self.cmp()?;
            a = (truth(a) && truth(b)) as i32 as f64;
        }
        Ok(a)
    }
    fn cmp(&mut self) -> Result<f64, String> {
        let a = self.add()?;
        for op in ["==", "!=", "<=", ">=", "<", ">"] {
            if self.eat(op) {
                let b = self.add()?;
                let r = match op {
                    "==" => (a - b).abs() < 1e-9,
                    "!=" => (a - b).abs() >= 1e-9,
                    "<=" => a <= b,
                    ">=" => a >= b,
                    "<" => a < b,
                    _ => a > b,
                };
                return Ok(r as i32 as f64);
            }
        }
        Ok(a)
    }
    fn add(&mut self) -> Result<f64, String> {
        let mut a = self.mul()?;
        loop {
            if self.eat("+") {
                a += self.mul()?;
            } else if self.eat("-") {
                a -= self.mul()?;
            } else {
                return Ok(a);
            }
        }
    }
    fn mul(&mut self) -> Result<f64, String> {
        let mut a = self.unary()?;
        loop {
            if self.eat("*") {
                a *= self.unary()?;
            } else if self.eat("/") {
                a /= self.unary()?;
            } else if self.eat("%") {
                let b = self.unary()?;
                a = a.rem_euclid(b);
            } else {
                return Ok(a);
            }
        }
    }
    fn unary(&mut self) -> Result<f64, String> {
        if self.eat("-") {
            return Ok(-self.unary()?);
        }
        if self.eat("!") {
            return Ok((!truth(self.unary()?)) as i32 as f64);
        }
        let a = self.atom()?;
        if self.eat("^") {
            return Ok(a.powf(self.unary()?));
        }
        Ok(a)
    }
    fn atom(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.i += 1;
                Ok(n)
            }
            Some(Tok::Op("(")) => {
                self.i += 1;
                let v = self.ternary()?;
                if !self.eat(")") {
                    return Err("expected ')'".into());
                }
                Ok(v)
            }
            Some(Tok::Name(n)) => {
                self.i += 1;
                if self.eat("(") {
                    let mut args = Vec::new();
                    if !self.eat(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.eat(")") {
                                break;
                            }
                            if !self.eat(",") {
                                return Err(format!("expected ',' in {n}(…)"));
                            }
                        }
                    }
                    let a0 = args.first().copied().unwrap_or(0.0);
                    let a1 = args.get(1).copied().unwrap_or(0.0);
                    return Ok(match n.as_str() {
                        "min" => args.iter().copied().fold(f64::INFINITY, f64::min),
                        "max" => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        "ceil" => a0.ceil(),
                        "floor" => a0.floor(),
                        "round" => a0.round(),
                        "log2" => a0.log2(),
                        "ln" => a0.ln(),
                        "sqrt" => a0.sqrt(),
                        "abs" => a0.abs(),
                        "fdiv" => (a0 / a1).floor(),
                        "cdiv" => (a0 / a1).ceil(),
                        _ => return Err(format!("unknown function {n}")),
                    });
                }
                (self.vars)(&n).ok_or_else(|| format!("unknown name {n}"))
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

/// Evaluates `src` with names looked up in `vars`.
pub fn eval_with(src: &str, vars: &dyn Fn(&str) -> Option<f64>) -> Result<f64, String> {
    let t = lex(src)?;
    let mut p = P { t, i: 0, vars };
    let v = p.ternary()?;
    if p.i != p.t.len() {
        return Err(format!("unexpected text after position {} in {src:?}", p.i));
    }
    Ok(v)
}

pub fn eval(src: &str, vars: &Vars) -> Result<f64, String> {
    eval_with(src, &|n| vars.get(n).copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_and_logic() {
        let mut v = Vars::new();
        v.insert("h".into(), 32.0);
        v.insert("k".into(), 3.0);
        v.insert("pad".into(), 1.0);
        v.insert("stride".into(), 2.0);
        assert_eq!(eval("fdiv(h + 2*pad - k, stride) + 1", &v).unwrap(), 16.0);
        assert_eq!(eval("h % 5 == 2 && !(k > 3)", &v).unwrap(), 1.0);
        assert_eq!(eval("k > 2 ? 2^k : -1", &v).unwrap(), 8.0);
        assert_eq!(eval("max(1, k, 2) * 1e-3", &v).unwrap(), 0.003);
        assert!(eval("nope + 1", &v).is_err());
        assert!(eval("1 +", &v).is_err());
    }
}
