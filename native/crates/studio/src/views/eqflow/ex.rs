//! A small expression: one source for the formula with numbers in it, its value, and the terms
//! that make it. What a card prints and what it claims cannot drift apart, because both are read
//! off the same tree.

/// A calculation with its real numbers.
#[derive(Clone)]
pub enum Ex {
    /// A named value; `at` is the tile it comes from (input of the card, element of it).
    Var { tex: String, v: f64, at: Option<(usize, usize)> },
    /// A constant of the formula itself, printed as it is.
    Num(f64),
    Add(Vec<Ex>),
    Sub(Box<Ex>, Box<Ex>),
    Mul(Vec<Ex>),
    Div(Box<Ex>, Box<Ex>),
    Pow(Box<Ex>, Box<Ex>),
    Exp(Box<Ex>),
    Sqrt(Box<Ex>),
    Abs(Box<Ex>),
    /// A named function: its TeX name, what it does, its arguments.
    Fun(String, fn(&[f64]) -> f64, Vec<Ex>),
    /// The terms of a sum that are not written out: how many, and what they add up to.
    Rest(usize, f64),
}

/// One term of the sum (or factor list) a value is made of.
pub struct Part {
    pub tex: String,
    pub value: f64,
    pub at: Vec<(usize, usize)>,
    pub rest: Option<usize>,
}

pub fn var(tex: impl Into<String>, v: impl Into<f64>) -> Ex {
    Ex::Var { tex: tex.into(), v: v.into(), at: None }
}

pub fn at(tex: impl Into<String>, v: impl Into<f64>, input: usize, elem: usize) -> Ex {
    Ex::Var { tex: tex.into(), v: v.into(), at: Some((input, elem)) }
}

pub fn n(v: f64) -> Ex {
    Ex::Num(v)
}

pub fn add(v: Vec<Ex>) -> Ex {
    Ex::Add(v)
}
pub fn sub(a: Ex, b: Ex) -> Ex {
    Ex::Sub(Box::new(a), Box::new(b))
}
pub fn mul(v: Vec<Ex>) -> Ex {
    Ex::Mul(v)
}
pub fn div(a: Ex, b: Ex) -> Ex {
    Ex::Div(Box::new(a), Box::new(b))
}
pub fn pow(a: Ex, b: Ex) -> Ex {
    Ex::Pow(Box::new(a), Box::new(b))
}
pub fn sq(a: Ex) -> Ex {
    pow(a, n(2.0))
}
pub fn sqrt(a: Ex) -> Ex {
    Ex::Sqrt(Box::new(a))
}
pub fn exp(a: Ex) -> Ex {
    Ex::Exp(Box::new(a))
}
pub fn abs(a: Ex) -> Ex {
    Ex::Abs(Box::new(a))
}
pub fn fun(name: &str, f: fn(&[f64]) -> f64, args: Vec<Ex>) -> Ex {
    Ex::Fun(name.into(), f, args)
}
pub fn ln(a: Ex) -> Ex {
    fun("\\ln", |x| x[0].ln(), vec![a])
}
pub fn log2(a: Ex) -> Ex {
    fun("\\log_2", |x| x[0].log2(), vec![a])
}
pub fn max(v: Vec<Ex>) -> Ex {
    fun("\\max", |x| x.iter().copied().fold(f64::NEG_INFINITY, f64::max), v)
}
pub fn min(v: Vec<Ex>) -> Ex {
    fun("\\min", |x| x.iter().copied().fold(f64::INFINITY, f64::min), v)
}

/// The sum of `terms`, the `k` largest written out in order and the others folded into one.
pub fn sum_top(terms: Vec<(usize, f64)>, k: usize, mut write: impl FnMut(usize) -> Ex) -> Ex {
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by(|&a, &b| terms[b].1.abs().total_cmp(&terms[a].1.abs()));
    // One left over is written out: "the other 1 term" says less than the term.
    let k = if terms.len() == k + 1 { k + 1 } else { k };
    let mut shown: Vec<usize> = order.iter().copied().take(k).collect();
    shown.sort_unstable();
    let rest: f64 = order.iter().skip(k).map(|&i| terms[i].1).sum();
    let mut v: Vec<Ex> = shown.iter().map(|&i| write(terms[i].0)).collect();
    if terms.len() > k {
        v.push(Ex::Rest(terms.len() - k, rest));
    }
    Ex::Add(v)
}

/// A number as a card prints it: about three figures.
pub fn num(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "∞".into() } else { "−∞".into() };
    }
    let a = v.abs();
    let s = if a == 0.0 {
        "0".into()
    } else if a.fract() == 0.0 && a < 1e7 {
        format!("{a:.0}")
    } else if a >= 1e6 {
        format!("{a:.2e}")
    } else if a >= 1000.0 {
        format!("{a:.0}")
    } else if a >= 100.0 {
        format!("{a:.1}")
    } else if a >= 10.0 {
        format!("{a:.2}")
    } else if a >= 0.1 {
        format!("{a:.3}")
    } else if a >= 0.001 {
        format!("{a:.4}")
    } else {
        format!("{a:.1e}")
    };
    // 0.99996 rounds to 1.000: keep the digits, a reader sees it is not exactly one.
    if v < 0.0 {
        format!("−{s}")
    } else {
        s
    }
}

impl Ex {
    pub fn eval(&self) -> f64 {
        match self {
            Ex::Var { v, .. } | Ex::Num(v) | Ex::Rest(_, v) => *v,
            Ex::Add(v) => v.iter().map(Ex::eval).sum(),
            Ex::Sub(a, b) => a.eval() - b.eval(),
            Ex::Mul(v) => v.iter().map(Ex::eval).product(),
            Ex::Div(a, b) => a.eval() / b.eval(),
            Ex::Pow(a, b) => a.eval().powf(b.eval()),
            Ex::Exp(a) => a.eval().exp(),
            Ex::Sqrt(a) => a.eval().sqrt(),
            Ex::Abs(a) => a.eval().abs(),
            Ex::Fun(_, f, a) => f(&a.iter().map(Ex::eval).collect::<Vec<_>>()),
        }
    }

    fn level(&self) -> u8 {
        match self {
            Ex::Add(v) if v.len() == 1 => v[0].level(),
            Ex::Mul(v) if v.len() == 1 => v[0].level(),
            Ex::Add(_) | Ex::Sub(..) | Ex::Rest(..) => 1,
            Ex::Mul(_) => 2,
            _ => 4,
        }
    }

    /// The printed text of a leaf without its sign, and whether it is negative.
    fn leaf(&self, numbers: bool) -> Option<(String, bool)> {
        match self {
            Ex::Var { tex, v, at } => Some(if numbers {
                let s = num(v.abs());
                (match at {
                    Some((i, e)) => format!("\\sym{{{i}:{e}}}{{\\text{{{s}}}}}"),
                    None => format!("\\text{{{s}}}"),
                }, *v < 0.0)
            } else {
                (tex.clone(), false)
            }),
            Ex::Num(v) => Some((format!("\\text{{{}}}", num(v.abs())), *v < 0.0)),
            Ex::Rest(_, v) => Some(if numbers { (format!("\\sym{{rest}}{{\\text{{[…{}]}}}}", num(v.abs())), *v < 0.0) } else { ("\\dots".into(), false) }),
            _ => None,
        }
    }

    /// In the typesetter's LaTeX: with the symbols, or (`numbers`) with the values in their place.
    pub fn tex(&self, numbers: bool) -> String {
        self.tex_in(numbers, 0)
    }

    fn tex_in(&self, numbers: bool, need: u8) -> String {
        if let Some((s, neg)) = self.leaf(numbers) {
            return match (neg, need) {
                (false, _) => s,
                (true, 0) => format!("\\text{{−}}{s}"),
                (true, _) => format!("(\\text{{−}}{s})"),
            };
        }
        let body = match self {
            Ex::Add(v) if v.is_empty() => "0".into(),
            Ex::Add(v) => {
                let mut out = String::new();
                for (i, t) in v.iter().enumerate() {
                    if i == 0 {
                        out.push_str(&t.tex_in(numbers, 0));
                        continue;
                    }
                    match t.leaf(numbers) {
                        Some((s, neg)) => out.push_str(&format!(" {} {s}", if neg { "-" } else { "+" })),
                        None => out.push_str(&format!(" + {}", t.tex_in(numbers, 1))),
                    }
                }
                out
            }
            Ex::Sub(a, b) => format!("{} - {}", a.tex_in(numbers, 0), b.tex_in(numbers, 2)),
            Ex::Mul(v) => v.iter().map(|t| t.tex_in(numbers, 2)).collect::<Vec<_>>().join(if numbers { " \\cdot " } else { "\\, " }),
            Ex::Div(a, b) => return format!("\\frac{{{}}}{{{}}}", a.tex_in(numbers, 0), b.tex_in(numbers, 0)),
            Ex::Pow(a, b) => return format!("{{{}}}^{{{}}}", a.tex_in(numbers, 4), b.tex_in(numbers, 0)),
            Ex::Exp(a) => return format!("e^{{{}}}", a.tex_in(numbers, 0)),
            Ex::Sqrt(a) => return format!("\\sqrt{{{}}}", a.tex_in(numbers, 0)),
            Ex::Abs(a) => return format!("\\left|{}\\right|", a.tex_in(numbers, 0)),
            Ex::Fun(name, _, a) => return format!("{name}\\left({}\\right)", a.iter().map(|x| x.tex_in(numbers, 0)).collect::<Vec<_>>().join(",\\, ")),
            _ => String::new(),
        };
        // The parts of a sum need no brackets of their own when nothing outside binds tighter.
        if need > self.level() || (need == 4 && self.level() < 4) {
            format!("\\left({body}\\right)")
        } else {
            body
        }
    }

    /// Every tile the calculation reads.
    pub fn uses(&self) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        self.walk(&mut |e| {
            if let Ex::Var { at: Some(a), .. } = e {
                if !v.contains(a) {
                    v.push(*a);
                }
            }
        });
        v
    }

    pub fn walk(&self, f: &mut dyn FnMut(&Ex)) {
        f(self);
        match self {
            Ex::Add(v) | Ex::Mul(v) | Ex::Fun(_, _, v) => v.iter().for_each(|x| x.walk(f)),
            Ex::Sub(a, b) | Ex::Div(a, b) | Ex::Pow(a, b) => {
                a.walk(f);
                b.walk(f);
            }
            Ex::Exp(a) | Ex::Sqrt(a) | Ex::Abs(a) => a.walk(f),
            _ => {}
        }
    }

    /// The largest sum inside the calculation (the thing a trace lists), or its operands.
    fn heart(&self) -> Option<&Vec<Ex>> {
        let mut best: Option<&Vec<Ex>> = None;
        fn go<'a>(e: &'a Ex, best: &mut Option<&'a Vec<Ex>>) {
            match e {
                Ex::Add(v) => {
                    if v.len() > 1 && best.is_none_or(|b| v.len() > b.len()) {
                        *best = Some(v);
                    }
                    v.iter().for_each(|x| go(x, best));
                }
                Ex::Mul(v) | Ex::Fun(_, _, v) => v.iter().for_each(|x| go(x, best)),
                Ex::Sub(a, b) | Ex::Div(a, b) | Ex::Pow(a, b) => {
                    go(a, best);
                    go(b, best);
                }
                Ex::Exp(a) | Ex::Sqrt(a) | Ex::Abs(a) => go(a, best),
                _ => {}
            }
        }
        go(self, &mut best);
        best
    }

    /// The terms behind the value: each term of its sum, or each named value when it has no sum.
    pub fn parts(&self) -> Vec<Part> {
        if let Some(v) = self.heart() {
            return v.iter().map(|e| Part { tex: format!("{} = {}", e.tex(false), e.tex(true)), value: e.eval(), at: e.uses(), rest: if let Ex::Rest(k, _) = e { Some(*k) } else { None } }).collect();
        }
        let mut out: Vec<Part> = Vec::new();
        self.walk(&mut |e| {
            if let Ex::Var { tex, v, at } = e {
                if !out.iter().any(|p| p.tex == *tex) {
                    out.push(Part { tex: tex.clone(), value: *v, at: at.iter().copied().collect(), rest: None });
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prints_and_evaluates_the_same_tree() {
        let e = add(vec![mul(vec![at("w_1", 0.5, 0, 1), at("x_1", -2.0, 1, 1)]), Ex::Rest(6, 0.25)]);
        assert!((e.eval() + 0.75).abs() < 1e-12);
        assert_eq!(e.tex(true), "\\sym{0:1}{\\text{0.500}} \\cdot (\\text{−}\\sym{1:1}{\\text{2}}) + \\sym{rest}{\\text{[…0.250]}}");
        assert_eq!(e.uses(), vec![(0, 1), (1, 1)]);
        assert_eq!(e.parts().len(), 2);
        let f = div(sub(var("x", 3.0), var("m", 1.0)), sqrt(var("v", 4.0)));
        assert_eq!(f.eval(), 1.0);
        let s = sum_top((0..10).map(|i| (i, i as f64)).collect(), 3, |i| var(format!("t_{i}"), i as f64));
        assert_eq!(s.eval(), 45.0);
        let p = mul(vec![sub(var("a", 3.0), var("b", 1.0)), n(2.0)]);
        assert!(p.tex(true).contains("\\left("));
        assert_eq!(num(-0.01234), "−0.0123");
    }
}
