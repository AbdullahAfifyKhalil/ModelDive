//! A small math typesetter for the Math view: a LaTeX subset (fractions, sub/superscripts, roots,
//! big operators with limits, matrices, \left…\right delimiters, Greek and operators, roman
//! words) parsed into boxes with TeX-like metrics and drawn on the canvas. Formulas are always laid
//! out left to right, also in right-to-left languages.
//!
//! `\sym{id}{…}` marks a symbol linked to a tensor: its box is reported back (for hover and
//! clicks) and drawn in its own colour. Terms appear one by one when `reveal` < 1 (the build-up
//! animation): each top-level item fades and rises in turn.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

#[derive(Debug, Clone)]
pub enum Node {
    Seq(Vec<Node>),
    /// Text and whether it is a variable (drawn larger and in the variable colour) or roman.
    Atom(String, Kind),
    Frac(Box<Node>, Box<Node>),
    Scripts(Box<Node>, Option<Box<Node>>, Option<Box<Node>>),
    /// `(optional_root_index, radicand)`, e.g. `\sqrt{x}` or `\sqrt[n]{x}`.
    Sqrt(Option<Box<Node>>, Box<Node>),
    Big(String, Option<Box<Node>>, Option<Box<Node>>),
    Matrix(Vec<Vec<Node>>),
    Delim(String, Box<Node>, String),
    Sym(String, Box<Node>),
    Space(f32),
    Accent(Box<Node>, char),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Var,
    Num,
    Op,
    Roman,
}

fn greek(name: &str) -> Option<&'static str> {
    Some(match name {
        "alpha" => "α", "beta" => "β", "gamma" => "γ", "delta" => "δ", "epsilon" | "varepsilon" => "ε", "zeta" => "ζ", "eta" => "η", "theta" => "θ", "iota" => "ι", "kappa" => "κ", "lambda" => "λ", "mu" => "μ", "nu" => "ν", "xi" => "ξ", "pi" => "π", "rho" => "ρ", "sigma" => "σ", "tau" => "τ", "phi" | "varphi" => "φ", "chi" => "χ", "psi" => "ψ", "omega" => "ω",
        "Gamma" => "Γ", "Delta" => "Δ", "Theta" => "Θ", "Lambda" => "Λ", "Pi" => "Π", "Sigma" => "Σ", "Phi" => "Φ", "Psi" => "Ψ", "Omega" => "Ω", "ell" => "ℓ", "partial" => "∂", "nabla" => "∇", "infty" => "∞",
        _ => return None,
    })
}

fn op(name: &str) -> Option<&'static str> {
    Some(match name {
        "cdot" => "·", "odot" => "⊙", "times" => "×", "top" => "⊤", "leftarrow" => "←", "rightarrow" | "to" => "→", "in" => "∈", "sim" => "∼", "approx" => "≈", "le" | "leq" => "≤", "ge" | "geq" => "≥", "ne" | "neq" => "≠", "pm" => "±", "mid" => "|", "dots" | "ldots" | "cdots" => "…", "{" => "{", "}" => "}", "|" => "‖", "propto" => "∝", "oplus" => "⊕", "otimes" => "⊗", "langle" => "⟨", "rangle" => "⟩",
        _ => return None,
    })
}

const ROMAN: [&str; 14] = ["log", "exp", "sin", "cos", "tanh", "max", "min", "softmax", "det", "tr", "arg", "lim", "ln", "sup"];

struct P<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> P<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn ws(&mut self) {
        while self.peek() == Some(b' ') {
            self.i += 1;
        }
    }
    fn command(&mut self) -> String {
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start && self.i < self.s.len() {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.s[start..self.i]).into_owned()
    }
    fn raw_group(&mut self) -> String {
        self.ws();
        if self.peek() != Some(b'{') {
            let c = self.command();
            return c;
        }
        self.i += 1;
        let start = self.i;
        let mut depth = 1;
        while let Some(c) = self.peek() {
            if c == b'{' {
                depth += 1;
            } else if c == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            self.i += 1;
        }
        let out = String::from_utf8_lossy(&self.s[start..self.i]).into_owned();
        if self.peek() == Some(b'}') {
            self.i += 1;
        }
        out
    }
    /// One argument: a braced group or a single item.
    fn arg(&mut self) -> Node {
        if self.depth >= 64 {
            return Node::Seq(Vec::new());
        }
        self.depth += 1;
        self.ws();
        let n = if self.peek() == Some(b'{') {
            self.i += 1;
            let n = self.seq(b"}");
            if self.peek() == Some(b'}') {
                self.i += 1;
            }
            n
        } else {
            self.item().unwrap_or(Node::Seq(Vec::new()))
        };
        self.depth -= 1;
        n
    }
    fn seq(&mut self, stop: &[u8]) -> Node {
        let mut v = Vec::new();
        loop {
            self.ws();
            match self.peek() {
                None => break,
                Some(c) if stop.contains(&c) => break,
                Some(b'\\') if self.s.get(self.i + 1) == Some(&b'\\') && stop.contains(&b'&') => break,
                Some(b'\\') if self.s[self.i..].starts_with(b"\\right") || self.s[self.i..].starts_with(b"\\end") => break,
                _ => {}
            }
            let Some(n) = self.item() else { break };
            // Scripts bind to the item before. Multiple primes and `^` superscripts combine
            // instead of overwriting one another (e.g. `f''`, `f'^2`).
            let (mut sup, mut sub): (Option<Box<Node>>, Option<Box<Node>>) = (None, None);
            let append_sup = |slot: &mut Option<Box<Node>>, extra: Node| {
                match slot.take() {
                    None => *slot = Some(Box::new(extra)),
                    Some(prev) => match *prev {
                        Node::Seq(mut items) => {
                            items.push(extra);
                            *slot = Some(Box::new(Node::Seq(items)));
                        }
                        other => *slot = Some(Box::new(Node::Seq(vec![other, extra]))),
                    },
                }
            };
            loop {
                self.ws();
                match self.peek() {
                    Some(b'^') => {
                        self.i += 1;
                        let a = self.arg();
                        append_sup(&mut sup, a);
                    }
                    Some(b'_') => {
                        self.i += 1;
                        sub = Some(Box::new(self.arg()));
                    }
                    Some(b'\'') => {
                        let mut count = 0usize;
                        while self.peek() == Some(b'\'') {
                            self.i += 1;
                            count += 1;
                        }
                        let glyph = match count {
                            1 => "′".to_string(),
                            2 => "″".to_string(),
                            3 => "‴".to_string(),
                            k => "′".repeat(k),
                        };
                        append_sup(&mut sup, Node::Atom(glyph, Kind::Op));
                    }
                    _ => break,
                }
            }
            v.push(match (n, sup, sub) {
                (Node::Big(s, _, _), a, b) => Node::Big(s, a, b),
                (n, None, None) => n,
                (n, a, b) => Node::Scripts(Box::new(n), a, b),
            });
        }
        Node::Seq(v)
    }
    fn item(&mut self) -> Option<Node> {
        if self.depth >= 64 {
            return None;
        }
        let c = self.peek()?;
        match c {
            b'{' => {
                self.i += 1;
                self.depth += 1;
                let n = self.seq(b"}");
                self.depth -= 1;
                if self.peek() == Some(b'}') {
                    self.i += 1;
                }
                Some(n)
            }
            b'\\' => {
                self.i += 1;
                let name = self.command();
                Some(match name.as_str() {
                    "frac" | "tfrac" | "dfrac" => {
                        let a = self.arg();
                        let b = self.arg();
                        Node::Frac(Box::new(a), Box::new(b))
                    }
                    "binom" | "tbinom" | "dbinom" => {
                        let a = self.arg();
                        let b = self.arg();
                        Node::Delim("(".into(), Box::new(Node::Matrix(vec![vec![a], vec![b]])), ")".into())
                    }
                    "sqrt" => {
                        self.ws();
                        let root = if self.peek() == Some(b'[') {
                            self.i += 1;
                            let r = self.seq(b"]");
                            if self.peek() == Some(b']') {
                                self.i += 1;
                            }
                            Some(Box::new(r))
                        } else {
                            None
                        };
                        Node::Sqrt(root, Box::new(self.arg()))
                    }
                    "sum" => Node::Big("∑".into(), None, None),
                    "prod" => Node::Big("∏".into(), None, None),
                    "int" => Node::Big("∫".into(), None, None),
                    "sym" => {
                        let id = self.raw_group();
                        Node::Sym(id, Box::new(self.arg()))
                    }
                    "operatorname" | "mathrm" | "text" | "textrm" => Node::Atom(self.raw_group(), Kind::Roman),
                    "mathcal" | "mathbb" | "mathbf" | "boldsymbol" => {
                        let g = self.raw_group();
                        let mapped = match (name.as_str(), g.as_str()) {
                            ("mathbb", "R") => "ℝ".to_string(),
                            ("mathbb", "E") => "𝔼".to_string(),
                            ("mathcal", "N") => "𝒩".to_string(),
                            ("mathcal", "L") => "ℒ".to_string(),
                            ("mathcal", "F") => "ℱ".to_string(),
                            ("mathcal", "T") => "𝒯".to_string(),
                            _ => g,
                        };
                        Node::Atom(mapped, Kind::Var)
                    }
                    "bar" | "hat" | "dot" | "tilde" | "vec" => {
                        let a = self.arg();
                        Node::Accent(Box::new(a), match name.as_str() {
                            "bar" => '\u{304}',
                            "hat" => '\u{302}',
                            "dot" => '\u{307}',
                            "tilde" => '\u{303}',
                            _ => '\u{20D7}',
                        })
                    }
                    "left" => {
                        self.ws();
                        let l = self.delim();
                        let inner = self.seq(&[]);
                        let r = if self.s[self.i..].starts_with(b"\\right") {
                            self.i += 6;
                            self.ws();
                            self.delim()
                        } else {
                            String::new()
                        };
                        Node::Delim(l, Box::new(inner), r)
                    }
                    "begin" => {
                        let env = self.raw_group();
                        let mut rows = vec![Vec::new()];
                        loop {
                            let cell = self.seq(b"&");
                            rows.last_mut().unwrap().push(cell);
                            self.ws();
                            if self.peek() == Some(b'&') {
                                self.i += 1;
                            } else if self.s[self.i..].starts_with(b"\\\\") {
                                self.i += 2;
                                rows.push(Vec::new());
                            } else if self.s[self.i..].starts_with(b"\\end") {
                                self.i += 4;
                                let _ = self.raw_group();
                                break;
                            } else {
                                break;
                            }
                        }
                        let (l, r) = match env.as_str() {
                            "cases" => ("{", ""),
                            "bmatrix" => ("[", "]"),
                            "vmatrix" => ("|", "|"),
                            _ => ("(", ")"),
                        };
                        Node::Delim(l.into(), Box::new(Node::Matrix(rows)), r.into())
                    }
                    "quad" => Node::Space(1.0),
                    "qquad" => Node::Space(2.0),
                    "," => Node::Space(0.17),
                    ";" | ":" => Node::Space(0.28),
                    " " => Node::Space(0.25),
                    "!" => Node::Space(-0.1),
                    n => {
                        if let Some(g) = greek(n) {
                            Node::Atom(g.into(), Kind::Var)
                        } else if let Some(o) = op(n) {
                            Node::Atom(o.into(), Kind::Op)
                        } else if ROMAN.contains(&n) {
                            Node::Atom(n.into(), Kind::Roman)
                        } else {
                            Node::Atom(n.into(), Kind::Roman)
                        }
                    }
                })
            }
            b'0'..=b'9' | b'.' => {
                let start = self.i;
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() || c == b'.' {
                        self.i += 1;
                    } else {
                        break;
                    }
                }
                Some(Node::Atom(String::from_utf8_lossy(&self.s[start..self.i]).into_owned(), Kind::Num))
            }
            b'}' => None,
            _ => {
                let rest = std::str::from_utf8(&self.s[self.i..]).ok()?;
                let ch = rest.chars().next()?;
                self.i += ch.len_utf8();
                let kind = if ch.is_alphabetic() { Kind::Var } else { Kind::Op };
                Some(Node::Atom(ch.to_string(), kind))
            }
        }
    }
    fn delim(&mut self) -> String {
        match self.peek() {
            Some(b'\\') => {
                self.i += 1;
                let n = self.command();
                op(&n).unwrap_or("").to_string()
            }
            Some(b'.') => {
                self.i += 1;
                String::new()
            }
            Some(c) => {
                self.i += 1;
                (c as char).to_string()
            }
            None => String::new(),
        }
    }
}

pub fn parse(s: &str) -> Node {
    let mut p = P { s: s.as_bytes(), i: 0, depth: 0 };
    let mut items = Vec::new();
    while p.i < p.s.len() {
        let n = p.seq(&[]);
        items.push(n);
        if p.i < p.s.len() {
            p.i += 1;
        }
    }
    if items.len() == 1 {
        items.pop().unwrap()
    } else {
        Node::Seq(items)
    }
}

/// A laid-out box: width, height above and depth below the baseline.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bx {
    pub w: f32,
    pub a: f32,
    pub d: f32,
}

/// Colours and the link state for drawing.
pub struct Style<'a> {
    pub var: Color,
    pub ink: Color,
    pub num: Color,
    pub op: Color,
    pub sym: Box<dyn Fn(&str) -> Color + 'a>,
    /// The symbol to highlight.
    pub hot: Option<String>,
    pub glow: Color,
}

/// A drawn symbol's box (for hover and clicks).
pub struct Hit {
    pub id: String,
    pub rect: Rect,
}

fn font_for(k: Kind) -> Font {
    match k {
        Kind::Roman => Font::Regular,
        Kind::Num => Font::Regular,
        _ => Font::Regular,
    }
}

fn spacing(k: Kind, s: &str) -> f32 {
    // Thick spaces around relations, medium around binary operators (in em).
    if k != Kind::Op {
        return 0.0;
    }
    match s {
        "=" | "←" | "→" | "≈" | "∈" | "∼" | "≤" | "≥" | "≠" | "∝" => 0.28,
        "+" | "−" | "-" | "·" | "⊙" | "×" | "±" | "⊕" | "⊗" => 0.22,
        "," => 0.0,
        _ => 0.05,
    }
}

pub fn measure(ui: &mut Ui, n: &Node, size: f32) -> Bx {
    match n {
        Node::Seq(v) => {
            let mut b = Bx { w: 0.0, a: size * 0.72, d: size * 0.22 };
            for c in v {
                let m = measure(ui, c, size);
                b.w += m.w;
                b.a = b.a.max(m.a);
                b.d = b.d.max(m.d);
            }
            b
        }
        Node::Atom(s, k) => {
            let s = if s == "-" { "−" } else { s.as_str() };
            let sp = spacing(*k, s) * size * 2.0;
            let extra = if *k == Kind::Roman && ROMAN.contains(&s) { size * 0.12 } else { 0.0 };
            Bx { w: ui.text_width(s, size, font_for(*k)) + sp + extra, a: size * 0.72, d: size * 0.22 }
        }
        Node::Space(em) => Bx { w: em * size, a: 0.0, d: 0.0 },
        Node::Frac(a, b) => {
            let s = (size * 0.8).max(8.0);
            let (ta, tb) = (measure(ui, a, s), measure(ui, b, s));
            let axis = size * 0.3;
            Bx { w: ta.w.max(tb.w) + size * 0.3, a: axis + ta.a + ta.d + size * 0.12, d: (tb.a + tb.d + size * 0.12 - axis).max(size * 0.2) }
        }
        Node::Scripts(base, sup, sub) => {
            let b = measure(ui, base, size);
            let s = (size * 0.7).max(7.0);
            let up = sup.as_ref().map(|x| measure(ui, x, s)).unwrap_or_default();
            let dn = sub.as_ref().map(|x| measure(ui, x, s)).unwrap_or_default();
            Bx { w: b.w + up.w.max(dn.w) + size * 0.05, a: b.a.max(if sup.is_some() { size * 0.45 + up.a } else { 0.0 }), d: b.d.max(if sub.is_some() { size * 0.25 + dn.d + dn.a * 0.5 } else { 0.0 }) }
        }
        Node::Sqrt(root, x) => {
            let m = measure(ui, x, size);
            let (extra_w, extra_a) = match root {
                Some(r) => {
                    let rs = (size * 0.55).max(7.0);
                    let rm = measure(ui, r, rs);
                    ((rm.w - size * 0.22).max(0.0), rm.a + rm.d + size * 0.36)
                }
                None => (0.0, 0.0),
            };
            Bx { w: extra_w + m.w + size * 0.75, a: (m.a + size * 0.2).max(extra_a), d: m.d + 1.0 }
        }
        Node::Big(s, sup, sub) => {
            let big = size * 1.5;
            let l = (size * 0.65).max(7.0);
            let w0 = ui.text_width(s, big, Font::Regular);
            let up = sup.as_ref().map(|x| measure(ui, x, l)).unwrap_or_default();
            let dn = sub.as_ref().map(|x| measure(ui, x, l)).unwrap_or_default();
            Bx { w: w0.max(up.w).max(dn.w) + size * 0.3, a: big * 0.75 + if sup.is_some() { up.a + up.d + 2.0 } else { 0.0 }, d: big * 0.25 + if sub.is_some() { dn.a + dn.d + 2.0 } else { 0.0 } }
        }
        Node::Matrix(rows) => {
            let (cw, rh) = grid(ui, rows, size);
            let h: f32 = rh.iter().map(|(a, d)| a + d + size * 0.25).sum();
            let axis = size * 0.3;
            Bx { w: cw.iter().sum::<f32>() + size * 0.8 * cw.len().saturating_sub(1) as f32, a: h / 2.0 + axis, d: h / 2.0 - axis }
        }
        Node::Delim(l, x, r) => {
            let m = measure(ui, x, size);
            let dw = |s: &str| if s.is_empty() { 0.0 } else { size * 0.45 };
            Bx { w: m.w + dw(l) + dw(r), a: m.a + 1.0, d: m.d + 1.0 }
        }
        Node::Sym(_, x) => measure(ui, x, size),
        Node::Accent(x, _) => {
            let m = measure(ui, x, size);
            Bx { w: m.w, a: m.a + size * 0.1, d: m.d }
        }
    }
}

fn grid(ui: &mut Ui, rows: &[Vec<Node>], size: f32) -> (Vec<f32>, Vec<(f32, f32)>) {
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut cw = vec![0f32; cols];
    let mut rh = Vec::new();
    for r in rows {
        let (mut a, mut d) = (0f32, 0f32);
        for (j, c) in r.iter().enumerate() {
            let m = measure(ui, c, size);
            cw[j] = cw[j].max(m.w);
            a = a.max(m.a);
            d = d.max(m.d);
        }
        rh.push((a, d));
    }
    (cw, rh)
}

/// Draw `n` with its baseline at `y`; returns the width. `reveal` (0..1) fades in the top-level
/// items one after another.
pub fn draw(ui: &mut Ui, n: &Node, x: f32, y: f32, size: f32, st: &Style<'_>, hits: &mut Vec<Hit>, color: Option<Color>) -> f32 {
    let m = measure(ui, n, size);
    match n {
        Node::Seq(v) => {
            let mut cx = x;
            for c in v {
                cx += draw(ui, c, cx, y, size, st, hits, color);
            }
        }
        Node::Atom(s, k) => {
            let s = if s == "-" { "−" } else { s.as_str() };
            let sp = spacing(*k, s) * size;
            let c = color.unwrap_or(match k {
                Kind::Var => st.var,
                Kind::Num => st.num,
                Kind::Op => st.op,
                Kind::Roman => st.ink,
            });
            let extra = if *k == Kind::Roman && ROMAN.contains(&s) { size * 0.06 } else { 0.0 };
            let Ui { canvas, text, .. } = ui;
            text.draw(canvas, s, x + sp + extra, y, size, font_for(*k), c);
        }
        Node::Space(_) => {}
        Node::Frac(a, b) => {
            let s = (size * 0.8).max(8.0);
            let (ta, tb) = (measure(ui, a, s), measure(ui, b, s));
            let axis = y - size * 0.3;
            let w = m.w;
            draw(ui, a, x + (w - ta.w) / 2.0, axis - size * 0.12 - ta.d, s, st, hits, color);
            draw(ui, b, x + (w - tb.w) / 2.0, axis + size * 0.12 + tb.a, s, st, hits, color);
            ui.canvas.line(x + size * 0.1, axis, x + w - size * 0.1, axis, (size / 18.0).max(1.0), color.unwrap_or(st.ink));
        }
        Node::Scripts(base, sup, sub) => {
            let b = measure(ui, base, size);
            let s = (size * 0.7).max(7.0);
            draw(ui, base, x, y, size, st, hits, color);
            let sx = x + b.w + size * 0.05;
            if let Some(u) = sup {
                draw(ui, u, sx, y - size * 0.45, s, st, hits, color);
            }
            if let Some(d) = sub {
                draw(ui, d, sx, y + size * 0.25, s, st, hits, color);
            }
        }
        Node::Sqrt(root, inner) => {
            let im = measure(ui, inner, size);
            let c = color.unwrap_or(st.ink);
            let lw = (size / 16.0).max(1.0);
            let lead = if let Some(r) = root {
                let rs = (size * 0.55).max(7.0);
                let rm = measure(ui, r, rs);
                let lead = (rm.w - size * 0.22).max(0.0);
                let rx = x + lead + size * 0.22 - rm.w;
                let ry = y - size * 0.36 - rm.d;
                draw(ui, r, rx, ry, rs, st, hits, color);
                lead
            } else {
                0.0
            };
            let rx0 = x + lead;
            let (top, bot) = (y - im.a - size * 0.12, y + im.d);
            ui.canvas.line(rx0, y - size * 0.25, rx0 + size * 0.2, y - size * 0.32, lw, c);
            ui.canvas.line(rx0 + size * 0.2, y - size * 0.32, rx0 + size * 0.38, bot, lw, c);
            ui.canvas.line(rx0 + size * 0.38, bot, rx0 + size * 0.62, top, lw, c);
            ui.canvas.line(rx0 + size * 0.62, top, x + m.w, top, lw, c);
            draw(ui, inner, rx0 + size * 0.7, y, size, st, hits, color);
        }
        Node::Big(s, sup, sub) => {
            let big = size * 1.5;
            let l = (size * 0.65).max(7.0);
            let w0 = ui.text_width(s, big, Font::Regular);
            let w = m.w - size * 0.3;
            let Ui { canvas, text, .. } = ui;
            text.draw(canvas, s, x + (w - w0) / 2.0, y + big * 0.2, big, Font::Regular, color.unwrap_or(st.op));
            if let Some(u) = sup {
                let um = measure(ui, u, l);
                draw(ui, u, x + (w - um.w) / 2.0, y - big * 0.62 - um.d - 2.0, l, st, hits, color);
            }
            if let Some(d) = sub {
                let dm = measure(ui, d, l);
                draw(ui, d, x + (w - dm.w) / 2.0, y + big * 0.32 + dm.a + 2.0, l, st, hits, color);
            }
        }
        Node::Matrix(rows) => {
            let (cw, rh) = grid(ui, rows, size);
            let mut cy = y - m.a;
            for (r, (a, d)) in rows.iter().zip(&rh) {
                cy += a + size * 0.12;
                let mut cx = x;
                for (j, c) in r.iter().enumerate() {
                    let cm = measure(ui, c, size);
                    draw(ui, c, cx + (cw[j] - cm.w) / 2.0, cy, size, st, hits, color);
                    cx += cw[j] + size * 0.8;
                }
                cy += d + size * 0.13;
            }
        }
        Node::Delim(l, inner, r) => {
            let im = measure(ui, inner, size);
            let c = color.unwrap_or(st.op);
            let lw = (size / 16.0).max(1.0);
            let (top, bot) = (y - im.a, y + im.d);
            let dw = size * 0.45;
            let mut cx = x;
            let bracket = |ui: &mut Ui, s: &str, x0: f32, left: bool| {
                let (a, b) = if left { (x0 + dw * 0.75, x0 + dw * 0.3) } else { (x0 + dw * 0.25, x0 + dw * 0.7) };
                match s {
                    "(" | ")" => {
                        let n = 10;
                        let pts: Vec<(f32, f32)> = (0..=n)
                            .map(|i| {
                                let t = i as f32 / n as f32;
                                let bulge = (std::f32::consts::PI * t).sin();
                                (a + (b - a) * bulge, top + (bot - top) * t)
                            })
                            .collect();
                        ui.canvas.polyline(&pts, lw, c);
                    }
                    "[" | "]" => {
                        ui.canvas.line(b, top, b, bot, lw, c);
                        ui.canvas.line(b, top, a, top, lw, c);
                        ui.canvas.line(b, bot, a, bot, lw, c);
                    }
                    "{" | "}" => {
                        let mid = (top + bot) * 0.5;
                        let m = (a + b) * 0.5;
                        let rad = ((bot - top) * 0.16).min(dw * 0.6);
                        let pts = [
                            (a, top),
                            (m + (a - m) * 0.25, top + rad * 0.3),
                            (m, top + rad),
                            (m, mid - rad),
                            (b, mid),
                            (m, mid + rad),
                            (m, bot - rad),
                            (m + (a - m) * 0.25, bot - rad * 0.3),
                            (a, bot),
                        ];
                        ui.canvas.polyline(&pts, lw, c);
                    }
                    "|" | "‖" => ui.canvas.line((a + b) / 2.0, top, (a + b) / 2.0, bot, lw, c),
                    "" => {}
                    other => {
                        let Ui { canvas, text, .. } = ui;
                        text.draw(canvas, other, x0, y, size, Font::Regular, c);
                    }
                }
            };
            if !l.is_empty() {
                bracket(ui, l, cx, true);
                cx += dw;
            }
            draw(ui, inner, cx, y, size, st, hits, color);
            cx += im.w;
            if !r.is_empty() {
                bracket(ui, r, cx, false);
            }
        }
        Node::Sym(id, inner) => {
            let rect = Rect::new(x - 2.0, y - m.a - 2.0, m.w + 4.0, m.a + m.d + 4.0);
            let col = (st.sym)(id);
            if st.hot.as_deref() == Some(id.as_str()) {
                ui.canvas.fill_round_rect(rect, 4.0, st.glow);
                ui.canvas.stroke_round_rect(rect, 4.0, 1.5, col);
            } else {
                ui.canvas.line(x, y + m.d * 0.6 + 1.0, x + m.w, y + m.d * 0.6 + 1.0, 1.0, col.with_alpha(0.55));
            }
            draw(ui, inner, x, y, size, st, hits, Some(color.unwrap_or(col)));
            hits.push(Hit { id: id.clone(), rect });
        }
        Node::Accent(inner, mark) => {
            let im = measure(ui, inner, size);
            draw(ui, inner, x, y, size, st, hits, color);
            let c = color.unwrap_or(st.var);
            let top = y - im.a - size * 0.02;
            match mark {
                '\u{304}' => ui.canvas.line(x + im.w * 0.15, top, x + im.w * 0.85, top, 1.0, c),
                '\u{302}' => {
                    ui.canvas.line(x + im.w * 0.2, top + size * 0.08, x + im.w * 0.5, top - size * 0.06, 1.0, c);
                    ui.canvas.line(x + im.w * 0.5, top - size * 0.06, x + im.w * 0.8, top + size * 0.08, 1.0, c);
                }
                '\u{307}' => ui.canvas.fill_circle(x + im.w * 0.5, top, size * 0.06, c),
                _ => ui.canvas.line(x + im.w * 0.15, top, x + im.w * 0.85, top, 1.0, c),
            }
        }
    }
    m.w
}

/// Where to break a row of terms so that each line fits `width`: after a comma when the line is
/// then not too short, else before a relation or a sum.
fn break_lines(ui: &mut Ui, items: &[&Node], width: f32, s: f32) -> Vec<(usize, usize)> {
    let is = |n: &Node, set: &[&str]| matches!(n, Node::Atom(t, _) if set.contains(&t.as_str()));
    let widths: Vec<f32> = items.iter().map(|it| measure(ui, it, s).w).collect();
    let mut out = Vec::new();
    let mut from = 0;
    while from < items.len() {
        let room = if out.is_empty() { width } else { width - s };
        let (mut w, mut comma, mut sign, mut end) = (0.0, None, None, items.len());
        for i in from..items.len() {
            if i > from {
                if is(items[i - 1], &[",", ";"]) && w > room * 0.35 {
                    comma = Some(i);
                } else if is(items[i], &["=", "+", "-", "−", "→", "←", "≈", "≤", ":"]) {
                    sign = Some(i);
                }
            }
            w += widths[i];
            if w > room {
                end = comma.or(sign).unwrap_or(items.len());
                break;
            }
        }
        out.push((from, end));
        from = end;
    }
    if out.is_empty() {
        out.push((0, 0));
    }
    out
}

/// Draw a formula inside `r` with the top-level items revealed up to `reveal` (0..1); returns
/// the formula's box. One that does not fit is drawn a little smaller, then broken into lines
/// after a comma or before a relation or a sum, as a book does.
pub fn formula(ui: &mut Ui, n: &Node, r: Rect, size: f32, st: &Style<'_>, reveal: f32, hits: &mut Vec<Hit>) -> Bx {
    let mut s = size;
    let mut m = measure(ui, n, s);
    while m.w > r.w && s > size * 0.86 {
        s *= 0.95;
        m = measure(ui, n, s);
    }
    let items: Vec<&Node> = match n {
        Node::Seq(v) => v.iter().collect(),
        other => vec![other],
    };
    let mut lines = if m.w > r.w { break_lines(ui, &items, r.w, s) } else { vec![(0, items.len())] };
    // One term wider than the page: only a smaller size helps.
    let widest = |ui: &mut Ui, lines: &[(usize, usize)], s: f32| lines.iter().map(|&(a, b)| items[a..b].iter().map(|it| measure(ui, it, s).w).sum::<f32>()).fold(0.0, f32::max);
    while m.w > r.w && s > 9.0 && widest(ui, &lines, s) > r.w {
        s *= 0.92;
        lines = break_lines(ui, &items, r.w, s);
    }
    // Baseline of every line, and the box of them all.
    let mut baselines = Vec::with_capacity(lines.len());
    let mut whole = Bx { w: 0.0, a: 0.0, d: 0.0 };
    let mut depth = 0.0f32;
    for (k, &(a, b)) in lines.iter().enumerate() {
        let (mut up, mut down, mut w) = (s * 0.72, s * 0.22, 0.0f32);
        for it in &items[a..b] {
            let bx = measure(ui, it, s);
            up = up.max(bx.a);
            down = down.max(bx.d);
            w += bx.w;
        }
        let base = if k == 0 {
            whole.a = up;
            0.0
        } else {
            depth + s * 0.45 + up
        };
        baselines.push(base);
        depth = base + down;
        whole.w = whole.w.max(w + if k > 0 { s } else { 0.0 });
    }
    whole.d = depth;
    let m = whole;
    let count = items.len().max(1) as f32;
    let mut x = r.x;
    let mut line = 0;
    let mut y = r.y + m.a;
    for (i, it) in items.iter().enumerate() {
        if i == lines[line].1 && line + 1 < lines.len() {
            line += 1;
            x = r.x + s;
            y = r.y + m.a + baselines[line];
        }
        let k = ((reveal * count - i as f32) * 1.5).clamp(0.0, 1.0);
        let w = measure(ui, it, s).w;
        if k <= 0.0 {
            x += w;
            continue;
        }
        if k < 1.0 {
            // Fade and rise into place.
            let lift = (1.0 - k) * s * 0.4;
            let fade = |c: Color| c.with_alpha(k);
            let faded = Style { var: fade(st.var), ink: fade(st.ink), num: fade(st.num), op: fade(st.op), sym: Box::new(move |_: &str| st.ink.with_alpha(k)), hot: None, glow: st.glow };
            draw(ui, it, x, y + lift, s, &faded, hits, None);
        } else {
            draw(ui, it, x, y, s, st, hits, None);
        }
        x += w;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binom_and_cases_parse_with_proper_delimiters() {
        let unwrap_one = |n: Node| match n {
            Node::Seq(mut v) if v.len() == 1 => v.pop().unwrap(),
            other => other,
        };
        match unwrap_one(parse(r"\binom{n}{k}")) {
            Node::Delim(l, inner, r) => {
                assert_eq!((l.as_str(), r.as_str()), ("(", ")"));
                match *inner {
                    Node::Matrix(rows) => assert_eq!(rows.len(), 2),
                    other => panic!("expected Matrix in binom, got {other:?}"),
                }
            }
            other => panic!("expected Delim for binom, got {other:?}"),
        }
        match unwrap_one(parse(r"\begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}")) {
            Node::Delim(l, inner, r) => {
                assert_eq!((l.as_str(), r.as_str()), ("{", ""));
                match *inner {
                    Node::Matrix(rows) => assert_eq!(rows.len(), 2),
                    other => panic!("expected Matrix in cases, got {other:?}"),
                }
            }
            other => panic!("expected Delim for cases, got {other:?}"),
        }
    }

    #[test]
    fn primes_and_nth_sqrt_parse_cleanly() {
        let unwrap_one = |n: Node| match n {
            Node::Seq(mut v) if v.len() == 1 => v.pop().unwrap(),
            other => other,
        };
        // Double prime must not overwrite to a single prime.
        match unwrap_one(parse("f''")) {
            Node::Scripts(_, Some(sup), None) => match *sup {
                Node::Atom(s, _) => assert_eq!(s, "″"),
                other => panic!("expected double prime atom, got {other:?}"),
            },
            other => panic!("expected Scripts for f'', got {other:?}"),
        }
        // Prime combined with superscript `f'^2` must preserve both.
        match unwrap_one(parse("f'^2")) {
            Node::Scripts(_, Some(sup), None) => match *sup {
                Node::Seq(items) => assert_eq!(items.len(), 2),
                other => panic!("expected combined Seq sup for f'^2, got {other:?}"),
            },
            other => panic!("expected Scripts for f'^2, got {other:?}"),
        }
        // `\sqrt[n]{x}` must parse both optional root index and radicand.
        match unwrap_one(parse(r"\sqrt[3]{x + 1}")) {
            Node::Sqrt(Some(root), inner) => {
                match unwrap_one(*root) {
                    Node::Atom(s, _) => assert_eq!(s, "3"),
                    other => panic!("expected root 3, got {other:?}"),
                }
                match *inner {
                    Node::Seq(items) => assert_eq!(items.len(), 3),
                    other => panic!("expected radicand Seq, got {other:?}"),
                }
            }
            other => panic!("expected Sqrt with root, got {other:?}"),
        }
        // Plain `\sqrt{x}` still parses with `None` root.
        match unwrap_one(parse(r"\sqrt{x}")) {
            Node::Sqrt(None, _) => {}
            other => panic!("expected Sqrt(None, _), got {other:?}"),
        }
    }
}
