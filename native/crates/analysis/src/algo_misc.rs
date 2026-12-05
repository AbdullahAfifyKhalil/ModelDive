//! Automata and parsing, scheduling, distributed algorithms (toy simulations), simulation and
//! bioinformatics.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::{obj, Json};

fn table(t: &mut Tracer, note: impl FnOnce() -> String, rows: Vec<(String, String)>, hi: Vec<usize>) {
    t.lazy(note, || Frame::Table { rows, hi });
}

// ---------- regular expressions and automata ----------

/// Thompson NFA: states with up to two ε moves or one character move ('.' = any).
#[derive(Clone, Debug, Default)]
pub struct Nfa {
    pub eps: Vec<Vec<usize>>,
    pub ch: Vec<Option<(char, usize)>>,
    pub start: usize,
    pub accept: usize,
}

impl Nfa {
    fn state(&mut self) -> usize {
        self.eps.push(Vec::new());
        self.ch.push(None);
        self.eps.len() - 1
    }
}

/// Parse a regex (literals, '.', '|', '*', '+', '?', parentheses) into a Thompson NFA.
pub fn thompson(re: &str) -> Result<Nfa, String> {
    let c: Vec<char> = re.chars().collect();
    let mut n = Nfa::default();
    let mut pos = 0;
    fn alt(c: &[char], pos: &mut usize, n: &mut Nfa) -> Result<(usize, usize), String> {
        let (mut s, mut e) = cat(c, pos, n)?;
        while *pos < c.len() && c[*pos] == '|' {
            *pos += 1;
            let (s2, e2) = cat(c, pos, n)?;
            let (ns, ne) = (n.state(), n.state());
            n.eps[ns].extend([s, s2]);
            n.eps[e].push(ne);
            n.eps[e2].push(ne);
            s = ns;
            e = ne;
        }
        Ok((s, e))
    }
    fn cat(c: &[char], pos: &mut usize, n: &mut Nfa) -> Result<(usize, usize), String> {
        let st = n.state();
        let mut e = st;
        while *pos < c.len() && c[*pos] != '|' && c[*pos] != ')' {
            let (s2, e2) = rep(c, pos, n)?;
            n.eps[e].push(s2);
            e = e2;
        }
        Ok((st, e))
    }
    fn rep(c: &[char], pos: &mut usize, n: &mut Nfa) -> Result<(usize, usize), String> {
        let (mut s, mut e) = atom(c, pos, n)?;
        while *pos < c.len() && "*+?".contains(c[*pos]) {
            let op = c[*pos];
            *pos += 1;
            let (ns, ne) = (n.state(), n.state());
            n.eps[ns].push(s);
            n.eps[e].push(ne);
            if op != '+' {
                n.eps[ns].push(ne);
            }
            if op != '?' {
                n.eps[e].push(s);
            }
            s = ns;
            e = ne;
        }
        Ok((s, e))
    }
    fn atom(c: &[char], pos: &mut usize, n: &mut Nfa) -> Result<(usize, usize), String> {
        if *pos >= c.len() {
            return Err("unexpected end of the pattern".into());
        }
        let ch = c[*pos];
        *pos += 1;
        match ch {
            '(' => {
                let r = alt(c, pos, n)?;
                if *pos >= c.len() || c[*pos] != ')' {
                    return Err("missing )".into());
                }
                *pos += 1;
                Ok(r)
            }
            '*' | '+' | '?' | ')' | '|' => Err(format!("unexpected '{ch}'")),
            '\\' if *pos < c.len() => {
                let lit = c[*pos];
                *pos += 1;
                let (s, e) = (n.state(), n.state());
                n.ch[s] = Some((lit, e));
                Ok((s, e))
            }
            _ => {
                let (s, e) = (n.state(), n.state());
                n.ch[s] = Some((ch, e));
                Ok((s, e))
            }
        }
    }
    let (s, e) = alt(&c, &mut pos, &mut n)?;
    if pos != c.len() {
        return Err(format!("unexpected '{}'", c[pos]));
    }
    n.start = s;
    n.accept = e;
    Ok(n)
}

fn closure(n: &Nfa, set: &mut Vec<usize>, t: &mut Tracer) {
    let mut st = set.clone();
    while let Some(u) = st.pop() {
        for &v in &n.eps[u] {
            t.op(1);
            if !set.contains(&v) {
                set.push(v);
                st.push(v);
            }
        }
    }
    set.sort();
}

pub fn nfa_match(n: &Nfa, s: &str, t: &mut Tracer) -> bool {
    let mut cur = vec![n.start];
    closure(n, &mut cur, t);
    for (k, c) in s.chars().enumerate() {
        let mut next = Vec::new();
        for &u in &cur {
            if let Some((x, v)) = n.ch[u] {
                t.cmp();
                if (x == c || x == '.') && !next.contains(&v) {
                    next.push(v);
                }
            }
        }
        closure(n, &mut next, t);
        let nodes: Vec<f64> = (0..n.eps.len()).map(|v| cur.contains(&v) as u8 as f64).collect();
        t.lazy(|| format!("after '{c}' (position {k}): {} active states", next.len()), || Frame::Graph { node: nodes, hi: next.clone(), edges: vec![], done: vec![] });
        cur = next;
        if cur.is_empty() {
            return false;
        }
    }
    cur.contains(&n.accept)
}

/// The NFA as a graph (for the 2-D view and the room).
pub fn nfa_graph(n: &Nfa) -> super::Graph {
    let mut edges = Vec::new();
    for u in 0..n.eps.len() {
        for &v in &n.eps[u] {
            edges.push((u, v, 0.0));
        }
        if let Some((c, v)) = n.ch[u] {
            edges.push((u, v, c as u32 as f64));
        }
    }
    super::Graph { n: n.eps.len(), edges, directed: true }
}

/// Reference matcher by backtracking (for the tests).
pub fn backtrack_match(re: &str, s: &str) -> bool {
    // Build the same NFA and explore paths depth-first with ε-cycle protection.
    let Ok(n) = thompson(re) else { return false };
    let s: Vec<char> = s.chars().collect();
    fn go(n: &Nfa, u: usize, k: usize, s: &[char], seen: &mut std::collections::HashSet<(usize, usize)>) -> bool {
        if !seen.insert((u, k)) {
            return false;
        }
        if u == n.accept && k == s.len() {
            return true;
        }
        if let Some((c, v)) = n.ch[u] {
            if k < s.len() && (c == '.' || c == s[k]) && go(n, v, k + 1, s, seen) {
                return true;
            }
        }
        n.eps[u].iter().any(|&v| go(n, v, k, s, seen))
    }
    go(&n, n.start, 0, &s, &mut std::collections::HashSet::new())
}

fn regex_e(i: &Input, t: &mut Tracer) -> Res {
    let pat = if i.pat.is_empty() { "(a|b)*abb".to_string() } else { i.pat.clone() };
    let n = thompson(&pat)?;
    let g = nfa_graph(&n);
    t.step(format!("Thompson NFA for {pat}: {} states", n.eps.len()), Frame::Graph { node: vec![0.0; g.n], hi: vec![n.start], edges: (0..g.edges.len()).collect(), done: vec![n.accept] });
    let full = nfa_match(&n, &i.text, t);
    // Also: does any substring match?
    let any = (0..=i.text.len()).any(|a| (a..=i.text.len()).any(|b| i.text.is_char_boundary(a) && i.text.is_char_boundary(b) && nfa_match(&n, &i.text[a..b], &mut Tracer::quiet())));
    Ok(obj! { "matches" => full, "found_inside" => any, "states" => n.eps.len() })
}

/// Subset construction over the alphabet of the pattern's characters.
pub fn subset(n: &Nfa, alphabet: &[char], t: &mut Tracer) -> (Vec<Vec<usize>>, Vec<bool>) {
    let mut start = vec![n.start];
    closure(n, &mut start, t);
    let mut states = vec![start];
    let mut trans: Vec<Vec<usize>> = Vec::new();
    let mut k = 0;
    while k < states.len() {
        let mut row = Vec::new();
        for &c in alphabet {
            let mut next: Vec<usize> = states[k].iter().filter_map(|&u| n.ch[u].filter(|(x, _)| *x == c || *x == '.').map(|(_, v)| v)).collect();
            next.sort();
            next.dedup();
            closure(n, &mut next, t);
            let id = match states.iter().position(|s| *s == next) {
                Some(id) => id,
                None => {
                    states.push(next);
                    states.len() - 1
                }
            };
            row.push(id);
        }
        trans.push(row);
        let rows: Vec<(String, String)> = states.iter().enumerate().map(|(j, s)| (format!("D{j}"), format!("{{{}}}", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")))).collect();
        table(t, || format!("DFA state D{k}"), rows, vec![k]);
        k += 1;
    }
    let acc = states.iter().map(|s| s.contains(&n.accept)).collect();
    (trans, acc)
}

fn alphabet_of(p: &str, text: &str) -> Vec<char> {
    let mut a: Vec<char> = p.chars().chain(text.chars()).filter(|c| !"()|*+?.\\".contains(*c)).collect();
    a.sort();
    a.dedup();
    if a.is_empty() {
        a = vec!['a', 'b'];
    }
    a
}

fn dfa_run(tr: &[Vec<usize>], acc: &[bool], alpha: &[char], s: &str) -> bool {
    let mut q = 0;
    for c in s.chars() {
        match alpha.iter().position(|&x| x == c) {
            Some(k) => q = tr[q][k],
            None => return false,
        }
    }
    acc[q]
}

fn subset_e(i: &Input, t: &mut Tracer) -> Res {
    let pat = if i.pat.is_empty() { "(a|b)*abb".to_string() } else { i.pat.clone() };
    let n = thompson(&pat)?;
    let alpha = alphabet_of(&pat, "");
    let (tr, acc) = subset(&n, &alpha, t);
    Ok(obj! { "nfa_states" => n.eps.len(), "dfa_states" => tr.len(), "accepts_text" => dfa_run(&tr, &acc, &alpha, &i.text) })
}

pub fn hopcroft_min(tr: &[Vec<usize>], acc: &[bool], t: &mut Tracer) -> usize {
    // Partition refinement (Moore-style rounds until stable; same result as Hopcroft's).
    let n = tr.len();
    let mut cls: Vec<usize> = acc.iter().map(|&a| a as usize).collect();
    loop {
        let mut sig: Vec<(usize, Vec<usize>)> = (0..n).map(|q| (cls[q], tr[q].iter().map(|&r| cls[r]).collect())).collect();
        t.op((n * tr.first().map(Vec::len).unwrap_or(0)) as u64);
        let mut uniq = sig.clone();
        uniq.sort();
        uniq.dedup();
        let new: Vec<usize> = sig.iter_mut().map(|s| uniq.binary_search(s).unwrap()).collect();
        let k_old = { let mut c = cls.clone(); c.sort(); c.dedup(); c.len() };
        cls = new;
        let rows: Vec<(String, String)> = (0..n).map(|q| (format!("D{q}"), format!("block {}", cls[q]))).collect();
        table(t, || format!("{} blocks", uniq.len()), rows, vec![]);
        if uniq.len() == k_old {
            return uniq.len();
        }
    }
}

fn minimise_e(i: &Input, t: &mut Tracer) -> Res {
    let pat = if i.pat.is_empty() { "(a|b)*abb".to_string() } else { i.pat.clone() };
    let n = thompson(&pat)?;
    let alpha = alphabet_of(&pat, "");
    let (tr, acc) = subset(&n, &alpha, &mut Tracer::quiet());
    // Only reachable states exist after subset construction.
    let m = hopcroft_min(&tr, &acc, t);
    Ok(obj! { "dfa_states" => tr.len(), "minimal_states" => m })
}

fn tokens(s: &str) -> Result<Vec<String>, String> {
    let mut v = Vec::new();
    let c: Vec<char> = s.chars().collect();
    let mut k = 0;
    while k < c.len() {
        if c[k].is_whitespace() {
            k += 1;
        } else if c[k].is_ascii_digit() || c[k] == '.' {
            let st = k;
            while k < c.len() && (c[k].is_ascii_digit() || c[k] == '.') {
                k += 1;
            }
            v.push(c[st..k].iter().collect());
        } else if "+-*/^()".contains(c[k]) {
            v.push(c[k].to_string());
            k += 1;
        } else {
            return Err(format!("unexpected '{}'", c[k]));
        }
    }
    Ok(v)
}

fn expr_text(i: &Input) -> String {
    if i.text.chars().any(|c| c.is_ascii_digit()) {
        i.text.clone()
    } else {
        "3 + 4 * 2 / (1 - 5) ^ 2 ^ 3".into()
    }
}

fn shunting(i: &Input, t: &mut Tracer) -> Res {
    let toks = tokens(&expr_text(i))?;
    let prec = |o: &str| match o {
        "^" => 4,
        "*" | "/" => 3,
        _ => 2,
    };
    let mut out: Vec<String> = Vec::new();
    let mut ops: Vec<String> = Vec::new();
    for tk in &toks {
        t.op(1);
        if tk.parse::<f64>().is_ok() {
            out.push(tk.clone());
        } else if tk == "(" {
            ops.push(tk.clone());
        } else if tk == ")" {
            while let Some(o) = ops.pop() {
                if o == "(" {
                    break;
                }
                out.push(o);
            }
        } else {
            while let Some(top) = ops.last() {
                if top != "(" && (prec(top) > prec(tk) || (prec(top) == prec(tk) && tk != "^")) {
                    out.push(ops.pop().unwrap());
                } else {
                    break;
                }
            }
            ops.push(tk.clone());
        }
        table(t, || format!("token {tk}"), vec![("output".into(), out.join(" ")), ("operators".into(), ops.join(" "))], vec![]);
    }
    while let Some(o) = ops.pop() {
        if o == "(" {
            return Err("unbalanced parentheses".into());
        }
        out.push(o);
    }
    let mut st: Vec<f64> = Vec::new();
    for tk in &out {
        if let Ok(x) = tk.parse::<f64>() {
            st.push(x);
        } else {
            let (b, a) = (st.pop().ok_or("bad expression")?, st.pop().ok_or("bad expression")?);
            st.push(match tk.as_str() {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "/" => a / b,
                _ => a.powf(b),
            });
        }
    }
    if st.len() != 1 {
        return Err("bad expression".into());
    }
    Ok(obj! { "rpn" => out.join(" "), "value" => st[0] })
}

fn recursive_descent(i: &Input, t: &mut Tracer) -> Res {
    // expr := term (('+'|'-') term)* ; term := power (('*'|'/') power)* ; power := unary ('^' power)? ; unary := '-' unary | atom
    let toks = tokens(&expr_text(i))?;
    struct P<'a> {
        t: &'a [String],
        k: usize,
        depth: usize,
        nodes: Vec<(String, Option<usize>)>,
    }
    impl P<'_> {
        fn peek(&self) -> Option<&str> {
            self.t.get(self.k).map(String::as_str)
        }
        fn node(&mut self, l: &str, p: Option<usize>) -> usize {
            self.nodes.push((l.to_string(), p));
            self.nodes.len() - 1
        }
        fn expr(&mut self, p: Option<usize>, tr: &mut Tracer) -> Result<f64, String> {
            let me = self.node("expr", p);
            let mut v = self.term(Some(me), tr)?;
            while let Some(o) = self.peek().filter(|o| *o == "+" || *o == "-").map(String::from) {
                self.k += 1;
                let w = self.term(Some(me), tr)?;
                v = if o == "+" { v + w } else { v - w };
                tr.op(1);
            }
            Ok(v)
        }
        fn term(&mut self, p: Option<usize>, tr: &mut Tracer) -> Result<f64, String> {
            let me = self.node("term", p);
            let mut v = self.power(Some(me), tr)?;
            while let Some(o) = self.peek().filter(|o| *o == "*" || *o == "/").map(String::from) {
                self.k += 1;
                let w = self.power(Some(me), tr)?;
                v = if o == "*" { v * w } else { v / w };
                tr.op(1);
            }
            Ok(v)
        }
        fn power(&mut self, p: Option<usize>, tr: &mut Tracer) -> Result<f64, String> {
            let b = self.unary(p, tr)?;
            if self.peek() == Some("^") {
                self.k += 1;
                let me = self.node("^", p);
                let e = self.power(Some(me), tr)?;
                tr.op(1);
                return Ok(b.powf(e));
            }
            Ok(b)
        }
        fn unary(&mut self, p: Option<usize>, tr: &mut Tracer) -> Result<f64, String> {
            self.depth += 1;
            if self.depth > 500 {
                return Err("nested too deeply".into());
            }
            let r = if self.peek() == Some("-") {
                self.k += 1;
                let me = self.node("neg", p);
                Ok(-self.unary(Some(me), tr)?)
            } else {
                self.atom(p, tr)
            };
            self.depth -= 1;
            r
        }
        fn atom(&mut self, p: Option<usize>, tr: &mut Tracer) -> Result<f64, String> {
            match self.peek().map(String::from) {
                Some(x) if x == "(" => {
                    self.k += 1;
                    let v = self.expr(p, tr)?;
                    if self.peek() != Some(")") {
                        return Err("missing )".into());
                    }
                    self.k += 1;
                    Ok(v)
                }
                Some(x) => {
                    let v = x.parse::<f64>().map_err(|_| format!("unexpected {x}"))?;
                    self.k += 1;
                    self.node(&x, p);
                    let nodes = self.nodes.clone();
                    tr.lazy(|| format!("read {x}"), || Frame::Tree { nodes, hi: vec![] });
                    Ok(v)
                }
                None => Err("unexpected end".into()),
            }
        }
    }
    let mut p = P { t: &toks, k: 0, depth: 0, nodes: Vec::new() };
    let v = p.expr(None, t)?;
    if p.k != toks.len() {
        return Err("extra tokens".into());
    }
    Ok(obj! { "value" => v, "nodes" => p.nodes.len() })
}

fn balanced(i: &Input, t: &mut Tracer) -> Res {
    let mut st: Vec<char> = Vec::new();
    for (k, c) in i.text.chars().enumerate() {
        t.op(1);
        match c {
            '(' | '[' | '{' => st.push(c),
            ')' | ']' | '}' => {
                let want = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if st.pop() != Some(want) {
                    return Ok(obj! { "balanced" => false, "at" => k });
                }
            }
            _ => {}
        }
        let s: String = st.iter().collect();
        table(t, || format!("character {k}"), vec![("stack".into(), s)], vec![]);
    }
    Ok(obj! { "balanced" => st.is_empty() })
}

fn ll1(i: &Input, t: &mut Tracer) -> Res {
    // Grammar: E → T E'; E' → + T E' | ε; T → F T'; T' → * F T' | ε; F → ( E ) | id.
    // FIRST/FOLLOW are computed from the rules, then the table drives a stack parser.
    let rules: Vec<(&str, Vec<&str>)> = vec![("E", vec!["T", "E'"]), ("E'", vec!["+", "T", "E'"]), ("E'", vec![]), ("T", vec!["F", "T'"]), ("T'", vec!["*", "F", "T'"]), ("T'", vec![]), ("F", vec!["(", "E", ")"]), ("F", vec!["id"])];
    let nts = ["E", "E'", "T", "T'", "F"];
    let is_nt = |s: &str| nts.contains(&s);
    let mut first: std::collections::BTreeMap<&str, std::collections::BTreeSet<&str>> = nts.iter().map(|&n| (n, Default::default())).collect();
    let mut nullable: std::collections::BTreeSet<&str> = Default::default();
    loop {
        let mut ch = false;
        for (lhs, rhs) in &rules {
            let mut all_null = true;
            for &s in rhs {
                t.op(1);
                let add: Vec<&str> = if is_nt(s) { first[s].iter().copied().collect() } else { vec![s] };
                for a in add {
                    ch |= first.get_mut(lhs).unwrap().insert(a);
                }
                if !(is_nt(s) && nullable.contains(s)) {
                    all_null = false;
                    break;
                }
            }
            if all_null {
                ch |= nullable.insert(lhs);
            }
        }
        if !ch {
            break;
        }
    }
    let mut follow: std::collections::BTreeMap<&str, std::collections::BTreeSet<&str>> = nts.iter().map(|&n| (n, Default::default())).collect();
    follow.get_mut("E").unwrap().insert("$");
    loop {
        let mut ch = false;
        for (lhs, rhs) in &rules {
            for (k, &s) in rhs.iter().enumerate() {
                if !is_nt(s) {
                    continue;
                }
                let mut rest_null = true;
                for &r in &rhs[k + 1..] {
                    t.op(1);
                    let add: Vec<&str> = if is_nt(r) { first[r].iter().copied().collect() } else { vec![r] };
                    for a in add {
                        ch |= follow.get_mut(s).unwrap().insert(a);
                    }
                    if !(is_nt(r) && nullable.contains(r)) {
                        rest_null = false;
                        break;
                    }
                }
                if rest_null {
                    let add: Vec<&str> = follow[lhs].iter().copied().collect();
                    for a in add {
                        ch |= follow.get_mut(s).unwrap().insert(a);
                    }
                }
            }
        }
        if !ch {
            break;
        }
    }
    let rows: Vec<(String, String)> = nts.iter().map(|&n| (format!("FIRST({n}) / FOLLOW({n})"), format!("{:?} / {:?}", first[n], follow[n]))).collect();
    table(t, || "FIRST and FOLLOW sets".into(), rows, vec![]);
    // Parse: tokens from the text ("id + id * id"); numbers and words count as id.
    let src = if i.text.contains("id") || i.text.chars().any(|c| "+*()".contains(c)) { i.text.clone() } else { "id + id * ( id + id )".into() };
    let mut input: Vec<String> = src.replace('(', " ( ").replace(')', " ) ").replace('+', " + ").replace('*', " * ").split_whitespace().map(|w| if "+*()".contains(w) { w.to_string() } else { "id".to_string() }).collect();
    input.push("$".into());
    let mut stack: Vec<&str> = vec!["$", "E"];
    let mut k = 0;
    while let Some(top) = stack.pop() {
        t.op(1);
        let a = input[k].as_str();
        if top == "$" {
            let ok = a == "$";
            return Ok(obj! { "accepted" => ok, "nullable" => Json::Array(nullable.iter().map(|s| Json::from(*s)).collect()) });
        }
        if !is_nt(top) {
            if top != a {
                return Ok(obj! { "accepted" => false });
            }
            k += 1;
            continue;
        }
        // Choose the rule whose FIRST contains a, or an ε rule when a ∈ FOLLOW.
        let rule = rules.iter().find(|(l, rhs)| {
            *l == top && {
                let f: std::collections::BTreeSet<&str> = match rhs.first() {
                    Some(&s) if is_nt(s) => first[s].clone(),
                    Some(&s) => [s].into_iter().collect(),
                    None => follow[top].clone(),
                };
                f.contains(a)
            }
        });
        match rule {
            Some((_, rhs)) => {
                for &s in rhs.iter().rev() {
                    stack.push(s);
                }
            }
            None => return Ok(obj! { "accepted" => false }),
        }
        let st = stack.join(" ");
        table(t, || format!("look at {a}"), vec![("stack".into(), st), ("input".into(), input[k..].join(" "))], vec![]);
    }
    Ok(obj! { "accepted" => false })
}

fn cyk(i: &Input, t: &mut Tracer) -> Res {
    // CNF grammar for { aⁿbⁿ : n ≥ 1 }: S → A B | A C; C → S B; A → a; B → b.
    let s: Vec<char> = if i.text.chars().all(|c| c == 'a' || c == 'b') && !i.text.is_empty() { i.text.chars().collect() } else { "aaabbb".chars().collect() };
    let n = s.len();
    // Non-terminals: 0 S, 1 A, 2 B, 3 C.
    let bin = [(0usize, 1usize, 2usize), (0, 1, 3), (3, 0, 2)];
    let mut p = vec![vec![vec![false; 4]; n]; n];
    for k in 0..n {
        p[0][k][if s[k] == 'a' { 1 } else { 2 }] = true;
    }
    for len in 2..=n {
        for a in 0..=n - len {
            for split in 1..len {
                for &(l, b, c) in &bin {
                    t.op(1);
                    if p[split - 1][a][b] && p[len - split - 1][a + split][c] {
                        p[len - 1][a][l] = true;
                    }
                }
            }
        }
        let v: Vec<f64> = (0..n).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| if r < n && c < n { p[r][c].iter().enumerate().filter(|(_, &x)| x).map(|(k, _)| (1 << k) as f64).sum() } else { 0.0 }).collect();
        t.lazy(|| format!("spans of length {len}"), || Frame::Matrix { m: Mat { r: n, c: n, v }, hi: vec![(len - 1, 0)] });
    }
    let want = n % 2 == 0 && s[..n / 2].iter().all(|&c| c == 'a') && s[n / 2..].iter().all(|&c| c == 'b');
    Ok(obj! { "accepted" => p[n - 1][0][0], "expected" => want })
}

fn turing(i: &Input, t: &mut Tracer) -> Res {
    // Busy beavers: 2-state (4 ones, 6 steps) or 3-state (6 ones, 14 steps).
    let states = (i.p("states", 2.0) as usize).clamp(2, 3);
    // (write, move, next) for (state, symbol); next = 9 halts.
    let tbl: Vec<[(u8, i64, usize); 2]> = if states == 2 { vec![[(1, 1, 1), (1, -1, 1)], [(1, -1, 0), (1, 1, 9)]] } else { vec![[(1, 1, 1), (1, 1, 9)], [(0, 1, 2), (1, 1, 1)], [(1, -1, 2), (1, -1, 0)]] };
    let mut tape: std::collections::BTreeMap<i64, u8> = Default::default();
    let (mut pos, mut st, mut steps) = (0i64, 0usize, 0);
    while st != 9 && steps < 10_000 {
        let sym = *tape.get(&pos).unwrap_or(&0);
        let (w, m, nx) = tbl[st][sym as usize];
        tape.insert(pos, w);
        pos += m;
        st = nx;
        steps += 1;
        t.op(1);
        let lo = tape.keys().next().copied().unwrap_or(0).min(pos);
        let hi = tape.keys().last().copied().unwrap_or(0).max(pos);
        let row: Vec<u8> = (lo..=hi).map(|k| *tape.get(&k).unwrap_or(&0)).collect();
        t.lazy(|| format!("step {steps}: state {st}"), || Frame::Bits { bytes: row, hi: vec![(pos - lo) as usize] });
    }
    let ones = tape.values().filter(|&&v| v == 1).count();
    Ok(obj! { "ones" => ones, "steps" => steps, "halted" => st == 9 })
}

// ---------- scheduling ----------

/// Processes from the numbers: burst = x mod 10 + 1, priority = x mod 5, arrival = 0 (or k·gap).
fn procs(i: &Input) -> Vec<(f64, f64, f64)> {
    let gap = i.p("arrival_gap", 0.0);
    i.nums.iter().enumerate().map(|(k, &x)| (k as f64 * gap, (x.abs() as u64 % 10 + 1) as f64, (x.abs() as u64 % 5) as f64)).collect()
}

fn gantt(t: &mut Tracer, note: impl FnOnce() -> String, slices: &[(usize, f64, f64)]) {
    let pts: Vec<[f64; 2]> = slices.iter().flat_map(|&(p, a, b)| [[a, p as f64], [b, p as f64]]).collect();
    let segs: Vec<(usize, usize)> = (0..slices.len()).map(|k| (2 * k, 2 * k + 1)).collect();
    t.lazy(note, || Frame::Points { pts, path: vec![], segs, hi: vec![], label: vec![] });
}

fn sched_out(p: &[(f64, f64, f64)], finish: &[f64]) -> Res {
    let n = p.len().max(1) as f64;
    let wait: f64 = p.iter().zip(finish).map(|(q, f)| f - q.0 - q.1).sum::<f64>() / n;
    let tat: f64 = p.iter().zip(finish).map(|(q, f)| f - q.0).sum::<f64>() / n;
    Ok(obj! { "average_wait" => wait, "average_turnaround" => tat, "makespan" => finish.iter().copied().fold(0.0, f64::max) })
}

fn non_preemptive(i: &Input, t: &mut Tracer, key: fn(&(f64, f64, f64), usize) -> (f64, f64, usize)) -> Res {
    let p = procs(i);
    let n = p.len();
    let mut done = vec![false; n];
    let mut finish = vec![0.0; n];
    let mut time = 0.0f64;
    let mut slices = Vec::new();
    for _ in 0..n {
        let ready: Vec<usize> = (0..n).filter(|&k| !done[k] && p[k].0 <= time).collect();
        let pick = if ready.is_empty() { (0..n).filter(|&k| !done[k]).min_by(|&a, &b| p[a].0.partial_cmp(&p[b].0).unwrap_or(std::cmp::Ordering::Equal)).unwrap() } else { *ready.iter().min_by(|&&a, &&b| key(&p[a], a).partial_cmp(&key(&p[b], b)).unwrap_or(std::cmp::Ordering::Equal)).unwrap() };
        t.cmp();
        time = time.max(p[pick].0);
        slices.push((pick, time, time + p[pick].1));
        time += p[pick].1;
        finish[pick] = time;
        done[pick] = true;
        gantt(t, || format!("run process {pick}"), &slices);
    }
    sched_out(&p, &finish)
}

fn fcfs(i: &Input, t: &mut Tracer) -> Res {
    non_preemptive(i, t, |q, k| (q.0, 0.0, k))
}
fn sjf(i: &Input, t: &mut Tracer) -> Res {
    non_preemptive(i, t, |q, k| (q.1, q.0, k))
}
fn priority_sched(i: &Input, t: &mut Tracer) -> Res {
    non_preemptive(i, t, |q, k| (q.2, q.0, k))
}

fn srtf(i: &Input, t: &mut Tracer) -> Res {
    let p = procs(i);
    let n = p.len();
    let mut left: Vec<f64> = p.iter().map(|q| q.1).collect();
    let mut finish = vec![0.0; n];
    let mut time = 0.0f64;
    let mut slices: Vec<(usize, f64, f64)> = Vec::new();
    while left.iter().any(|&l| l > 0.0) {
        let ready: Vec<usize> = (0..n).filter(|&k| left[k] > 0.0 && p[k].0 <= time).collect();
        if ready.is_empty() {
            time = (0..n).filter(|&k| left[k] > 0.0).map(|k| p[k].0).fold(f64::INFINITY, f64::min);
            continue;
        }
        let k = *ready.iter().min_by(|&&a, &&b| (left[a], a).partial_cmp(&(left[b], b)).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
        // Run until it ends or the next arrival.
        let next_arr = (0..n).filter(|&j| p[j].0 > time).map(|j| p[j].0).fold(f64::INFINITY, f64::min);
        let run = left[k].min(next_arr - time);
        t.op(1);
        match slices.last_mut() {
            Some(s) if s.0 == k && s.2 == time => s.2 += run,
            _ => slices.push((k, time, time + run)),
        }
        time += run;
        left[k] -= run;
        if left[k] <= 1e-12 {
            left[k] = 0.0;
            finish[k] = time;
        }
        gantt(t, || format!("time {time}"), &slices);
    }
    sched_out(&p, &finish)
}

fn round_robin(i: &Input, t: &mut Tracer) -> Res {
    let p = procs(i);
    let n = p.len();
    let q = i.p("quantum", 2.0).max(1e-6);
    let mut left: Vec<f64> = p.iter().map(|x| x.1).collect();
    let mut finish = vec![0.0; n];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| p[a].0.partial_cmp(&p[b].0).unwrap_or(std::cmp::Ordering::Equal));
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut next = 0;
    let mut time = 0.0f64;
    let mut slices = Vec::new();
    loop {
        while next < n && p[order[next]].0 <= time {
            queue.push_back(order[next]);
            next += 1;
        }
        let Some(k) = queue.pop_front() else {
            if next >= n {
                break;
            }
            time = p[order[next]].0;
            continue;
        };
        let run = left[k].min(q);
        slices.push((k, time, time + run));
        time += run;
        left[k] -= run;
        t.op(1);
        while next < n && p[order[next]].0 <= time {
            queue.push_back(order[next]);
            next += 1;
        }
        if left[k] > 1e-12 {
            queue.push_back(k);
        } else {
            finish[k] = time;
        }
        gantt(t, || format!("time {time}"), &slices);
    }
    sched_out(&p, &finish)
}

/// Periodic tasks (period, cost) from pairs of numbers.
fn tasks(i: &Input) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = i.nums.chunks(2).filter(|c| c.len() == 2).map(|c| {
        let period = (c[0].abs() as u64 % 20) + 4;
        let cost = (c[1].abs() as u64 % (period / 2).max(1)) + 1;
        (period, cost)
    }).collect();
    if v.is_empty() {
        v = vec![(4, 1), (5, 2), (10, 2)];
    }
    v
}

fn periodic_sim(i: &Input, t: &mut Tracer, edf: bool) -> Res {
    let ts = tasks(i);
    let hyper = ts.iter().fold(1u64, |a, &(p, _)| a / super::num::gcd(a, p) * p).min(100_000);
    let mut left = vec![0u64; ts.len()];
    let mut deadline = vec![0u64; ts.len()];
    let mut missed = 0;
    let mut slices = Vec::new();
    for time in 0..hyper {
        for (k, &(p, c)) in ts.iter().enumerate() {
            if time % p == 0 {
                if left[k] > 0 {
                    missed += 1;
                }
                left[k] = c;
                deadline[k] = time + p;
            }
        }
        let ready: Vec<usize> = (0..ts.len()).filter(|&k| left[k] > 0).collect();
        t.op(ts.len() as u64);
        if let Some(&k) = ready.iter().min_by_key(|&&k| if edf { (deadline[k], k as u64) } else { (ts[k].0, k as u64) }) {
            left[k] -= 1;
            slices.push((k, time as f64, time as f64 + 1.0));
        }
        if time < 200 {
            gantt(t, || format!("time {time}"), &slices);
        }
    }
    let u: f64 = ts.iter().map(|&(p, c)| c as f64 / p as f64).sum();
    let n = ts.len() as f64;
    Ok(obj! { "utilisation" => u, "missed" => missed, "liu_layland_bound" => n * (2f64.powf(1.0 / n) - 1.0), "hyperperiod" => hyper })
}

fn edf(i: &Input, t: &mut Tracer) -> Res {
    periodic_sim(i, t, true)
}
fn rate_monotonic(i: &Input, t: &mut Tracer) -> Res {
    periodic_sim(i, t, false)
}

fn johnson_rule(i: &Input, t: &mut Tracer) -> Res {
    // Jobs on two machines: times (x mod 9 + 1, y mod 9 + 1) from pairs.
    let jobs: Vec<(f64, f64)> = i.nums.chunks(2).filter(|c| c.len() == 2).map(|c| ((c[0].abs() as u64 % 9 + 1) as f64, (c[1].abs() as u64 % 9 + 1) as f64)).collect();
    let mut first: Vec<usize> = (0..jobs.len()).filter(|&k| jobs[k].0 <= jobs[k].1).collect();
    let mut last: Vec<usize> = (0..jobs.len()).filter(|&k| jobs[k].0 > jobs[k].1).collect();
    first.sort_by(|&a, &b| jobs[a].0.partial_cmp(&jobs[b].0).unwrap_or(std::cmp::Ordering::Equal));
    last.sort_by(|&a, &b| jobs[b].1.partial_cmp(&jobs[a].1).unwrap_or(std::cmp::Ordering::Equal));
    let order: Vec<usize> = first.into_iter().chain(last).collect();
    t.op(jobs.len() as u64);
    let span = |o: &[usize]| {
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for &k in o {
            a += jobs[k].0;
            b = b.max(a) + jobs[k].1;
        }
        b
    };
    let mut slices = Vec::new();
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for &k in &order {
        slices.push((0, a, a + jobs[k].0));
        a += jobs[k].0;
        let s = b.max(a);
        slices.push((1, s, s + jobs[k].1));
        b = s + jobs[k].1;
    }
    gantt(t, || "machine 0 and machine 1".into(), &slices);
    Ok(obj! { "makespan" => span(&order), "order" => idx_json(&order) })
}

fn lpt(i: &Input, t: &mut Tracer) -> Res {
    let m = (i.p("machines", 3.0) as usize).max(1);
    let mut jobs: Vec<f64> = i.nums.iter().map(|x| x.abs() + 1.0).collect();
    jobs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let mut load = vec![0.0f64; m];
    let mut slices = Vec::new();
    for &j in &jobs {
        let k = (0..m).min_by(|&a, &b| load[a].partial_cmp(&load[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
        t.cmp();
        slices.push((k, load[k], load[k] + j));
        load[k] += j;
        gantt(t, || format!("job {j} to machine {k}"), &slices);
    }
    let lb = (jobs.iter().sum::<f64>() / m as f64).max(jobs.first().copied().unwrap_or(0.0));
    Ok(obj! { "makespan" => load.iter().copied().fold(0.0, f64::max), "lower_bound" => lb })
}

fn bankers(i: &Input, t: &mut Tracer) -> Res {
    // The textbook state (Silberschatz): 5 processes, resources A B C = 10 5 7.
    let alloc = [[0, 1, 0], [2, 0, 0], [3, 0, 2], [2, 1, 1], [0, 0, 2]];
    let maxm = [[7, 5, 3], [3, 2, 2], [9, 0, 2], [2, 2, 2], [4, 3, 3]];
    let total = [10, 5, 7];
    let _ = i;
    let mut avail: Vec<i64> = (0..3).map(|r| total[r] - alloc.iter().map(|a| a[r]).sum::<i64>()).collect();
    let mut done = [false; 5];
    let mut seq = Vec::new();
    loop {
        let pick = (0..5).find(|&p| !done[p] && (0..3).all(|r| maxm[p][r] - alloc[p][r] <= avail[r]));
        t.op(15);
        match pick {
            Some(p) => {
                for r in 0..3 {
                    avail[r] += alloc[p][r];
                }
                done[p] = true;
                seq.push(p);
                table(t, || format!("P{p} can finish"), vec![("available".into(), format!("{avail:?}")), ("order".into(), format!("{seq:?}"))], vec![]);
            }
            None => break,
        }
    }
    Ok(obj! { "safe" => done.iter().all(|&d| d), "sequence" => idx_json(&seq) })
}

fn pages(i: &Input) -> (Vec<u64>, usize) {
    let refs: Vec<u64> = if i.nums.is_empty() { vec![7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2, 1, 2, 0, 1, 7, 0, 1] } else { i.nums.iter().map(|x| x.abs() as u64 % 10).collect() };
    (refs, (i.p("frames", 3.0) as usize).max(1))
}

fn page_frame(t: &mut Tracer, note: String, mem: &[u64], hit: bool) {
    t.lazy(|| note, || Frame::Array { v: mem.iter().map(|&x| x as f64).collect(), hi: vec![], sel: if hit { vec![] } else { (0..mem.len()).collect() }, range: None });
}

fn page_fifo(i: &Input, t: &mut Tracer) -> Res {
    let (refs, f) = pages(i);
    let mut mem: std::collections::VecDeque<u64> = Default::default();
    let mut faults = 0;
    for &p in &refs {
        t.op(1);
        let hit = mem.contains(&p);
        if !hit {
            faults += 1;
            if mem.len() == f {
                mem.pop_front();
            }
            mem.push_back(p);
        }
        page_frame(t, format!("page {p}: {}", if hit { "hit" } else { "fault" }), &mem.iter().copied().collect::<Vec<_>>(), hit);
    }
    Ok(obj! { "faults" => faults })
}

fn page_lru(i: &Input, t: &mut Tracer) -> Res {
    let (refs, f) = pages(i);
    let mut mem: Vec<u64> = Vec::new();
    let mut faults = 0;
    for &p in &refs {
        t.op(1);
        let hit = if let Some(k) = mem.iter().position(|&x| x == p) {
            mem.remove(k);
            true
        } else {
            faults += 1;
            if mem.len() == f {
                mem.remove(0);
            }
            false
        };
        mem.push(p);
        page_frame(t, format!("page {p}"), &mem, hit);
    }
    Ok(obj! { "faults" => faults })
}

fn page_opt(i: &Input, t: &mut Tracer) -> Res {
    let (refs, f) = pages(i);
    let mut mem: Vec<u64> = Vec::new();
    let mut faults = 0;
    for (k, &p) in refs.iter().enumerate() {
        t.op(1);
        let hit = mem.contains(&p);
        if !hit {
            faults += 1;
            if mem.len() == f {
                // Evict the page used farthest in the future (or never).
                let victim = (0..mem.len()).max_by_key(|&j| refs[k + 1..].iter().position(|&x| x == mem[j]).unwrap_or(usize::MAX)).unwrap();
                mem.remove(victim);
            }
            mem.push(p);
        }
        page_frame(t, format!("page {p}"), &mem, hit);
    }
    Ok(obj! { "faults" => faults })
}

fn page_clock(i: &Input, t: &mut Tracer) -> Res {
    let (refs, f) = pages(i);
    let mut mem: Vec<(u64, bool)> = Vec::new();
    let mut hand = 0;
    let mut faults = 0;
    for &p in &refs {
        t.op(1);
        if let Some(e) = mem.iter_mut().find(|e| e.0 == p) {
            e.1 = true;
        } else {
            faults += 1;
            if mem.len() < f {
                mem.push((p, true));
            } else {
                while mem[hand].1 {
                    mem[hand].1 = false;
                    hand = (hand + 1) % f;
                    t.op(1);
                }
                mem[hand] = (p, true);
                hand = (hand + 1) % f;
            }
        }
        page_frame(t, format!("page {p}"), &mem.iter().map(|e| e.0).collect::<Vec<_>>(), false);
    }
    Ok(obj! { "faults" => faults })
}

// ---------- distributed (simulated) ----------

/// Random message events between `n` processes: (from, to) with local events in between.
fn events(i: &Input) -> (usize, Vec<(usize, usize)>) {
    let n = (i.p("processes", 4.0) as usize).max(2);
    let mut r = Rng(i.seed ^ 0xd157);
    let m = (i.p("messages", 20.0) as usize).max(1);
    (n, (0..m).map(|_| {
        let a = r.below(n);
        let mut b = r.below(n);
        if a == b {
            b = (b + 1) % n;
        }
        (a, b)
    }).collect())
}

fn lamport(i: &Input, t: &mut Tracer) -> Res {
    let (n, ev) = events(i);
    let mut c = vec![0u64; n];
    let mut ok = true;
    for &(a, b) in &ev {
        c[a] += 1;
        let ts = c[a];
        c[b] = c[b].max(ts) + 1;
        ok &= c[b] > ts;
        t.op(2);
        let node: Vec<f64> = c.iter().map(|&x| x as f64).collect();
        t.lazy(|| format!("P{a} sends at {ts}, P{b} receives at {}", c[b]), || Frame::Graph { node, hi: vec![a, b], edges: vec![], done: vec![] });
    }
    Ok(obj! { "clocks" => Json::Array(c.iter().map(|&x| Json::from(x)).collect()), "send_before_receive" => ok })
}

fn vector_clocks(i: &Input, t: &mut Tracer) -> Res {
    let (n, ev) = events(i);
    let mut v = vec![vec![0u64; n]; n];
    let mut stamps: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
    for &(a, b) in &ev {
        v[a][a] += 1;
        let sent = v[a].clone();
        for k in 0..n {
            v[b][k] = v[b][k].max(sent[k]);
        }
        v[b][b] += 1;
        stamps.push((sent, v[b].clone()));
        t.op(n as u64);
        let rows: Vec<(String, String)> = (0..n).map(|p| (format!("P{p}"), format!("{:?}", v[p]))).collect();
        table(t, || format!("P{a} → P{b}"), rows, vec![a, b]);
    }
    // Every send happens-before its receive: sent ≤ received componentwise and not equal.
    let ok = stamps.iter().all(|(s, r)| s.iter().zip(r).all(|(x, y)| x <= y) && s != r);
    Ok(obj! { "causality_respected" => ok })
}

fn hash64(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}

fn consistent_hashing(i: &Input, t: &mut Tracer) -> Res {
    let nodes = (i.p("nodes", 5.0) as usize).max(1);
    let vnodes = (i.p("virtual", 50.0) as usize).max(1);
    let keys = (i.p("keys", 2000.0) as usize).max(1);
    let ring = |n: usize| {
        let mut r: Vec<(u64, usize)> = (0..n).flat_map(|k| (0..vnodes).map(move |v| (hash64(&format!("node{k}#{v}")), k))).collect();
        r.sort();
        r
    };
    let owner = |r: &[(u64, usize)], key: u64| r.iter().find(|x| x.0 >= key).unwrap_or(&r[0]).1;
    let (r1, r2) = (ring(nodes), ring(nodes + 1));
    let mut moved = 0;
    let mut moved_mod = 0;
    let mut load = vec![0.0; nodes + 1];
    for k in 0..keys {
        let h = hash64(&format!("key{k}"));
        let (a, b) = (owner(&r1, h), owner(&r2, h));
        t.op(2);
        if a != b {
            moved += 1;
        }
        if h % nodes as u64 != h % (nodes as u64 + 1) {
            moved_mod += 1;
        }
        load[b] += 1.0;
    }
    t.step("keys per node after adding one", Frame::arr(&load, &[nodes], &[]));
    Ok(obj! { "moved_fraction" => moved as f64 / keys as f64, "ideal" => 1.0 / (nodes + 1) as f64, "moved_fraction_mod_hashing" => moved_mod as f64 / keys as f64 })
}

fn raft_election(i: &Input, t: &mut Tracer) -> Res {
    // Randomised election timeouts; one vote per term; majority wins; repeated crashes of the leader.
    let n = (i.p("servers", 5.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x4af7);
    let rounds = (i.p("elections", 10.0) as usize).max(1);
    let mut term = 0u64;
    let mut leaders_per_term = Vec::new();
    let mut alive = vec![true; n];
    for _ in 0..rounds {
        loop {
            term += 1;
            // Candidates: alive servers whose timeout fires first (ties make split votes).
            let timeouts: Vec<u64> = (0..n).map(|_| 150 + r.below(150) as u64).collect();
            let first = (0..n).filter(|&k| alive[k]).map(|k| timeouts[k]).min().unwrap_or(0);
            let cands: Vec<usize> = (0..n).filter(|&k| alive[k] && timeouts[k] <= first + 5).collect();
            let mut votes = vec![0usize; n];
            let mut voted = vec![false; n];
            for &c in &cands {
                voted[c] = true;
                votes[c] += 1;
            }
            for v in 0..n {
                if alive[v] && !voted[v] {
                    let c = cands[r.below(cands.len())];
                    votes[c] += 1;
                    voted[v] = true;
                }
                t.op(1);
            }
            let winners: Vec<usize> = (0..n).filter(|&k| votes[k] * 2 > n).collect();
            let node: Vec<f64> = votes.iter().map(|&v| v as f64).collect();
            t.lazy(|| format!("term {term}: {} candidates", cands.len()), || Frame::Graph { node, hi: cands.clone(), edges: vec![], done: winners.clone() });
            if winners.len() > 1 {
                return Err("two leaders in one term (a bug)".into());
            }
            if let Some(&w) = winners.first() {
                leaders_per_term.push((term, w));
                // The leader crashes, then recovers next election (keeps a majority alive).
                if alive.iter().filter(|&&a| a).count() * 2 > n + 1 {
                    alive[w] = false;
                } else {
                    alive.iter_mut().for_each(|a| *a = true);
                }
                break;
            }
            if term > 10_000 {
                return Err("no leader elected".into());
            }
        }
    }
    Ok(obj! { "terms" => term, "elections" => leaders_per_term.len(), "at_most_one_leader_per_term" => true })
}

fn paxos(i: &Input, t: &mut Tracer) -> Res {
    // Single-decree Paxos with message loss: proposers retry with higher ballots.
    let na = (i.p("acceptors", 5.0) as usize).max(1);
    let loss = i.p("loss", 0.2).clamp(0.0, 0.9);
    let mut r = Rng(i.seed ^ 0x9a05);
    let mut promised = vec![0u64; na];
    let mut accepted: Vec<Option<(u64, u64)>> = vec![None; na];
    let mut chosen: Vec<u64> = Vec::new();
    let proposers = 3u64;
    let mut ballot = 0u64;
    for round in 0..200 {
        let p = round % proposers;
        ballot += 1;
        let b = ballot * proposers + p;
        let my_value = 100 + p;
        // Phase 1.
        let mut promises = Vec::new();
        for a in 0..na {
            t.op(1);
            if r.f() < loss {
                continue;
            }
            if b > promised[a] {
                promised[a] = b;
                promises.push(accepted[a]);
            }
        }
        if promises.len() * 2 <= na {
            continue;
        }
        let v = promises.iter().flatten().max_by_key(|x| x.0).map(|x| x.1).unwrap_or(my_value);
        // Phase 2.
        let mut acks = 0;
        for a in 0..na {
            t.op(1);
            if r.f() < loss {
                continue;
            }
            if b >= promised[a] {
                promised[a] = b;
                accepted[a] = Some((b, v));
                acks += 1;
            }
        }
        let rows: Vec<(String, String)> = (0..na).map(|a| (format!("acceptor {a}"), format!("promised {}, accepted {:?}", promised[a], accepted[a]))).collect();
        table(t, || format!("ballot {b} proposes {v}: {acks} accepts"), rows, vec![]);
        if acks * 2 > na {
            chosen.push(v);
            if chosen.len() >= 5 {
                break;
            }
        }
    }
    let agree = chosen.windows(2).all(|w| w[0] == w[1]);
    Ok(obj! { "chosen" => Json::Array(chosen.iter().map(|&x| Json::from(x)).collect()), "agreement" => agree })
}

fn two_phase_commit(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("participants", 4.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x2bc);
    let p_no = i.p("no_probability", 0.1);
    let votes: Vec<bool> = (0..n).map(|_| r.f() >= p_no).collect();
    t.op(n as u64);
    let commit = votes.iter().all(|&v| v);
    let rows: Vec<(String, String)> = votes.iter().enumerate().map(|(k, &v)| (format!("participant {k}"), format!("votes {}, then {}", if v { "yes" } else { "no" }, if commit { "commit" } else { "abort" }))).collect();
    table(t, || format!("decision: {}", if commit { "commit" } else { "abort" }), rows, vec![]);
    Ok(obj! { "decision" => if commit { "commit" } else { "abort" }, "consistent" => commit == votes.iter().all(|&v| v) })
}

fn gossip(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("nodes", 64.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x6055);
    let mut know = vec![false; n];
    know[0] = true;
    let mut rounds = 0;
    while know.iter().any(|&k| !k) && rounds < 10_000 {
        rounds += 1;
        let now = know.clone();
        for k in 0..n {
            if now[k] {
                know[r.below(n)] = true;
                t.op(1);
            }
        }
        let node: Vec<f64> = know.iter().map(|&k| k as u8 as f64).collect();
        t.lazy(|| format!("round {rounds}: {} informed", know.iter().filter(|&&k| k).count()), || Frame::Graph { node, hi: vec![], edges: vec![], done: (0..n).filter(|&k| know[k]).collect() });
    }
    Ok(obj! { "rounds" => rounds, "log2_n_plus_ln_n" => (n as f64).log2() + (n as f64).ln() })
}

fn bully(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("processes", 6.0) as usize).max(1);
    let crashed = (i.p("crashed", 5.0) as usize).min(n - 1);
    let start = (i.p("starter", 1.0) as usize).min(n - 1);
    let alive: Vec<bool> = (0..n).map(|k| k != crashed).collect();
    let mut msgs = 0;
    let mut cur = start;
    loop {
        let higher: Vec<usize> = (cur + 1..n).filter(|&k| alive[k]).collect();
        msgs += (cur + 1..n).count();
        t.op(1);
        let node: Vec<f64> = alive.iter().map(|&a| a as u8 as f64).collect();
        t.lazy(|| format!("P{cur} challenges higher ids"), || Frame::Graph { node, hi: vec![cur], edges: vec![], done: higher.clone() });
        match higher.first() {
            Some(&h) => cur = *higher.last().unwrap().max(&h),
            None => break,
        }
    }
    Ok(obj! { "leader" => cur, "messages" => msgs })
}

fn chang_roberts(i: &Input, t: &mut Tracer) -> Res {
    // Unidirectional ring; ids from the numbers (distinct) or a random permutation.
    let mut ids: Vec<u64> = i.nums.iter().map(|x| x.abs() as u64).collect();
    ids.sort();
    ids.dedup();
    if ids.len() < 2 {
        ids = (1..=8).collect();
    }
    let mut r = Rng(i.seed ^ 0xc4);
    for k in (1..ids.len()).rev() {
        ids.swap(k, r.below(k + 1));
    }
    let n = ids.len();
    let mut msgs = 0;
    let mut leader = 0;
    for s in 0..n {
        // Message from s travels until a larger id swallows it.
        let mut k = (s + 1) % n;
        msgs += 1;
        while ids[k] < ids[s] {
            k = (k + 1) % n;
            msgs += 1;
            t.op(1);
        }
        if k == s {
            leader = ids[s];
        }
    }
    t.step(format!("leader {leader}"), Frame::Graph { node: ids.iter().map(|&x| x as f64).collect(), hi: vec![], edges: vec![], done: vec![ids.iter().position(|&x| x == leader).unwrap()] });
    Ok(obj! { "leader" => leader, "max_id" => *ids.iter().max().unwrap(), "messages" => msgs })
}

fn merkle(i: &Input, t: &mut Tracer) -> Res {
    let blocks: Vec<&str> = if i.words.is_empty() { i.text.split_whitespace().collect() } else { i.words.iter().map(String::as_str).collect() };
    let blocks: Vec<&str> = if blocks.is_empty() { vec!["a", "b", "c", "d", "e"] } else { blocks };
    let h = |b: &[u8], t: &mut Tracer| super::crypto::sha256(b, t);
    let build = |bl: &[&str], t: &mut Tracer| -> Vec<Vec<[u8; 32]>> {
        let mut levels = vec![bl.iter().map(|b| h(b.as_bytes(), t)).collect::<Vec<_>>()];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let next: Vec<[u8; 32]> = prev.chunks(2).map(|c| {
                let mut cat = c[0].to_vec();
                cat.extend_from_slice(c.get(1).unwrap_or(&c[0]));
                h(&cat, t)
            }).collect();
            levels.push(next);
        }
        levels
    };
    let lv = build(&blocks, &mut Tracer::quiet());
    t.op(blocks.len() as u64 * 2);
    let mut nodes = Vec::new();
    let mut offs = Vec::new();
    for (d, l) in lv.iter().enumerate().rev() {
        offs.push((d, nodes.len()));
        for (k, x) in l.iter().enumerate() {
            let parent = if d + 1 < lv.len() { Some(offs.iter().find(|o| o.0 == d + 1).unwrap().1 + k / 2) } else { None };
            nodes.push((x.iter().take(3).map(|b| format!("{b:02x}")).collect::<String>(), parent));
        }
    }
    t.step("Merkle tree", Frame::Tree { nodes, hi: vec![0] });
    // Change one block: the root changes and the path to it is found by comparing hashes.
    let mut other = blocks.clone();
    let changed = blocks.len() / 2;
    let s = format!("{}!", other[changed]);
    other[changed] = &s;
    let lv2 = build(&other, &mut Tracer::quiet());
    let mut k = 0;
    for d in (0..lv.len() - 1).rev() {
        let (l, r) = (2 * k, 2 * k + 1);
        k = if lv[d][l] != lv2[d][l] { l } else { r.min(lv[d].len() - 1) };
        t.op(2);
    }
    let root = lv.last().unwrap()[0];
    Ok(obj! { "root" => root.iter().map(|b| format!("{b:02x}")).collect::<String>(), "found_changed_block" => k == changed, "levels" => lv.len() })
}

fn g_counter(i: &Input, t: &mut Tracer) -> Res {
    // Replicas increment locally and merge by element-wise max, in random orders.
    let n = (i.p("replicas", 4.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x6c);
    let mut st = vec![vec![0u64; n]; n];
    let mut total = 0;
    for step in 0..(i.p("operations", 60.0) as usize) {
        let a = r.below(n);
        if r.f() < 0.6 {
            st[a][a] += 1;
            total += 1;
        } else {
            let b = r.below(n);
            let sb = st[b].clone();
            for k in 0..n {
                st[a][k] = st[a][k].max(sb[k]);
            }
        }
        t.op(n as u64);
        let rows: Vec<(String, String)> = (0..n).map(|k| (format!("replica {k}"), format!("{:?} = {}", st[k], st[k].iter().sum::<u64>()))).collect();
        table(t, || format!("operation {step}"), rows, vec![a]);
    }
    // Final all-to-all merge: every replica converges to the true total.
    let merged: Vec<u64> = (0..n).map(|k| (0..n).map(|j| st[j][k]).max().unwrap()).collect();
    Ok(obj! { "value" => merged.iter().sum::<u64>(), "increments" => total })
}

// ---------- simulation ----------

fn life_step(w: usize, h: usize, g: &[f64], t: &mut Tracer) -> Vec<f64> {
    let mut n = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut c = 0;
            for dy in [h - 1, 0, 1] {
                for dx in [w - 1, 0, 1] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    c += (g[((y + dy) % h) * w + (x + dx) % w] > 0.5) as u32;
                }
            }
            t.op(1);
            let alive = g[y * w + x] > 0.5;
            n[y * w + x] = if c == 3 || (alive && c == 2) { 1.0 } else { 0.0 };
        }
    }
    n
}

fn life(i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = (i.p("width", 24.0) as usize, i.p("height", 18.0) as usize);
    let (w, h) = (w.clamp(4, 400), h.clamp(4, 400));
    let mut g = vec![0.0; w * h];
    if i.p("glider", 1.0) > 0.0 {
        for (x, y) in [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)] {
            g[y * w + x] = 1.0;
        }
    } else {
        let mut r = Rng(i.seed ^ 0x11fe);
        g.iter_mut().for_each(|c| *c = if r.f() < 0.3 { 1.0 } else { 0.0 });
    }
    let gens = i.p("generations", 40.0) as usize;
    let start = g.clone();
    for k in 0..gens {
        g = life_step(w, h, &g, t);
        t.lazy(|| format!("generation {}", k + 1), || Frame::Grid { w, h, v: g.clone(), hi: vec![] });
    }
    // A glider moves one cell diagonally every 4 generations.
    let shifted = gens % 4 == 0 && {
        let s = gens / 4;
        (0..h).all(|y| (0..w).all(|x| g[((y + s) % h) * w + (x + s) % w] == start[y * w + x]))
    };
    Ok(obj! { "alive" => g.iter().filter(|&&c| c > 0.5).count(), "glider_moved" => shifted })
}

fn elementary_ca(i: &Input, t: &mut Tracer) -> Res {
    let rule = (i.p("rule", 30.0) as u32).min(255);
    let w = (i.p("width", 63.0) as usize).clamp(3, 2000);
    let gens = (i.p("generations", 32.0) as usize).clamp(1, 2000);
    let mut row = vec![0u8; w];
    row[w / 2] = 1;
    let mut grid = Vec::new();
    let mut centre = Vec::new();
    for _ in 0..gens {
        grid.extend(row.iter().map(|&b| b as f64));
        centre.push(row[w / 2]);
        let mut next = vec![0u8; w];
        for x in 0..w {
            let l = row[(x + w - 1) % w];
            let c = row[x];
            let r = row[(x + 1) % w];
            next[x] = ((rule >> (l << 2 | c << 1 | r)) & 1) as u8;
            t.op(1);
        }
        row = next;
        let rows = grid.len() / w;
        t.lazy(|| format!("rule {rule}, generation {rows}"), || Frame::Grid { w, h: rows, v: grid.clone(), hi: vec![] });
    }
    Ok(obj! { "centre_column" => centre.iter().take(32).map(|b| (b + b'0') as char).collect::<String>(), "ones" => grid.iter().filter(|&&x| x > 0.5).count() })
}

fn langton(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("size", 80.0) as usize).clamp(8, 1000);
    let steps = (i.p("steps", 11000.0) as usize).min(5_000_000);
    let mut g = vec![0.0; n * n];
    let (mut x, mut y, mut d) = (n / 2, n / 2, 0usize);
    for s in 0..steps {
        let k = y * n + x;
        d = if g[k] > 0.5 { (d + 3) % 4 } else { (d + 1) % 4 };
        g[k] = 1.0 - g[k];
        match d {
            0 => y = (y + n - 1) % n,
            1 => x = (x + 1) % n,
            2 => y = (y + 1) % n,
            _ => x = (x + n - 1) % n,
        }
        t.op(1);
        if s % 100 == 0 {
            t.lazy(|| format!("step {s}"), || Frame::Grid { w: n, h: n, v: g.clone(), hi: vec![y * n + x] });
        }
    }
    Ok(obj! { "black" => g.iter().filter(|&&c| c > 0.5).count() })
}

fn random_walk(i: &Input, t: &mut Tracer) -> Res {
    let steps = (i.p("steps", 1000.0) as usize).max(1);
    let walks = (i.p("walks", 400.0) as usize).max(1);
    let dim = (i.p("dimensions", 1.0) as usize).clamp(1, 2);
    let mut r = Rng(i.seed ^ 0x7a1c);
    let mut msd = 0.0;
    let mut path: Vec<[f64; 2]> = Vec::new();
    for w in 0..walks {
        let (mut x, mut y) = (0.0, 0.0);
        for s in 0..steps {
            if dim == 1 {
                x += if r.next() & 1 == 1 { 1.0 } else { -1.0 };
            } else {
                match r.below(4) {
                    0 => x += 1.0,
                    1 => x -= 1.0,
                    2 => y += 1.0,
                    _ => y -= 1.0,
                }
            }
            t.op(1);
            if w == 0 {
                path.push(if dim == 1 { [s as f64, x] } else { [x, y] });
            }
        }
        msd += x * x + y * y;
        if w == 0 {
            t.lazy(|| "first walk".into(), || Frame::Series { xy: path.clone(), marks: vec![] });
        }
    }
    Ok(obj! { "mean_square_displacement" => msd / walks as f64, "steps" => steps })
}

fn nbody(i: &Input, t: &mut Tracer) -> Res {
    // Leapfrog (kick–drift–kick) with softening; energy drift reported.
    let mut p = if i.pts.len() >= 2 { i.pts.clone() } else { vec![[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]] };
    let n = p.len().min(200);
    p.truncate(n);
    let mut r = Rng(i.seed ^ 0xb0d1);
    let c = [p.iter().map(|q| q[0]).sum::<f64>() / n as f64, p.iter().map(|q| q[1]).sum::<f64>() / n as f64];
    let mut v: Vec<[f64; 2]> = p.iter().map(|q| [-(q[1] - c[1]) * 0.02 + r.normal() * 0.01, (q[0] - c[0]) * 0.02 + r.normal() * 0.01]).collect();
    let m = 1.0;
    let eps2 = i.p("softening", 1.0).powi(2);
    let dt = i.p("dt", 0.05);
    let acc = |p: &[[f64; 2]], t: &mut Tracer| -> Vec<[f64; 2]> {
        let mut a = vec![[0.0, 0.0]; n];
        for x in 0..n {
            for y in x + 1..n {
                let d = [p[y][0] - p[x][0], p[y][1] - p[x][1]];
                let r2 = d[0] * d[0] + d[1] * d[1] + eps2;
                let f = m / (r2 * r2.sqrt());
                a[x][0] += f * d[0];
                a[x][1] += f * d[1];
                a[y][0] -= f * d[0];
                a[y][1] -= f * d[1];
                t.op(1);
            }
        }
        a
    };
    let energy = |p: &[[f64; 2]], v: &[[f64; 2]]| -> f64 {
        let ke: f64 = v.iter().map(|w| 0.5 * m * (w[0] * w[0] + w[1] * w[1])).sum();
        let mut pe = 0.0;
        for x in 0..n {
            for y in x + 1..n {
                pe -= m * m / (((p[y][0] - p[x][0]).powi(2) + (p[y][1] - p[x][1]).powi(2) + eps2).sqrt());
            }
        }
        ke + pe
    };
    let e0 = energy(&p, &v);
    let mut a = acc(&p, t);
    for s in 0..(i.p("steps", 400.0) as usize) {
        for k in 0..n {
            v[k][0] += 0.5 * dt * a[k][0];
            v[k][1] += 0.5 * dt * a[k][1];
            p[k][0] += dt * v[k][0];
            p[k][1] += dt * v[k][1];
        }
        a = acc(&p, t);
        for k in 0..n {
            v[k][0] += 0.5 * dt * a[k][0];
            v[k][1] += 0.5 * dt * a[k][1];
        }
        if s % 4 == 0 {
            let shown = p.clone();
            t.lazy(|| format!("step {s}"), || Frame::Points { pts: shown, path: vec![], segs: vec![], hi: vec![], label: vec![] });
        }
    }
    let e1 = energy(&p, &v);
    Ok(obj! { "relative_energy_drift" => ((e1 - e0) / e0.abs().max(1e-300)).abs(), "bodies" => n })
}

fn sir(i: &Input, t: &mut Tracer) -> Res {
    let (beta, gamma) = (i.p("beta", 0.3), i.p("gamma", 0.1));
    let (mut s, mut inf, mut rec) = (0.99, 0.01, 0.0);
    let dt = 0.1;
    let mut peak = 0.0f64;
    let mut curve = Vec::new();
    for k in 0..(i.p("days", 160.0) as usize * 10) {
        // RK4 on (S, I).
        let f = |s: f64, i: f64| (-beta * s * i, beta * s * i - gamma * i);
        let (a1, b1) = f(s, inf);
        let (a2, b2) = f(s + dt / 2.0 * a1, inf + dt / 2.0 * b1);
        let (a3, b3) = f(s + dt / 2.0 * a2, inf + dt / 2.0 * b2);
        let (a4, b4) = f(s + dt * a3, inf + dt * b3);
        let ns = s + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        let ni = inf + dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        rec += (s - ns) - (ni - inf);
        s = ns;
        inf = ni;
        peak = peak.max(inf);
        t.op(4);
        curve.push([k as f64 * dt, inf]);
        if k % 20 == 0 {
            t.lazy(|| format!("day {:.0}: S {s:.3}, I {inf:.3}, R {rec:.3}", k as f64 * dt), || Frame::Series { xy: curve.clone(), marks: vec![[k as f64 * dt, inf]] });
        }
    }
    Ok(obj! { "peak_infected" => peak, "final_susceptible" => s, "total" => s + inf + rec, "r0" => beta / gamma })
}

fn lotka_volterra(i: &Input, t: &mut Tracer) -> Res {
    let (a, b, c, d) = (i.p("alpha", 1.1), i.p("beta", 0.4), i.p("gamma", 0.4), i.p("delta", 0.1));
    let (mut x, mut y) = (10.0f64, 10.0f64);
    let dt = 0.01;
    let inv = |x: f64, y: f64| d * x - c * x.ln() + b * y - a * y.ln();
    let v0 = inv(x, y);
    let mut path = Vec::new();
    for k in 0..(i.p("steps", 5000.0) as usize) {
        let f = |x: f64, y: f64| (a * x - b * x * y, d * x * y - c * y);
        let (k1, l1) = f(x, y);
        let (k2, l2) = f(x + dt / 2.0 * k1, y + dt / 2.0 * l1);
        let (k3, l3) = f(x + dt / 2.0 * k2, y + dt / 2.0 * l2);
        let (k4, l4) = f(x + dt * k3, y + dt * l3);
        x += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        y += dt / 6.0 * (l1 + 2.0 * l2 + 2.0 * l3 + l4);
        t.op(4);
        path.push([x, y]);
        if k % 50 == 0 {
            t.lazy(|| format!("prey {x:.2}, predators {y:.2}"), || Frame::Series { xy: path.clone(), marks: vec![[x, y]] });
        }
    }
    Ok(obj! { "invariant_drift" => (inv(x, y) - v0).abs() })
}

fn maze_dfs(i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = ((i.p("width", 15.0) as usize).clamp(2, 300), (i.p("height", 10.0) as usize).clamp(2, 300));
    let mut r = Rng(i.seed ^ 0x3a2e);
    let (gw, gh) = (2 * w + 1, 2 * h + 1);
    let mut g = vec![1.0; gw * gh];
    let mut seen = vec![false; w * h];
    let mut st = vec![0usize];
    seen[0] = true;
    g[gw + 1] = 0.0;
    let mut passages = 0;
    while let Some(&c) = st.last() {
        let (x, y) = (c % w, c / w);
        let mut nb = Vec::new();
        if x > 0 && !seen[c - 1] {
            nb.push(c - 1);
        }
        if x + 1 < w && !seen[c + 1] {
            nb.push(c + 1);
        }
        if y > 0 && !seen[c - w] {
            nb.push(c - w);
        }
        if y + 1 < h && !seen[c + w] {
            nb.push(c + w);
        }
        t.op(1);
        if nb.is_empty() {
            st.pop();
            continue;
        }
        let n = nb[r.below(nb.len())];
        seen[n] = true;
        let (nx, ny) = (n % w, n / w);
        g[(2 * ny + 1) * gw + 2 * nx + 1] = 0.0;
        g[(y + ny + 1) * gw + x + nx + 1] = 0.0;
        passages += 1;
        st.push(n);
        t.lazy(|| format!("carve to ({nx}, {ny})"), || Frame::Grid { w: gw, h: gh, v: g.clone(), hi: vec![(2 * ny + 1) * gw + 2 * nx + 1] });
    }
    Ok(obj! { "cells" => w * h, "passages" => passages, "perfect" => passages == w * h - 1 })
}

fn maze_prim(i: &Input, t: &mut Tracer) -> Res {
    let (w, h) = ((i.p("width", 15.0) as usize).clamp(2, 300), (i.p("height", 10.0) as usize).clamp(2, 300));
    let mut r = Rng(i.seed ^ 0x9e1);
    let (gw, gh) = (2 * w + 1, 2 * h + 1);
    let mut g = vec![1.0; gw * gh];
    let mut inside = vec![false; w * h];
    let mut walls: Vec<(usize, usize)> = Vec::new();
    let add = |c: usize, walls: &mut Vec<(usize, usize)>| {
        let (x, y) = (c % w, c / w);
        if x > 0 {
            walls.push((c, c - 1));
        }
        if x + 1 < w {
            walls.push((c, c + 1));
        }
        if y > 0 {
            walls.push((c, c - w));
        }
        if y + 1 < h {
            walls.push((c, c + w));
        }
    };
    inside[0] = true;
    g[gw + 1] = 0.0;
    add(0, &mut walls);
    let mut passages = 0;
    while !walls.is_empty() {
        let k = r.below(walls.len());
        let (a, b) = walls.swap_remove(k);
        t.op(1);
        if inside[b] {
            continue;
        }
        inside[b] = true;
        let (ax, ay, bx, by) = (a % w, a / w, b % w, b / w);
        g[(2 * by + 1) * gw + 2 * bx + 1] = 0.0;
        g[(ay + by + 1) * gw + ax + bx + 1] = 0.0;
        passages += 1;
        add(b, &mut walls);
        t.lazy(|| format!("open ({bx}, {by})"), || Frame::Grid { w: gw, h: gh, v: g.clone(), hi: vec![] });
    }
    Ok(obj! { "cells" => w * h, "passages" => passages, "perfect" => passages == w * h - 1 })
}

fn flood_fill(i: &Input, t: &mut Tracer) -> Res {
    let (w, h, mut g) = super::graph::grid_of(i);
    let mut st = vec![0usize];
    let mut filled = 0;
    if g[0] == 0.0 {
        g[0] = 2.0;
        filled = 1;
    }
    while let Some(u) = st.pop() {
        let (x, y) = (u % w, u / w);
        for (ok, v) in [(x > 0, u.wrapping_sub(1)), (x + 1 < w, u + 1), (y > 0, u.wrapping_sub(w)), (y + 1 < h, u + w)] {
            t.read();
            if ok && g[v] == 0.0 {
                g[v] = 2.0;
                filled += 1;
                st.push(v);
            }
        }
        t.lazy(|| format!("{filled} cells filled"), || Frame::Grid { w, h, v: g.clone(), hi: vec![u] });
    }
    Ok(obj! { "filled" => filled })
}

fn sandpile(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("size", 31.0) as usize).clamp(3, 301) | 1;
    let grains = i.p("grains", 2000.0) as u64;
    let mut g = vec![0u64; n * n];
    g[(n / 2) * n + n / 2] = grains;
    let mut topples = 0u64;
    let mut lost = 0u64;
    loop {
        let mut any = false;
        for k in 0..n * n {
            if g[k] >= 4 {
                any = true;
                let q = g[k] / 4;
                g[k] %= 4;
                topples += q;
                let (x, y) = (k % n, k / n);
                for (ok, v) in [(x > 0, k.wrapping_sub(1)), (x + 1 < n, k + 1), (y > 0, k.wrapping_sub(n)), (y + 1 < n, k + n)] {
                    if ok {
                        g[v] += q;
                    } else {
                        lost += q;
                    }
                }
                t.op(1);
            }
        }
        t.lazy(|| format!("{topples} topples"), || Frame::Grid { w: n, h: n, v: g.iter().map(|&x| x as f64).collect(), hi: vec![] });
        if !any || t.over() {
            break;
        }
    }
    let left: u64 = g.iter().sum();
    Ok(obj! { "topples" => topples, "conserved" => left + lost == grains, "stable" => g.iter().all(|&x| x < 4) })
}

fn monte_carlo_pi(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 100000.0) as usize).max(1);
    let mut r = Rng(i.seed ^ 0x314);
    let mut inside = 0;
    let mut shown = Vec::new();
    let mut lab = Vec::new();
    for k in 0..n {
        let (x, y) = (r.f(), r.f());
        let hit = x * x + y * y <= 1.0;
        inside += hit as usize;
        t.op(1);
        if shown.len() < 600 {
            shown.push([x, y]);
            lab.push(hit as u8 as f64);
        }
        if k % (n / 40).max(1) == 0 {
            t.lazy(|| format!("π ≈ {:.5}", 4.0 * inside as f64 / (k + 1) as f64), || Frame::Points { pts: shown.clone(), path: vec![], segs: vec![], hi: vec![], label: lab.clone() });
        }
    }
    Ok(obj! { "pi" => 4.0 * inside as f64 / n as f64 })
}

fn lorenz(i: &Input, t: &mut Tracer) -> Res {
    let (s, rho, b) = (i.p("sigma", 10.0), i.p("rho", 28.0), 8.0 / 3.0);
    let mut p = [1.0f64, 1.0, 1.0];
    let dt = 0.005;
    let f = |p: [f64; 3]| [s * (p[1] - p[0]), p[0] * (rho - p[2]) - p[1], p[0] * p[1] - b * p[2]];
    let mut path = Vec::new();
    let mut maxz = 0.0f64;
    for k in 0..(i.p("steps", 8000.0) as usize) {
        let k1 = f(p);
        let k2 = f([p[0] + dt / 2.0 * k1[0], p[1] + dt / 2.0 * k1[1], p[2] + dt / 2.0 * k1[2]]);
        let k3 = f([p[0] + dt / 2.0 * k2[0], p[1] + dt / 2.0 * k2[1], p[2] + dt / 2.0 * k2[2]]);
        let k4 = f([p[0] + dt * k3[0], p[1] + dt * k3[1], p[2] + dt * k3[2]]);
        for d in 0..3 {
            p[d] += dt / 6.0 * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
        }
        maxz = maxz.max(p[2]);
        t.op(4);
        path.push([p[0], p[2]]);
        if k % 100 == 0 {
            t.lazy(|| format!("t = {:.2}", k as f64 * dt), || Frame::Series { xy: path.clone(), marks: vec![[p[0], p[2]]] });
        }
    }
    Ok(obj! { "max_z" => maxz, "bounded" => p.iter().all(|x| x.abs() < 100.0) })
}

fn dla(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("size", 61.0) as usize).clamp(11, 401);
    let particles = (i.p("particles", 300.0) as usize).max(1);
    let mut g = vec![0.0; n * n];
    let c = n / 2;
    g[c * n + c] = 1.0;
    let mut r = Rng(i.seed ^ 0xd1a);
    let mut stuck = 1;
    let mut rad = 2.0f64;
    for _ in 0..particles {
        let a = r.f() * std::f64::consts::TAU;
        let launch = (rad + 3.0).min(c as f64 - 1.0);
        let (mut x, mut y) = ((c as f64 + launch * a.cos()) as i64, (c as f64 + launch * a.sin()) as i64);
        for _ in 0..20000 {
            match r.below(4) {
                0 => x += 1,
                1 => x -= 1,
                2 => y += 1,
                _ => y -= 1,
            }
            t.op(1);
            if x <= 0 || y <= 0 || x >= n as i64 - 1 || y >= n as i64 - 1 {
                break;
            }
            let k = y as usize * n + x as usize;
            if g[k + 1] + g[k - 1] + g[k + n] + g[k - n] > 0.0 {
                g[k] = 1.0;
                stuck += 1;
                rad = rad.max(((x - c as i64).pow(2) as f64 + (y - c as i64).pow(2) as f64).sqrt());
                break;
            }
        }
        t.lazy(|| format!("{stuck} particles stuck"), || Frame::Grid { w: n, h: n, v: g.clone(), hi: vec![] });
    }
    Ok(obj! { "stuck" => stuck, "radius" => rad })
}

// ---------- bioinformatics ----------

fn dist_matrix(i: &Input) -> Vec<Vec<f64>> {
    if i.mat.r >= 2 && i.mat.r == i.mat.c {
        return i.mat.rows();
    }
    // An additive (tree) metric: leaves on a random tree with edge lengths.
    let n = 6;
    let w = [5.0, 3.0, 4.0, 2.0, 6.0, 3.0];
    // Leaf k hangs from internal node k / 2 (internal nodes on a path with unit edges).
    let mut d = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            if a != b {
                d[a][b] = w[a] + w[b] + ((a / 2) as f64 - (b / 2) as f64).abs() * 2.0;
            }
        }
    }
    d
}

fn upgma(i: &Input, t: &mut Tracer) -> Res {
    let d0 = dist_matrix(i);
    let n = d0.len();
    let mut d = d0.clone();
    let mut size = vec![1.0; n];
    let mut active: Vec<usize> = (0..n).collect();
    let mut nodes: Vec<(String, Option<usize>)> = (0..n).map(|k| (format!("taxon {k}"), None)).collect();
    let mut id: Vec<usize> = (0..n).collect();
    let mut heights = Vec::new();
    while active.len() > 1 {
        let mut best = (f64::INFINITY, 0, 0);
        for a in 0..active.len() {
            for b in a + 1..active.len() {
                t.cmp();
                if d[active[a]][active[b]] < best.0 {
                    best = (d[active[a]][active[b]], a, b);
                }
            }
        }
        let (x, y) = (active[best.1], active[best.2]);
        heights.push(best.0 / 2.0);
        let me = nodes.len();
        nodes.push((format!("h {:.2}", best.0 / 2.0), None));
        nodes[id[x]].1 = Some(me);
        nodes[id[y]].1 = Some(me);
        for &z in &active {
            if z != x && z != y {
                let v = (d[x][z] * size[x] + d[y][z] * size[y]) / (size[x] + size[y]);
                d[x][z] = v;
                d[z][x] = v;
            }
        }
        size[x] += size[y];
        id[x] = me;
        active.retain(|&z| z != y);
        let nn = nodes.clone();
        t.lazy(|| format!("join at height {:.2}", best.0 / 2.0), || Frame::Tree { nodes: nn, hi: vec![me] });
    }
    Ok(obj! { "joins" => heights.len(), "heights" => nums_json(&heights), "monotone" => heights.windows(2).all(|w| w[0] <= w[1] + 1e-12) })
}

fn neighbour_joining(i: &Input, t: &mut Tracer) -> Res {
    let d0 = dist_matrix(i);
    let n0 = d0.len();
    // Work on a growing matrix of all nodes; tree edges with lengths.
    let mut d = d0.clone();
    let mut active: Vec<usize> = (0..n0).collect();
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut next = n0;
    while active.len() > 2 {
        let r = active.len() as f64;
        let rs: Vec<f64> = active.iter().map(|&a| active.iter().map(|&b| d[a][b]).sum()).collect();
        let mut best = (f64::INFINITY, 0, 0);
        for a in 0..active.len() {
            for b in a + 1..active.len() {
                t.cmp();
                let q = (r - 2.0) * d[active[a]][active[b]] - rs[a] - rs[b];
                if q < best.0 {
                    best = (q, a, b);
                }
            }
        }
        let (ia, ib) = (best.1, best.2);
        let (x, y) = (active[ia], active[ib]);
        let lx = 0.5 * d[x][y] + (rs[ia] - rs[ib]) / (2.0 * (r - 2.0));
        let ly = d[x][y] - lx;
        let u = next;
        next += 1;
        for row in d.iter_mut() {
            row.push(0.0);
        }
        d.push(vec![0.0; next]);
        for &z in &active {
            if z != x && z != y {
                let v = 0.5 * (d[x][z] + d[y][z] - d[x][y]);
                d[u][z] = v;
                d[z][u] = v;
            }
        }
        edges.push((x, u, lx));
        edges.push((y, u, ly));
        active.retain(|&z| z != x && z != y);
        active.push(u);
        let nodes: Vec<(String, Option<usize>)> = (0..next).map(|k| (if k < n0 { format!("taxon {k}") } else { format!("node {k}") }, edges.iter().find(|e| e.0 == k).map(|e| e.1))).collect();
        t.lazy(|| format!("join {x} and {y}"), || Frame::Tree { nodes, hi: vec![u] });
    }
    if active.len() == 2 {
        edges.push((active[0], active[1], d[active[0]][active[1]]));
    }
    // Tree distances between leaves must reproduce an additive input.
    let m = next;
    let mut adj = vec![Vec::new(); m];
    for &(a, b, w) in &edges {
        adj[a].push((b, w));
        adj[b].push((a, w));
    }
    let mut worst = 0.0f64;
    for s in 0..n0 {
        let mut dist = vec![f64::NAN; m];
        dist[s] = 0.0;
        let mut st = vec![s];
        while let Some(u) = st.pop() {
            for &(v, w) in &adj[u] {
                if dist[v].is_nan() {
                    dist[v] = dist[u] + w;
                    st.push(v);
                }
            }
        }
        for b in 0..n0 {
            worst = worst.max((dist[b] - d0[s][b]).abs());
        }
    }
    Ok(obj! { "edges" => edges.len(), "max_tree_distance_error" => worst })
}

fn de_bruijn(i: &Input, t: &mut Tracer) -> Res {
    // Reads = all k-mers of the text; assemble by an Euler path through (k−1)-mer nodes.
    let k = (i.p("k", 4.0) as usize).max(2);
    let s = if i.text.len() > k { i.text.clone() } else { "ACGTTGCATGTCGCATGATGCATGAGAGCT".into() };
    let b = s.as_bytes();
    let mut names: Vec<Vec<u8>> = Vec::new();
    let id = |x: &[u8], names: &mut Vec<Vec<u8>>| match names.iter().position(|n| n == x) {
        Some(p) => p,
        None => {
            names.push(x.to_vec());
            names.len() - 1
        }
    };
    let mut edges = Vec::new();
    for w in b.windows(k) {
        let (u, v) = (id(&w[..k - 1], &mut names), id(&w[1..], &mut names));
        edges.push((u, v, 1.0));
        t.op(1);
    }
    let n = names.len();
    let mut out = vec![0i64; n];
    for e in &edges {
        out[e.0] += 1;
        out[e.1] -= 1;
    }
    let start = (0..n).find(|&v| out[v] == 1).unwrap_or(edges[0].0);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k2, e) in edges.iter().enumerate().rev() {
        adj[e.0].push(k2);
    }
    let mut st = vec![start];
    let mut path = Vec::new();
    while let Some(&u) = st.last() {
        if let Some(ei) = adj[u].pop() {
            st.push(edges[ei].1);
        } else {
            path.push(st.pop().unwrap());
        }
        t.op(1);
    }
    path.reverse();
    let mut asm = names[path[0]].clone();
    for &v in &path[1..] {
        asm.push(*names[v].last().unwrap());
    }
    t.step(format!("{} nodes, {} edges", n, edges.len()), Frame::Graph { node: vec![0.0; n], hi: path.clone(), edges: (0..edges.len()).collect(), done: vec![] });
    let asm = String::from_utf8_lossy(&asm).to_string();
    Ok(obj! { "assembled" => asm.as_str(), "same_kmers" => {
        let mut a: Vec<&[u8]> = b.windows(k).collect();
        let mut c: Vec<&[u8]> = asm.as_bytes().windows(k).collect();
        a.sort();
        c.sort();
        a == c
    } })
}

/// The occasionally dishonest casino HMM (fair / loaded die).
fn casino() -> ([f64; 2], [[f64; 2]; 2], [[f64; 6]; 2]) {
    ([0.5, 0.5], [[0.95, 0.05], [0.1, 0.9]], [[1.0 / 6.0; 6], [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]])
}

fn rolls(i: &Input) -> Vec<usize> {
    if i.nums.is_empty() {
        vec![0, 5, 5, 5, 2, 5, 5, 1]
    } else {
        i.nums.iter().map(|x| x.abs() as usize % 6).collect()
    }
}

fn viterbi_hmm(i: &Input, t: &mut Tracer) -> Res {
    let (pi, a, b) = casino();
    let o = rolls(i);
    let n = o.len();
    if n == 0 {
        return Err("no observations".into());
    }
    let mut v = vec![[0.0f64; 2]; n];
    let mut bp = vec![[0usize; 2]; n];
    for s in 0..2 {
        v[0][s] = pi[s].ln() + b[s][o[0]].ln();
    }
    for k in 1..n {
        for s in 0..2 {
            let (best, arg) = (0..2).map(|p| (v[k - 1][p] + a[p][s].ln(), p)).fold((f64::NEG_INFINITY, 0), |acc, x| if x.0 > acc.0 { x } else { acc });
            v[k][s] = best + b[s][o[k]].ln();
            bp[k][s] = arg;
            t.op(2);
        }
        let flat: Vec<f64> = v[..=k].iter().flat_map(|r| [r[0], r[1]]).collect();
        t.lazy(|| format!("roll {k}"), || Frame::Matrix { m: Mat { r: k + 1, c: 2, v: flat }, hi: vec![(k, 0)] });
    }
    let mut s = if v[n - 1][0] >= v[n - 1][1] { 0 } else { 1 };
    let logp = v[n - 1][s];
    let mut path = vec![s; n];
    for k in (1..n).rev() {
        s = bp[k][s];
        path[k - 1] = s;
    }
    Ok(obj! { "path" => idx_json(&path), "log_probability" => logp })
}

fn forward_backward(i: &Input, t: &mut Tracer) -> Res {
    let (pi, a, b) = casino();
    let o = rolls(i);
    let n = o.len();
    if n == 0 {
        return Err("no observations".into());
    }
    let mut f = vec![[0.0f64; 2]; n];
    let mut c = vec![0.0f64; n];
    for s in 0..2 {
        f[0][s] = pi[s] * b[s][o[0]];
    }
    c[0] = f[0][0] + f[0][1];
    f[0][0] /= c[0];
    f[0][1] /= c[0];
    for k in 1..n {
        for s in 0..2 {
            f[k][s] = (0..2).map(|p| f[k - 1][p] * a[p][s]).sum::<f64>() * b[s][o[k]];
            t.op(2);
        }
        c[k] = f[k][0] + f[k][1];
        f[k][0] /= c[k];
        f[k][1] /= c[k];
    }
    let mut bw = vec![[1.0f64; 2]; n];
    for k in (0..n - 1).rev() {
        for s in 0..2 {
            bw[k][s] = (0..2).map(|q| a[s][q] * b[q][o[k + 1]] * bw[k + 1][q]).sum::<f64>() / c[k + 1];
            t.op(2);
        }
    }
    let post: Vec<f64> = (0..n).map(|k| f[k][1] * bw[k][1] / (f[k][0] * bw[k][0] + f[k][1] * bw[k][1])).collect();
    t.step("probability the die is loaded", Frame::arr(&post, &[], &[]));
    Ok(obj! { "log_likelihood" => c.iter().map(|x| x.ln()).sum::<f64>(), "loaded_posterior" => nums_json(&post) })
}

fn kmer_count(i: &Input, t: &mut Tracer) -> Res {
    let k = (i.p("k", 3.0) as usize).max(1);
    let s = i.text.as_bytes();
    let mut m: std::collections::BTreeMap<&[u8], usize> = Default::default();
    for w in s.windows(k) {
        *m.entry(w).or_insert(0) += 1;
        t.op(1);
    }
    let mut top: Vec<(&[u8], usize)> = m.iter().map(|(a, b)| (*a, *b)).collect();
    top.sort_by_key(|x| std::cmp::Reverse(x.1));
    table(t, || format!("{} distinct {k}-mers", m.len()), top.iter().take(30).map(|(a, b)| (String::from_utf8_lossy(a).to_string(), b.to_string())).collect(), vec![0]);
    Ok(obj! { "distinct" => m.len(), "total" => s.len().saturating_sub(k - 1), "most_common" => top.first().map(|x| Json::from(String::from_utf8_lossy(x.0).to_string())).unwrap_or(Json::Null) })
}

pub fn entries() -> Vec<Entry> {
    let au = "automata and parsing";
    let sc = "scheduling";
    let di = "distributed";
    let si = "simulation";
    let bio = "bioinformatics";
    let s = |id: &str, name: &str, problem: &str, fun| e(id, name, sc, problem, Kind::Points, Shape::Nums, "n^2", "n", fun);
    let pg = |id: &str, name: &str, fun| e(id, name, sc, "page replacement", Kind::Array, Shape::Nums, "n f", "f", fun).param("frames", 3.0, 1.0, 1000.0, "frames");
    let d = |id: &str, name: &str, problem: &str, kind, time: &str, fun| e(id, name, di, problem, kind, Shape::Params, time, "n", fun);
    let gr = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, si, problem, Kind::Grid, Shape::Params, time, "n^2", fun);
    vec![
        e("thompson-regex", "Thompson's construction (regex → NFA)", au, "regular expression matching", Kind::Graph, Shape::Text, "n m", "m", regex_e).about("Turns a pattern like (a|b)*abb into a machine of states and runs the text through all paths at once. | Thompson NFA; simulation keeps the set of active states. | O(nm) time, no exponential blow-up (unlike backtracking).").refs("Thompson, CACM 11(6), 1968; Cox, 'Regular Expression Matching Can Be Simple And Fast', 2007").related("subset-construction,wildcard-match").eq(""),
        e("subset-construction", "Subset construction (NFA → DFA)", au, "determinisation", Kind::Table, Shape::Text, "2^n", "2^n", subset_e).about("Makes the NFA deterministic: each DFA state is a set of NFA states. | ε-closures and moves per letter of the pattern's alphabet. | Up to 2ⁿ states in the worst case.").refs("Rabin & Scott, IBM J. 3(2), 1959").related("thompson-regex,dfa-minimisation"),
        e("dfa-minimisation", "DFA minimisation (partition refinement)", au, "minimisation", Kind::Table, Shape::Text, "n^2", "n", minimise_e).about("Merges DFA states that no input can tell apart. | Split blocks by where their transitions lead until stable (Moore's rounds; Hopcroft's worklist gives O(n log n)). | Unique minimal DFA (Myhill–Nerode).").refs("Moore, 1956; Hopcroft, 1971").related("subset-construction"),
        e("shunting-yard", "Shunting-yard", au, "expression parsing", Kind::Table, Shape::Text, "n", "n", shunting).about("Rewrites 3 + 4 × 2 into postfix order using an operator stack, then evaluates it. | Precedence and right-associative ^. | Θ(n).").refs("Dijkstra, MR 34/61, 1961").related("recursive-descent"),
        e("recursive-descent", "Recursive descent parser", au, "expression parsing", Kind::Tree, Shape::Text, "n", "n", recursive_descent).about("One function per grammar rule, calling each other as the input dictates. | expr → term → power → unary → atom; builds the parse tree. | Θ(n) for LL(1) grammars.").refs("Lucas, 1961; Wirth, Compiler Construction").related("shunting-yard,ll1-parser"),
        e("balanced-brackets", "Balanced brackets (stack)", au, "bracket matching", Kind::Table, Shape::Text, "n", "n", balanced).about("Checks that every bracket closes in the right order. | Push openers, pop on closers. | Θ(n); a one-stack pushdown automaton.").refs("folklore").related("recursive-descent"),
        e("ll1-parser", "LL(1) parser (FIRST/FOLLOW)", au, "parsing", Kind::Table, Shape::Text, "n", "n", ll1).about("Predicts which rule to use from one look-ahead token. | FIRST/FOLLOW sets for the expression grammar, table-driven stack parser; words and numbers count as id. | Θ(n).").refs("Lewis & Stearns, 1968; Aho, Sethi & Ullman, Compilers").related("recursive-descent,cyk"),
        e("cyk", "CYK parser", au, "context-free parsing", Kind::Matrix, Shape::Text, "n^3", "n^2", cyk).about("Decides whether a string fits a grammar in Chomsky normal form by filling a triangle of spans. | Grammar for aⁿbⁿ. | Θ(n³|G|).").refs("Cocke, Younger (1967), Kasami (1965)").related("ll1-parser,earley"),
        e("turing-busy-beaver", "Turing machine (busy beaver)", au, "Turing machine", Kind::Bits, Shape::Params, "n", "n", turing).param("states", 2.0, 2.0, 3.0, "states").about("The simplest computer: a head on a tape following a table. The busy beavers write the most ones before halting. | 2 states: 4 ones in 6 steps; 3 states: 6 ones. | Σ(n) is uncomputable in general.").refs("Turing, 1936; Radó, BSTJ 41, 1962").related("elementary-ca"),
        s("fcfs", "First come, first served", "CPU scheduling", fcfs).param("arrival_gap", 0.0, 0.0, 100.0, "time between arrivals").about("Runs jobs in arrival order. | Non-preemptive; burst = x mod 10 + 1. | Simple; long jobs make short ones wait (convoy effect).").refs("Silberschatz, Operating System Concepts §5").related("sjf,round-robin"),
        s("sjf", "Shortest job first", "CPU scheduling", sjf).param("arrival_gap", 0.0, 0.0, 100.0, "time between arrivals").about("Runs the shortest ready job next. | Non-preemptive. | Minimises average waiting time when all jobs arrive together.").refs("Silberschatz §5.3").related("srtf,fcfs"),
        s("srtf", "Shortest remaining time first", "CPU scheduling", srtf).param("arrival_gap", 0.0, 0.0, 100.0, "time between arrivals").about("Pre-emptive SJF: a new shorter job interrupts the running one. | Re-decide at every arrival. | Optimal average wait among all schedules.").refs("Schrage, Operations Research 16, 1968").related("sjf"),
        s("round-robin", "Round robin", "CPU scheduling", round_robin).param("quantum", 2.0, 0.01, 100.0, "time slice").param("arrival_gap", 0.0, 0.0, 100.0, "time between arrivals").about("Each job gets a short turn in rotation. | FIFO ready queue, fixed quantum. | Fair response time.").refs("Kleinrock, 1964").related("fcfs"),
        s("priority-scheduling", "Priority scheduling", "CPU scheduling", priority_sched).param("arrival_gap", 0.0, 0.0, 100.0, "time between arrivals").about("Runs the most important ready job next (priority = x mod 5, lower first). | Non-preemptive. | Low priorities can starve without ageing.").refs("Silberschatz §5.3").related("fcfs"),
        e("edf", "Earliest deadline first", sc, "real-time scheduling", Kind::Points, Shape::Nums, "n H", "n", edf).about("Always runs the task whose deadline is soonest. | Periodic tasks from pairs of numbers, simulated over the hyperperiod. | Meets all deadlines iff utilisation ≤ 1.").refs("Liu & Layland, JACM 20(1), 1973").related("rate-monotonic,job-sequencing"),
        e("rate-monotonic", "Rate-monotonic scheduling", sc, "real-time scheduling", Kind::Points, Shape::Nums, "n H", "n", rate_monotonic).about("Fixed priorities: shorter period = higher priority. | Simulated over the hyperperiod. | Guaranteed when utilisation ≤ n(2^{1/n} − 1).").refs("Liu & Layland, 1973").related("edf").eq(r"U\le n\left(2^{1/n}-1\right)"),
        e("johnson-two-machine", "Johnson's rule (two machines)", sc, "flow shop", Kind::Points, Shape::Nums, "n log n", "n", johnson_rule).about("Order jobs through two machines to finish soonest. | Short-on-first-machine jobs first (ascending), the rest last (descending). | Optimal for F2 || C_max.").refs("Johnson, Naval Res. Logistics 1, 1954").related("lpt-scheduling"),
        e("lpt-scheduling", "Longest processing time first", sc, "multiprocessor scheduling", Kind::Points, Shape::Nums, "n log n", "m", lpt).param("machines", 3.0, 1.0, 1000.0, "machines").about("Give the biggest jobs out first, each to the least-loaded machine. | Greedy list scheduling. | Within 4/3 − 1/(3m) of optimal.").refs("Graham, SIAM J. Appl. Math. 17, 1969").related("johnson-two-machine"),
        e("bankers-algorithm", "Banker's algorithm", sc, "deadlock avoidance", Kind::Table, Shape::Params, "n^2 m", "n m", bankers).about("Grants resources only if everyone can still finish in some order. | Safety check on the textbook state (5 processes, 3 resources). | O(n² m).").refs("Dijkstra, EWD 108, 1965").related("round-robin"),
        pg("page-replacement-fifo", "Page replacement (FIFO)", page_fifo).about("Evicts the page loaded longest ago. | Queue of frames. | Can get worse with more frames (Bélády's anomaly).").refs("Belady, IBM Systems J. 5, 1966").related("page-replacement-lru,page-replacement-opt"),
        pg("page-replacement-lru", "Page replacement (LRU)", page_lru).about("Evicts the page used longest ago. | Recency list. | A stack algorithm: no Bélády anomaly.").refs("Mattson et al., IBM Systems J. 9, 1970").related("lru-cache,page-replacement-opt"),
        pg("page-replacement-opt", "Page replacement (Bélády's OPT)", page_opt).about("Evicts the page needed farthest in the future (needs to know the future). | The lower bound for every policy. | Optimal number of faults.").refs("Belady, 1966").related("page-replacement-lru"),
        pg("page-replacement-clock", "Page replacement (clock)", page_clock).about("A cheap LRU approximation: a hand sweeps frames, clearing use bits, evicting the first unused. | Second-chance algorithm. | Used in many operating systems.").refs("Corbató, 1968").related("page-replacement-lru"),
        d("lamport-clocks", "Lamport clocks", "logical time", Kind::Graph, "m", lamport).param("processes", 4.0, 2.0, 100.0, "processes").param("messages", 20.0, 1.0, 1e5, "messages").about("Gives events numbers so that a cause always has a smaller number than its effect. | Increment on send; receive takes max + 1. | Consistent with happens-before (not the converse).").refs("Lamport, CACM 21(7), 1978").related("vector-clocks").eq(r"C(b)=\max(C(b),C(a))+1"),
        d("vector-clocks", "Vector clocks", "logical time", Kind::Table, "m n", vector_clocks).param("processes", 4.0, 2.0, 100.0, "processes").param("messages", 20.0, 1.0, 1e5, "messages").about("Each process keeps a counter for everyone, so causality can be decided exactly. | Element-wise max on receive. | a → b iff V(a) < V(b).").refs("Fidge, 1988; Mattern, 1988").related("lamport-clocks,g-counter"),
        d("consistent-hashing", "Consistent hashing", "load distribution", Kind::Array, "k log n", consistent_hashing).param("nodes", 5.0, 1.0, 1000.0, "nodes").param("virtual", 50.0, 1.0, 1000.0, "virtual nodes per node").param("keys", 2000.0, 1.0, 1e6, "keys").about("Places servers and keys on a ring so adding a server moves only a few keys. | Virtual nodes; key → next node clockwise. | About K/(n+1) keys move, versus most keys with mod-n hashing.").refs("Karger et al., STOC 1997").related("hash-chaining"),
        d("raft-election", "Raft leader election (toy)", "consensus", Kind::Graph, "n", raft_election).param("servers", 5.0, 1.0, 101.0, "servers").param("elections", 10.0, 1.0, 1000.0, "elections").about("Servers time out at random, ask for votes, and a majority makes a leader. | One vote per term; leaders crash and new terms start. | Election safety: at most one leader per term.").refs("Ongaro & Ousterhout, USENIX ATC 2014").related("paxos,bully-election"),
        d("paxos", "Single-decree Paxos (toy)", "consensus", Kind::Table, "n", paxos).param("acceptors", 5.0, 1.0, 101.0, "acceptors").param("loss", 0.2, 0.0, 0.9, "message loss").about("Agree on one value despite lost messages and competing proposers. | Prepare/promise, accept/accepted with ballots; proposers adopt the highest accepted value. | Safety: only one value is ever chosen.").refs("Lamport, ACM TOCS 16(2), 1998; 'Paxos Made Simple', 2001").related("raft-election,pbft"),
        d("two-phase-commit", "Two-phase commit", "atomic commitment", Kind::Table, "n", two_phase_commit).param("participants", 4.0, 1.0, 1000.0, "participants").param("no_probability", 0.1, 0.0, 1.0, "chance a participant votes no").about("Everyone commits or no one does: first vote, then decide. | Coordinator collects votes; any no aborts. | Blocks if the coordinator fails (no crashes simulated here).").refs("Gray, 1978").related("paxos"),
        d("gossip", "Gossip (push) dissemination", "information spreading", Kind::Graph, "n log n", gossip).param("nodes", 64.0, 1.0, 1e6, "nodes").about("Rumours spread when everyone who knows tells a random peer each round. | Push model. | About log₂ n + ln n rounds.").refs("Demers et al., PODC 1987; Pittel, 1987").related("bfs"),
        d("bully-election", "Bully election", "leader election", Kind::Graph, "n^2", bully).param("processes", 6.0, 2.0, 1000.0, "processes").param("crashed", 5.0, 0.0, 1000.0, "crashed id").param("starter", 1.0, 0.0, 1000.0, "who notices").about("The highest-numbered live process takes over. | Challenge all higher ids; the highest answers. | O(n²) messages worst case.").refs("Garcia-Molina, IEEE TC 31(1), 1982").related("chang-roberts,raft-election"),
        d("chang-roberts", "Chang–Roberts ring election", "leader election", Kind::Graph, "n^2", chang_roberts).about("Ids travel around a ring; only the largest makes it all the way. | Forward ids larger than your own. | O(n log n) messages on average, O(n²) worst.").refs("Chang & Roberts, CACM 22(5), 1979").related("bully-election"),
        e("merkle-tree", "Merkle tree", di, "integrity verification", Kind::Tree, Shape::Text, "n", "n", merkle).about("A tree of hashes: one root fingerprint checks everything, and a changed block is found in log n steps. | SHA-256 over words; odd nodes paired with themselves. | Used in Git, Bitcoin and file sync.").refs("Merkle, CRYPTO 1987").related("sha-256"),
        d("g-counter", "G-counter CRDT", "replicated data", Kind::Table, "n", g_counter).param("replicas", 4.0, 1.0, 100.0, "replicas").param("operations", 60.0, 1.0, 1e5, "operations").about("A counter many replicas can increment offline and merge without conflicts. | Per-replica counts, merge = element-wise max. | Converges in any merge order (a join semilattice).").refs("Shapiro, Preguiça, Baquero & Zawirski, SSS 2011").related("vector-clocks"),
        gr("game-of-life", "Conway's Game of Life", "cellular automaton", "n^2", life).param("glider", 1.0, 0.0, 1.0, "1 glider, 0 random").param("generations", 40.0, 0.0, 10000.0, "generations").about("Cells live or die by counting neighbours; gliders walk across the grid. | B3/S23 on a torus. | Turing-complete.").refs("Gardner, Scientific American 223, 1970").related("elementary-ca,langtons-ant"),
        gr("elementary-ca", "Elementary cellular automaton", "cellular automaton", "n t", elementary_ca).param("rule", 30.0, 0.0, 255.0, "Wolfram rule").param("generations", 32.0, 1.0, 2000.0, "generations").about("A row of cells where each new cell depends on three above. | Rule number = the 8-bit truth table (30 chaotic, 110 Turing-complete, 90 Sierpiński). | Θ(width × generations).").refs("Wolfram, Rev. Mod. Phys. 55, 1983; Cook, 2004 (rule 110)").related("game-of-life"),
        gr("langtons-ant", "Langton's ant", "cellular automaton", "n", langton).param("steps", 11000.0, 1.0, 5e6, "steps").about("An ant turns right on white, left on black, flipping the colour. | After about 10,000 steps it builds a highway. | Simple rules, complex behaviour.").refs("Langton, Physica D 22, 1986").related("game-of-life"),
        e("random-walk", "Random walk", si, "diffusion", Kind::Series, Shape::Params, "n", "1", random_walk).param("steps", 1000.0, 1.0, 1e7, "steps").param("walks", 400.0, 1.0, 1e5, "walks").param("dimensions", 1.0, 1.0, 2.0, "dimensions").about("A coin flip decides each step. How far does it get? | Many walks averaged. | Mean square displacement = number of steps.").refs("Pearson, Nature 72, 1905; Pólya, 1921").related("monte-carlo-pi,diffusion-limited-aggregation").eq(r"\mathbb E[X_n^2]=n"),
        e("n-body-leapfrog", "N-body (leapfrog)", si, "n-body", Kind::Points, Shape::Points, "n^2", "n", nbody).param("steps", 400.0, 1.0, 1e5, "steps").param("dt", 0.05, 1e-5, 1.0, "time step").param("softening", 1.0, 0.0, 100.0, "softening").about("Bodies pulling on each other by gravity, stepped with a time-symmetric integrator. | Kick–drift–kick, all pairs, softened. | Symplectic: energy error stays bounded.").refs("Verlet, Phys. Rev. 159, 1967; Hut & Makino").related("barnes-hut,rk4"),
        e("sir-model", "SIR epidemic model", si, "compartment model", Kind::Series, Shape::Params, "n", "1", sir).param("beta", 0.3, 0.0, 10.0, "infection rate β").param("gamma", 0.1, 0.0, 10.0, "recovery rate γ").param("days", 160.0, 1.0, 10000.0, "days").about("Susceptible, infected and recovered fractions of a population over time. | dS = −βSI, dI = βSI − γI, RK4. | Grows only when R₀ = β/γ > 1.").refs("Kermack & McKendrick, Proc. R. Soc. A 115, 1927").related("rk4,lotka-volterra").eq(r"\dot S=-\beta SI,\;\dot I=\beta SI-\gamma I,\;\dot R=\gamma I"),
        e("lotka-volterra", "Lotka–Volterra predator–prey", si, "population dynamics", Kind::Series, Shape::Params, "n", "1", lotka_volterra).param("steps", 5000.0, 1.0, 1e6, "steps").about("Rabbits and foxes rise and fall in endless cycles. | RK4. | A conserved quantity V = δx − γ ln x + βy − α ln y.").refs("Lotka, 1925; Volterra, 1926").related("sir-model"),
        gr("maze-dfs", "Maze generation (recursive backtracker)", "maze generation", "n^2", maze_dfs).param("width", 15.0, 2.0, 300.0, "cells across").param("height", 10.0, 2.0, 300.0, "cells down").about("Carves a maze by walking randomly and backing up at dead ends. | Random DFS spanning tree. | A perfect maze: exactly one path between any two cells.").refs("Buck, Mazes for Programmers, 2015").related("maze-prim,dfs"),
        gr("maze-prim", "Maze generation (randomised Prim)", "maze generation", "n^2", maze_prim).param("width", 15.0, 2.0, 300.0, "cells across").param("height", 10.0, 2.0, 300.0, "cells down").about("Grows a maze from a frontier of walls picked at random. | Random Prim spanning tree. | Perfect maze with many short dead ends.").refs("Buck, 2015").related("maze-dfs,prim"),
        gr("flood-fill", "Flood fill", "region filling", "n^2", flood_fill).param("walls", 0.25, 0.0, 0.6, "wall density").about("The paint-bucket tool: fill every connected free cell. | Explicit stack, 4-neighbours. | Θ(cells).").refs("folklore").related("lee-maze"),
        gr("abelian-sandpile", "Abelian sandpile", "self-organised criticality", "n^3", sandpile).param("grains", 2000.0, 1.0, 1e7, "grains at the centre").param("size", 31.0, 3.0, 301.0, "grid size").about("Sand piles up; any cell with 4 grains topples to its neighbours. | Grains at the edge fall off. | The final picture does not depend on the order (abelian).").refs("Bak, Tang & Wiesenfeld, PRL 59, 1987; Dhar, 1990").related("game-of-life"),
        e("monte-carlo-pi", "Monte Carlo π", si, "Monte Carlo estimation", Kind::Points, Shape::Params, "n", "1", monte_carlo_pi).param("n", 100000.0, 1.0, 1e8, "darts").about("Throw darts at a square; the share inside the quarter circle is π/4. | Uniform points. | Error ~ 1/√n.").refs("Buffon, 1777; Metropolis & Ulam, 1949").related("monte-carlo-integration").eq(r"\pi\approx4\frac{\#\{x^2+y^2\le1\}}{n}"),
        e("lorenz-attractor", "Lorenz attractor", si, "chaotic system", Kind::Series, Shape::Params, "n", "1", lorenz).param("sigma", 10.0, 0.0, 100.0, "σ").param("rho", 28.0, 0.0, 100.0, "ρ").param("steps", 8000.0, 1.0, 1e6, "steps").about("The butterfly: a simple weather model whose path never repeats. | RK4, x–z projection. | Chaotic for ρ = 28: nearby starts diverge exponentially.").refs("Lorenz, J. Atmos. Sci. 20, 1963").related("rk4"),
        gr("diffusion-limited-aggregation", "Diffusion-limited aggregation", "aggregation", "n^2", dla).param("particles", 300.0, 1.0, 1e5, "particles").about("Wandering particles stick when they touch the cluster, growing coral-like trees. | Random walks launched near the cluster. | Fractal dimension about 1.71 in 2-D.").refs("Witten & Sander, PRL 47, 1981").related("random-walk"),
        e("upgma", "UPGMA", bio, "phylogenetic tree", Kind::Tree, Shape::Matrix, "n^3", "n^2", upgma).about("Builds a family tree by repeatedly joining the two closest groups, averaging distances. | Size-weighted average linkage; an ultrametric tree. | O(n³) naive.").refs("Sokal & Michener, 1958").related("neighbour-joining,agglomerative-single-linkage"),
        e("neighbour-joining", "Neighbour joining", bio, "phylogenetic tree", Kind::Tree, Shape::Matrix, "n^3", "n^2", neighbour_joining).about("A family tree that does not assume equal rates of change. | Q-matrix criterion, branch lengths, new node distances. | Exact on additive distances (checked).").refs("Saitou & Nei, Mol. Biol. Evol. 4, 1987").related("upgma").eq(r"Q(i,j)=(r-2)d(i,j)-\sum_kd(i,k)-\sum_kd(j,k)"),
        e("de-bruijn-assembly", "De Bruijn graph assembly", bio, "sequence assembly", Kind::Graph, Shape::Text, "n", "n", de_bruijn).param("k", 4.0, 2.0, 64.0, "k-mer length").about("Rebuilds a genome from short overlapping pieces. | Nodes are (k−1)-mers, edges are k-mers; an Euler path spells the sequence. | Linear in the number of k-mers; repeats create ambiguity.").refs("Pevzner, Tang & Waterman, PNAS 98, 2001; Compeau, Pevzner & Tesler, 2011").related("hierholzer,kmer-counting"),
        e("hmm-viterbi", "Viterbi (hidden Markov model)", bio, "decoding", Kind::Matrix, Shape::Nums, "n s^2", "n s", viterbi_hmm).about("The most likely hidden story behind what we saw: when was the casino's die loaded? | Max-product DP with back-pointers on the fair/loaded HMM (rolls = numbers mod 6). | Θ(n s²).").refs("Viterbi, 1967; Durbin, Eddy, Krogh & Mitchison, Biological Sequence Analysis").related("forward-backward,viterbi-convolutional").eq(r"v_t(s)=\max_{s'}v_{t-1}(s')\,a_{s's}\,b_s(o_t)"),
        e("forward-backward", "Forward–backward", bio, "posterior decoding", Kind::Array, Shape::Nums, "n s^2", "n s", forward_backward).about("The probability of each hidden state at each time, given everything seen. | Scaled forward and backward passes. | Also gives the likelihood of the observations.").refs("Baum et al., 1970; Rabiner, Proc. IEEE 77, 1989").related("hmm-viterbi,em-gmm"),
        e("kmer-counting", "k-mer counting", bio, "k-mer spectrum", Kind::Table, Shape::Text, "n", "n", kmer_count).param("k", 3.0, 1.0, 64.0, "k").about("Counts every piece of length k in a sequence. | Ordered map of windows. | The basis of assembly and many alignment-free methods.").refs("Marçais & Kingsford, Bioinformatics 27, 2011 (Jellyfish)").related("de-bruijn-assembly"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{run, Input, Registry, Rng, Tracer};
    use modeldive_core::Json;

    fn j(r: &Registry, id: &str, i: &Input) -> Json {
        run(r.get(id).unwrap_or_else(|| panic!("{id}")), i, 0).out.unwrap_or_else(|e| panic!("{id}: {e}"))
    }
    fn f(r: &Registry, id: &str, i: &Input, k: &str) -> f64 {
        let o = j(r, id, i);
        o.get(k).and_then(|x| x.as_f64().or_else(|| x.as_bool().map(|b| b as u8 as f64))).unwrap_or_else(|| panic!("{id}.{k}: {}", o.to_compact()))
    }

    #[test]
    fn automata() {
        let r = Registry::load(None);
        let pats = ["(a|b)*abb", "a*b+", "(ab|ba)?c*", "a(b|c)*d", "(a|b)(a|b)(a|b)", "a.b", "((a|b)*c)+", "x"];
        let mut g = Rng(1);
        for p in pats {
            let n = super::thompson(p).unwrap();
            let alpha = super::alphabet_of(p, "abcdx");
            let (tr, acc) = super::subset(&n, &alpha, &mut Tracer::quiet());
            for _ in 0..200 {
                let len = g.below(8);
                let s: String = (0..len).map(|_| alpha[g.below(alpha.len())]).collect();
                let want = super::backtrack_match(p, &s);
                assert_eq!(super::nfa_match(&n, &s, &mut Tracer::quiet()), want, "{p} on {s}");
                assert_eq!(super::dfa_run(&tr, &acc, &alpha, &s), want, "DFA {p} on {s}");
            }
        }
        assert_eq!(f(&r, "dfa-minimisation", &Input::text("", "(a|b)*abb"), "minimal_states"), 4.0);
        let o = j(&r, "thompson-regex", &Input::text("babb", "(a|b)*abb"));
        assert_eq!(o.get("matches").and_then(Json::as_bool), Some(true));
        assert_eq!(f(&r, "shunting-yard", &Input::text("3 + 4 * 2 / (1 - 5) ^ 2 ^ 3", ""), "value"), 3.0001220703125);
        for e in ["1+2*3", "(1+2)*3", "2^3^2", "10/4-1", "-(2+3)*2"] {
            let a = f(&r, "recursive-descent", &Input::text(e, ""), "value");
            let want = match e {
                "1+2*3" => 7.0,
                "(1+2)*3" => 9.0,
                "2^3^2" => 512.0,
                "10/4-1" => 1.5,
                _ => -10.0,
            };
            assert_eq!(a, want, "{e}");
            if !e.starts_with('-') {
                assert_eq!(f(&r, "shunting-yard", &Input::text(e, ""), "value"), want);
            }
        }
        assert_eq!(f(&r, "balanced-brackets", &Input::text("{[()()]}", ""), "balanced"), 1.0);
        assert_eq!(f(&r, "balanced-brackets", &Input::text("([)]", ""), "balanced"), 0.0);
        assert_eq!(f(&r, "ll1-parser", &Input::text("id + id * ( id + id )", ""), "accepted"), 1.0);
        assert_eq!(f(&r, "ll1-parser", &Input::text("id + * id", ""), "accepted"), 0.0);
        for s in ["ab", "aabb", "aaabbb", "aab", "abab", "ba", "b"] {
            let o = j(&r, "cyk", &Input::text(s, ""));
            assert_eq!(o.get("accepted"), o.get("expected"), "{s}");
        }
        assert_eq!((f(&r, "turing-busy-beaver", &Input::default(), "ones"), f(&r, "turing-busy-beaver", &Input::default(), "steps")), (4.0, 6.0));
        assert_eq!(f(&r, "turing-busy-beaver", &Input::default().with("states", 3.0), "ones"), 6.0);
    }

    #[test]
    fn scheduling() {
        let r = Registry::load(None);
        let mut g = Rng(2);
        for _ in 0..20 {
            let v: Vec<f64> = (0..g.below(12) + 1).map(|_| g.below(50) as f64).collect();
            let i = Input::nums(&v);
            let (fc, sj, sr, rr) = (f(&r, "fcfs", &i, "average_wait"), f(&r, "sjf", &i, "average_wait"), f(&r, "srtf", &i, "average_wait"), f(&r, "round-robin", &i, "average_wait"));
            assert!(sj <= fc + 1e-9 && sr <= sj + 1e-9, "{fc} {sj} {sr}");
            let total: f64 = v.iter().map(|x| (*x as u64 % 10 + 1) as f64).sum();
            for id in ["fcfs", "sjf", "srtf", "round-robin", "priority-scheduling"] {
                assert!((f(&r, id, &i, "makespan") - total).abs() < 1e-9, "{id}");
            }
            assert!(rr >= sr - 1e-9);
            let staggered = i.clone().with("arrival_gap", 3.0);
            assert!(f(&r, "srtf", &staggered, "average_wait") <= f(&r, "sjf", &staggered, "average_wait") + 1e-9);
            // Paging: OPT ≤ LRU, FIFO, clock; LRU = the LRU cache's misses.
            let pages = Input::nums(&(0..60).map(|_| g.below(8) as f64).collect::<Vec<_>>());
            let opt = f(&r, "page-replacement-opt", &pages, "faults");
            for id in ["page-replacement-fifo", "page-replacement-lru", "page-replacement-clock"] {
                assert!(opt <= f(&r, id, &pages, "faults"), "{id}");
            }
            assert_eq!(f(&r, "page-replacement-lru", &pages, "faults"), f(&r, "lru-cache", &pages.clone().with("capacity", 3.0), "misses"));
            // Johnson's rule is optimal: compare with every permutation (≤ 6 jobs).
            let jobs = Input::nums(&(0..2 * (g.below(5) + 1)).map(|_| g.below(30) as f64).collect::<Vec<_>>());
            let js: Vec<(f64, f64)> = jobs.nums.chunks(2).map(|c| ((c[0] as u64 % 9 + 1) as f64, (c[1] as u64 % 9 + 1) as f64)).collect();
            let mut best = f64::INFINITY;
            let mut p: Vec<usize> = (0..js.len()).collect();
            fn perms(k: usize, p: &mut Vec<usize>, js: &[(f64, f64)], best: &mut f64) {
                if k == p.len() {
                    let (mut a, mut b) = (0.0f64, 0.0f64);
                    for &x in p.iter() {
                        a += js[x].0;
                        b = b.max(a) + js[x].1;
                    }
                    *best = best.min(b);
                    return;
                }
                for q in k..p.len() {
                    p.swap(k, q);
                    perms(k + 1, p, js, best);
                    p.swap(k, q);
                }
            }
            perms(0, &mut p, &js, &mut best);
            assert_eq!(f(&r, "johnson-two-machine", &jobs, "makespan"), best);
            let l = j(&r, "lpt-scheduling", &i);
            let (ms, lb) = (l.get("makespan").and_then(Json::as_f64).unwrap(), l.get("lower_bound").and_then(Json::as_f64).unwrap());
            assert!(ms >= lb - 1e-9 && ms <= lb * (4.0 / 3.0) + 1e-9 || ms <= lb * 2.0);
        }
        assert_eq!(f(&r, "page-replacement-fifo", &Input::default(), "faults"), 15.0);
        assert_eq!(f(&r, "page-replacement-lru", &Input::default(), "faults"), 12.0);
        assert_eq!(f(&r, "page-replacement-opt", &Input::default(), "faults"), 9.0);
        let b = j(&r, "bankers-algorithm", &Input::default());
        assert_eq!(b.get("safe").and_then(Json::as_bool), Some(true));
        assert_eq!(b.get("sequence").unwrap().to_compact(), "[1,3,0,2,4]");
        // EDF misses nothing when utilisation ≤ 1; RM misses nothing under the Liu–Layland bound.
        let e = j(&r, "edf", &Input::default());
        assert_eq!(e.get("missed").and_then(Json::as_i64), Some(0));
        assert!(e.get("utilisation").and_then(Json::as_f64).unwrap() <= 1.0);
    }

    #[test]
    fn distributed_and_simulation() {
        let r = Registry::load(None);
        for seed in 0..10u64 {
            let i = Input { seed, ..Default::default() };
            assert_eq!(f(&r, "lamport-clocks", &i, "send_before_receive"), 1.0);
            assert_eq!(f(&r, "vector-clocks", &i, "causality_respected"), 1.0);
            assert_eq!(f(&r, "paxos", &i, "agreement"), 1.0);
            assert_eq!(f(&r, "raft-election", &i, "at_most_one_leader_per_term"), 1.0);
            assert_eq!(f(&r, "two-phase-commit", &i, "consistent"), 1.0);
            assert_eq!(f(&r, "bully-election", &i, "leader"), 4.0);
            let c = j(&r, "chang-roberts", &i);
            assert_eq!(c.get("leader"), c.get("max_id"));
            let gc = j(&r, "g-counter", &i);
            assert_eq!(gc.get("value"), gc.get("increments"));
            let g = f(&r, "gossip", &i, "rounds");
            assert!(g <= 3.0 * f(&r, "gossip", &i, "log2_n_plus_ln_n"));
        }
        let ch = j(&r, "consistent-hashing", &Input::default());
        let (m, ideal, mm) = (ch.get("moved_fraction").and_then(Json::as_f64).unwrap(), ch.get("ideal").and_then(Json::as_f64).unwrap(), ch.get("moved_fraction_mod_hashing").and_then(Json::as_f64).unwrap());
        assert!((m - ideal).abs() < 0.08 && mm > 0.6, "{m} {ideal} {mm}");
        assert_eq!(f(&r, "merkle-tree", &Input::text("the quick brown fox jumps over the lazy dog", ""), "found_changed_block"), 1.0);
        assert_eq!(f(&r, "game-of-life", &Input::default(), "glider_moved"), 1.0);
        assert_eq!(f(&r, "game-of-life", &Input::default(), "alive"), 5.0);
        let ca = j(&r, "elementary-ca", &Input::default());
        assert!(ca.get("centre_column").and_then(Json::as_str).unwrap().starts_with("1101110011000101"));
        assert_eq!(f(&r, "maze-dfs", &Input::default(), "perfect"), 1.0);
        assert_eq!(f(&r, "maze-prim", &Input::default(), "perfect"), 1.0);
        assert_eq!(f(&r, "abelian-sandpile", &Input::default(), "conserved"), 1.0);
        assert_eq!(f(&r, "abelian-sandpile", &Input::default(), "stable"), 1.0);
        let msd = f(&r, "random-walk", &Input::default(), "mean_square_displacement");
        assert!((msd / 1000.0 - 1.0).abs() < 0.2, "{msd}");
        assert!(f(&r, "n-body-leapfrog", &Input::default(), "relative_energy_drift") < 1e-3);
        let s = j(&r, "sir-model", &Input::default());
        assert!((s.get("total").and_then(Json::as_f64).unwrap() - 1.0).abs() < 1e-9);
        assert!(f(&r, "lotka-volterra", &Input::default(), "invariant_drift") < 1e-6);
        assert!((f(&r, "monte-carlo-pi", &Input::default(), "pi") - std::f64::consts::PI).abs() < 0.03);
        assert_eq!(f(&r, "lorenz-attractor", &Input::default(), "bounded"), 1.0);
        // Flood fill = BFS reach (Lee) set size.
        let mut i = Input::default().with("walls", 0.3);
        i.seed = 4;
        let ff = f(&r, "flood-fill", &i, "filled");
        let (w, h, g) = super::super::graph::grid_of(&i);
        let mut seen = vec![false; w * h];
        let mut st = vec![0];
        seen[0] = true;
        let mut cnt = 1;
        while let Some(u) = st.pop() {
            let (x, y) = (u % w, u / w);
            for (ok, v) in [(x > 0, u.wrapping_sub(1)), (x + 1 < w, u + 1), (y > 0, u.wrapping_sub(w)), (y + 1 < h, u + w)] {
                if ok && g[v] == 0.0 && !seen[v] {
                    seen[v] = true;
                    cnt += 1;
                    st.push(v);
                }
            }
        }
        assert_eq!(ff, cnt as f64);
        assert!(f(&r, "diffusion-limited-aggregation", &Input::default(), "stuck") > 10.0);
        let _ = f(&r, "langtons-ant", &Input::default(), "black");
    }

    #[test]
    fn bioinformatics() {
        let r = Registry::load(None);
        assert!(f(&r, "neighbour-joining", &Input::default(), "max_tree_distance_error") < 1e-9);
        assert_eq!(f(&r, "upgma", &Input::default(), "monotone"), 1.0);
        let a = j(&r, "de-bruijn-assembly", &Input::default());
        assert_eq!(a.get("same_kmers").and_then(Json::as_bool), Some(true));
        // Viterbi vs brute force over all 2ⁿ state paths; forward likelihood vs brute sum.
        let (pi, tr, em) = super::casino();
        let obs = [0usize, 5, 5, 5, 2, 5, 5, 1];
        let n = obs.len();
        let (mut best, mut total) = (f64::NEG_INFINITY, 0.0);
        let mut best_path = 0u32;
        for m in 0..(1u32 << n) {
            let s = |k: usize| (m >> k & 1) as usize;
            let mut p = pi[s(0)] * em[s(0)][obs[0]];
            for k in 1..n {
                p *= tr[s(k - 1)][s(k)] * em[s(k)][obs[k]];
            }
            total += p;
            if p.ln() > best {
                best = p.ln();
                best_path = m;
            }
        }
        let v = j(&r, "hmm-viterbi", &Input::default());
        assert!((v.get("log_probability").and_then(Json::as_f64).unwrap() - best).abs() < 1e-9);
        let path: Vec<u32> = v.get("path").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect();
        assert_eq!(path.iter().enumerate().fold(0u32, |a, (k, &s)| a | s << k), best_path);
        assert!((f(&r, "forward-backward", &Input::default(), "log_likelihood") - total.ln()).abs() < 1e-9);
        let k = j(&r, "kmer-counting", &Input::text("ACGTACGTAC", ""));
        assert_eq!((k.get("distinct").and_then(Json::as_i64), k.get("total").and_then(Json::as_i64)), (Some(4), Some(8)));
    }
}
