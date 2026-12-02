//! Text-generation metrics, written to give the numbers of the reference tools:
//! - corpus BLEU as sacreBLEU 2 computes it (13a tokenisation, 4-grams, exponential smoothing,
//!   one reference; signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.x`);
//! - corpus chrF (sacreBLEU's `CHRF()`: character 6-grams without whitespace, β = 2);
//! - ROUGE-1, ROUGE-2, ROUGE-L and ROUGE-Lsum F-measures as Google's `rouge-score` gives them
//!   without stemming (lower-case alphanumeric tokens; Lsum = summary-level union LCS over
//!   newline-separated sentences), averaged over the examples.

use std::collections::HashMap;

pub const BLEU_SIGNATURE: &str = "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.x";
pub const CHRF_SIGNATURE: &str = "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.x";

/// sacreBLEU's 13a tokeniser (mteval-v13a).
pub fn tokenize_13a(line: &str) -> String {
    let mut s = line.replace("<skipped>", "").replace("-\n", "").replace('\n', " ");
    if s.contains('&') {
        s = s.replace("&quot;", "\"").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">");
    }
    let punct = |c: char| matches!(c, '{'..='~' | '['..='`' | ' '..='&' | '('..='+' | ':'..='@' | '/');
    // sacreBLEU pads the line with a space on each side before its regular expressions.
    let s = format!(" {s} ");
    let mut a = String::with_capacity(s.len() * 2);
    for c in s.chars() {
        if punct(c) {
            a.push(' ');
            a.push(c);
            a.push(' ');
        } else {
            a.push(c);
        }
    }
    // re.sub passes, left to right without overlap.
    let pass = |text: &str, rule: &dyn Fn(char, char) -> Option<String>| -> String {
        let c: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len() + 8);
        let mut i = 0;
        while i < c.len() {
            if i + 1 < c.len() {
                if let Some(r) = rule(c[i], c[i + 1]) {
                    out.push_str(&r);
                    i += 2;
                    continue;
                }
            }
            out.push(c[i]);
            i += 1;
        }
        out
    };
    let digit = |c: char| c.is_ascii_digit();
    let b = pass(&a, &|x, y| (!digit(x) && (y == '.' || y == ',')).then(|| format!("{x} {y} ")));
    let c = pass(&b, &|x, y| ((x == '.' || x == ',') && !digit(y)).then(|| format!(" {x} {y}")));
    let d = pass(&c, &|x, y| (digit(x) && y == '-').then(|| format!("{x} - ")));
    d.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn ngrams<T: std::hash::Hash + Eq + Clone>(v: &[T], n: usize) -> HashMap<Vec<T>, usize> {
    let mut m = HashMap::new();
    if v.len() >= n {
        for w in v.windows(n) {
            *m.entry(w.to_vec()).or_insert(0) += 1;
        }
    }
    m
}

fn overlap<T: std::hash::Hash + Eq>(a: &HashMap<T, usize>, b: &HashMap<T, usize>) -> usize {
    a.iter().map(|(k, &c)| c.min(b.get(k).copied().unwrap_or(0))).sum()
}

/// A BLEU result with its parts.
#[derive(Debug, Clone, Default)]
pub struct Bleu {
    pub score: f64,
    pub precisions: [f64; 4],
    pub bp: f64,
    pub sys_len: usize,
    pub ref_len: usize,
}

/// Corpus BLEU (sacreBLEU defaults) of hypotheses against one reference each.
pub fn bleu(hyps: &[String], refs: &[String]) -> Bleu {
    let (mut correct, mut total) = ([0usize; 4], [0usize; 4]);
    let (mut sys_len, mut ref_len) = (0, 0);
    for (h, r) in hyps.iter().zip(refs) {
        let ht: Vec<String> = tokenize_13a(h).split(' ').filter(|t| !t.is_empty()).map(str::to_string).collect();
        let rt: Vec<String> = tokenize_13a(r).split(' ').filter(|t| !t.is_empty()).map(str::to_string).collect();
        sys_len += ht.len();
        ref_len += rt.len();
        for n in 1..=4 {
            let (hn, rn) = (ngrams(&ht, n), ngrams(&rt, n));
            correct[n - 1] += overlap(&hn, &rn);
            total[n - 1] += ht.len().saturating_sub(n - 1);
        }
    }
    let mut precisions = [0f64; 4];
    let mut smooth = 1f64;
    for n in 0..4 {
        if total[n] == 0 {
            break;
        }
        if correct[n] == 0 {
            smooth *= 2.0;
            precisions[n] = 100.0 / (smooth * total[n] as f64);
        } else {
            precisions[n] = 100.0 * correct[n] as f64 / total[n] as f64;
        }
    }
    let bp = if sys_len < ref_len { if sys_len > 0 { (1.0 - ref_len as f64 / sys_len as f64).exp() } else { 0.0 } } else { 1.0 };
    let log = |p: f64| if p == 0.0 { -9_999_999_999.0 } else { p.ln() };
    let score = bp * (precisions.iter().map(|&p| log(p)).sum::<f64>() / 4.0).exp();
    Bleu { score, precisions, bp, sys_len, ref_len }
}

/// Corpus chrF (sacreBLEU `CHRF()`).
pub fn chrf(hyps: &[String], refs: &[String]) -> f64 {
    const ORDER: usize = 6;
    let mut stats = [[0usize; 3]; ORDER];
    for (h, r) in hyps.iter().zip(refs) {
        let hc: Vec<char> = h.split_whitespace().collect::<String>().chars().collect();
        let rc: Vec<char> = r.split_whitespace().collect::<String>().chars().collect();
        for n in 1..=ORDER {
            let (hn, rn) = (ngrams(&hc, n), ngrams(&rc, n));
            stats[n - 1][0] += hn.values().sum::<usize>();
            stats[n - 1][1] += rn.values().sum::<usize>();
            stats[n - 1][2] += overlap(&hn, &rn);
        }
    }
    let factor = 4.0f64;
    let (mut p, mut r, mut eff) = (0f64, 0f64, 0usize);
    for [nh, nr, nm] in stats {
        if nh > 0 && nr > 0 {
            p += nm as f64 / nh as f64;
            r += nm as f64 / nr as f64;
            eff += 1;
        }
    }
    if eff == 0 {
        return 0.0;
    }
    let (p, r) = (p / eff as f64, r / eff as f64);
    if p + r == 0.0 {
        0.0
    } else {
        100.0 * (1.0 + factor) * p * r / (factor * p + r)
    }
}

/// rouge-score's default tokeniser without a stemmer.
pub fn rouge_tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let cleaned: String = lower.chars().map(|c| if c.is_ascii_lowercase() || c.is_ascii_digit() { c } else { ' ' }).collect();
    cleaned.split_whitespace().map(str::to_string).collect()
}

fn f1(hits: usize, n_ref: usize, n_hyp: usize) -> f64 {
    if n_ref == 0 || n_hyp == 0 {
        return 0.0;
    }
    let (p, r) = (hits as f64 / n_hyp as f64, hits as f64 / n_ref as f64);
    if p + r > 0.0 {
        2.0 * p * r / (p + r)
    } else {
        0.0
    }
}

fn lcs_table(a: &[String], b: &[String]) -> Vec<Vec<usize>> {
    let mut t = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            t[i][j] = if a[i - 1] == b[j - 1] { t[i - 1][j - 1] + 1 } else { t[i - 1][j].max(t[i][j - 1]) };
        }
    }
    t
}

/// Indices into `r` of one LCS with `c` (rouge-score's `_backtrack_norec`).
fn lcs_indices(r: &[String], c: &[String]) -> Vec<usize> {
    let t = lcs_table(r, c);
    let (mut i, mut j) = (r.len(), c.len());
    let mut out = Vec::new();
    while i > 0 && j > 0 {
        if r[i - 1] == c[j - 1] {
            out.push(i - 1);
            i -= 1;
            j -= 1;
        } else if t[i][j - 1] > t[i - 1][j] {
            j -= 1;
        } else {
            i -= 1;
        }
    }
    out.reverse();
    out
}

fn lsum(reference: &str, hypothesis: &str) -> f64 {
    let sents = |t: &str| -> Vec<Vec<String>> { t.split('\n').filter(|s| !s.is_empty()).map(rouge_tokens).collect() };
    let (rs, cs) = (sents(reference), sents(hypothesis));
    let m: usize = rs.iter().map(Vec::len).sum();
    let n: usize = cs.iter().map(Vec::len).sum();
    if rs.is_empty() || cs.is_empty() || m == 0 || n == 0 {
        return 0.0;
    }
    let mut cr: HashMap<&str, usize> = HashMap::new();
    let mut cc: HashMap<&str, usize> = HashMap::new();
    rs.iter().flatten().for_each(|t| *cr.entry(t).or_insert(0) += 1);
    cs.iter().flatten().for_each(|t| *cc.entry(t).or_insert(0) += 1);
    let mut hits = 0;
    for r in &rs {
        let mut union: Vec<usize> = cs.iter().flat_map(|c| lcs_indices(r, c)).collect();
        union.sort_unstable();
        union.dedup();
        for i in union {
            let t = r[i].as_str();
            if cc.get(t).is_some_and(|&v| v > 0) && cr.get(t).is_some_and(|&v| v > 0) {
                hits += 1;
                *cc.entry(t).or_insert(0) -= 1;
                *cr.entry(t).or_insert(0) -= 1;
            }
        }
    }
    f1(hits, m, n)
}

/// Mean ROUGE F-measures (×100): rouge1, rouge2, rougeL, rougeLsum.
#[derive(Debug, Clone, Copy, Default)]
pub struct Rouge {
    pub r1: f64,
    pub r2: f64,
    pub l: f64,
    pub lsum: f64,
}

/// One example's ROUGE scores (F, 0–1).
pub fn rouge_one(reference: &str, hypothesis: &str) -> Rouge {
    let (r, h) = (rouge_tokens(reference), rouge_tokens(hypothesis));
    let n = |k: usize| {
        let (a, b) = (ngrams(&r, k), ngrams(&h, k));
        f1(overlap(&a, &b), a.values().sum(), b.values().sum())
    };
    let l = if r.is_empty() || h.is_empty() { 0.0 } else { f1(lcs_table(&r, &h)[r.len()][h.len()], r.len(), h.len()) };
    Rouge { r1: n(1), r2: n(2), l, lsum: lsum(reference, hypothesis) }
}

/// Mean ROUGE over examples, ×100.
pub fn rouge(hyps: &[String], refs: &[String]) -> Rouge {
    let k = hyps.len().min(refs.len()).max(1) as f64;
    let mut out = Rouge::default();
    for (h, r) in hyps.iter().zip(refs) {
        let s = rouge_one(r, h);
        out.r1 += s.r1;
        out.r2 += s.r2;
        out.l += s.l;
        out.lsum += s.lsum;
    }
    Rouge { r1: 100.0 * out.r1 / k, r2: 100.0 * out.r2 / k, l: 100.0 * out.l / k, lsum: 100.0 * out.lsum / k }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_13a_splits_punctuation_but_not_numbers() {
        assert_eq!(tokenize_13a("Hello, world! It costs $3.50 (approx.) e-mail 1-2"), "Hello , world ! It costs $ 3.50 ( approx . ) e-mail 1 - 2");
    }

    #[test]
    fn identical_text_scores_full_marks() {
        let h = vec!["the cat sat on the mat".to_string()];
        assert!((bleu(&h, &h).score - 100.0).abs() < 1e-9);
        assert!((chrf(&h, &h) - 100.0).abs() < 1e-9);
        let r = rouge(&h, &h);
        assert!((r.r1 - 100.0).abs() < 1e-9 && (r.lsum - 100.0).abs() < 1e-9);
    }
}
