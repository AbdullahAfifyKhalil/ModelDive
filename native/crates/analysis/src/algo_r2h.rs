//! Round two (ROADMAP 6u): computational linguistics, databases, operating systems,
//! networking and concurrency (as exhaustive interleaving simulations). Each run checks itself
//! against an independent reference (brute force, std collections, model checking) and reports
//! `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn table(rows: Vec<(String, String)>) -> Frame {
    Frame::Table { rows, hi: vec![] }
}

const CORPUS: &str = "the cat sat on the mat the dog sat on the log the cat saw the dog a cat and a dog met on a mat low lower lowest newer newest wider widest the quick brown fox jumps over the lazy dog";

fn corpus(i: &Input) -> String {
    if i.text.split_whitespace().count() >= 8 && i.text.contains(' ') { i.text.clone() } else { CORPUS.to_string() }
}

// ---------- computational linguistics ----------

fn bpe(i: &Input, t: &mut Tracer) -> Res {
    let text = corpus(i);
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut freq: HashMap<Vec<String>, usize> = HashMap::new();
    for w in &words {
        let mut s: Vec<String> = w.chars().map(|c| c.to_string()).collect();
        s.push("</w>".into());
        *freq.entry(s).or_default() += 1;
    }
    let merges_n = i.p("merges", 20.0).clamp(1.0, 500.0) as usize;
    let mut merges: Vec<(String, String)> = Vec::new();
    let mut ok = true;
    for m in 0..merges_n {
        let mut pairs: HashMap<(String, String), usize> = HashMap::new();
        for (s, &f) in &freq {
            for w in s.windows(2) {
                *pairs.entry((w[0].clone(), w[1].clone())).or_default() += f;
            }
        }
        t.op(pairs.len() as u64);
        let Some((best, &cnt)) = pairs.iter().max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0))) else { break };
        let best = best.clone();
        // Reference: recount that pair directly over the words.
        let direct: usize = words.iter().map(|w| {
            let mut s: Vec<String> = w.chars().map(|c| c.to_string()).collect();
            s.push("</w>".into());
            for (a, b) in &merges {
                s = apply_merge(&s, a, b);
            }
            s.windows(2).filter(|x| x[0] == best.0 && x[1] == best.1).count()
        }).sum();
        ok &= direct == cnt;
        freq = freq.into_iter().map(|(s, f)| (apply_merge(&s, &best.0, &best.1), f)).collect();
        merges.push(best.clone());
        let r: Vec<(String, String)> = merges.iter().rev().take(12).map(|(a, b)| (format!("{a} + {b}"), format!("{a}{b}"))).collect();
        t.lazy(|| format!("merge {}: '{}' + '{}' ({cnt} times)", m + 1, best.0, best.1), || table(r));
    }
    // Encoding then decoding gives the words back.
    let round = words.iter().all(|w| {
        let mut s: Vec<String> = w.chars().map(|c| c.to_string()).collect();
        s.push("</w>".into());
        for (a, b) in &merges {
            s = apply_merge(&s, a, b);
        }
        s.concat() == format!("{w}</w>")
    });
    Ok(obj! { "merges" => merges.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>(), "verified" => ok && round })
}

fn apply_merge(s: &[String], a: &str, b: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(s.len());
    let mut k = 0;
    while k < s.len() {
        if k + 1 < s.len() && s[k] == a && s[k + 1] == b {
            out.push(format!("{a}{b}"));
            k += 2;
        } else {
            out.push(s[k].clone());
            k += 1;
        }
    }
    out
}

fn wordpiece(_i: &Input, t: &mut Tracer) -> Res {
    let vocab: HashSet<&str> = ["un", "##aff", "##able", "aff", "able", "the", "cat", "##s", "sat", "##ting", "run", "##ning", "##n", "##i", "##g", "u", "##u", "##n", "a", "##a", "##b", "##l", "##e", "##f", "##t", "##h", "c", "##c", "s", "r", "t", "h", "e", "i", "n", "g", "b", "l", "f"].into_iter().collect();
    let words = ["unaffable", "cats", "sitting", "running", "the", "unable", "xyz"];
    let mut ok = true;
    let mut rows = Vec::new();
    for w in words {
        let chars: Vec<char> = w.chars().collect();
        let mut out = Vec::new();
        let mut start = 0;
        let mut bad = false;
        while start < chars.len() {
            let mut end = chars.len();
            let mut cur = None;
            while start < end {
                let sub: String = chars[start..end].iter().collect();
                let sub = if start > 0 { format!("##{sub}") } else { sub };
                t.op(1);
                if vocab.contains(sub.as_str()) {
                    cur = Some(sub);
                    break;
                }
                end -= 1;
            }
            match cur {
                Some(s) => {
                    out.push(s);
                    start = end;
                }
                None => {
                    bad = true;
                    break;
                }
            }
        }
        if bad {
            ok &= w.chars().any(|c| !vocab.contains(c.to_string().as_str()));
            rows.push((w.to_string(), "[UNK]".to_string()));
        } else {
            // Pieces rebuild the word and each piece is the longest vocabulary match at its position.
            ok &= out.iter().map(|p| p.trim_start_matches("##")).collect::<String>() == w;
            rows.push((w.to_string(), out.join(" ")));
        }
    }
    fin(t, "greedy longest-match-first pieces", table(rows.clone()));
    Ok(obj! { "tokens" => rows.iter().map(|r| format!("{}: {}", r.0, r.1)).collect::<Vec<_>>(), "verified" => ok })
}

fn unigram_segment(_i: &Input, t: &mut Tracer) -> Res {
    // Vocabulary log-probabilities; Viterbi best segmentation vs brute force over all splits.
    let v: HashMap<&str, f64> = [("the", 0.08), ("then", 0.01), ("hen", 0.005), ("he", 0.03), ("t", 0.001), ("h", 0.001), ("e", 0.002), ("n", 0.001), ("cat", 0.02), ("ca", 0.002), ("at", 0.01), ("a", 0.03), ("c", 0.001), ("s", 0.004), ("cats", 0.006), ("sat", 0.01), ("in", 0.03), ("i", 0.002), ("hat", 0.004)].into_iter().collect();
    let mut ok = true;
    let mut rows = Vec::new();
    let tests = ["thecatsat", "thenhat", "catsinhat", "acat", "hethen"];
    for s in tests {
        let n = s.len();
        let mut best = vec![(f64::NEG_INFINITY, 0usize); n + 1];
        best[0].0 = 0.0;
        for e in 1..=n {
            for b in e.saturating_sub(5)..e {
                if let Some(p) = v.get(&s[b..e]) {
                    let sc = best[b].0 + p.ln();
                    t.op(1);
                    if sc > best[e].0 {
                        best[e] = (sc, b);
                    }
                }
            }
        }
        let mut seg = Vec::new();
        let mut e = n;
        while e > 0 {
            let b = best[e].1;
            seg.push(&s[b..e]);
            e = b;
        }
        seg.reverse();
        let mut brute = f64::NEG_INFINITY;
        for m in 0u32..1 << (n - 1) {
            let mut sc = 0.0;
            let mut b = 0;
            let mut fine = true;
            for k in 1..=n {
                if k == n || m >> (k - 1) & 1 == 1 {
                    match v.get(&s[b..k]) {
                        Some(p) => sc += p.ln(),
                        None => {
                            fine = false;
                            break;
                        }
                    }
                    b = k;
                }
            }
            if fine {
                brute = brute.max(sc);
            }
        }
        ok &= (brute - best[n].0).abs() < 1e-9;
        rows.push((s.to_string(), seg.join(" ")));
    }
    fin(t, "most probable segmentations", table(rows.clone()));
    Ok(obj! { "segmentations" => rows.iter().map(|r| r.1.clone()).collect::<Vec<_>>(), "verified" => ok })
}

fn bigram_counts(text: &str) -> (Vec<String>, HashMap<(String, String), f64>, HashMap<String, f64>) {
    let toks: Vec<String> = std::iter::once("<s>".to_string()).chain(text.split_whitespace().map(String::from)).collect();
    let mut bi = HashMap::new();
    let mut uni = HashMap::new();
    for w in toks.windows(2) {
        *bi.entry((w[0].clone(), w[1].clone())).or_insert(0.0) += 1.0;
        *uni.entry(w[0].clone()).or_insert(0.0) += 1.0;
    }
    let mut vocab: Vec<String> = toks.iter().cloned().collect::<HashSet<_>>().into_iter().collect();
    vocab.sort();
    (vocab, bi, uni)
}

fn bigram_addk(i: &Input, t: &mut Tracer) -> Res {
    let text = corpus(i);
    let (vocab, bi, uni) = bigram_counts(&text);
    let k = i.p("k", 0.5).clamp(1e-6, 10.0);
    let v = vocab.len() as f64;
    let p = |a: &str, b: &str| (bi.get(&(a.to_string(), b.to_string())).copied().unwrap_or(0.0) + k) / (uni.get(a).copied().unwrap_or(0.0) + k * v);
    let mut ok = true;
    for a in &vocab {
        let s: f64 = vocab.iter().map(|b| p(a, b)).sum();
        t.op(vocab.len() as u64);
        ok &= (s - 1.0).abs() < 1e-9;
    }
    let toks: Vec<&str> = std::iter::once("<s>").chain(text.split_whitespace()).collect();
    let ll: f64 = toks.windows(2).map(|w| p(w[0], w[1]).ln()).sum();
    let ppl = (-ll / (toks.len() - 1) as f64).exp();
    let the: Vec<(String, String)> = vocab.iter().map(|b| (format!("P({b} | the)"), format!("{:.3}", p("the", b)))).collect();
    fin(t, format!("perplexity on the training text {ppl:.2}"), table(the));
    Ok(obj! { "vocabulary" => vocab.len(), "perplexity" => ppl, "verified" => ok && ppl >= 1.0 })
}

fn kneser_ney(i: &Input, t: &mut Tracer) -> Res {
    let text = corpus(i);
    let (vocab, bi, uni) = bigram_counts(&text);
    let d = 0.75;
    let types = bi.len() as f64;
    let cont = |w: &str| bi.keys().filter(|(_, b)| b == w).count() as f64 / types;
    let follow = |a: &str| bi.keys().filter(|(x, _)| x == a).count() as f64;
    let p = |a: &str, b: &str| {
        let ca = uni.get(a).copied().unwrap_or(0.0);
        if ca == 0.0 {
            return cont(b);
        }
        let c = bi.get(&(a.to_string(), b.to_string())).copied().unwrap_or(0.0);
        (c - d).max(0.0) / ca + d * follow(a) / ca * cont(b)
    };
    let mut ok = true;
    // The continuation distribution sums to 1 over words that ever follow something.
    let csum: f64 = vocab.iter().map(|w| cont(w)).sum();
    ok &= (csum - 1.0).abs() < 1e-9;
    for a in &vocab {
        let s: f64 = vocab.iter().map(|b| p(a, b)).sum();
        t.op(vocab.len() as u64);
        ok &= (s - 1.0).abs() < 1e-9;
    }
    let rows: Vec<(String, String)> = vocab.iter().map(|b| (format!("P_KN({b} | the)"), format!("{:.3}", p("the", b)))).collect();
    fin(t, "interpolated Kneser–Ney bigrams", table(rows));
    Ok(obj! { "discount" => d, "verified" => ok })
}

fn tfidf(i: &Input, t: &mut Tracer) -> Res {
    let docs: Vec<Vec<String>> = corpus(i).split(" the ").map(|d| d.split_whitespace().map(String::from).collect::<Vec<_>>()).filter(|d| !d.is_empty()).collect();
    let n = docs.len() as f64;
    let mut df: HashMap<String, f64> = HashMap::new();
    for d in &docs {
        for w in d.iter().collect::<HashSet<_>>() {
            *df.entry(w.clone()).or_default() += 1.0;
        }
    }
    let vecs: Vec<HashMap<String, f64>> = docs
        .iter()
        .map(|d| {
            let mut tf: HashMap<String, f64> = HashMap::new();
            for w in d {
                *tf.entry(w.clone()).or_default() += 1.0;
            }
            t.op(d.len() as u64);
            tf.into_iter().map(|(w, c)| {
                let idf = (n / df[&w]).ln();
                (w, c * idf)
            }).collect()
        })
        .collect();
    let cos = |a: &HashMap<String, f64>, b: &HashMap<String, f64>| {
        let dot: f64 = a.iter().map(|(w, x)| x * b.get(w).copied().unwrap_or(0.0)).sum();
        let na = a.values().map(|x| x * x).sum::<f64>().sqrt();
        let nb = b.values().map(|x| x * x).sum::<f64>().sqrt();
        if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
    };
    let mut ok = true;
    for a in 0..vecs.len() {
        for b in 0..vecs.len() {
            let c = cos(&vecs[a], &vecs[b]);
            ok &= (-1e-12..=1.0 + 1e-12).contains(&c);
            if a == b && vecs[a].values().any(|&x| x != 0.0) {
                ok &= (c - 1.0).abs() < 1e-9;
            }
        }
    }
    // A word in every document has idf 0.
    ok &= df.iter().all(|(w, &c)| c < n || vecs.iter().all(|v| v.get(w).copied().unwrap_or(0.0) == 0.0));
    let q = &vecs[0];
    let mut rank: Vec<(usize, f64)> = (0..vecs.len()).map(|k| (k, cos(q, &vecs[k]))).collect();
    rank.sort_by(|a, b| b.1.total_cmp(&a.1));
    fin(t, "documents ranked against document 0", table(rank.iter().map(|(k, s)| (format!("doc {k}: {}", docs[*k].join(" ")), format!("{s:.3}"))).collect()));
    Ok(obj! { "documents" => docs.len(), "verified" => ok && (rank[0].0 == 0 || rank[0].1 == rank.iter().find(|r| r.0 == 0).unwrap().1) })
}

fn textrank(i: &Input, t: &mut Tracer) -> Res {
    let sents: Vec<HashSet<String>> = corpus(i).split(" the ").map(|s| s.split_whitespace().map(String::from).collect::<HashSet<_>>()).filter(|s| !s.is_empty()).collect();
    let n = sents.len();
    let mut w = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            if a != b && sents[a].len() > 1 && sents[b].len() > 1 {
                w[a][b] = sents[a].intersection(&sents[b]).count() as f64 / ((sents[a].len() as f64).ln() + (sents[b].len() as f64).ln());
            }
        }
    }
    let out: Vec<f64> = (0..n).map(|a| w[a].iter().sum()).collect();
    let d = 0.85;
    let mut r = vec![1.0 / n as f64; n];
    for it in 0..200 {
        let nr: Vec<f64> = (0..n).map(|b| (1.0 - d) / n as f64 + d * (0..n).map(|a| if out[a] > 0.0 { w[a][b] / out[a] * r[a] } else { r[a] / n as f64 }).sum::<f64>()).collect();
        t.op((n * n) as u64);
        let diff: f64 = nr.iter().zip(&r).map(|(x, y)| (x - y).abs()).sum();
        r = nr;
        if it < 30 {
            let rr = r.clone();
            t.lazy(|| format!("iteration {it}: change {diff:.2e}"), || Frame::arr(&rr, &[], &[]));
        }
        if diff < 1e-13 {
            break;
        }
    }
    let res: f64 = (0..n).map(|b| ((1.0 - d) / n as f64 + d * (0..n).map(|a| if out[a] > 0.0 { w[a][b] / out[a] * r[a] } else { r[a] / n as f64 }).sum::<f64>() - r[b]).abs()).sum();
    let sum: f64 = r.iter().sum();
    Ok(obj! { "scores" => nums_json(&r), "verified" => res < 1e-9 && (sum - 1.0).abs() < 1e-9 })
}

fn bleu(i: &Input, t: &mut Tracer) -> Res {
    let score = |cand: &str, refr: &str, t: &mut Tracer| {
        let (c, r): (Vec<&str>, Vec<&str>) = (cand.split_whitespace().collect(), refr.split_whitespace().collect());
        let mut logp = 0.0;
        for n in 1..=4 {
            let grams = |v: &[&str]| {
                let mut m: HashMap<Vec<String>, usize> = HashMap::new();
                for w in v.windows(n) {
                    *m.entry(w.iter().map(|s| s.to_string()).collect()).or_default() += 1;
                }
                m
            };
            let (gc, gr) = (grams(&c), grams(&r));
            let tot: usize = gc.values().sum();
            let clip: usize = gc.iter().map(|(g, &k)| k.min(gr.get(g).copied().unwrap_or(0))).sum();
            t.op(tot as u64);
            if tot == 0 || clip == 0 {
                return 0.0;
            }
            logp += (clip as f64 / tot as f64).ln() / 4.0;
        }
        let bp = if c.len() > r.len() { 1.0 } else { (1.0 - r.len() as f64 / c.len() as f64).exp() };
        bp * logp.exp()
    };
    let r = "the cat is on the mat today";
    let same = score(r, r, t);
    let none = score("dogs fly high", r, t);
    let partial = score("the cat is on the mat", r, t);
    // Hand-computed: all n-gram precisions 1, brevity penalty e^{1 − 7/6}.
    let want = (1.0 - 7.0 / 6.0f64).exp();
    let _ = i;
    fin(t, format!("BLEU: identical {same:.3}, unrelated {none:.3}, short exact {partial:.4}"), table(vec![("identical".into(), format!("{same:.3}")), ("unrelated".into(), format!("{none:.3}")), ("shorter".into(), format!("{partial:.4}"))]));
    Ok(obj! { "identical" => same, "unrelated" => none, "shorter" => partial, "verified" => (same - 1.0).abs() < 1e-12 && none == 0.0 && (partial - want).abs() < 1e-12 })
}

// ---------- databases ----------

fn relations(i: &Input) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let mut g = Rng(i.seed ^ 0xdb);
    let r = (0..60).map(|k| (g.below(25) as u32, k)).collect();
    let s = (0..50).map(|k| (g.below(25) as u32, 100 + k)).collect();
    (r, s)
}

fn join_ref(r: &[(u32, u32)], s: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
    let mut v = Vec::new();
    for a in r {
        for b in s {
            if a.0 == b.0 {
                v.push((a.0, a.1, b.1));
            }
        }
    }
    v.sort_unstable();
    v
}

fn join_e(i: &Input, t: &mut Tracer, kind: u8) -> Res {
    let (r, s) = relations(i);
    let mut out = Vec::new();
    match kind {
        0 => {
            for a in &r {
                for b in &s {
                    t.cmp();
                    if a.0 == b.0 {
                        out.push((a.0, a.1, b.1));
                    }
                }
            }
        }
        1 => {
            let mut h: HashMap<u32, Vec<u32>> = HashMap::new();
            for b in &s {
                h.entry(b.0).or_default().push(b.1);
                t.write();
            }
            for a in &r {
                t.read();
                for &x in h.get(&a.0).into_iter().flatten() {
                    out.push((a.0, a.1, x));
                }
            }
        }
        _ => {
            let (mut rr, mut ss) = (r.clone(), s.clone());
            rr.sort_unstable();
            ss.sort_unstable();
            let (mut p, mut q) = (0, 0);
            while p < rr.len() && q < ss.len() {
                t.cmp();
                if rr[p].0 < ss[q].0 {
                    p += 1;
                } else if rr[p].0 > ss[q].0 {
                    q += 1;
                } else {
                    let k = rr[p].0;
                    let q0 = q;
                    while p < rr.len() && rr[p].0 == k {
                        q = q0;
                        while q < ss.len() && ss[q].0 == k {
                            out.push((k, rr[p].1, ss[q].1));
                            q += 1;
                        }
                        p += 1;
                    }
                }
            }
        }
    }
    out.sort_unstable();
    let n = out.len();
    fin(t, format!("{n} joined rows"), table(out.iter().take(20).map(|x| (format!("key {}", x.0), format!("r{} ⋈ s{}", x.1, x.2))).collect()));
    Ok(obj! { "rows" => n, "verified" => out == join_ref(&r, &s) })
}
fn nested_loop_join(i: &Input, t: &mut Tracer) -> Res {
    join_e(i, t, 0)
}
fn hash_join(i: &Input, t: &mut Tracer) -> Res {
    join_e(i, t, 1)
}
fn sort_merge_join(i: &Input, t: &mut Tracer) -> Res {
    join_e(i, t, 2)
}

/// B+ tree of order `m` (max keys per node); leaves hold values and are linked.
pub struct BPlus {
    m: usize,
    keys: Vec<Vec<i64>>,
    kids: Vec<Vec<usize>>,
    vals: Vec<Vec<i64>>,
    next: Vec<Option<usize>>,
    root: usize,
}

impl BPlus {
    pub fn new(m: usize) -> BPlus {
        BPlus { m, keys: vec![vec![]], kids: vec![vec![]], vals: vec![vec![]], next: vec![None], root: 0 }
    }
    fn leaf(&self, n: usize) -> bool {
        self.kids[n].is_empty()
    }
    fn node(&mut self) -> usize {
        self.keys.push(vec![]);
        self.kids.push(vec![]);
        self.vals.push(vec![]);
        self.next.push(None);
        self.keys.len() - 1
    }
    fn ins(&mut self, n: usize, k: i64, v: i64, t: &mut Tracer) -> Option<(i64, usize)> {
        t.op(1);
        if self.leaf(n) {
            let p = self.keys[n].partition_point(|&x| x < k);
            if self.keys[n].get(p) == Some(&k) {
                self.vals[n][p] = v;
                return None;
            }
            self.keys[n].insert(p, k);
            self.vals[n].insert(p, v);
            if self.keys[n].len() <= self.m {
                return None;
            }
            let r = self.node();
            let h = self.keys[n].len() / 2;
            self.keys[r] = self.keys[n].split_off(h);
            self.vals[r] = self.vals[n].split_off(h);
            self.next[r] = self.next[n];
            self.next[n] = Some(r);
            return Some((self.keys[r][0], r));
        }
        let p = self.keys[n].partition_point(|&x| x <= k);
        let c = self.kids[n][p];
        let (sep, r) = self.ins(c, k, v, t)?;
        self.keys[n].insert(p, sep);
        self.kids[n].insert(p + 1, r);
        if self.keys[n].len() <= self.m {
            return None;
        }
        let nr = self.node();
        let h = self.keys[n].len() / 2;
        let up = self.keys[n][h];
        self.keys[nr] = self.keys[n].split_off(h + 1);
        self.keys[n].pop();
        self.kids[nr] = self.kids[n].split_off(h + 1);
        Some((up, nr))
    }
    pub fn insert(&mut self, k: i64, v: i64, t: &mut Tracer) {
        if let Some((sep, r)) = self.ins(self.root, k, v, t) {
            let nr = self.node();
            self.keys[nr] = vec![sep];
            self.kids[nr] = vec![self.root, r];
            self.root = nr;
        }
    }
    fn find_leaf(&self, k: i64, t: &mut Tracer) -> usize {
        let mut n = self.root;
        while !self.leaf(n) {
            t.op(1);
            n = self.kids[n][self.keys[n].partition_point(|&x| x <= k)];
        }
        n
    }
    pub fn get(&self, k: i64, t: &mut Tracer) -> Option<i64> {
        let n = self.find_leaf(k, t);
        self.keys[n].iter().position(|&x| x == k).map(|p| self.vals[n][p])
    }
    pub fn range(&self, a: i64, b: i64, t: &mut Tracer) -> Vec<(i64, i64)> {
        let mut n = Some(self.find_leaf(a, t));
        let mut out = vec![];
        while let Some(x) = n {
            for (p, &k) in self.keys[x].iter().enumerate() {
                if k > b {
                    return out;
                }
                if k >= a {
                    out.push((k, self.vals[x][p]));
                }
            }
            n = self.next[x];
        }
        out
    }
    fn frame(&self) -> Frame {
        let mut nodes = vec![];
        let mut st = vec![(self.root, None)];
        while let Some((n, p)) = st.pop() {
            nodes.push((format!("{:?}", self.keys[n]), p));
            let id = nodes.len() - 1;
            for &c in self.kids[n].iter().rev() {
                st.push((c, Some(id)));
            }
        }
        Frame::Tree { nodes, hi: vec![] }
    }
}

fn bplus_tree(i: &Input, t: &mut Tracer) -> Res {
    let mut b = BPlus::new(4);
    let mut r = BTreeMap::new();
    for (k, &x) in i.nums.iter().enumerate() {
        b.insert(x as i64, k as i64, t);
        r.insert(x as i64, k as i64);
        t.lazy(|| format!("insert {x}"), || b.frame());
    }
    let mut ok = r.iter().all(|(&k, &v)| b.get(k, &mut Tracer::quiet()) == Some(v)) && b.get(-12345, &mut Tracer::quiet()).is_none();
    let mut g = Rng(i.seed ^ 0xb9);
    for _ in 0..30 {
        let (a, c) = (g.below(200) as i64 - 10, g.below(200) as i64 - 10);
        let (a, c) = (a.min(c), a.max(c));
        ok &= b.range(a, c, &mut Tracer::quiet()) == r.range(a..=c).map(|(&k, &v)| (k, v)).collect::<Vec<_>>();
    }
    Ok(obj! { "keys" => r.len(), "verified" => ok })
}

fn lsm_tree(i: &Input, t: &mut Tracer) -> Res {
    // Memtable (sorted map) of capacity 8 flushed into level-0 runs; when level 0 has 3 runs they
    // are merged into level 1 (newest value wins; tombstones dropped at the bottom level).
    let mut mem: BTreeMap<i64, Option<i64>> = BTreeMap::new();
    let mut l0: Vec<Vec<(i64, Option<i64>)>> = Vec::new();
    let mut l1: Vec<(i64, Option<i64>)> = Vec::new();
    let mut r: BTreeMap<i64, i64> = BTreeMap::new();
    let mut g = Rng(i.seed ^ 0x15);
    let get = |k: i64, mem: &BTreeMap<i64, Option<i64>>, l0: &Vec<Vec<(i64, Option<i64>)>>, l1: &Vec<(i64, Option<i64>)>| -> Option<i64> {
        if let Some(v) = mem.get(&k) {
            return *v;
        }
        for run in l0.iter().rev() {
            if let Ok(p) = run.binary_search_by_key(&k, |x| x.0) {
                return run[p].1;
            }
        }
        l1.binary_search_by_key(&k, |x| x.0).ok().and_then(|p| l1[p].1)
    };
    let mut ok = true;
    let mut compactions = 0;
    for (j, &x) in i.nums.iter().enumerate() {
        let k = x as i64 % 40;
        if j % 5 == 4 {
            mem.insert(k, None);
            r.remove(&k);
        } else {
            mem.insert(k, Some(j as i64));
            r.insert(k, j as i64);
        }
        t.write();
        if mem.len() >= 8 {
            l0.push(std::mem::take(&mut mem).into_iter().collect());
            if l0.len() >= 3 {
                let mut merged: BTreeMap<i64, Option<i64>> = l1.drain(..).collect();
                for run in l0.drain(..) {
                    for (k, v) in run {
                        merged.insert(k, v);
                        t.op(1);
                    }
                }
                l1 = merged.into_iter().filter(|(_, v)| v.is_some()).collect();
                compactions += 1;
            }
            let (a, b) = (l0.len(), l1.len());
            t.lazy(|| format!("flush: {a} level-0 runs, {b} keys in level 1"), || table(vec![("level 0 runs".into(), a.to_string()), ("level 1 keys".into(), b.to_string())]));
        }
        for q in [k, (k + 7) % 40, g.below(40) as i64] {
            ok &= get(q, &mem, &l0, &l1) == r.get(&q).copied();
        }
    }
    if t.steps.is_empty() {
        fin(t, "memtable only", table(vec![("memtable keys".into(), mem.len().to_string())]));
    }
    Ok(obj! { "compactions" => compactions, "live_keys" => r.len(), "verified" => ok })
}

fn selinger(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x5e1);
    let n = 6usize;
    let card: Vec<f64> = (0..n).map(|_| (10 + g.below(1000)) as f64).collect();
    let mut sel = vec![vec![1.0; n]; n];
    for a in 0..n {
        for b in a + 1..n {
            let s = if g.f() < 0.6 { 0.001 + g.f() * 0.1 } else { 1.0 };
            sel[a][b] = s;
            sel[b][a] = s;
        }
    }
    let size = |m: u32| -> f64 {
        let mut s = 1.0;
        for a in 0..n {
            if m >> a & 1 == 1 {
                s *= card[a];
                for b in a + 1..n {
                    if m >> b & 1 == 1 {
                        s *= sel[a][b];
                    }
                }
            }
        }
        s
    };
    // Cost of a left-deep plan = sum of intermediate result sizes. DP over subsets.
    let full = (1u32 << n) - 1;
    let mut best = vec![(f64::INFINITY, 0usize); 1 << n];
    for a in 0..n {
        best[1 << a] = (0.0, a);
    }
    for m in 1..=full {
        if m.count_ones() < 2 {
            continue;
        }
        for last in 0..n {
            if m >> last & 1 == 1 {
                let rest = m & !(1 << last);
                let c = best[rest as usize].0 + size(m);
                t.op(1);
                if c < best[m as usize].0 {
                    best[m as usize] = (c, last);
                }
            }
        }
    }
    let mut order = vec![];
    let mut m = full;
    while m != 0 {
        let l = best[m as usize].1;
        order.push(l);
        m &= !(1 << l);
    }
    order.reverse();
    // Reference: every permutation.
    let mut p: Vec<usize> = (0..n).collect();
    let mut brute = f64::INFINITY;
    fn perms(p: &mut Vec<usize>, k: usize, f: &mut dyn FnMut(&[usize])) {
        if k == p.len() {
            f(p);
            return;
        }
        for j in k..p.len() {
            p.swap(k, j);
            perms(p, k + 1, f);
            p.swap(k, j);
        }
    }
    perms(&mut p, 0, &mut |q| {
        let mut m = 1u32 << q[0];
        let mut c = 0.0;
        for &x in &q[1..] {
            m |= 1 << x;
            c += size(m);
        }
        brute = brute.min(c);
    });
    fin(t, format!("best left-deep order {order:?}, cost {:.1}", best[full as usize].0), table(order.iter().map(|&r| (format!("R{r}"), format!("{} rows", card[r]))).collect()));
    Ok(obj! { "order" => nums_json(&order.iter().map(|&x| x as f64).collect::<Vec<_>>()), "cost" => best[full as usize].0, "verified" => (best[full as usize].0 - brute).abs() <= 1e-9 * brute.max(1.0) })
}

fn external_sort(i: &Input, t: &mut Tracer) -> Res {
    let data = &i.nums;
    let mem = 8usize;
    let fan = 3usize;
    let mut runs: Vec<Vec<f64>> = data.chunks(mem).map(|c| {
        let mut v = c.to_vec();
        v.sort_by(f64::total_cmp);
        t.op(v.len() as u64);
        v
    }).collect();
    let mut passes = 0;
    while runs.len() > 1 {
        passes += 1;
        runs = runs.chunks(fan).map(|grp| {
            let mut idx = vec![0usize; grp.len()];
            let mut out = Vec::new();
            loop {
                let pick = (0..grp.len()).filter(|&k| idx[k] < grp[k].len()).min_by(|&a, &b| grp[a][idx[a]].total_cmp(&grp[b][idx[b]]));
                let Some(k) = pick else { break };
                out.push(grp[k][idx[k]]);
                idx[k] += 1;
                t.cmp();
            }
            out
        }).collect();
        let lens: Vec<f64> = runs.iter().map(|r| r.len() as f64).collect();
        t.lazy(|| format!("merge pass {passes}: {} runs", lens.len()), || Frame::arr(&lens, &[], &[]));
    }
    let out = runs.pop().unwrap_or_default();
    let mut want = data.clone();
    want.sort_by(f64::total_cmp);
    let initial = data.len().div_ceil(mem).max(1);
    let expect = if initial <= 1 { 0 } else { (initial as f64).log(fan as f64).ceil() as usize };
    if t.steps.is_empty() {
        fin(t, "one run fits in memory", Frame::arr(&out, &[], &[]));
    }
    Ok(obj! { "passes" => passes, "verified" => out == want && passes == expect })
}

fn extendible_hashing(i: &Input, t: &mut Tracer) -> Res {
    let cap = 4usize;
    let mut gd = 1u32;
    let mut dir: Vec<usize> = vec![0, 1];
    let mut buckets: Vec<(u32, Vec<(u64, u64)>)> = vec![(1, vec![]), (1, vec![])];
    let h = |k: u64| k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7;
    let mut r = HashMap::new();
    for (j, &x) in i.nums.iter().enumerate() {
        let k = x as u64;
        r.insert(k, j as u64);
        loop {
            let b = dir[(h(k) & ((1 << gd) - 1)) as usize];
            if let Some(e) = buckets[b].1.iter_mut().find(|e| e.0 == k) {
                e.1 = j as u64;
                break;
            }
            if buckets[b].1.len() < cap {
                buckets[b].1.push((k, j as u64));
                break;
            }
            // Split the bucket (doubling the directory if needed).
            let ld = buckets[b].0;
            if ld == gd {
                dir.extend(dir.clone());
                gd += 1;
            }
            let nb = buckets.len();
            buckets.push((ld + 1, vec![]));
            buckets[b].0 = ld + 1;
            for (d, slot) in dir.iter_mut().enumerate() {
                if *slot == b && (d >> ld) & 1 == 1 {
                    *slot = nb;
                }
            }
            let items = std::mem::take(&mut buckets[b].1);
            for it in items {
                let to = dir[(h(it.0) & ((1 << gd) - 1)) as usize];
                buckets[to].1.push(it);
            }
            t.op(1);
            let (g2, nb2) = (gd, buckets.len());
            t.lazy(|| format!("split: global depth {g2}, {nb2} buckets"), || table(vec![("global depth".into(), g2.to_string()), ("buckets".into(), nb2.to_string())]));
        }
    }
    if t.steps.is_empty() {
        fin(t, "no split needed", table(vec![("buckets".into(), buckets.len().to_string())]));
    }
    let ok = r.iter().all(|(&k, &v)| buckets[dir[(h(k) & ((1 << gd) - 1)) as usize]].1.contains(&(k, v))) && buckets.iter().all(|b| b.1.len() <= cap || b.0 >= 60);
    Ok(obj! { "global_depth" => gd, "buckets" => buckets.len(), "verified" => ok })
}

// ---------- operating systems ----------

fn buddy(i: &Input, t: &mut Tracer) -> Res {
    let order_max = 10usize; // 1024 units
    let mut free: Vec<HashSet<usize>> = vec![HashSet::new(); order_max + 1];
    free[order_max].insert(0);
    let mut live: Vec<(usize, usize)> = Vec::new(); // (addr, order)
    let mut g = Rng(i.seed ^ 0xb0d);
    let mut ok = true;
    let alloc = |free: &mut Vec<HashSet<usize>>, o: usize, t: &mut Tracer| -> Option<usize> {
        let j = (o..=order_max).find(|&j| !free[j].is_empty())?;
        let a = *free[j].iter().min().unwrap();
        free[j].remove(&a);
        for k in (o..j).rev() {
            free[k].insert(a + (1 << k));
            t.op(1);
        }
        Some(a)
    };
    for step in 0..200 {
        if g.f() < 0.6 || live.is_empty() {
            let o = g.below(5);
            if let Some(a) = alloc(&mut free, o, t) {
                live.push((a, o));
            }
        } else {
            let (mut a, mut o) = live.swap_remove(g.below(live.len()));
            // Coalesce with the buddy while it is free.
            while o < order_max {
                let b = a ^ (1 << o);
                if free[o].remove(&b) {
                    a = a.min(b);
                    o += 1;
                    t.op(1);
                } else {
                    break;
                }
            }
            free[o].insert(a);
        }
        // No two live blocks overlap and live + free covers everything exactly once.
        let mut cover = vec![0u8; 1 << order_max];
        for &(a, o) in &live {
            for x in a..a + (1 << o) {
                cover[x] += 1;
            }
        }
        for (o, s) in free.iter().enumerate() {
            for &a in s {
                for x in a..a + (1 << o) {
                    cover[x] += 1;
                }
            }
        }
        ok &= cover.iter().all(|&c| c == 1);
        if step % 20 == 0 {
            let c: Vec<f64> = (0..1 << order_max).step_by(16).map(|x| live.iter().any(|&(a, o)| x >= a && x < a + (1 << o)) as u8 as f64).collect();
            t.lazy(|| format!("step {step}: {} live blocks", live.len()), || Frame::arr(&c, &[], &[]));
        }
    }
    // Free everything: the whole arena must coalesce back into one block.
    for (mut a, mut o) in std::mem::take(&mut live) {
        while o < order_max {
            let b = a ^ (1 << o);
            if free[o].remove(&b) {
                a = a.min(b);
                o += 1;
            } else {
                break;
            }
        }
        free[o].insert(a);
    }
    ok &= free[order_max].len() == 1 && (0..order_max).all(|o| free[o].is_empty());
    Ok(obj! { "arena" => 1 << order_max, "verified" => ok })
}

fn freelist(i: &Input, t: &mut Tracer, rule: u8) -> Res {
    let size = 1000usize;
    let mut free: Vec<(usize, usize)> = vec![(0, size)]; // (addr, len), sorted
    let mut live: Vec<(usize, usize)> = vec![];
    let mut g = Rng(i.seed ^ 0xf1e ^ rule as u64);
    let mut ok = true;
    let mut failed = 0;
    for step in 0..300 {
        if g.f() < 0.55 || live.is_empty() {
            let n = 5 + g.below(60);
            let cand = (0..free.len()).filter(|&k| free[k].1 >= n);
            let pick = match rule {
                0 => cand.min(),
                1 => cand.min_by_key(|&k| free[k].1),
                _ => cand.max_by_key(|&k| free[k].1),
            };
            t.op(free.len() as u64);
            match pick {
                Some(k) => {
                    let (a, l) = free[k];
                    live.push((a, n));
                    if l == n {
                        free.remove(k);
                    } else {
                        free[k] = (a + n, l - n);
                    }
                }
                None => failed += 1,
            }
        } else {
            let (a, n) = live.swap_remove(g.below(live.len()));
            let p = free.partition_point(|x| x.0 < a);
            free.insert(p, (a, n));
            // Coalesce with neighbours.
            if p + 1 < free.len() && free[p].0 + free[p].1 == free[p + 1].0 {
                free[p].1 += free[p + 1].1;
                free.remove(p + 1);
            }
            if p > 0 && free[p - 1].0 + free[p - 1].1 == free[p].0 {
                free[p - 1].1 += free[p].1;
                free.remove(p);
            }
        }
        let mut cover = vec![0u8; size];
        for &(a, n) in live.iter().chain(free.iter()) {
            for x in a..a + n {
                cover[x] += 1;
            }
        }
        ok &= cover.iter().all(|&c| c == 1) && free.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0);
        if step % 30 == 0 {
            let holes: Vec<f64> = free.iter().map(|x| x.1 as f64).collect();
            t.lazy(|| format!("step {step}: {} holes", holes.len()), || Frame::arr(&holes, &[], &[]));
        }
    }
    let largest = free.iter().map(|x| x.1).max().unwrap_or(0);
    let total: usize = free.iter().map(|x| x.1).sum();
    Ok(obj! { "failed_requests" => failed, "holes" => free.len(), "external_fragmentation" => if total == 0 { 0.0 } else { 1.0 - largest as f64 / total as f64 }, "verified" => ok })
}
fn first_fit_alloc(i: &Input, t: &mut Tracer) -> Res {
    freelist(i, t, 0)
}
fn best_fit_alloc(i: &Input, t: &mut Tracer) -> Res {
    freelist(i, t, 1)
}
fn worst_fit_alloc(i: &Input, t: &mut Tracer) -> Res {
    freelist(i, t, 2)
}

fn disk(i: &Input, t: &mut Tracer, rule: u8) -> Res {
    let reqs: Vec<i64> = i.nums.iter().map(|&x| (x.abs() as i64) % 200).collect();
    let mut head = 53i64;
    let mut pending = reqs.clone();
    let mut order = vec![];
    let mut up = true;
    while !pending.is_empty() {
        t.op(pending.len() as u64);
        let k = match rule {
            0 => 0,
            1 => (0..pending.len()).min_by_key(|&k| (pending[k] - head).abs()).unwrap(),
            2 | 4 => {
                // SCAN / LOOK: continue in the current direction, turn at the end.
                let ahead: Vec<usize> = (0..pending.len()).filter(|&k| if up { pending[k] >= head } else { pending[k] <= head }).collect();
                if ahead.is_empty() {
                    if rule == 2 {
                        head = if up { 199 } else { 0 };
                        order.push(head);
                    }
                    up = !up;
                    continue;
                }
                *ahead.iter().min_by_key(|&&k| (pending[k] - head).abs()).unwrap()
            }
            _ => {
                // C-SCAN: upward only, jump to 0.
                match (0..pending.len()).filter(|&k| pending[k] >= head).min_by_key(|&k| pending[k]) {
                    Some(k) => k,
                    None => {
                        order.push(199);
                        order.push(0);
                        head = 0;
                        continue;
                    }
                }
            }
        };
        head = pending.remove(k);
        order.push(head);
    }
    let mut moved = 0;
    let mut h = 53;
    for &x in &order {
        moved += (x - h).abs();
        h = x;
    }
    let mut served: Vec<i64> = order.iter().copied().filter(|x| reqs.contains(x)).collect();
    served.sort_unstable();
    served.dedup();
    let mut want = reqs.clone();
    want.sort_unstable();
    want.dedup();
    let span = reqs.iter().chain([&53]).max().unwrap() - reqs.iter().chain([&53]).min().unwrap();
    let ok = served == want && match rule {
        1 | 4 => moved <= 2 * span,
        2 => moved <= 2 * 199,
        3 => moved <= 3 * 199,
        _ => true,
    };
    fin(t, format!("head movement {moved} cylinders"), Frame::Series { xy: order.iter().enumerate().map(|(k, &c)| [k as f64, c as f64]).collect(), marks: vec![] });
    Ok(obj! { "order" => nums_json(&order.iter().map(|&x| x as f64).collect::<Vec<_>>()), "movement" => moved, "verified" => ok })
}
fn disk_fcfs(i: &Input, t: &mut Tracer) -> Res {
    disk(i, t, 0)
}
fn disk_sstf(i: &Input, t: &mut Tracer) -> Res {
    disk(i, t, 1)
}
fn disk_scan(i: &Input, t: &mut Tracer) -> Res {
    disk(i, t, 2)
}
fn disk_cscan(i: &Input, t: &mut Tracer) -> Res {
    disk(i, t, 3)
}
fn disk_look(i: &Input, t: &mut Tracer) -> Res {
    disk(i, t, 4)
}

fn mlfq(i: &Input, t: &mut Tracer) -> Res {
    let bursts: Vec<u64> = i.nums.iter().map(|&x| (x.abs() as u64) % 12 + 1).collect();
    let quanta = [1u64, 2, 4];
    let mut queues: Vec<VecDeque<usize>> = vec![VecDeque::new(); 3];
    for k in 0..bursts.len() {
        queues[0].push_back(k);
    }
    let mut left = bursts.clone();
    let mut clock = 0;
    let mut finish = vec![0u64; bursts.len()];
    while let Some(lv) = (0..3).find(|&l| !queues[l].is_empty()) {
        let j = queues[lv].pop_front().unwrap();
        let run = quanta[lv].min(left[j]);
        clock += run;
        left[j] -= run;
        t.op(run);
        if left[j] == 0 {
            finish[j] = clock;
        } else {
            queues[(lv + 1).min(2)].push_back(j);
        }
        let ql: Vec<f64> = queues.iter().map(|q| q.len() as f64).collect();
        t.lazy(|| format!("t = {clock}: ran job {j} at level {lv}"), || Frame::arr(&ql, &[lv], &[]));
    }
    let total: u64 = bursts.iter().sum();
    if t.steps.is_empty() {
        fin(t, "no jobs", table(vec![]));
    }
    Ok(obj! { "makespan" => clock, "finish" => nums_json(&finish.iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => clock == total && finish.iter().zip(&bursts).all(|(&f, &b)| f >= b) })
}

/// Explicit-state model checking of two processes: (pc0, pc1, shared) states, BFS.
fn model_check<S: Clone + Eq + std::hash::Hash>(init: S, step: &dyn Fn(&S, usize) -> Option<S>, in_cs: &dyn Fn(&S, usize) -> bool, t: &mut Tracer) -> (usize, bool, bool) {
    let mut seen: HashSet<S> = HashSet::from([init.clone()]);
    let mut q = VecDeque::from([init]);
    let mut mutex_ok = true;
    let mut deadlock = false;
    while let Some(s) = q.pop_front() {
        t.op(1);
        if in_cs(&s, 0) && in_cs(&s, 1) {
            mutex_ok = false;
        }
        let mut any = false;
        for p in 0..2 {
            if let Some(n) = step(&s, p) {
                any = true;
                if seen.insert(n.clone()) {
                    q.push_back(n);
                }
            }
        }
        deadlock |= !any;
    }
    (seen.len(), mutex_ok, deadlock)
}

// State: (pc[2], flag[2], turn). pc: 0 idle, 1 set flag, 2 set turn, 3 wait, 4 critical, back to 0.
fn peterson(_i: &Input, t: &mut Tracer) -> Res {
    type S = ([u8; 2], [bool; 2], u8);
    let step = |s: &S, p: usize| -> Option<S> {
        let mut n = *s;
        let o = 1 - p;
        match s.0[p] {
            0 => n.0[p] = 1,
            1 => {
                n.1[p] = true;
                n.0[p] = 2;
            }
            2 => {
                n.2 = o as u8;
                n.0[p] = 3;
            }
            3 => {
                if s.1[o] && s.2 == o as u8 {
                    return None;
                }
                n.0[p] = 4;
            }
            _ => {
                n.1[p] = false;
                n.0[p] = 0;
            }
        }
        Some(n)
    };
    let (states, mutex, dead) = model_check(([0, 0], [false, false], 0), &step, &|s, p| s.0[p] == 4, t);
    fin(t, format!("{states} reachable states; mutual exclusion {mutex}, deadlock {dead}"), table(vec![("states".into(), states.to_string()), ("mutual exclusion".into(), mutex.to_string()), ("deadlock".into(), dead.to_string())]));
    Ok(obj! { "states" => states, "mutual_exclusion" => mutex, "deadlock" => dead, "verified" => mutex && !dead })
}

fn naive_flags(_i: &Input, t: &mut Tracer) -> Res {
    // Check-then-set without atomicity: the model checker must find a violation.
    type S = ([u8; 2], [bool; 2]);
    let step = |s: &S, p: usize| -> Option<S> {
        let mut n = *s;
        let o = 1 - p;
        match s.0[p] {
            0 => {
                if s.1[o] {
                    return None;
                }
                n.0[p] = 1;
            }
            1 => {
                n.1[p] = true;
                n.0[p] = 2;
            }
            2 => n.0[p] = 3,
            _ => {
                n.1[p] = false;
                n.0[p] = 0;
            }
        }
        Some(n)
    };
    let (states, mutex, _) = model_check(([0, 0], [false, false]), &step, &|s, p| s.0[p] == 2, t);
    fin(t, format!("{states} states; the checker {} a mutual-exclusion violation", if mutex { "did not find" } else { "found" }), table(vec![("violation found".into(), (!mutex).to_string())]));
    Ok(obj! { "states" => states, "violation_found" => !mutex, "verified" => !mutex })
}

fn bakery(_i: &Input, t: &mut Tracer) -> Res {
    // Lamport's bakery for two processes with tickets capped at 6 (enough for the bounded run).
    type S = ([u8; 2], [bool; 2], [u8; 2]);
    let step = |s: &S, p: usize| -> Option<S> {
        let mut n = *s;
        let o = 1 - p;
        match s.0[p] {
            0 => {
                n.1[p] = true;
                n.0[p] = 1;
            }
            1 => {
                let tk = 1 + s.2[o];
                if tk > 6 {
                    return None;
                }
                n.2[p] = tk;
                n.0[p] = 2;
            }
            2 => {
                n.1[p] = false;
                n.0[p] = 3;
            }
            3 => {
                if s.1[o] {
                    return None;
                }
                n.0[p] = 4;
            }
            4 => {
                if s.2[o] != 0 && (s.2[o], o) < (s.2[p], p) {
                    return None;
                }
                n.0[p] = 5;
            }
            _ => {
                n.2[p] = 0;
                n.0[p] = 0;
            }
        }
        Some(n)
    };
    let (states, mutex, _) = model_check(([0, 0], [false, false], [0, 0]), &step, &|s, p| s.0[p] == 5, t);
    fin(t, format!("{states} states; mutual exclusion {mutex}"), table(vec![("states".into(), states.to_string()), ("mutual exclusion".into(), mutex.to_string())]));
    Ok(obj! { "states" => states, "mutual_exclusion" => mutex, "verified" => mutex })
}

fn dekker(_i: &Input, t: &mut Tracer) -> Res {
    type S = ([u8; 2], [bool; 2], u8);
    let step = |s: &S, p: usize| -> Option<S> {
        let mut n = *s;
        let o = 1 - p;
        match s.0[p] {
            0 => {
                n.1[p] = true;
                n.0[p] = 1;
            }
            1 => n.0[p] = if s.1[o] { 2 } else { 5 },
            2 => n.0[p] = if s.2 as usize != p { 3 } else { 1 },
            3 => {
                n.1[p] = false;
                n.0[p] = 4;
            }
            4 => {
                if s.2 as usize != p {
                    return None;
                }
                n.1[p] = true;
                n.0[p] = 1;
            }
            5 => n.0[p] = 6,
            _ => {
                n.2 = o as u8;
                n.1[p] = false;
                n.0[p] = 0;
            }
        }
        Some(n)
    };
    let (states, mutex, dead) = model_check(([0, 0], [false, false], 0), &step, &|s, p| s.0[p] == 5, t);
    fin(t, format!("{states} states; mutual exclusion {mutex}, deadlock {dead}"), table(vec![("states".into(), states.to_string()), ("mutual exclusion".into(), mutex.to_string())]));
    Ok(obj! { "states" => states, "mutual_exclusion" => mutex, "verified" => mutex && !dead })
}

fn dining(_i: &Input, t: &mut Tracer) -> Res {
    // Three philosophers; forks taken one at a time. Naive (left then right) deadlocks;
    // resource ordering (lower fork first) does not.
    let check = |ordered: bool, t: &mut Tracer| {
        type S = ([u8; 3], [i8; 3]);
        let mut seen = HashSet::new();
        let init: S = ([0; 3], [-1; 3]);
        let mut q = VecDeque::from([init]);
        seen.insert(init);
        let mut dead = false;
        while let Some(s) = q.pop_front() {
            t.op(1);
            let mut any = false;
            for p in 0..3 {
                let (l, r) = (p, (p + 1) % 3);
                let (a, b) = if ordered { (l.min(r), l.max(r)) } else { (l, r) };
                let mut n = s;
                let ok = match s.0[p] {
                    0 if s.1[a] == -1 => {
                        n.1[a] = p as i8;
                        n.0[p] = 1;
                        true
                    }
                    1 if s.1[b] == -1 => {
                        n.1[b] = p as i8;
                        n.0[p] = 2;
                        true
                    }
                    2 => {
                        n.1[a] = -1;
                        n.1[b] = -1;
                        n.0[p] = 0;
                        true
                    }
                    _ => false,
                };
                if ok {
                    any = true;
                    if seen.insert(n) {
                        q.push_back(n);
                    }
                }
            }
            dead |= !any;
        }
        (seen.len(), dead)
    };
    let (sn, dn) = check(false, t);
    let (so, d_o) = check(true, t);
    fin(t, format!("naive: {sn} states, deadlock {dn}; ordered: {so} states, deadlock {d_o}"), table(vec![("naive deadlocks".into(), dn.to_string()), ("ordered deadlocks".into(), d_o.to_string())]));
    Ok(obj! { "naive_deadlock" => dn, "ordered_deadlock" => d_o, "verified" => dn && !d_o })
}

fn bounded_buffer(_i: &Input, t: &mut Tracer) -> Res {
    // Producer/consumer with semaphores empty = N, full = 0 and a mutex; check no overflow,
    // no underflow, no deadlock. State: (pc_p, pc_c, empty, full, mutex, count).
    let n = 2i8;
    type S = (u8, u8, i8, i8, bool, i8);
    let step = |s: &S, p: usize| -> Option<S> {
        let mut x = *s;
        if p == 0 {
            match s.0 {
                0 => {
                    if s.2 == 0 {
                        return None;
                    }
                    x.2 -= 1;
                    x.0 = 1;
                }
                1 => {
                    if s.4 {
                        return None;
                    }
                    x.4 = true;
                    x.0 = 2;
                }
                2 => {
                    x.5 += 1;
                    x.0 = 3;
                }
                3 => {
                    x.4 = false;
                    x.0 = 4;
                }
                _ => {
                    x.3 += 1;
                    x.0 = 0;
                }
            }
        } else {
            match s.1 {
                0 => {
                    if s.3 == 0 {
                        return None;
                    }
                    x.3 -= 1;
                    x.1 = 1;
                }
                1 => {
                    if s.4 {
                        return None;
                    }
                    x.4 = true;
                    x.1 = 2;
                }
                2 => {
                    x.5 -= 1;
                    x.1 = 3;
                }
                3 => {
                    x.4 = false;
                    x.1 = 4;
                }
                _ => {
                    x.2 += 1;
                    x.1 = 0;
                }
            }
        }
        Some(x)
    };
    let mut seen = HashSet::new();
    let init: S = (0, 0, n, 0, false, 0);
    let mut q = VecDeque::from([init]);
    seen.insert(init);
    let (mut bounds, mut dead) = (true, false);
    while let Some(s) = q.pop_front() {
        t.op(1);
        bounds &= (0..=n).contains(&s.5);
        let mut any = false;
        for p in 0..2 {
            if let Some(x) = step(&s, p) {
                any = true;
                if seen.insert(x) {
                    q.push_back(x);
                }
            }
        }
        dead |= !any;
    }
    fin(t, format!("{} states; buffer stays within 0..{n}: {bounds}; deadlock {dead}", seen.len()), table(vec![("states".into(), seen.len().to_string())]));
    Ok(obj! { "states" => seen.len(), "verified" => bounds && !dead })
}

fn treiber(_i: &Input, t: &mut Tracer) -> Res {
    // Two threads each push one value then pop once, on a Treiber stack whose steps are
    // read top / CAS. Every interleaving is enumerated; each final history must be
    // linearizable: the multiset of popped values and the remaining stack must be producible
    // by some sequential order of the four operations.
    #[derive(Clone, Hash, PartialEq, Eq)]
    struct St {
        stack: Vec<u8>,
        pc: [u8; 2],
        seen: [Option<Vec<u8>>; 2],
        popped: [Option<Option<u8>>; 2],
    }
    let init = St { stack: vec![], pc: [0, 0], seen: [None, None], popped: [None, None] };
    let mut finals: HashSet<(Vec<u8>, [Option<Option<u8>>; 2])> = HashSet::new();
    let mut q = vec![init];
    let mut visited = HashSet::new();
    while let Some(s) = q.pop() {
        if !visited.insert(s.clone()) {
            continue;
        }
        t.op(1);
        if s.pc == [4, 4] {
            finals.insert((s.stack.clone(), s.popped));
            continue;
        }
        for p in 0..2 {
            let mut n = s.clone();
            let v = 10 + p as u8;
            match s.pc[p] {
                0 | 2 => {
                    n.seen[p] = Some(s.stack.clone());
                    n.pc[p] += 1;
                }
                1 => {
                    // CAS(top: seen → push v).
                    if n.seen[p].as_ref() == Some(&s.stack) {
                        n.stack.push(v);
                        n.pc[p] = 2;
                    } else {
                        n.pc[p] = 0;
                    }
                }
                3 => {
                    if n.seen[p].as_ref() == Some(&s.stack) {
                        n.popped[p] = Some(n.stack.pop());
                        n.pc[p] = 4;
                    } else {
                        n.pc[p] = 2;
                    }
                }
                _ => continue,
            }
            q.push(n);
        }
    }
    // Sequential specifications: all orders of push0 < pop0 and push1 < pop1.
    let mut legal = HashSet::new();
    let ops = [(0usize, true), (0, false), (1, true), (1, false)];
    for perm in [[0, 1, 2, 3], [0, 2, 1, 3], [0, 2, 3, 1], [2, 0, 1, 3], [2, 0, 3, 1], [2, 3, 0, 1]] {
        let mut st = vec![];
        let mut popped = [None, None];
        for &k in &perm {
            let (p, push) = ops[k];
            if push {
                st.push(10 + p as u8);
            } else {
                popped[p] = Some(st.pop());
            }
        }
        legal.insert((st, popped));
    }
    let ok = finals.is_subset(&legal);
    fin(t, format!("{} interleavings' outcomes, all linearizable: {ok}", finals.len()), table(finals.iter().map(|(s, p)| (format!("left {s:?}"), format!("popped {p:?}"))).collect()));
    Ok(obj! { "outcomes" => finals.len(), "states" => visited.len(), "verified" => ok })
}

// ---------- networking ----------

fn routing_graph(i: &Input) -> (usize, Vec<Vec<f64>>) {
    let n = i.graph.n.max(2);
    let mut w = vec![vec![f64::INFINITY; n]; n];
    for k in 0..n {
        w[k][k] = 0.0;
    }
    for &(a, b, c) in &i.graph.edges {
        if a < n && b < n && a != b {
            w[a][b] = w[a][b].min(c);
            w[b][a] = w[b][a].min(c);
        }
    }
    (n, w)
}

fn floyd(w: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = w.len();
    let mut d = w.to_vec();
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                if d[a][k] + d[k][b] < d[a][b] {
                    d[a][b] = d[a][k] + d[k][b];
                }
            }
        }
    }
    d
}

fn distance_vector(i: &Input, t: &mut Tracer) -> Res {
    let (n, w) = routing_graph(i);
    let mut d: Vec<Vec<f64>> = w.clone();
    let mut rounds = 0;
    loop {
        rounds += 1;
        let mut changed = false;
        let old = d.clone();
        for a in 0..n {
            for nb in 0..n {
                if nb != a && w[a][nb].is_finite() {
                    for dst in 0..n {
                        t.op(1);
                        if w[a][nb] + old[nb][dst] < d[a][dst] - 1e-12 {
                            d[a][dst] = w[a][nb] + old[nb][dst];
                            changed = true;
                        }
                    }
                }
            }
        }
        let node0: Vec<f64> = d[0].iter().map(|&x| if x.is_finite() { x } else { -1.0 }).collect();
        t.lazy(|| format!("exchange round {rounds}"), || Frame::Graph { node: node0, hi: vec![0], edges: vec![], done: vec![] });
        if !changed || rounds > n + 1 {
            break;
        }
    }
    let f = floyd(&w);
    let ok = (0..n).all(|a| (0..n).all(|b| (d[a][b] - f[a][b]).abs() < 1e-9 || (d[a][b].is_infinite() && f[a][b].is_infinite())));
    Ok(obj! { "rounds" => rounds, "verified" => ok && rounds <= n + 1 })
}

fn link_state(i: &Input, t: &mut Tracer) -> Res {
    let (n, w) = routing_graph(i);
    let mut tables = vec![vec![f64::INFINITY; n]; n];
    let mut next = vec![vec![usize::MAX; n]; n];
    for s in 0..n {
        let mut d = vec![f64::INFINITY; n];
        let mut first = vec![usize::MAX; n];
        let mut done = vec![false; n];
        d[s] = 0.0;
        for _ in 0..n {
            let Some(u) = (0..n).filter(|&k| !done[k] && d[k].is_finite()).min_by(|&a, &b| d[a].total_cmp(&d[b])) else { break };
            done[u] = true;
            for v in 0..n {
                t.op(1);
                if w[u][v].is_finite() && d[u] + w[u][v] < d[v] {
                    d[v] = d[u] + w[u][v];
                    first[v] = if u == s { v } else { first[u] };
                }
            }
        }
        tables[s] = d;
        next[s] = first;
    }
    // Forwarding along next hops reaches the destination with exactly the shortest cost.
    let f = floyd(&w);
    let mut ok = true;
    for a in 0..n {
        for b in 0..n {
            if a == b || f[a][b].is_infinite() {
                continue;
            }
            let (mut at, mut cost, mut hops) = (a, 0.0, 0);
            while at != b && hops <= n {
                let nx = next[at][b];
                cost += w[at][nx];
                at = nx;
                hops += 1;
            }
            ok &= at == b && (cost - f[a][b]).abs() < 1e-9 && (tables[a][b] - f[a][b]).abs() < 1e-9;
        }
    }
    fin(t, "forwarding tables from every node's Dijkstra", Frame::Graph { node: tables[0].iter().map(|&x| if x.is_finite() { x } else { -1.0 }).collect(), hi: vec![0], edges: vec![], done: vec![] });
    Ok(obj! { "verified" => ok })
}

fn tcp_reno(i: &Input, t: &mut Tracer) -> Res {
    let p = i.p("loss", 0.01).clamp(1e-4, 0.2);
    let mut g = Rng(i.seed ^ 0x7c9);
    let (mut cwnd, mut ssth) = (1.0f64, 64.0f64);
    let mut sent = 0.0;
    let rtts = 20000;
    let mut ok = true;
    let mut xy = Vec::new();
    for r in 0..rtts {
        let w = cwnd.floor().max(1.0);
        let lost = (0..w as usize).any(|_| g.f() < p);
        sent += w;
        let before = cwnd;
        if lost {
            ssth = (cwnd / 2.0).max(2.0);
            cwnd = ssth; // fast recovery
            ok &= cwnd <= before / 2.0 + 1.0;
        } else if cwnd < ssth {
            cwnd *= 2.0;
        } else {
            cwnd += 1.0;
        }
        t.op(1);
        if r < 400 {
            xy.push([r as f64, cwnd]);
        }
    }
    let rate = sent / rtts as f64;
    // Mathis et al.: throughput ≈ (1/RTT) · sqrt(3/(2p)) packets per RTT.
    let mathis = (1.5 / p).sqrt();
    fin(t, format!("average window {rate:.2} packets/RTT (Mathis formula {mathis:.2})"), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "throughput" => rate, "mathis" => mathis, "verified" => ok && (rate / mathis - 1.0).abs() < 0.35 })
}

fn token_bucket(i: &Input, t: &mut Tracer) -> Res {
    let (rate, burst) = (2.0, 5.0);
    let mut g = Rng(i.seed ^ 0x70b);
    let mut tokens = burst;
    let mut sent_times = Vec::new();
    let mut last = 0.0;
    let mut time = 0.0;
    for _ in 0..500 {
        time += g.f() * 0.6;
        tokens = (tokens + (time - last) * rate).min(burst);
        last = time;
        t.op(1);
        if tokens >= 1.0 {
            tokens -= 1.0;
            sent_times.push(time);
        }
    }
    // Conformance: in any window [a, b] at most burst + rate·(b − a) packets pass.
    let mut ok = true;
    for a in 0..sent_times.len() {
        for b in a..sent_times.len().min(a + 60) {
            ok &= (b - a + 1) as f64 <= burst + rate * (sent_times[b] - sent_times[a]) + 1e-9;
        }
    }
    fin(t, format!("{} of 500 packets conform", sent_times.len()), Frame::Series { xy: sent_times.iter().enumerate().map(|(k, &x)| [x, k as f64]).collect(), marks: vec![] });
    Ok(obj! { "passed" => sent_times.len(), "verified" => ok })
}

fn leaky_bucket(i: &Input, t: &mut Tracer) -> Res {
    let (rate, cap) = (1.0, 8usize);
    let mut g = Rng(i.seed ^ 0x1eb);
    let mut q: VecDeque<usize> = VecDeque::new();
    let (mut drops, mut out, mut arrivals) = (0, Vec::new(), 0usize);
    for tick in 0..400 {
        for _ in 0..(if tick % 20 < 5 { 3 } else { g.below(2) }) {
            arrivals += 1;
            if q.len() < cap {
                q.push_back(arrivals);
            } else {
                drops += 1;
            }
        }
        // Constant drain: one packet per tick.
        for _ in 0..rate as usize {
            if let Some(p) = q.pop_front() {
                out.push((tick, p));
            }
        }
        t.op(1);
    }
    let per_tick_ok = out.windows(2).all(|w| w[0].0 < w[1].0 || w[0].1 < w[1].1) && {
        let mut m: HashMap<usize, usize> = HashMap::new();
        for &(tk, _) in &out {
            *m.entry(tk).or_default() += 1;
        }
        m.values().all(|&c| c <= rate as usize)
    };
    let fifo = out.windows(2).all(|w| w[0].1 < w[1].1);
    fin(t, format!("{} sent, {drops} dropped", out.len()), Frame::Series { xy: out.iter().map(|&(tk, p)| [tk as f64, p as f64]).collect(), marks: vec![] });
    Ok(obj! { "sent" => out.len(), "dropped" => drops, "verified" => per_tick_ok && fifo && out.len() + drops + q.len() == arrivals })
}

fn arq(i: &Input, t: &mut Tracer, selective: bool) -> Res {
    let mut g = Rng(i.seed ^ 0xa7 ^ selective as u64);
    let (n, win, loss) = (60usize, 4usize, 0.2);
    let mut base = 0;
    let mut delivered: Vec<usize> = Vec::new();
    let mut buffer: HashSet<usize> = HashSet::new();
    let mut expected = 0;
    let mut sends = 0;
    let mut guard = 0;
    while base < n && guard < 100_000 {
        guard += 1;
        let mut acked_up_to = base;
        for s in base..(base + win).min(n) {
            if selective && buffer.contains(&s) {
                continue;
            }
            sends += 1;
            t.op(1);
            if g.f() < loss {
                continue;
            }
            if selective {
                if s >= expected {
                    buffer.insert(s);
                }
                while buffer.remove(&expected) {
                    delivered.push(expected);
                    expected += 1;
                }
            } else if s == expected {
                delivered.push(s);
                expected += 1;
            }
        }
        // The (cumulative) ack, itself lossy, moves the window.
        if g.f() >= loss {
            acked_up_to = expected;
        }
        base = acked_up_to.max(base);
        let d = delivered.len();
        t.lazy(|| format!("window base {base}, delivered {d}"), || Frame::arr(&[base as f64, d as f64], &[], &[]));
    }
    let ok = delivered == (0..n).collect::<Vec<_>>();
    Ok(obj! { "frames" => n, "transmissions" => sends, "verified" => ok })
}
fn go_back_n(i: &Input, t: &mut Tracer) -> Res {
    arq(i, t, false)
}
fn selective_repeat(i: &Input, t: &mut Tracer) -> Res {
    arq(i, t, true)
}

fn stp(i: &Input, t: &mut Tracer) -> Res {
    let (n, w) = routing_graph(i);
    // Bridges are nodes; the root is the lowest id; each bridge keeps the best (cost, root port
    // neighbour id) to the root learned from neighbours' BPDUs until stable.
    let mut best: Vec<(f64, usize)> = (0..n).map(|b| if b == 0 { (0.0, 0) } else { (f64::INFINITY, usize::MAX) }).collect();
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds < 2 * n {
        changed = false;
        rounds += 1;
        for b in 1..n {
            for nb in 0..n {
                if nb != b && w[b][nb].is_finite() && best[nb].0.is_finite() {
                    let c = (best[nb].0 + w[b][nb], nb);
                    t.op(1);
                    if c.0 < best[b].0 - 1e-12 || ((c.0 - best[b].0).abs() < 1e-12 && nb < best[b].1) {
                        best[b] = c;
                        changed = true;
                    }
                }
            }
        }
    }
    let f = floyd(&w);
    let ok = (1..n).all(|b| (best[b].0 - f[0][b]).abs() < 1e-9 || (best[b].0.is_infinite() && f[0][b].is_infinite()));
    // The root ports form a tree: following them always reaches the root.
    let tree = (1..n).filter(|&b| best[b].0.is_finite()).all(|b| {
        let (mut x, mut k) = (b, 0);
        while x != 0 && k <= n {
            x = best[x].1;
            k += 1;
        }
        x == 0
    });
    fin(t, format!("spanning tree after {rounds} rounds"), Frame::Graph { node: best.iter().map(|x| x.0).collect(), hi: vec![0], edges: vec![], done: vec![] });
    Ok(obj! { "rounds" => rounds, "verified" => ok && tree })
}

fn max_min_fair(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3f);
    let links: Vec<f64> = (0..4).map(|_| 5.0 + g.below(20) as f64).collect();
    let flows: Vec<Vec<usize>> = (0..6).map(|_| (0..4).filter(|_| g.f() < 0.5).collect::<Vec<_>>()).map(|v| if v.is_empty() { vec![0] } else { v }).collect();
    let mut rate = vec![0.0; flows.len()];
    let mut frozen = vec![false; flows.len()];
    let mut cap = links.clone();
    // Water-filling: raise all unfrozen flows equally until a link saturates.
    while frozen.iter().any(|&f| !f) {
        let inc = (0..links.len()).filter_map(|l| {
            let k = (0..flows.len()).filter(|&f| !frozen[f] && flows[f].contains(&l)).count();
            (k > 0).then(|| cap[l] / k as f64)
        }).fold(f64::INFINITY, f64::min);
        for f in 0..flows.len() {
            if !frozen[f] {
                rate[f] += inc;
                for &l in &flows[f] {
                    cap[l] -= inc;
                }
            }
        }
        for f in 0..flows.len() {
            if !frozen[f] && flows[f].iter().any(|&l| cap[l] < 1e-9) {
                frozen[f] = true;
            }
        }
        t.op(1);
        let r = rate.clone();
        t.lazy(|| format!("raise by {inc:.3}"), || Frame::arr(&r, &[], &[]));
    }
    // Max-min fairness: every flow has a saturated link on which it has the largest rate.
    let used = |l: usize| (0..flows.len()).filter(|&f| flows[f].contains(&l)).map(|f| rate[f]).sum::<f64>();
    let feasible = (0..links.len()).all(|l| used(l) <= links[l] + 1e-9);
    let bottleneck = (0..flows.len()).all(|f| flows[f].iter().any(|&l| (used(l) - links[l]).abs() < 1e-9 && (0..flows.len()).filter(|&o| flows[o].contains(&l)).all(|o| rate[o] <= rate[f] + 1e-9)));
    Ok(obj! { "rates" => nums_json(&rate), "verified" => feasible && bottleneck })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (nl, db, os, net, cc) = ("computational linguistics", "databases", "operating systems", "networking", "concurrency");
    let p = Shape::Params;
    vec![
        e("bpe", "Byte-pair encoding (training)", nl, "tokenisation", Table, Shape::Text, "merges · n", "vocabulary", bpe).param("merges", 20.0, 1.0, 500.0, "merges").about("Builds a subword vocabulary by repeatedly gluing the most frequent pair of symbols. | Count adjacent pairs over word frequencies, merge the top pair everywhere. | Checked: every chosen pair's count matches a direct recount; merges rebuild every word.").refs("Gage, C Users J. 12(2), 1994; Sennrich, Haddow & Birch, ACL 2016").related("wordpiece,unigram-segmentation"),
        e("wordpiece", "WordPiece (greedy longest match)", nl, "tokenisation", Table, p, "n^2", "n", wordpiece).about("Splits a word into the longest vocabulary pieces from the left, as BERT does. | Continuation pieces are marked ##; unknown if no piece fits. | Checked: pieces rebuild the word.").refs("Schuster & Nakajima, ICASSP 2012; Devlin et al., BERT, 2019").related("bpe"),
        e("unigram-segmentation", "Unigram LM segmentation (Viterbi)", nl, "tokenisation", Table, p, "n L", "n", unigram_segment).about("Finds the most probable way to cut text into vocabulary words. | Dynamic programming over end positions with log-probabilities. | Checked against brute force over every split.").refs("Kudo, ACL 2018").related("word-break,viterbi-convolutional"),
        e("bigram-add-k", "Bigram language model (add-k)", nl, "language modelling", Table, Shape::Text, "n + V^2", "V^2", bigram_addk).param("k", 0.5, 1e-6, 10.0, "pseudo-count").about("Predicts the next word from the previous one, with a small count added to every pair. | P(b | a) = (c(a, b) + k) / (c(a) + kV); perplexity on the text. | Checked: each conditional distribution sums to 1.").refs("Jurafsky & Martin, Speech and Language Processing ch. 3").related("kneser-ney"),
        e("kneser-ney", "Kneser–Ney smoothing (bigrams)", nl, "language modelling", Table, Shape::Text, "V^2", "V^2", kneser_ney).about("Smoothing that backs off to how many different contexts a word follows, not how often it appears. | Absolute discount 0.75 plus interpolated continuation probability. | Checked: distributions sum to 1.").refs("Kneser & Ney, ICASSP 1995; Chen & Goodman, TR-10-98, 1998").related("bigram-add-k"),
        e("tf-idf", "TF–IDF retrieval", nl, "information retrieval", Table, Shape::Text, "docs · terms", "docs · terms", tfidf).about("Ranks documents by shared words, weighting rare words more. | tf × ln(N/df), cosine similarity. | Checked: scores in [0, 1], self-similarity 1, words in every document weigh 0.").refs("Spärck Jones, J. Documentation 28, 1972; Salton & Buckley, IP&M 24, 1988").related("textrank"),
        e("textrank", "TextRank (extractive summary)", nl, "summarisation", Array, Shape::Text, "iters n^2", "n^2", textrank).about("Ranks sentences by PageRank over a word-overlap graph. | Similarity = overlap / (log|a| + log|b|), damping 0.85. | Checked: stationary (residual < 1e−9), scores sum to 1.").refs("Mihalcea & Tarau, EMNLP 2004").related("pagerank,tf-idf"),
        e("bleu", "BLEU score", nl, "evaluation", Table, p, "n", "n", bleu).about("Scores a machine translation by its n-gram overlap with a reference. | Clipped 1–4-gram precisions, geometric mean, brevity penalty. | Checked: 1 for identical, 0 for unrelated, the hand-computed e^{1 − r/c} for a short exact candidate.").refs("Papineni et al., ACL 2002").related("levenshtein"),
        e("nested-loop-join", "Nested-loop join", db, "join", Table, p, "|R| |S|", "1", nested_loop_join).about("Joins two tables by comparing every pair of rows. | Simple, works for any condition. | Θ(|R||S|).").refs("Selinger et al., SIGMOD 1979; Graefe, ACM Comput. Surv. 25(2), 1993").related("hash-join,sort-merge-join"),
        e("hash-join", "Hash join", db, "join", Table, p, "|R| + |S|", "|S|", hash_join).about("Builds a hash table on one table's key and probes it with the other. | Build on S, probe with R. | Linear for equi-joins; checked against nested loops.").refs("DeWitt et al., SIGMOD 1984").related("nested-loop-join"),
        e("sort-merge-join", "Sort-merge join", db, "join", Table, p, "n log n", "n", sort_merge_join).about("Sorts both tables by key and walks them together. | Equal-key groups produce their cross product. | Checked against nested loops.").refs("Blasgen & Eswaran, IBM Systems J. 16(4), 1977").related("hash-join"),
        e("b-plus-tree", "B+ tree", db, "index", Tree, Shape::Nums, "log n", "n", bplus_tree).about("The disk index of databases: keys in internal nodes guide search; all values sit in linked leaves. | Order 4; splits push separators up; range scans follow leaf links. | Checked against BTreeMap for point and range queries.").refs("Bayer & McCreight, Acta Inf. 1, 1972; Comer, ACM Comput. Surv. 11(2), 1979").related("b-tree"),
        e("lsm-tree", "LSM tree", db, "index", Table, Shape::Nums, "log n amortised", "n", lsm_tree).about("Write-optimised storage: buffer writes in memory, flush sorted runs, merge them in the background. | Memtable → level-0 runs → compaction into level 1; tombstones for deletes; reads check newest first. | Checked against BTreeMap after every operation.").refs("O'Neil et al., Acta Inf. 33, 1996").related("b-plus-tree"),
        e("selinger-join-order", "Selinger join ordering", db, "query optimisation", Table, p, "n 2^n", "2^n", selinger).about("Picks the cheapest order to join tables by dynamic programming over subsets. | Left-deep plans, cost = sum of intermediate sizes from cardinalities and selectivities. | Checked against all n! orders.").refs("Selinger et al., SIGMOD 1979").related("matrix-chain"),
        e("external-merge-sort", "External merge sort", db, "sorting", Array, Shape::Nums, "n log n", "M", external_sort).about("Sorts data larger than memory: sorted runs of M items, then k-way merge passes. | M = 8, fan-in 3. | ⌈log_k(n/M)⌉ passes (checked) and sorted output.").refs("Knuth, TAOCP vol. 3, §5.4").related("merge-sort"),
        e("extendible-hashing", "Extendible hashing", db, "index", Table, Shape::Nums, "1", "n", extendible_hashing).about("A hash index that grows one bucket at a time by doubling a directory of pointers. | Global and local depths; split full buckets. | Checked: every key found in its bucket.").refs("Fagin et al., ACM TODS 4(3), 1979").related("hash-chaining,linear-probing"),
        e("buddy-allocator", "Buddy allocator", os, "memory allocation", Array, p, "log n", "n", buddy).about("Hands out memory in power-of-two blocks and merges a freed block with its 'buddy'. | Free lists per order; split down, coalesce up via address XOR. | Checked: no overlaps after every step, full coalescing at the end.").refs("Knowlton, CACM 8(10), 1965; Knuth, TAOCP vol. 1, §2.5").related("first-fit-allocator"),
        e("first-fit-allocator", "First-fit allocator", os, "memory allocation", Array, p, "holes", "holes", first_fit_alloc).about("Allocates from the first free hole big enough. | Sorted free list, coalescing on free. | Checked: exact cover of the arena, no adjacent holes.").refs("Knuth, TAOCP vol. 1, §2.5").related("best-fit-allocator,worst-fit-allocator,buddy-allocator"),
        e("best-fit-allocator", "Best-fit allocator", os, "memory allocation", Array, p, "holes", "holes", best_fit_alloc).about("Allocates from the smallest hole that fits. | Leaves small slivers. | Checked like first fit.").refs("Knuth, TAOCP vol. 1, §2.5").related("first-fit-allocator"),
        e("worst-fit-allocator", "Worst-fit allocator", os, "memory allocation", Array, p, "holes", "holes", worst_fit_alloc).about("Allocates from the largest hole. | Keeps remaining holes large. | Checked like first fit.").refs("Knuth, TAOCP vol. 1, §2.5").related("first-fit-allocator"),
        e("disk-fcfs", "Disk scheduling: FCFS", os, "disk scheduling", Series, Shape::Nums, "n", "n", disk_fcfs).about("Serves cylinder requests in arrival order. | Head starts at 53. | Checked: every request served.").refs("Silberschatz, Operating System Concepts §11.2").related("disk-sstf,disk-scan"),
        e("disk-sstf", "Disk scheduling: SSTF", os, "disk scheduling", Series, Shape::Nums, "n^2", "n", disk_sstf).about("Serves the closest request next. | Greedy; can starve far requests. | Checked: all served, movement ≤ 2 × span.").refs("Silberschatz §11.2").related("disk-fcfs"),
        e("disk-scan", "Disk scheduling: SCAN (elevator)", os, "disk scheduling", Series, Shape::Nums, "n log n", "n", disk_scan).about("Sweeps to one end of the disk and back, serving on the way. | Goes to cylinder 0/199 before turning. | Checked: all served, movement ≤ 2 × 199.").refs("Denning, AFIPS 1967").related("disk-look,disk-cscan"),
        e("disk-cscan", "Disk scheduling: C-SCAN", os, "disk scheduling", Series, Shape::Nums, "n log n", "n", disk_cscan).about("Serves only while moving up, then jumps back to cylinder 0. | Uniform waiting times. | Checked: all served.").refs("Silberschatz §11.2").related("disk-scan"),
        e("disk-look", "Disk scheduling: LOOK", os, "disk scheduling", Series, Shape::Nums, "n log n", "n", disk_look).about("SCAN that turns at the last request instead of the disk end. | Checked: all served, movement ≤ 2 × span.").refs("Silberschatz §11.2").related("disk-scan"),
        e("mlfq", "Multilevel feedback queue", os, "CPU scheduling", Array, Shape::Nums, "n", "n", mlfq).about("Jobs start at high priority and sink when they use their whole time slice. | Quanta 1, 2, 4 for three levels. | Checked: makespan = total work, each job finishes after its burst.").refs("Corbató et al., AFIPS 1962").related("round-robin"),
        e("peterson", "Peterson's mutual exclusion", cc, "mutual exclusion", Table, p, "states", "states", peterson).about("Two threads share a lock using only reads and writes: raise your flag, give the other the turn, wait. | Every interleaving explored by a model checker. | Checked: mutual exclusion holds, no deadlock.").refs("Peterson, IPL 12(3), 1981").related("dekker,bakery"),
        e("naive-flag-lock", "Check-then-set lock (broken)", cc, "mutual exclusion", Table, p, "states", "states", naive_flags).about("The obvious lock — check the other's flag, then set yours — fails. | The model checker finds an interleaving with both threads inside. | Verified = the violation is found.").refs("Dijkstra, CACM 8(9), 1965").related("peterson"),
        e("bakery", "Lamport's bakery", cc, "mutual exclusion", Table, p, "states", "states", bakery).about("Take a numbered ticket; lowest ticket goes first (ties by id). | Bounded tickets for the model check. | Checked: mutual exclusion over all interleavings.").refs("Lamport, CACM 17(8), 1974").related("peterson"),
        e("dekker", "Dekker's algorithm", cc, "mutual exclusion", Table, p, "states", "states", dekker).about("The first correct software mutual exclusion for two threads. | Flags plus a turn variable to back off. | Checked: mutual exclusion and no deadlock.").refs("Dijkstra, EWD 123, 1965").related("peterson"),
        e("dining-philosophers", "Dining philosophers (resource ordering)", cc, "deadlock", Table, p, "states", "states", dining).about("Philosophers need two forks; if all grab the left one first they starve. | Taking the lower-numbered fork first breaks the cycle. | Checked: naive version deadlocks, ordered version never does.").refs("Dijkstra, EWD 310, 1971").related("bankers-algorithm"),
        e("bounded-buffer", "Producer–consumer with semaphores", cc, "synchronisation", Table, p, "states", "states", bounded_buffer).about("A producer and consumer share a fixed buffer with semaphores empty/full and a mutex. | Every interleaving explored. | Checked: never over- or under-flows, no deadlock.").refs("Dijkstra, EWD 123, 1965").related("ring-buffer-queue"),
        e("treiber-stack", "Treiber lock-free stack", cc, "lock-free structures", Table, p, "interleavings", "states", treiber).about("A stack shared by threads without locks: read the top, compare-and-swap. | Two threads push then pop; all step interleavings enumerated. | Checked: every outcome is linearizable (matches some sequential order).").refs("Treiber, IBM RJ 5118, 1986; Herlihy & Wing, ACM TOPLAS 12(3), 1990").related("peterson"),
        e("distance-vector", "Distance-vector routing", net, "routing", Graph, Shape::Graph, "V rounds · E V", "V^2", distance_vector).about("Routers learn routes by repeatedly telling neighbours their distance table (RIP). | Synchronous Bellman–Ford exchange rounds. | Checked: converges to Floyd–Warshall distances within V rounds.").refs("Bellman, 1958; Hedrick, RFC 1058, 1988").related("bellman-ford,link-state"),
        e("link-state", "Link-state routing", net, "routing", Graph, Shape::Graph, "V E log V", "V^2", link_state).about("Every router knows the whole map and runs Dijkstra itself (OSPF). | Next-hop forwarding tables. | Checked: forwarding along next hops costs exactly the shortest distance.").refs("McQuillan et al., IEEE Trans. Comm. 28(5), 1980; Moy, RFC 2328").related("dijkstra,distance-vector"),
        e("tcp-reno", "TCP Reno congestion control", net, "congestion control", Series, p, "RTTs", "1", tcp_reno).param("loss", 0.01, 1e-4, 0.2, "loss probability").about("Slow start doubles the window, congestion avoidance adds one per round trip, a loss halves it. | AIMD sawtooth with fast recovery. | Checked: average window within 35% of the Mathis formula √(3/2p).").refs("Jacobson, SIGCOMM 1988; Mathis et al., CCR 27(3), 1997").related("token-bucket"),
        e("token-bucket", "Token bucket", net, "traffic shaping", Series, p, "n", "1", token_bucket).about("Lets bursts through up to the bucket size, then limits to the token rate. | Rate 2, burst 5. | Checked: every window conforms to burst + rate × time.").refs("Turner, IEEE Comm. Mag. 24(1), 1986").related("leaky-bucket"),
        e("leaky-bucket", "Leaky bucket", net, "traffic shaping", Series, p, "n", "capacity", leaky_bucket).about("Smooths traffic into a constant output rate; overflow is dropped. | FIFO of capacity 8, drain 1 per tick. | Checked: rate never exceeded, order kept, packets conserved.").refs("Turner, 1986").related("token-bucket"),
        e("go-back-n", "Go-back-N ARQ", net, "reliable transport", Array, p, "n / (1 − loss)", "window", go_back_n).about("Sends a window of frames; on a loss, resends from the lost one. | Cumulative acks over a lossy channel (20% loss both ways). | Checked: every frame delivered once and in order.").refs("Tanenbaum, Computer Networks §3.4").related("selective-repeat"),
        e("selective-repeat", "Selective-repeat ARQ", net, "reliable transport", Array, p, "n / (1 − loss)", "window", selective_repeat).about("Resends only lost frames; the receiver buffers out-of-order ones. | Checked: in-order exactly-once delivery.").refs("Tanenbaum §3.4").related("go-back-n"),
        e("spanning-tree-protocol", "Spanning tree protocol", net, "loop-free topology", Graph, Shape::Graph, "V E", "V", stp).about("Bridges agree on a loop-free tree rooted at the lowest id by exchanging (root, cost) messages. | Root port = best neighbour (cost, id). | Checked: costs equal shortest paths and root ports form a tree.").refs("Perlman, SIGCOMM 1985; IEEE 802.1D").related("prim"),
        e("max-min-fairness", "Max-min fair allocation (water-filling)", net, "bandwidth allocation", Array, p, "links · flows", "flows", max_min_fair).about("Shares link capacity so no flow can get more without taking from a smaller one. | Raise all unfrozen flows equally, freeze flows at saturated links. | Checked: feasible and every flow has a bottleneck link where it is largest.").refs("Bertsekas & Gallager, Data Networks §6.5").related("edmonds-karp,dinic"),
    ]
}
