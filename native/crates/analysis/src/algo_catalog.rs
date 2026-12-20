//! The bulk catalogue (ROADMAP 6u round two): algorithms listed in compact `.algocat` files —
//! names, aliases, family, problem, complexity, references, a description and an optional
//! step-language body — so community lists of hundreds of thousands or millions of algorithms
//! can be imported without one JSON object each. Entries without a body are "catalogued, not
//! runnable yet"; entries with a body run through the step language like user JSON entries.
//!
//! Format (UTF-8, one algorithm per line, fields separated by TAB, `#` starts a comment line):
//!
//! ```text
//! #algocat 1
//! id  name  aliases;…  family  problem  time  space  refs;…  description  [step-language body]  [kind]  [shape]
//! ```
//!
//! Trailing fields may be left out (columns 10–11 default to `array` / `numbers`). In the body, `\n`
//! stands for a newline and `\t` for a tab.
//!
//! Storage is one text arena plus fixed-size row records (no per-entry heap objects), and the
//! search index is a sorted vocabulary of token slices with flat posting lists, so a million
//! entries take tens of megabytes and a prefix query is two binary searches plus a merge.

use super::{e, Entry, Imp, Kind, Shape};

const FIELDS: usize = 12;

#[derive(Clone, Copy)]
struct Row {
    off: u32,
    len: [u16; FIELDS],
}

pub struct Catalog {
    buf: String,
    rows: Vec<Row>,
    /// Row indices sorted lexicographically by exact ID (field 0) for O(log N) exact `find()`.
    id_order: Vec<u32>,
    /// Sorted unique tokens as (offset, length) into `buf`.
    vocab: Vec<(u32, u16)>,
    /// postings[start[k]..start[k + 1]] = sorted rows containing token k.
    start: Vec<u32>,
    postings: Vec<u32>,
    pub sources: Vec<String>,
    pub errors: Vec<String>,
}

fn is_tok(c: char) -> bool {
    c.is_alphanumeric()
}

impl Catalog {
    pub fn empty() -> Catalog {
        Catalog { buf: String::new(), rows: vec![], id_order: vec![], vocab: vec![], start: vec![0], postings: vec![], sources: vec![], errors: vec![] }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Bytes held (arena, rows, index).
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity()
            + self.rows.capacity() * std::mem::size_of::<Row>()
            + self.id_order.capacity() * 4
            + self.vocab.capacity() * 8
            + self.start.capacity() * 4
            + self.postings.capacity() * 4
    }

    fn field(&self, r: usize, f: usize) -> &str {
        let row = self.rows[r];
        let mut o = row.off as usize;
        for k in 0..f {
            o += row.len[k] as usize;
        }
        &self.buf[o..o + row.len[f] as usize]
    }

    /// Add the lines of one `.algocat` text (call [`Catalog::index`] afterwards).
    pub fn add_text(&mut self, text: &str, source: &str) {
        self.sources.push(source.to_string());
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fs: Vec<&str> = line.split('\t').collect();
            if fs.len() < 2 || fs[0].trim().is_empty() || fs[1].trim().is_empty() {
                if self.errors.len() < 100 {
                    self.errors.push(format!("{source}:{}: needs at least an id and a name", ln + 1));
                }
                continue;
            }
            fs.truncate(FIELDS);
            if fs.iter().any(|f| f.len() > u16::MAX as usize) || self.buf.len() + line.len() > u32::MAX as usize {
                if self.errors.len() < 100 {
                    self.errors.push(format!("{source}:{}: field too long", ln + 1));
                }
                continue;
            }
            let off = self.buf.len() as u32;
            let mut len = [0u16; FIELDS];
            for (k, f) in fs.iter().enumerate() {
                let f = if k != 9 { f.trim() } else { f };
                self.buf.push_str(f);
                len[k] = f.len() as u16;
            }
            self.rows.push(Row { off, len });
        }
    }

    /// Build the token index over id, name, aliases, family and problem.
    pub fn index(&mut self) {
        let mut pairs: Vec<(u32, u16, u32)> = Vec::with_capacity(self.rows.len() * 6);
        let mut lower = String::with_capacity(self.buf.len());
        // Lower-cased copy of the searchable fields lives at the end of the arena so tokens can
        // point into it; it is appended once.
        let base = self.buf.len();
        for r in 0..self.rows.len() {
            let row_start = base + lower.len();
            for f in 0..5 {
                for ch in self.field(r, f).chars() {
                    for lc in ch.to_lowercase() {
                        lower.push(if is_tok(lc) { lc } else { ' ' });
                    }
                }
                lower.push(' ');
            }
            let seg = &lower[row_start - base..];
            let mut k = 0;
            let bytes = seg.as_bytes();
            while k < bytes.len() {
                while k < bytes.len() && bytes[k] == b' ' {
                    k += 1;
                }
                let s = k;
                while k < bytes.len() && bytes[k] != b' ' {
                    k += 1;
                }
                if k > s && k - s <= u16::MAX as usize {
                    pairs.push(((row_start + s) as u32, (k - s) as u16, r as u32));
                }
            }
        }
        self.buf.push_str(&lower);
        drop(lower);
        let buf = self.buf.as_bytes();
        let tok = |p: &(u32, u16, u32)| &buf[p.0 as usize..p.0 as usize + p.1 as usize];
        pairs.sort_unstable_by(|a, b| tok(a).cmp(tok(b)).then(a.2.cmp(&b.2)));
        self.vocab.clear();
        self.start = vec![0];
        self.postings = Vec::with_capacity(pairs.len());
        let mut last: Option<&[u8]> = None;
        for p in &pairs {
            let t = tok(p);
            if last != Some(t) {
                if last.is_some() {
                    self.start.push(self.postings.len() as u32);
                }
                self.vocab.push((p.0, p.1));
                last = Some(t);
            }
            if self.postings.len() as u32 == *self.start.last().unwrap() || *self.postings.last().unwrap() != p.2 {
                self.postings.push(p.2);
            }
        }
        if last.is_some() {
            self.start.push(self.postings.len() as u32);
        }
        // Build exact sorted-ID index for O(log N) `Catalog::find`.
        let buf = self.buf.as_bytes();
        let rows = &self.rows;
        self.id_order = (0..rows.len() as u32).collect();
        self.id_order.sort_unstable_by(|&a, &b| {
            let ra = rows[a as usize];
            let rb = rows[b as usize];
            let sa = &buf[ra.off as usize..ra.off as usize + ra.len[0] as usize];
            let sb = &buf[rb.off as usize..rb.off as usize + rb.len[0] as usize];
            sa.cmp(sb).then(a.cmp(&b))
        });
        self.id_order.shrink_to_fit();
        self.vocab.shrink_to_fit();
        self.postings.shrink_to_fit();
        self.buf.shrink_to_fit();
    }

    pub fn parse(text: &str, source: &str) -> Catalog {
        let mut c = Catalog::empty();
        c.add_text(text, source);
        c.index();
        c
    }

    /// Load every `*.algocat` file in a folder.
    pub fn load(dir: &std::path::Path) -> Catalog {
        let mut c = Catalog::empty();
        let mut files: Vec<_> = std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "algocat")).collect()).unwrap_or_default();
        files.sort();
        for f in files {
            match std::fs::read_to_string(&f) {
                Ok(t) => c.add_text(&t, &f.display().to_string()),
                Err(e) => c.errors.push(format!("{}: {e}", f.display())),
            }
        }
        c.index();
        c
    }

    fn tok_str(&self, k: usize) -> &[u8] {
        let (o, l) = self.vocab[k];
        &self.buf.as_bytes()[o as usize..o as usize + l as usize]
    }

    /// Rows whose tokens start with `w` (sorted, deduplicated).
    fn prefix_rows(&self, w: &[u8]) -> Vec<u32> {
        let lo = self.vocab.partition_point(|_| false);
        let a = lo + self.vocab[lo..].partition_point(|&(o, l)| &self.buf.as_bytes()[o as usize..o as usize + l as usize] < w);
        let b = a + self.vocab[a..].partition_point(|&(o, l)| self.buf.as_bytes()[o as usize..o as usize + l as usize].starts_with(w));
        if b == a + 1 {
            return self.postings[self.start[a] as usize..self.start[a + 1] as usize].to_vec();
        }
        let mut v: Vec<u32> = (a..b).flat_map(|k| self.postings[self.start[k] as usize..self.start[k + 1] as usize].iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Entries matching every word of the query by token prefix; entries whose name starts with
    /// the query come first. Returns (total matches, the requested page of row numbers).
    pub fn search(&self, q: &str, offset: usize, limit: usize) -> (usize, Vec<usize>) {
        let words: Vec<String> = q.to_lowercase().split(|c: char| !is_tok(c)).filter(|w| !w.is_empty()).map(String::from).collect();
        if words.is_empty() {
            let n = self.rows.len();
            return (n, (offset.min(n)..(offset + limit).min(n)).collect());
        }
        let mut lists: Vec<Vec<u32>> = words.iter().map(|w| self.prefix_rows(w.as_bytes())).collect();
        lists.sort_by_key(|l| l.len());
        let mut acc = lists[0].clone();
        for l in &lists[1..] {
            let mut out = Vec::with_capacity(acc.len().min(l.len()));
            let (mut i, mut j) = (0, 0);
            while i < acc.len() && j < l.len() {
                match acc[i].cmp(&l[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        out.push(acc[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            acc = out;
            if acc.is_empty() {
                break;
            }
        }
        let ql = q.trim().to_lowercase();
        let (mut first, rest): (Vec<u32>, Vec<u32>) = acc.iter().partition(|&&r| self.field(r as usize, 1).to_lowercase().starts_with(&ql));
        let total = first.len() + rest.len();
        first.extend(rest);
        (total, first.into_iter().skip(offset).take(limit).map(|r| r as usize).collect())
    }

    /// Exact lookup by algorithm ID using binary search over sorted IDs.
    pub fn find(&self, id: &str) -> Option<usize> {
        if self.id_order.len() != self.rows.len() {
            return (0..self.rows.len()).find(|&r| self.field(r, 0) == id);
        }
        let idx = self.id_order.binary_search_by(|&r| self.field(r as usize, 0).cmp(id)).ok()?;
        Some(self.id_order[idx] as usize)
    }

    pub fn runnable(&self, r: usize) -> bool {
        !self.field(r, 9).trim().is_empty()
    }

    /// Encode an `Entry` into a single `.algocat` tab-separated line preserving `kind` and `shape`.
    pub fn encode_entry(x: &Entry) -> String {
        let clean = |s: &str| s.replace('\t', " ").replace(['\r', '\n'], " ");
        let body = match &x.imp {
            Imp::Dsl(b) => b.replace('\\', "\\\\").replace('\t', "\\t").replace('\r', "").replace('\n', "\\n"),
            _ => String::new(),
        };
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            clean(&x.id),
            clean(&x.name),
            clean(&x.aliases.join(";")),
            clean(&x.family),
            clean(&x.problem),
            clean(&x.time),
            clean(&x.space),
            clean(&x.refs.join(";")),
            clean(&x.about[0]),
            body,
            x.kind.name(),
            x.shape.name(),
        )
    }

    /// The row as a registry entry: step-language body → runnable, otherwise catalogued only.
    pub fn entry(&self, r: usize) -> Entry {
        let s = |f: usize| self.field(r, f).to_string();
        let kind = Kind::parse(self.field(r, 10)).unwrap_or(Kind::Array);
        let shape = Shape::parse(self.field(r, 11)).unwrap_or(Shape::Nums);
        let mut x = e(
            self.field(r, 0),
            self.field(r, 1),
            if s(3).is_empty() { "other" } else { self.field(r, 3) },
            self.field(r, 4),
            kind,
            shape,
            if s(5).is_empty() { "?" } else { self.field(r, 5) },
            if s(6).is_empty() { "?" } else { self.field(r, 6) },
            |_, _| Err("catalogued, not runnable yet".into()),
        );
        x = x.alias(&s(2).replace(';', ",")).refs(&s(7));
        x.about = [s(8), String::new(), String::new()];
        let raw_body = self.field(r, 9);
        let mut body = String::with_capacity(raw_body.len());
        let mut chars = raw_body.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => body.push('\n'),
                    Some('t') => body.push('\t'),
                    Some('\\') => body.push('\\'),
                    Some(other) => {
                        body.push('\\');
                        body.push(other);
                    }
                    None => body.push('\\'),
                }
            } else {
                body.push(ch);
            }
        }
        x.imp = if body.trim().is_empty() { Imp::Stub } else { Imp::Dsl(body) };
        x.source = format!("catalogue: {}", self.sources.last().map(String::as_str).unwrap_or(""));
        x
    }

    pub fn status(&self, r: usize) -> &'static str {
        if self.runnable(r) { "step language" } else { "catalogued, not runnable yet" }
    }

    pub fn id(&self, r: usize) -> &str {
        self.field(r, 0)
    }
    pub fn name(&self, r: usize) -> &str {
        self.field(r, 1)
    }
    pub fn family(&self, r: usize) -> &str {
        self.field(r, 3)
    }
    pub fn problem(&self, r: usize) -> &str {
        self.field(r, 4)
    }
    pub fn tokens(&self) -> usize {
        self.vocab.len()
    }
    pub fn token(&self, k: usize) -> String {
        String::from_utf8_lossy(self.tok_str(k)).into_owned()
    }
}

/// A synthetic catalogue of `n` entries (for scale tests and the benchmark command).
pub fn synthetic(n: usize) -> String {
    let fams = ["sorting", "graphs", "strings", "numerical", "geometry", "optimisation", "machine learning", "cryptography"];
    let words = ["fast", "adaptive", "parallel", "randomised", "streaming", "incremental", "approximate", "distributed", "dynamic", "succinct", "external", "online", "quantum", "greedy", "recursive", "iterative"];
    let nouns = ["sort", "search", "tree", "heap", "flow", "match", "hash", "filter", "solver", "sketch", "index", "walk", "cover", "cut", "path", "scan"];
    let mut s = String::with_capacity(n * 110);
    s.push_str("#algocat 1\n");
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for k in 0..n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let (a, b, f) = (words[(x % 16) as usize], nouns[((x >> 8) % 16) as usize], fams[((x >> 16) % 8) as usize]);
        s.push_str(&format!("cat-{k}\t{a} {b} {k}\t{b}-{k}\t{f}\t{b}\tn log n\tn\tSynthetic {k}\tA generated catalogue entry.\n"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_search() {
        let t = "#algocat 1\nfoo-sort\tFoo sort\tfoosort;fs\tsorting\tsort\tn^2\t1\tDoe 1999\tSorts by foo.\nbar-tree\tBar tree\t\tdata structures\tordered set\tlog n\tn\t\t\t\nrun-max\tMaximum (catalogued program)\t\tsearching\tmaximum\tn\t1\t\tThe largest.\tlet m = a[0]\\nfor i = 1 to n\\n  if a[i] > m\\n    m = a[i]\\n  end\\nend\\nreturn m\nbroken\n";
        let c = Catalog::parse(t, "test.algocat");
        assert_eq!(c.len(), 3);
        assert_eq!(c.errors.len(), 1);
        assert_eq!(c.search("foo", 0, 10).1, vec![0]);
        assert_eq!(c.search("FS", 0, 10).1, vec![0]);
        assert_eq!(c.search("tree bar", 0, 10).1, vec![1]);
        assert_eq!(c.search("sort", 0, 10).0, 1);
        assert_eq!(c.search("nothing", 0, 10).0, 0);
        assert!(!c.runnable(0));
        assert_eq!(c.status(1), "catalogued, not runnable yet");
        let x = c.entry(2);
        let r = super::super::run(&x, &super::super::Input::nums(&[3.0, 9.0, 2.0]), 10);
        assert_eq!(r.out.unwrap().get("result").and_then(modeldive_core::Json::as_f64), Some(9.0));
        assert_eq!(c.entry(0).aliases, vec!["foosort", "fs"]);
        assert_eq!(c.find("bar-tree"), Some(1));
    }

    #[test]
    fn find_exact_binary_search_and_kind_shape_roundtrip() {
        // 120 IDs sharing the exact prefix "sort" (would fail a 64-entry prefix scan).
        let mut text = String::from("#algocat 1\n");
        for i in 0..120 {
            text.push_str(&format!("sort-{i:03}\tSort {i}\t\tsorting\tsort\tn log n\tn\t\tDesc {i}\t\tgraph\tgraph\n"));
        }
        text.push_str("sort\tExact Sort\t\tsorting\tsort\tn log n\tn\t\tExact id\t\tplane\tpoints\n");
        let c = Catalog::parse(&text, "colliding.algocat");
        assert_eq!(c.find("sort"), Some(120));
        assert_eq!(c.find("sort-119"), Some(119));
        assert_eq!(c.find("sort-missing"), None);
        let e120 = c.entry(120);
        assert_eq!(e120.kind, Kind::Points);
        assert_eq!(e120.shape, Shape::Points);
        // Round-trip via encode_entry preserves kind & shape.
        let encoded = format!("#algocat 1\n{}\n", Catalog::encode_entry(&e120));
        let c2 = Catalog::parse(&encoded, "rt.algocat");
        let rt = c2.entry(0);
        assert_eq!(rt.id, "sort");
        assert_eq!(rt.kind, Kind::Points);
        assert_eq!(rt.shape, Shape::Points);
    }

    #[test]
    fn scale_100k() {
        let t0 = std::time::Instant::now();
        let c = Catalog::parse(&synthetic(100_000), "synthetic");
        let build = t0.elapsed();
        assert_eq!(c.len(), 100_000);
        let t1 = std::time::Instant::now();
        let (n, page) = c.search("parallel heap", 0, 50);
        let q = t1.elapsed();
        assert!(n > 0 && page.len() <= 50);
        for &r in &page {
            assert!(c.name(r).contains("parallel") && c.name(r).contains("heap"));
        }
        assert_eq!(c.search("cat 99999", 0, 5).1.first().map(|&r| c.id(r)), Some("cat-99999"));
        eprintln!("100k: build {build:?}, query {q:?}, {} MB", c.memory_bytes() / 1_000_000);
    }

    /// The 1M-entry benchmark (run with --ignored): writes the file, loads it, times queries.
    #[test]
    #[ignore]
    fn scale_1m_file() {
        let dir = std::env::var("MODELDIVE_ALGOCAT_DIR").unwrap_or_else(|_| std::env::temp_dir().display().to_string());
        let path = std::path::Path::new(&dir).join("synthetic-1m.algocat");
        std::fs::write(&path, synthetic(1_000_000)).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let t0 = std::time::Instant::now();
        let c = Catalog::load(path.parent().unwrap());
        let load = t0.elapsed();
        assert!(c.len() >= 1_000_000);
        let mut worst = std::time::Duration::ZERO;
        for q in ["parallel heap", "sort", "quantum walk 77", "cat 999999", "zzz", "greedy cut", "s"] {
            let t = std::time::Instant::now();
            let (n, page) = c.search(q, 0, 50);
            let d = t.elapsed();
            worst = worst.max(d);
            eprintln!("query {q:?}: {n} matches, {} shown, {d:?}", page.len());
        }
        eprintln!("1M file {} MB, load+index {load:?}, memory {} MB, tokens {}, worst query {worst:?}", size / 1_000_000, c.memory_bytes() / 1_000_000, c.tokens());
        std::fs::remove_file(&path).ok();
    }
}
