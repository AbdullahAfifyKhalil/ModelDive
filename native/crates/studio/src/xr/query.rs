//! Round eight: questions the tokenization and embedding spaces ask the app, answered on a
//! worker (catalog capabilities `spaces.tokenize`, `spaces.vocabulary`, `spaces.embedding`; all
//! read-only, so a paired headset may ask them while you type — no run, no scene change).
//!
//! Tokenization: the text's tokens; for every word the BPE merges *across the word* in the
//! order the tokenizer applies them (lowest learned rank first), which pairs were left unmerged
//! and why (no such merge was learned); and the lattice of every vocabulary piece that matches a
//! stretch of the word, with the path the tokenizer took through it — the picture of a
//! SentencePiece / WordPiece segmentation as well as a BPE one. A second tokenizer (the
//! comparison model) is answered beside it when one is open.
//!
//! Vocabulary: an even sample of ids with each one's merge depth and the rank of its last merge
//! (earlier = more frequent in the training text): the forest.
//!
//! Embedding: nearest neighbours through an HNSW index (built once per model, in the
//! background, over a seeded 64-dimension random projection of the unit rows; candidates are
//! re-ranked by exact cosine on the real rows; until the index is ready the answer is the exact
//! scan), analogies a − b + c, directions a → b with the tokens furthest along them, what a
//! selection of tokens shares, a UMAP of a sample, and how far the comparison model agrees on
//! each token's neighbours.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use modeldive_analysis::{ann, manifold};
use modeldive_core::{obj, Json};
use modeldive_engine::tokenizer::Tokenizer;

use super::spaces::show;
use crate::catalog::spec::ActionSpec;
use crate::lang::mark;
use crate::Engine;

/// Dimensions of the random projection the index is built on.
pub const PROJ: usize = 64;
/// Candidates taken from the index before the exact re-rank.
const CANDIDATES: usize = 96;

pub fn specs() -> Vec<ActionSpec> {
    vec![
        ActionSpec::new("spaces.tokenize", "Tokenization space: tokenize", "Tokenize `text` with the open language model's tokenizer and explain it: tokens (id, text, bytes), per word the BPE merges across the word in the order applied (rank, parts), the adjacent pairs left unmerged, and the lattice of vocabulary pieces matching stretches of the word with the path taken. With `compare` also the comparison model's tokenizer.")
            .str("text", "The text.")
            .req()
            .bool("compare", "Also tokenize with the comparison model (when one is open).")
            .read_only(),
        ActionSpec::new("spaces.vocabulary", "Tokenization space: vocabulary forest", "An even sample of the vocabulary: per id its text, byte length, merge depth (height of its merge tree) and the rank of its last merge (lower = learned earlier = more frequent).").int("count", "How many ids (default 2000, at most 8000).").read_only(),
        ActionSpec::new("spaces.embedding", "Embedding space: ask", "Questions about the open language model's embedding table. op=neighbours (word or id, k): nearest tokens by cosine through an HNSW index; op=analogy (a, b, c, k): nearest to a − b + c; op=direction (from, to, k): the tokens furthest along and against the direction; op=select (ids): what a set of tokens shares; op=umap (count): a 3-D UMAP of a sample; op=compare (ids): neighbour agreement with the comparison model; op=align (count): the two models' shared tokens as two clouds in one frame (the comparison model's rows turned onto this model's by the best orthogonal map); op=neuron (layer, unit): the tokens an MLP neuron's output weights promote and suppress and the tokens its input weights read; op=status: the index.")
            .choice("op", "What to ask.", &["neighbours", "analogy", "direction", "select", "umap", "compare", "align", "neuron", "status"])
            .req()
            .str("word", "neighbours: a word (its first token).")
            .int("id", "neighbours: a token id.")
            .str("a", "analogy: a (as in a − b + c).")
            .str("b", "analogy: b.")
            .str("c", "analogy: c.")
            .str("from", "direction: start word.")
            .str("to", "direction: end word.")
            .list("ids", "select / compare / umap: token ids.")
            .int("layer", "neuron: the layer.")
            .int("unit", "neuron: the MLP neuron (its index in the intermediate layer).")
            .int("k", "How many results (default 8).")
            .int("count", "umap: sample size (default 4000, at most 12000).")
            .read_only()
            .long(),
        super::circuits::spec(),
    ]
}

/// The comparison model's engine (the app's "other" model), refreshed by the headset tick.
pub fn other() -> &'static Mutex<Option<(String, Arc<Engine>)>> {
    static O: OnceLock<Mutex<Option<(String, Arc<Engine>)>>> = OnceLock::new();
    O.get_or_init(|| Mutex::new(None))
}

/// Set when a question needed the comparison model's engine and it was not loaded: the headset
/// tick then asks the app to load it (it is not loaded just because Compare has it open).
pub static WANT_OTHER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn other_engine() -> Option<(String, Arc<Engine>)> {
    let o = other().lock().ok().and_then(|o| o.clone());
    if o.is_none() {
        WANT_OTHER.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    o
}

pub fn run(e: &Arc<Engine>, name: &str, args: &Json) -> Result<Json, String> {
    let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let n = |k: &str, d: usize| args.get(k).and_then(Json::as_f64).filter(|v| *v >= 0.0).map(|v| v as usize).unwrap_or(d);
    match name {
        "spaces.tokenize" => {
            let text = s("text");
            let mut out = tokenize(&e.tokenizer, &text);
            if args.get("compare").and_then(Json::as_bool) == Some(true) {
                if let Some((name, o)) = other_engine() {
                    let mut t = tokenize(&o.tokenizer, &text);
                    t.insert("model", name);
                    out.insert("other", t);
                }
            }
            Ok(out)
        }
        "spaces.vocabulary" => Ok(vocabulary(&e.tokenizer, n("count", 2000).clamp(16, 8000))),
        "spaces.embedding" => embedding(e, &s("op"), args),
        "spaces.circuits" => super::circuits::run(e, args),
        _ => Err(format!("{name} is not a spaces question")),
    }
}

// ---------------------------------------------------------------------------------------------
// Tokenization

fn is_word_start(raw: &str) -> bool {
    raw.starts_with('Ġ') || raw.starts_with('▁') || raw.starts_with('Ċ')
}

/// BPE across a whole word: start from its characters, always join the adjacent pair learned
/// earliest. Returns the steps (left symbol index at that moment, rank, joined text) and the
/// symbols left at the end.
pub fn word_merges(tok: &Tokenizer, word: &str) -> (Vec<(usize, usize, String)>, Vec<String>) {
    let mut sym: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    let mut steps = Vec::new();
    while sym.len() > 1 && steps.len() < 256 {
        let Some((rank, i)) = (0..sym.len() - 1).filter_map(|i| tok.merge_rank(&sym[i], &sym[i + 1]).map(|r| (r, i))).min() else { break };
        let text = format!("{}{}", sym[i], sym[i + 1]);
        steps.push((i, rank, text.clone()));
        sym[i] = text;
        sym.remove(i + 1);
    }
    (steps, sym)
}

/// Every vocabulary piece that matches a stretch of the word: (start char, end char, id).
pub fn lattice(tok: &Tokenizer, word: &str, cap: usize) -> Vec<(usize, usize, u32)> {
    let chars: Vec<char> = word.chars().collect();
    let mut out = Vec::new();
    for a in 0..chars.len() {
        let mut piece = String::new();
        for (b, c) in chars.iter().enumerate().skip(a).take(24) {
            piece.push(*c);
            if let Some(id) = tok.id(&piece) {
                out.push((a, b + 1, id));
                if out.len() >= cap {
                    return out;
                }
            }
        }
    }
    out
}

fn joins(c: char) -> bool {
    matches!(c as u32, 0x0620..=0x064A | 0x066E..=0x06D3 | 0x06FA..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08C7)
}

fn rtl(c: char) -> bool {
    matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF)
}

/// A word of a byte-level vocabulary as its real bytes: every stored character is the stand-in
/// of one byte (`Tokenizer::byte_char`). `None` when the word is not stored that way (its
/// stand-ins do not decode to different, valid text).
pub fn word_bytes(tok: &Tokenizer, word: &str) -> Option<Vec<u8>> {
    use std::sync::OnceLock;
    static MAPS: OnceLock<Mutex<HashMap<usize, Arc<HashMap<char, u8>>>>> = OnceLock::new();
    let key = tok as *const Tokenizer as usize;
    let map = {
        let mut m = MAPS.get_or_init(|| Mutex::new(HashMap::new())).lock().ok()?;
        if m.len() > 8 {
            m.clear();
        }
        m.entry(key).or_insert_with(|| Arc::new((0..=255u8).map(|b| (tok.byte_char(b), b)).collect())).clone()
    };
    let bytes: Vec<u8> = word.chars().map(|c| map.get(&c).copied()).collect::<Option<_>>()?;
    match std::str::from_utf8(&bytes) {
        Ok(t) if t != word => Some(bytes),
        _ => None,
    }
}

/// What a piece of a word (bytes `a..b` of it) reads as: its whole characters as themselves —
/// Arabic letters keep the form they have inside the word (a zero-width joiner on each side
/// where the word goes on with a joining letter) — and a character it holds only part of as
/// that character with the numbers of the bytes held (ع₁ = the first byte of ع).
pub fn piece_text(bytes: &[u8], a: usize, b: usize) -> String {
    let Ok(word) = std::str::from_utf8(bytes) else { return String::new() };
    const SUB: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
    let mut out = String::new();
    let mut prev: Option<char> = None;
    let mut chars = word.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let end = at + c.len_utf8();
        if end <= a {
            prev = Some(c);
            continue;
        }
        if at >= b {
            break;
        }
        let next = chars.peek().map(|x| x.1);
        if at >= a && end <= b {
            if out.is_empty() && at == a && joins(c) && prev.is_some_and(joins) {
                out.push('\u{200d}');
            }
            out.push(match c { ' ' => '␣', '\n' => '↵', c if c.is_control() => '·', c => c });
            if end == b && joins(c) && next.is_some_and(joins) {
                out.push('\u{200d}');
            }
        } else {
            // Part of a character: the character and which of its bytes.
            out.push(c);
            for k in a.max(at)..b.min(end) {
                out.push(SUB[(k - at + 1).min(9)]);
            }
        }
        prev = Some(c);
    }
    out
}

pub fn tokenize(tok: &Tokenizer, text: &str) -> Json {
    let text: String = text.chars().take(2000).collect();
    let ids = tok.encode_bare(&text);
    let raws: Vec<String> = ids.iter().map(|i| tok.token(*i).to_string()).collect();
    let tokens: Vec<Json> = ids.iter().zip(&raws).map(|(id, raw)| obj! { "id" => *id, "text" => readable(tok, *id), "bytes" => tok.decode(&[*id], false).len(), "chars" => raw.chars().count() }).collect();
    // Words: a token that starts with the space marker opens one.
    let mut words: Vec<(usize, usize)> = Vec::new();
    for (i, raw) in raws.iter().enumerate() {
        match words.last_mut() {
            Some(w) if !is_word_start(raw) && raw.chars().count() < 40 && !(raw.starts_with('<') && raw.ends_with('>')) && !(raws[w.1 - 1].starts_with('<') && raws[w.1 - 1].ends_with('>')) => w.1 = i + 1,
            _ => words.push((i, i + 1)),
        }
    }
    let has_merges = tok.merge_count() > 0;
    let wj: Vec<Json> = words
        .iter()
        .take(64)
        .map(|(a, b)| {
            let word: String = raws[*a..*b].concat();
            let (steps, left) = if has_merges { word_merges(tok, &word) } else { (Vec::new(), Vec::new()) };
            let agrees = has_merges && left == raws[*a..*b];
            // Pairs of final tokens no learned merge joins.
            let blocked: Vec<Json> = (*a..b.saturating_sub(1)).filter(|i| tok.merge_rank(&raws[*i], &raws[i + 1]).is_none()).map(|i| Json::from(i - a)).collect();
            let lat = lattice(tok, &word, 160);
            // The path taken, as character boundaries inside the word.
            let mut at = 0;
            let path: Vec<Json> = raws[*a..*b].iter().map(|r| { at += r.chars().count(); Json::from(at) }).collect();
            // A byte-level word of another script: its leaves are bytes; every piece is shown as
            // the letters it holds (in the form they take in the word), not as byte stand-ins.
            let bytes = word_bytes(tok, &word);
            let real = bytes.as_ref().and_then(|b| std::str::from_utf8(b).ok().map(str::to_string));
            let n = word.chars().count();
            let mut spans: Vec<(usize, usize)> = (0..n).map(|i| (i, i + 1)).collect();
            let step_text: Vec<String> = steps
                .iter()
                .map(|(i, _, t)| {
                    let span = (spans[*i].0, spans[*i + 1].1);
                    spans[*i] = span;
                    spans.remove(*i + 1);
                    bytes.as_ref().map_or_else(|| show(t), |b| piece_text(b, span.0, span.1))
                })
                .collect();
            obj! {
                "text" => real.as_deref().map_or_else(|| show(&word), show),
                "first" => *a,
                "count" => b - a,
                "rtl" => real.as_deref().unwrap_or(&word).chars().any(rtl),
                "bytes" => bytes.is_some(),
                "chars" => Json::Array((0..n).map(|i| Json::from(bytes.as_ref().map_or_else(|| show(&word.chars().nth(i).map(String::from).unwrap_or_default()), |b| piece_text(b, i, i + 1)))).collect()),
                "steps" => Json::Array(steps.iter().zip(&step_text).map(|((i, r, _), t)| obj! { "at" => *i, "rank" => *r, "text" => t.as_str() }).collect()),
                "agrees" => agrees,
                "blocked" => Json::Array(blocked),
                "lattice" => Json::Array(lat.iter().map(|(x, y, id)| Json::Array(vec![Json::from(*x), Json::from(*y), Json::from(*id)])).collect()),
                "path" => Json::Array(path),
            }
        })
        .collect();
    obj! {
        "kind" => if has_merges { "bpe" } else { "vocabulary" },
        "vocab" => tok.vocab_size(),
        "merges" => tok.merge_count(),
        "bytes" => text.len(),
        "tokens" => Json::Array(tokens),
        "words" => Json::Array(wj),
    }
}

pub fn vocabulary(tok: &Tokenizer, count: usize) -> Json {
    let n = tok.vocab_size();
    let count = count.min(n.max(1));
    let merges = tok.merge_count().max(1);
    let rows: Vec<Json> = (0..count)
        .map(|s| {
            let id = (s as u64 * n as u64 / count as u64) as u32;
            let raw = tok.token(id);
            let tree = super::spaces::merge_tree(tok, id);
            // Height of the tree and the rank of the merge that finished the token.
            let leaves = tree.leaves.len();
            let mut h = vec![0usize; leaves + tree.merges.len()];
            for (k, (a, b, _, _)) in tree.merges.iter().enumerate() {
                h[leaves + k] = h[*a].max(h[*b]) + 1;
            }
            let whole = tree.merges.last().filter(|m| m.3 == raw);
            Json::Array(vec![Json::from(id), Json::from(show(raw).chars().take(24).collect::<String>()), Json::from(h.iter().copied().max().unwrap_or(0)), whole.map_or(Json::from(-1), |m| Json::from(m.2)), Json::from(raw.len())])
        })
        .collect();
    obj! { "vocab" => n, "merges" => merges, "rows" => Json::Array(rows), "columns" => Json::Array(["id", "text", "depth", "rank", "bytes"].iter().map(|c| Json::from(*c)).collect()) }
}

// ---------------------------------------------------------------------------------------------
// Embedding

/// A model's index: the projected unit rows and the HNSW graph over them.
pub struct Index {
    // Declared before `data`: the graph borrows the rows and must go first.
    hnsw: ann::Hnsw<'static>,
    data: Arc<Vec<f32>>,
    pub rows: usize,
    pub seconds: f32,
}

impl Index {
    pub fn vector(&self, i: usize) -> &[f32] {
        &self.data[i * PROJ..(i + 1) * PROJ]
    }
}

enum Slot {
    Building,
    Ready(Arc<Index>),
}

fn indexes() -> &'static Mutex<HashMap<usize, Slot>> {
    static I: OnceLock<Mutex<HashMap<usize, Slot>>> = OnceLock::new();
    I.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The projection matrix (PROJ × d), the same for every model of that width.
fn projection(d: usize) -> Vec<f32> {
    let mut rng = manifold::Rng::new(0x5eed_0000 + d as u64);
    let k = 1.0 / (PROJ as f32).sqrt();
    (0..PROJ * d).map(|_| rng.normal() * k).collect()
}

fn project(p: &[f32], v: &[f32], out: &mut [f32]) {
    let d = v.len();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for (k, o) in out.iter_mut().enumerate() {
        let row = &p[k * d..(k + 1) * d];
        *o = row.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() / n;
    }
}

/// Project every row (threads over chunks) and build the graph. Minutes of work at most; runs
/// on its own thread, never the window's.
pub fn build_index(e: &Engine) -> Index {
    let t0 = std::time::Instant::now();
    let emb = &e.model.embed;
    let (rows, d) = (emb.rows, emb.cols);
    let p = projection(d);
    let mut data = vec![0f32; rows * PROJ];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (c, chunk) in data.chunks_mut(per * PROJ).enumerate() {
            let p = &p;
            sc.spawn(move || {
                let mut v = vec![0f32; d];
                for (i, out) in chunk.chunks_mut(PROJ).enumerate() {
                    emb.row(c * per + i, &mut v);
                    project(p, &v, out);
                }
            });
        }
    });
    let data = Arc::new(data);
    // SAFETY: `hnsw` only reads the slice; `data` is never changed and, being declared after
    // `hnsw` in `Index`, is dropped after it.
    let slice: &'static [f32] = unsafe { std::mem::transmute::<&[f32], &'static [f32]>(&data[..]) };
    let hnsw = ann::Hnsw::build(slice, rows, PROJ, &ann::Options::default());
    Index { hnsw, data, rows, seconds: t0.elapsed().as_secs_f32() }
}

/// The model's index when it is ready; starts building it otherwise.
pub fn index(e: &Arc<Engine>) -> Option<Arc<Index>> {
    let key = Arc::as_ptr(e) as usize;
    let mut m = indexes().lock().ok()?;
    match m.get(&key) {
        Some(Slot::Ready(i)) => return Some(i.clone()),
        Some(Slot::Building) => return None,
        None => {}
    }
    // Indexes of models no longer open are let go (the key is the engine's address).
    if m.len() >= 3 {
        m.retain(|_, s| matches!(s, Slot::Building));
    }
    m.insert(key, Slot::Building);
    let e = e.clone();
    let _ = std::thread::Builder::new().name("modeldive-xr-index".into()).spawn(move || {
        let ix = Arc::new(build_index(&e));
        if let Ok(mut m) = indexes().lock() {
            m.insert(key, Slot::Ready(ix));
        }
    });
    None
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

/// The exact scan: every row against `q` (threads over chunks).
pub fn scan(e: &Engine, q: &[f32], k: usize, skip: &[usize]) -> Vec<(usize, f32)> {
    let emb = &e.model.embed;
    let (rows, d) = (emb.rows, emb.cols);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
    let per = rows.div_ceil(threads).max(1);
    let mut all: Vec<(usize, f32)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|c| {
                sc.spawn(move || {
                    let mut v = vec![0f32; d];
                    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
                    for i in (c * per)..((c + 1) * per).min(rows) {
                        if skip.contains(&i) {
                            continue;
                        }
                        emb.row(i, &mut v);
                        let s = cosine(&v, q);
                        if best.len() < k || s > best[best.len() - 1].1 {
                            best.push((i, s));
                            best.sort_by(|a, b| b.1.total_cmp(&a.1));
                            best.truncate(k);
                        }
                    }
                    best
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    all.truncate(k);
    all
}

/// Nearest rows to a vector: through the index when it is ready (candidates re-ranked by exact
/// cosine), else the exact scan. Returns (how it was answered, results).
pub fn nearest(e: &Arc<Engine>, q: &[f32], k: usize, skip: &[usize]) -> (&'static str, Vec<(usize, f32)>) {
    let Some(ix) = index(e) else { return (mark("exact scan (the index is being built)"), scan(e, q, k, skip)) };
    let emb = &e.model.embed;
    let mut pq = vec![0f32; PROJ];
    project(&projection(emb.cols), q, &mut pq);
    let cand = ix.hnsw.search(&pq, CANDIDATES.max(k * 4), 200, None);
    let mut v = vec![0f32; emb.cols];
    let mut out: Vec<(usize, f32)> = cand
        .iter()
        .map(|(i, _)| *i as usize)
        .filter(|i| !skip.contains(i))
        .map(|i| {
            emb.row(i, &mut v);
            (i, cosine(&v, q))
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out.truncate(k);
    (mark("HNSW index over a 64-dimension projection, re-ranked by exact cosine"), out)
}

/// A word's token id: the word with a leading space when that is one token, else its first token.
pub fn word_id(tok: &Tokenizer, w: &str) -> Option<usize> {
    let w = w.trim();
    if w.is_empty() {
        return None;
    }
    let spaced = tok.encode_bare(&format!(" {w}"));
    if spaced.len() == 1 {
        return Some(spaced[0] as usize);
    }
    let bare = tok.encode_bare(w);
    if bare.len() == 1 {
        return Some(bare[0] as usize);
    }
    spaced.first().or(bare.first()).map(|i| *i as usize)
}

fn row(e: &Engine, i: usize) -> Vec<f32> {
    let mut v = vec![0f32; e.model.embed.cols];
    e.model.embed.row(i.min(e.model.embed.rows.saturating_sub(1)), &mut v);
    v
}

/// A token as people read it: decoded (byte-level pieces of other scripts become their
/// characters), a leading space shown as ␣; the stored form when it is not whole characters.
pub fn readable(tok: &Tokenizer, id: u32) -> String {
    let d = tok.decode(&[id], false);
    if d.is_empty() || d.contains('\u{fffd}') {
        return show(tok.token(id));
    }
    show(&d).replace(' ', "␣")
}

fn hits(e: &Engine, r: &[(usize, f32)]) -> Json {
    Json::Array(r.iter().map(|(i, c)| obj! { "id" => *i, "text" => readable(&e.tokenizer, *i as u32), "cosine" => (*c as f64 * 1e4).round() / 1e4 }).collect())
}

fn ids_of(args: &Json, rows: usize) -> Vec<usize> {
    args.get("ids").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))).filter(|v| *v >= 0.0 && (*v as usize) < rows).map(|v| v as usize).take(4096).collect()).unwrap_or_default()
}

pub fn embedding(e: &Arc<Engine>, op: &str, args: &Json) -> Result<Json, String> {
    let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let k = args.get("k").and_then(Json::as_f64).map(|v| v as usize).unwrap_or(8).clamp(1, 64);
    let tok = &e.tokenizer;
    let rows = e.model.embed.rows;
    let need = |name: &str| word_id(tok, &s(name)).filter(|i| *i < rows).ok_or_else(|| format!("\"{name}\" is missing or has no token"));
    let word = |i: usize| readable(tok, i as u32);
    match op {
        "status" => {
            let ready = index(e);
            Ok(obj! { "index" => if ready.is_some() { "ready" } else { "building" }, "rows" => rows, "dims" => e.model.embed.cols, "projection" => PROJ, "seconds" => ready.map(|i| i.seconds as f64) })
        }
        "neighbours" => {
            let id = match args.get("id").and_then(Json::as_f64) {
                Some(i) if i >= 0.0 && (i as usize) < rows => i as usize,
                _ => need("word")?,
            };
            let (how, r) = nearest(e, &row(e, id), k, &[id]);
            Ok(obj! { "op" => op, "id" => id, "text" => word(id), "how" => crate::lang::tr(how), "near" => hits(e, &r) })
        }
        "analogy" => {
            let (a, b, c) = (need("a")?, need("b")?, need("c")?);
            let (va, vb, vc) = (row(e, a), row(e, b), row(e, c));
            let q: Vec<f32> = (0..va.len()).map(|i| va[i] - vb[i] + vc[i]).collect();
            let (how, r) = nearest(e, &q, k, &[a, b, c]);
            Ok(obj! { "op" => op, "a" => obj! { "id" => a, "text" => word(a) }, "b" => obj! { "id" => b, "text" => word(b) }, "c" => obj! { "id" => c, "text" => word(c) }, "how" => crate::lang::tr(how), "near" => hits(e, &r) })
        }
        "direction" => {
            let (a, b) = (need("from")?, need("to")?);
            let (va, vb) = (row(e, a), row(e, b));
            let q: Vec<f32> = va.iter().zip(&vb).map(|(x, y)| y - x).collect();
            let neg: Vec<f32> = q.iter().map(|x| -x).collect();
            // Along a direction the question is exact by nature (a scan): the index answers "near a point".
            let along = scan(e, &q, k, &[a, b]);
            let against = scan(e, &neg, k, &[a, b]);
            let len = q.iter().map(|x| x * x).sum::<f32>().sqrt();
            Ok(obj! { "op" => op, "from" => obj! { "id" => a, "text" => word(a) }, "to" => obj! { "id" => b, "text" => word(b) }, "length" => len as f64, "cosine" => cosine(&va, &vb) as f64, "along" => hits(e, &along), "against" => hits(e, &against) })
        }
        "select" => {
            let ids = ids_of(args, rows);
            if ids.is_empty() {
                return Err("\"ids\" is empty".into());
            }
            let d = e.model.embed.cols;
            let mut mean = vec![0f32; d];
            let vs: Vec<Vec<f32>> = ids.iter().take(512).map(|i| row(e, *i)).collect();
            for v in &vs {
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                for (m, x) in mean.iter_mut().zip(v) {
                    *m += x / n;
                }
            }
            let tight = vs.iter().map(|v| cosine(v, &mean)).sum::<f32>() / vs.len() as f32;
            let (how, r) = nearest(e, &mean, k, &[]);
            let inside = r.iter().filter(|(i, _)| ids.contains(i)).count();
            Ok(obj! { "op" => op, "count" => ids.len(), "tightness" => tight as f64, "how" => crate::lang::tr(how), "centre" => hits(e, &r), "centre_inside" => inside })
        }
        "umap" => {
            let count = args.get("count").and_then(Json::as_f64).map(|v| v as usize).unwrap_or(4000).clamp(64, 12000).min(rows);
            // The earliest part of the vocabulary (short, frequent pieces: where a sample has real
            // neighbours inside it), evenly thinned — a sample of the whole table is mostly rare
            // pieces with nothing near them.
            let span = rows.min(count * 4);
            let mut ids: Vec<usize> = (0..count).map(|s| (s as u64 * span as u64 / count as u64) as usize).collect();
            for i in ids_of(args, rows) {
                if !ids.contains(&i) {
                    ids.push(i);
                }
            }
            // On the real rows at unit length (Euclidean order there = cosine order). Round eight
            // fed UMAP the index's 64-dimension projection, which by itself keeps only ~17 % of
            // each token's 10 nearest (measured against umap-learn on the same sample: 17 % on
            // the projection, 33 % on the rows) — the map could not be better than its input.
            let dx = e.model.embed.cols;
            let mut x = vec![0f32; ids.len() * dx];
            for (j, i) in ids.iter().enumerate() {
                let v = &mut x[j * dx..(j + 1) * dx];
                e.model.embed.row(*i, v);
                let len = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
                v.iter_mut().for_each(|a| *a /= len);
            }
            let t0 = std::time::Instant::now();
            let y = manifold::umap(&x, ids.len(), dx, manifold::UmapOptions { dims: 3, neighbours: 15, min_dist: 0.1, spectral: true, ..Default::default() }, &mut |_, _| true);
            // Centred, largest extent 3 (the cloud's own scale).
            let n = ids.len();
            let mut c = [0f32; 3];
            for j in 0..n {
                for a in 0..3 {
                    c[a] += y[j * 3 + a] / n as f32;
                }
            }
            let ext = (0..n * 3).map(|i| (y[i] - c[i % 3]).abs()).fold(1e-9, f32::max);
            let kept = manifold::neighbours_kept(&x, dx, &y, 3, n.min(2000), 10);
            Ok(obj! {
                "op" => op,
                "ids" => Json::Array(ids.iter().map(|i| Json::from(*i)).collect()),
                "xyz" => Json::Array((0..n * 3).map(|i| Json::from((((y[i] - c[i % 3]) / ext * 3.0) as f64 * 1e3).round() / 1e3)).collect()),
                "seconds" => t0.elapsed().as_secs_f64(),
                "neighbours_kept" => kept as f64,
            })
        }
        // One MLP neuron up close: the tokens its output weights push up and down (its column
        // of W_down through the final norm and the unembedding) and the tokens whose embedding
        // lies along what it reads (its row of the gate / up projection).
        "neuron" => {
            let layer = args.get("layer").and_then(Json::as_f64).map(|v| v as usize).ok_or("\"layer\" is missing")?;
            let unit = args.get("unit").and_then(Json::as_f64).map(|v| v as usize).ok_or("\"unit\" is missing")?;
            let b = e.model.blocks.get(layer).ok_or("no such layer")?;
            let lin = modeldive_engine::math::live::block_linears(b);
            let down = lin.iter().find(|l| l.0 == "W_down").map(|l| l.1).ok_or("this layer has no dense MLP")?;
            let read = lin.iter().find(|l| l.0 == "W_gate").or_else(|| lin.iter().find(|l| l.0 == "W_up")).map(|l| l.1).ok_or("this layer has no dense MLP")?;
            if unit >= down.cols || unit >= read.rows {
                return Err(format!("layer {layer} has {} neurons", down.cols));
            }
            // The neuron's column of W_down: one value from each output row.
            let mut buf = vec![0f32; down.cols];
            let col: Vec<f32> = (0..down.rows).map(|r| { down.row(r, &mut buf); buf[unit] }).collect();
            let logits = e.model.logits(&col, 1);
            let mut order: Vec<usize> = (0..logits.len().min(rows)).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            let pick = |it: &mut dyn Iterator<Item = &usize>| Json::Array(it.take(k).map(|i| obj! { "id" => *i, "text" => readable(tok, *i as u32), "cosine" => (logits[*i] as f64 * 1e3).round() / 1e3 }).collect());
            let up = pick(&mut order.iter());
            let down_toks = pick(&mut order.iter().rev());
            let mut rd = vec![0f32; read.cols];
            read.row(unit, &mut rd);
            let reads = if rd.len() == e.model.embed.cols { scan(e, &rd, k, &[]) } else { Vec::new() };
            let norm = col.iter().map(|x| x * x).sum::<f32>().sqrt();
            Ok(obj! { "op" => op, "layer" => layer, "unit" => unit, "neurons" => down.cols, "write_norm" => norm as f64, "promotes" => up, "suppresses" => down_toks, "reads" => hits(e, &reads) })
        }
        // Two models' embedding spaces as two clouds in one frame: the tokens both vocabularies
        // hold (matched by stored text), this model's on its own three main directions and the
        // other's turned onto them by the best orthogonal map (Procrustes on the shared sample).
        "align" => {
            let Some((name, o)) = other_engine() else { return Err("no comparison model is open or it is still loading (Compare view: open a second language model, then ask again)".into()) };
            let count = args.get("count").and_then(Json::as_f64).map(|v| v as usize).unwrap_or(3000).clamp(64, 8000);
            let mut j = align(e, &o, count, &ids_of(args, rows))?;
            j.insert("model", name);
            Ok(j)
        }
        "compare" => {
            let Some((name, o)) = other_engine() else { return Err("no comparison model is open (Compare view: open a second model)".into()) };
            let ids = ids_of(args, rows);
            let mut out = Vec::new();
            for id in ids.iter().take(48) {
                let text = tok.token(*id as u32);
                // The same token in the other vocabulary (by its stored text).
                let Some(oid) = o.tokenizer.id(text).map(|i| i as usize).filter(|i| *i < o.model.embed.rows) else {
                    out.push(obj! { "id" => *id, "text" => show(text), "missing" => true });
                    continue;
                };
                let (_, mine) = nearest(e, &row(e, *id), 10, &[*id]);
                let (_, theirs) = nearest(&o, &row(&o, oid), 10, &[oid]);
                let a: Vec<&str> = mine.iter().map(|(i, _)| tok.token(*i as u32)).collect();
                let b: Vec<&str> = theirs.iter().map(|(i, _)| o.tokenizer.token(*i as u32)).collect();
                let both = a.iter().filter(|t| b.contains(t)).count();
                out.push(obj! { "id" => *id, "text" => show(text), "other_id" => oid, "shared" => both, "of" => 10, "mine" => hits(e, &mine[..mine.len().min(5)]), "theirs" => hits(&o, &theirs[..theirs.len().min(5)]) });
            }
            Ok(obj! { "op" => op, "model" => name, "tokens" => Json::Array(out) })
        }
        _ => Err(format!("unknown op \"{op}\"")),
    }
}

/// The first `k` principal directions of centred rows `x` (n × d): power iteration with
/// deflation (seeded start: the same axes every time).
fn principal(x: &[f32], n: usize, d: usize, k: usize) -> Vec<f32> {
    use modeldive_analysis::linalg::sgemm;
    let mut axes = vec![0f32; k * d];
    let mut rng = manifold::Rng::new(11);
    let mut xv = vec![0f32; n];
    for a in 0..k {
        let mut v: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        for _ in 0..40 {
            // Remove what the earlier axes already explain, then one step of XᵀX.
            for b in 0..a {
                let prev = &axes[b * d..(b + 1) * d];
                let dot: f32 = v.iter().zip(prev).map(|(p, q)| p * q).sum();
                v.iter_mut().zip(prev).for_each(|(p, q)| *p -= dot * q);
            }
            sgemm(false, false, n, 1, d, 1.0, x, &v, 0.0, &mut xv);
            sgemm(true, false, d, 1, n, 1.0, x, &xv, 0.0, &mut v);
            let len = v.iter().map(|p| p * p).sum::<f32>().sqrt().max(1e-20);
            v.iter_mut().for_each(|p| *p /= len);
        }
        axes[a * d..(a + 1) * d].copy_from_slice(&v);
    }
    axes
}

/// Orthogonal Procrustes in a small space: the rotation R (r × r) with A·R ≈ B, the polar
/// factor of M = AᵀB (Newton iteration X ← ½(X + X⁻ᵀ); r ≤ 32).
pub fn procrustes(a: &[f32], b: &[f32], n: usize, r: usize) -> Vec<f32> {
    let mut m = vec![0f64; r * r];
    for i in 0..n {
        for p in 0..r {
            for q in 0..r {
                m[p * r + q] += a[i * r + p] as f64 * b[i * r + q] as f64;
            }
        }
    }
    let scale = m.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    m.iter_mut().for_each(|v| *v /= scale);
    for _ in 0..80 {
        let Some(inv) = invert(&m, r) else { break };
        let mut next = vec![0f64; r * r];
        let mut moved = 0f64;
        for p in 0..r {
            for q in 0..r {
                next[p * r + q] = 0.5 * (m[p * r + q] + inv[q * r + p]);
                moved += (next[p * r + q] - m[p * r + q]).abs();
            }
        }
        m = next;
        if moved < 1e-10 {
            break;
        }
    }
    m.iter().map(|v| *v as f32).collect()
}

/// Gauss–Jordan inverse of an r × r matrix (None when singular).
fn invert(m: &[f64], r: usize) -> Option<Vec<f64>> {
    let mut a = m.to_vec();
    let mut inv = vec![0f64; r * r];
    for i in 0..r {
        inv[i * r + i] = 1.0;
    }
    for c in 0..r {
        let piv = (c..r).fold(c, |best, i| if a[i * r + c].abs() > a[best * r + c].abs() { i } else { best });
        if a[piv * r + c].abs() < 1e-14 {
            return None;
        }
        if piv != c {
            for k in 0..r {
                a.swap(c * r + k, piv * r + k);
                inv.swap(c * r + k, piv * r + k);
            }
        }
        let d = a[c * r + c];
        for k in 0..r {
            a[c * r + k] /= d;
            inv[c * r + k] /= d;
        }
        for i in 0..r {
            let f = a[i * r + c];
            if i != c && f != 0.0 {
                for k in 0..r {
                    a[i * r + k] -= f * a[c * r + k];
                    inv[i * r + k] -= f * inv[c * r + k];
                }
            }
        }
    }
    Some(inv)
}

/// Dimensions the two models are compared in (each model's own main directions of the shared sample).
pub const ALIGN_DIMS: usize = 24;

pub fn align(e: &Engine, o: &Engine, count: usize, extra: &[usize]) -> Result<Json, String> {
    let (tok, rows) = (&e.tokenizer, e.model.embed.rows);
    // Shared tokens: the asked ids, then an even walk over this model's early vocabulary, kept
    // when the other vocabulary holds the same stored text.
    let span = rows.min(count * 12);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let step = (span / (count * 2).max(1)).max(1);
    for i in extra.iter().copied().take(256).chain((0..span).step_by(step)) {
        if pairs.len() >= count {
            break;
        }
        if i < rows && seen.insert(i) {
            if let Some(j) = o.tokenizer.id(tok.token(i as u32)).map(|j| j as usize).filter(|j| *j < o.model.embed.rows) {
                pairs.push((i, j));
            }
        }
    }
    let n = pairs.len();
    if n < 32 {
        return Err(format!("the two vocabularies share too few tokens ({n})"));
    }
    // Each model's rows, unit length, centred, on its own main directions.
    let reduce = |m: &Engine, second: bool| -> (Vec<f32>, usize) {
        let d = m.model.embed.cols;
        let mut x = vec![0f32; n * d];
        for (k, p) in pairs.iter().enumerate() {
            let v = &mut x[k * d..(k + 1) * d];
            m.model.embed.row(if second { p.1 } else { p.0 }, v);
            let len = v.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            v.iter_mut().for_each(|a| *a /= len);
        }
        let mut mean = vec![0f32; d];
        for k in 0..n {
            mean.iter_mut().zip(&x[k * d..(k + 1) * d]).for_each(|(a, b)| *a += b / n as f32);
        }
        for k in 0..n {
            x[k * d..(k + 1) * d].iter_mut().zip(&mean).for_each(|(a, b)| *a -= b);
        }
        let r = ALIGN_DIMS.min(d).min(n - 1);
        let axes = principal(&x, n, d, r);
        let mut z = vec![0f32; n * r];
        modeldive_analysis::linalg::sgemm(false, true, n, r, d, 1.0, &x, &axes, 0.0, &mut z);
        (z, r)
    };
    let (za, ra) = reduce(e, false);
    let (zb, rb) = reduce(o, true);
    let r = ra.min(rb);
    let cut = |z: &[f32], from: usize| -> Vec<f32> { (0..n).flat_map(|k| z[k * from..k * from + r].to_vec()).collect() };
    let (za, zb) = (cut(&za, ra), cut(&zb, rb));
    // Turn the other model onto this one; both are then read on this model's first three directions.
    let rot = procrustes(&zb, &za, n, r);
    let mut zt = vec![0f32; n * r];
    modeldive_analysis::linalg::sgemm(false, false, n, r, r, 1.0, &zb, &rot, 0.0, &mut zt);
    let size = |z: &[f32]| (z.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt().max(1e-12);
    let (sa, sb) = (size(&za), size(&zt));
    let mut ext = 1e-9f32;
    for k in 0..n {
        for a in 0..3.min(r) {
            ext = ext.max((za[k * r + a] / sa).abs()).max((zt[k * r + a] / sb).abs());
        }
    }
    let r3 = |v: f32| Json::from((v as f64 * 1e3).round() / 1e3);
    let mut gap: Vec<f32> = Vec::with_capacity(n);
    let mut same = 0f64;
    for k in 0..n {
        let (a, b) = (&za[k * r..(k + 1) * r], &zt[k * r..(k + 1) * r]);
        let dot: f32 = a.iter().zip(b).map(|(p, q)| p * q).sum();
        let (la, lb) = (a.iter().map(|p| p * p).sum::<f32>().sqrt().max(1e-12), b.iter().map(|p| p * p).sum::<f32>().sqrt().max(1e-12));
        gap.push(1.0 - dot / (la * lb));
        same += (dot / (la * lb)) as f64;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| gap[*a].total_cmp(&gap[*b]));
    let name = |k: usize| obj! { "id" => pairs[k].0, "other_id" => pairs[k].1, "text" => readable(tok, pairs[k].0 as u32), "gap" => r3(gap[k]) };
    let xyz = |z: &[f32], s: f32| Json::Array((0..n * 3).map(|i| r3(if i % 3 < r { z[(i / 3) * r + i % 3] / s / ext * 3.0 } else { 0.0 })).collect());
    Ok(obj! {
        "op" => "align",
        "count" => n, "dims" => r,
        "ids" => Json::Array(pairs.iter().map(|p| Json::from(p.0)).collect()),
        "other_ids" => Json::Array(pairs.iter().map(|p| Json::from(p.1)).collect()),
        "mine" => xyz(&za, sa),
        "theirs" => xyz(&zt, sb),
        "gap" => Json::Array(gap.iter().map(|g| r3(*g)).collect()),
        "mean_cosine" => same / n as f64,
        "closest" => Json::Array(order.iter().take(8).map(|k| name(*k)).collect()),
        "furthest" => Json::Array(order.iter().rev().take(8).map(|k| name(*k)).collect()),
    })
}

/// `spaces.tokenize` for a model that is not a language model here (encoders, encoder–decoders,
/// text towers, Whisper, vision–language models): its own tokenizer's pieces, grouped into
/// words by its own marks (## before a WordPiece continuation, ▁ or Ġ before the first piece of
/// a SentencePiece / byte-level word), each word with its characters and the path taken through
/// them. No merge order and no lattice: these tokenizers give pieces, not their tables.
pub fn tokenize_any(t: &crate::catalog::tokenize::AnyTok, text: &str) -> Json {
    let text: String = text.chars().take(2000).collect();
    let (ids, pieces) = t.encode(&text, false);
    pieces_json(&ids, &pieces, t.kind(), text.len())
}

pub fn pieces_json(ids: &[u32], pieces: &[String], tokenizer: &str, bytes: usize) -> Json {
    let starts = |p: &str| p.starts_with('▁') || p.starts_with('Ġ') || p.starts_with(' ');
    let wordpiece = pieces.iter().any(|p| p.starts_with("##"));
    let marked = pieces.iter().any(|p| starts(p));
    let clean = |p: &str| -> String { p.trim_start_matches("##").trim_start_matches(['▁', 'Ġ', ' ']).trim_end_matches("</w>").to_string() };
    let wordy = |p: &str| !clean(p).is_empty() && clean(p).chars().all(char::is_alphanumeric);
    let tokens: Vec<Json> = ids.iter().zip(pieces).map(|(id, p)| obj! { "id" => *id, "text" => show(p), "bytes" => clean(p).len(), "chars" => p.chars().count() }).collect();
    let mut words: Vec<(usize, usize)> = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        let opens = if wordpiece {
            !p.starts_with("##")
        } else if marked {
            starts(p)
        } else {
            i == 0 || pieces[i - 1].ends_with("</w>") || !wordy(p) || !wordy(&pieces[i - 1])
        };
        match words.last_mut() {
            Some(w) if !opens => w.1 = i + 1,
            _ => words.push((i, i + 1)),
        }
    }
    let wj: Vec<Json> = words
        .iter()
        .take(64)
        .map(|(a, b)| {
            let parts: Vec<String> = pieces[*a..*b].iter().map(|p| clean(p)).collect();
            let word: String = parts.concat();
            let mut at = 0;
            let path: Vec<Json> = parts.iter().map(|p| { at += p.chars().count(); Json::from(at) }).collect();
            obj! {
                "text" => word.as_str(), "first" => *a, "count" => b - a, "rtl" => word.chars().any(rtl), "bytes" => false,
                "chars" => Json::Array(word.chars().map(|c| Json::from(c.to_string())).collect()),
                "steps" => Json::Array(Vec::new()), "agrees" => true, "blocked" => Json::Array(Vec::new()), "lattice" => Json::Array(Vec::new()), "path" => Json::Array(path),
            }
        })
        .collect();
    obj! {
        "kind" => if wordpiece { "wordpiece" } else if marked { "sentencepiece" } else { "pieces" },
        "tokenizer" => tokenizer,
        "vocab" => 0, "merges" => 0, "bytes" => bytes,
        "tokens" => Json::Array(tokens), "words" => Json::Array(wj),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procrustes_recovers_a_rotation() {
        // B = A·R for a known rotation: the map found is R.
        let (n, r) = (40, 3);
        let mut rng = manifold::Rng::new(5);
        let a: Vec<f32> = (0..n * r).map(|_| rng.normal()).collect();
        let (c, s) = (0.6f32, 0.8f32);
        let rot = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
        let mut b = vec![0f32; n * r];
        modeldive_analysis::linalg::sgemm(false, false, n, r, r, 1.0, &a, &rot, 0.0, &mut b);
        let found = procrustes(&a, &b, n, r);
        for (x, y) in found.iter().zip(&rot) {
            assert!((x - y).abs() < 1e-3, "{found:?}");
        }
    }

    #[test]
    fn pieces_group_into_words_by_their_own_marks() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        // WordPiece: ## continues a word.
        let j = pieces_json(&[1, 2, 3, 4], &s(&["un", "##believ", "##able", "cat"]), "encoder", 14);
        assert_eq!(j.get("kind").and_then(Json::as_str), Some("wordpiece"));
        let w = j.get("words").and_then(Json::as_array).unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].get("text").and_then(Json::as_str), Some("unbelievable"));
        assert_eq!(w[0].get("path").unwrap().to_compact(), "[2,8,12]");
        // SentencePiece: ▁ opens a word.
        let j = pieces_json(&[1, 2, 3], &s(&["▁Hel", "lo", "▁world"]), "encoder–decoder", 11);
        assert_eq!(j.get("kind").and_then(Json::as_str), Some("sentencepiece"));
        let w = j.get("words").and_then(Json::as_array).unwrap();
        assert_eq!((w.len(), w[0].get("text").and_then(Json::as_str), w[0].get("count").and_then(Json::as_i64)), (2, Some("Hello"), Some(2)));
    }

    fn tok() -> Tokenizer {

        // A tiny BPE: l+o (0), lo+w (1), e+r (2); "low", "er", letters.
        let data = Json::parse(
            r#"{"model":{"type":"BPE","vocab":{"l":0,"o":1,"w":2,"e":3,"r":4,"lo":5,"low":6,"er":7,"n":8},"merges":["l o","lo w","e r"]}}"#,
        )
        .unwrap();
        Tokenizer::from_json(&data, &Json::object(), &Json::object()).unwrap()
    }

    #[test]
    fn merges_across_the_word_in_learned_order() {
        let t = tok();
        let (steps, left) = word_merges(&t, "lower");
        assert_eq!(steps, vec![(0, 0, "lo".into()), (0, 1, "low".into()), (1, 2, "er".into())]);
        assert_eq!(left, vec!["low".to_string(), "er".to_string()]);
        // "low" + "er" was never learned: the word stays two tokens.
        assert!(t.merge_rank("low", "er").is_none());
    }

    #[test]
    fn lattice_has_every_matching_piece() {
        let t = tok();
        let l = lattice(&t, "lower", 100);
        // l, lo, low, o, w, e, er, r
        assert_eq!(l.len(), 8, "{l:?}");
        assert!(l.contains(&(0, 3, 6)) && l.contains(&(3, 5, 7)));
    }

    #[test]
    fn tokenize_explains_each_word() {
        let t = tok();
        let j = tokenize(&t, "lower");
        assert_eq!(j.get("kind").and_then(Json::as_str), Some("bpe"));
        let toks = j.get("tokens").and_then(Json::as_array).unwrap();
        assert_eq!(toks.iter().filter_map(|x| x.get("id").and_then(Json::as_i64)).collect::<Vec<_>>(), vec![6, 7]);
        let w = &j.get("words").and_then(Json::as_array).unwrap()[0];
        assert_eq!(w.get("agrees").and_then(Json::as_bool), Some(true), "{}", w.to_compact());
        assert_eq!(w.get("steps").and_then(Json::as_array).unwrap().len(), 3);
        assert_eq!(w.get("blocked").and_then(Json::as_array).unwrap().len(), 1);
        assert_eq!(w.get("path").unwrap().to_compact(), "[3,5]");
    }

    #[test]
    fn arabic_pieces_keep_their_letters_and_joining() {
        // "عرب": three two-byte letters. Whole letters come back as letters with joiners toward
        // the rest of the word; half a letter as the letter and the byte it is.
        let b = "عرب".as_bytes();
        assert_eq!(piece_text(b, 0, 6), "عرب");
        assert_eq!(piece_text(b, 0, 2), "ع\u{200d}");
        assert_eq!(piece_text(b, 2, 4), "\u{200d}ر\u{200d}");
        assert_eq!(piece_text(b, 4, 6), "\u{200d}ب");
        assert_eq!(piece_text(b, 0, 1), "ع₁");
        assert_eq!(piece_text(b, 1, 2), "ع₂");
        assert_eq!(piece_text(b, 1, 4), "ع₂ر\u{200d}");
        assert_eq!(piece_text(" a".as_bytes(), 0, 2), "␣a");
    }

    #[test]
    fn vocabulary_rows_carry_depth_and_rank() {
        let t = tok();
        let v = vocabulary(&t, 9);
        let rows = v.get("rows").and_then(Json::as_array).unwrap();
        let low = rows.iter().find(|r| r.as_array().unwrap()[1].as_str() == Some("low")).unwrap().as_array().unwrap().to_vec();
        assert_eq!((low[2].as_i64(), low[3].as_i64()), (Some(2), Some(1)), "depth 2, last merge rank 1");
        let l = rows.iter().find(|r| r.as_array().unwrap()[1].as_str() == Some("l")).unwrap().as_array().unwrap().to_vec();
        assert_eq!((l[2].as_i64(), l[3].as_i64()), (Some(0), Some(-1)));
    }

    #[test]
    fn projection_keeps_near_things_near() {
        let d = 256;
        let p = projection(d);
        let mut rng = manifold::Rng::new(3);
        let a: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        let near: Vec<f32> = a.iter().map(|x| x + 0.1 * rng.normal()).collect();
        let far: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        let (mut pa, mut pn, mut pf) = (vec![0f32; PROJ], vec![0f32; PROJ], vec![0f32; PROJ]);
        project(&p, &a, &mut pa);
        project(&p, &near, &mut pn);
        project(&p, &far, &mut pf);
        assert!(cosine(&pa, &pn) > 0.9 && cosine(&pa, &pf).abs() < 0.5, "{} {}", cosine(&pa, &pn), cosine(&pa, &pf));
    }
}
