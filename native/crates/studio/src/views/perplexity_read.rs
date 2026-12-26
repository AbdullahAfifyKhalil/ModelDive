//! How a model of any kind that knows text reads a passage: the surprise of every piece, its
//! totals by word and sentence, and the plain guessers it is held against. A language model reads
//! from left to right, a translator reads the target after its source, and a masked-word encoder
//! guesses one hidden word at a time.

use std::ops::Range;

use modeldive_engine::{inspect, measure2};

use super::probe::Probe;
use crate::lang::tr;
use crate::Engine;

/// One scored piece of the text (a token, or a whole word for a masked-word encoder).
#[derive(Clone, Debug, Default)]
pub struct Piece {
    pub text: String,
    pub nats: f32,
    pub rank: u32,
    pub doubt: f32,
    pub expected: Vec<(String, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Reading {
    /// The start of the text, which has nothing before it and is not scored.
    pub lead: String,
    pub pieces: Vec<Piece>,
    pub words: Vec<Range<usize>>,
    pub sentences: Vec<Range<usize>>,
    /// Characters of the text the model's vocabulary cannot write.
    pub lost: usize,
    /// Tokens of the whole text, when only its beginning was read.
    pub cut_from: Option<usize>,
}

impl Reading {
    pub fn nats(&self) -> Vec<f32> {
        self.pieces.iter().map(|p| p.nats).collect()
    }
    pub fn bits(&self) -> f64 {
        self.pieces.iter().map(|p| f64::from(p.nats)).sum::<f64>() / std::f64::consts::LN_2
    }
    pub fn chars(&self) -> usize {
        self.pieces.iter().map(|p| p.text.chars().count()).sum()
    }
    pub fn per_char(&self) -> f64 {
        self.bits() / self.chars().max(1) as f64
    }
    pub fn per_token(&self) -> f64 {
        self.bits() / self.pieces.len().max(1) as f64
    }
    pub fn perplexity(&self) -> f64 {
        self.per_token().exp2()
    }
    /// The range the perplexity of more text like this would lie in, 95 times in 100.
    pub fn range(&self) -> (f64, f64) {
        let (m, e) = measure2::mean_error(&self.nats());
        ((m - 1.96 * e).max(0.0).exp(), (m + 1.96 * e).exp())
    }
    /// The standard error of `per_char`.
    pub fn per_char_error(&self) -> f64 {
        measure2::mean_error(&self.nats()).1 * self.pieces.len() as f64 / std::f64::consts::LN_2 / self.chars().max(1) as f64
    }
    /// How often the model's first guess was the piece that came.
    pub fn first_guess(&self) -> f64 {
        self.pieces.iter().filter(|p| p.rank == 1).count() as f64 / self.pieces.len().max(1) as f64
    }
    pub fn span_text(&self, r: &Range<usize>) -> String {
        self.pieces[r.clone()].iter().map(|p| p.text.as_str()).collect()
    }
    pub fn span_bits(&self, r: &Range<usize>) -> f64 {
        self.pieces[r.clone()].iter().map(|p| f64::from(p.nats)).sum::<f64>() / std::f64::consts::LN_2
    }
    fn group(mut self) -> Reading {
        let texts: Vec<&str> = self.pieces.iter().map(|p| p.text.as_str()).collect();
        self.words = words(&texts);
        self.sentences = sentences(&texts, &self.words);
        self
    }
}

/// Scripts written without spaces between words.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x3040..=0x30FF | 0x3400..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x3FFFF)
}

/// Runs of pieces that make up one word each: a new one starts where a space is.
pub fn words(pieces: &[&str]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let (mut from, mut seen) = (0, false);
    for (i, p) in pieces.iter().enumerate() {
        let opens = (p.starts_with(char::is_whitespace) && !p.trim().is_empty()) || p.trim_start().chars().next().is_some_and(unspaced);
        if opens && seen {
            out.push(from..i);
            from = i;
            seen = false;
        }
        seen |= p.chars().any(|c| !c.is_whitespace());
        if seen && p.ends_with(char::is_whitespace) {
            out.push(from..i + 1);
            from = i + 1;
            seen = false;
        }
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// Runs of whole words up to a full stop, question mark or new line.
pub fn sentences(pieces: &[&str], words: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut from = 0;
    for w in words {
        let text: String = pieces[w.clone()].concat();
        let end = text.trim().trim_end_matches(['"', '\'', ')', '”', '’', '»']).ends_with(['.', '!', '?', '。', '！', '？', '؟', '۔', '।', '…']);
        if end || text.trim_start_matches(char::is_whitespace).contains('\n') {
            out.push(from..w.end);
            from = w.end;
        }
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What each token adds to the text. A character split over several tokens belongs to the last.
pub fn texts(decode: &dyn Fn(&[u32]) -> String, ids: &[u32]) -> Vec<String> {
    let mut out = Vec::with_capacity(ids.len());
    let (mut before, mut open): (Option<u32>, Vec<u32>) = (None, Vec::new());
    for &id in ids {
        open.push(id);
        let whole: Vec<u32> = before.iter().copied().chain(open.iter().copied()).collect();
        let (head, all) = (before.map_or(String::new(), |b| decode(&[b])), decode(&whole));
        let own = all.strip_prefix(head.as_str()).map(String::from).unwrap_or_else(|| decode(&open));
        if own.contains('\u{FFFD}') && open.len() < 8 {
            out.push(String::new());
            continue;
        }
        out.push(own);
        before = Some(id);
        open.clear();
    }
    out
}

/// Characters of `text` that do not survive the way to tokens and back.
fn lost(text: &str, round: &dyn Fn(&str) -> String) -> usize {
    let mut kinds: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    let gone: Vec<char> = kinds.into_iter().filter(|c| !round(&c.to_string()).contains(*c)).collect();
    text.chars().filter(|c| gone.contains(c)).count()
}

/// What to read, and how.
#[derive(Clone, Debug)]
pub struct Ask {
    pub text: String,
    /// What a translator reads first.
    pub source: String,
    /// The language it writes, for models that mark it.
    pub language: Option<String>,
    /// Tokens the model may look back at.
    pub window: usize,
    /// Read at most this many tokens.
    pub limit: usize,
    /// Likeliest tokens kept for every place.
    pub keep: usize,
}

impl Default for Ask {
    fn default() -> Self {
        Ask { text: String::new(), source: String::new(), language: None, window: 1024, limit: 8192, keep: 6 }
    }
}

pub fn read(p: &Probe, a: &Ask, progress: &dyn Fn(f64)) -> Result<Reading, String> {
    if a.text.trim().is_empty() {
        return Err(tr("Write or paste a text first."));
    }
    match p {
        Probe::Llm(e) => read_llm(e, a, progress),
        Probe::S2s(m) => read_s2s(m, a),
        Probe::Enc(m) => read_masked(m, a, progress),
    }
}

/// The ids a language model reads for a text: its start mark, when it has one, then the text.
pub fn ids_of(e: &Engine, text: &str) -> Vec<u32> {
    e.tokenizer.with_start(e.tokenizer.encode(text))
}

fn read_llm(e: &Engine, a: &Ask, progress: &dyn Fn(f64)) -> Result<Reading, String> {
    let bare = e.tokenizer.encode(&a.text);
    let mut ids = e.tokenizer.with_start(bare.clone());
    let all = ids.len();
    ids.truncate(a.limit.max(2));
    if ids.len() < 2 {
        return Err(tr("The text is one token long, so there is nothing to predict. Write a longer one."));
    }
    let decode = |t: &[u32]| e.tokenizer.decode(t, false);
    // Without a start mark the first token has nothing before it.
    let marked = e.tokenizer.with_start(bare).first() != e.tokenizer.encode(&a.text).first();
    let body = if marked { &ids[1..] } else { &ids[..] };
    let mut own = texts(&decode, body);
    let lead = if marked { String::new() } else { own.remove(0) };
    let scored = measure2::score(&e.model, &ids, a.window, a.keep, progress).map_err(|x| x.to_string())?;
    let pieces = own.into_iter().zip(scored).map(|(text, s)| Piece { text, nats: s.nats, rank: s.rank, doubt: s.doubt, expected: s.expected.iter().map(|(i, p)| (decode(&[*i]), *p)).collect() }).collect();
    let lost = lost(&a.text, &|c| decode(&e.tokenizer.encode(c)));
    Ok(Reading { lead, pieces, lost, cut_from: (all > ids.len()).then_some(all), ..Default::default() }.group())
}

/// The target's ids as the model would write them.
fn target_ids(m: &modeldive_engine::seq2seq::Seq2Seq, a: &Ask) -> Vec<u32> {
    m.tokenizer().encode_target(&a.text, a.language.as_deref())
}

fn read_s2s(m: &modeldive_engine::seq2seq::Seq2Seq, a: &Ask) -> Result<Reading, String> {
    let g = m.config_for(m.gen.clone(), a.language.as_deref());
    let mut target = target_ids(m, a);
    let code = a.language.as_deref().and_then(|l| m.languages().0.iter().find(|x| x.0 == l)).map(|x| x.1);
    target.retain(|i| Some(*i) != code);
    let all = target.len();
    target.truncate(a.limit.min(512));
    if target.is_empty() {
        return Err(tr("The text gave no tokens."));
    }
    let source = m.tokenize(&a.source).1;
    let mut decoder: Vec<u32> = std::iter::once(g.decoder_start).chain(g.forced_bos).collect();
    let skip = decoder.len() - 1;
    decoder.extend(&target[..target.len() - 1]);
    let l = m.forced_logits(&source, &decoder).map_err(|e| e.to_string())?;
    let v = l.len() / decoder.len();
    let pieces = target
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let s = measure2::read_row(&l[(i + skip) * v..(i + skip + 1) * v], *id, a.keep);
            let show = |i: u32| if g.eos.contains(&i) { String::new() } else { m.display(i) };
            Piece { text: show(*id), nats: s.nats, rank: s.rank, doubt: s.doubt, expected: s.expected.iter().map(|(i, p)| (m.display(*i), *p)).collect() }
        })
        .collect();
    let lost = lost(&a.text, &|c| m.detokenize(&target_ids(m, &Ask { text: c.into(), ..a.clone() })));
    Ok(Reading { pieces, lost, cut_from: (all > target.len()).then_some(all), ..Default::default() }.group())
}

/// Each word hidden in turn, and guessed from everything around it. A word of several tokens is
/// hidden whole; its surprises are added up.
fn read_masked(m: &modeldive_engine::encoder::Encoder, a: &Ask, progress: &dyn Fn(f64)) -> Result<Reading, String> {
    let Some(mask) = m.tokenizer.mask_text().filter(|_| m.has_lens()).map(String::from) else {
        return Err(tr("This encoder makes vectors or labels. It has no word guesser, so nothing in it can be surprised by a text. Encode shows what it does make."));
    };
    let words: Vec<&str> = a.text.split_whitespace().collect();
    let read = words.len().min(a.limit.min(400));
    let mut pieces = Vec::new();
    for i in 0..read {
        progress(i as f64 / read as f64);
        let word = words[i];
        let core = word.trim_matches(|c: char| c.is_ascii_punctuation() || "“”«»،؟。、".contains(c));
        let (head, tail) = if core.is_empty() { ("", "") } else { let at = word.find(core).unwrap_or(0); (&word[..at], &word[at + core.len()..]) };
        let own = m.tokenizer.body(&if i > 0 && head.is_empty() { format!(" {core}") } else { core.to_string() });
        let space = if i > 0 { " " } else { "" };
        let shown = |text: String| Piece { text, ..Default::default() };
        if core.is_empty() || own.is_empty() || own.len() > 12 {
            pieces.push(shown(format!("{space}{word}")));
            continue;
        }
        // The words around it, as many as the model reads.
        let reach = (m.max_positions / 5).clamp(8, 120);
        let (from, to) = (i.saturating_sub(reach), (i + 1 + reach).min(words.len()));
        let hidden = format!("{} {head}{}{tail} {}", words[from..i].join(" "), vec![mask.as_str(); own.len()].join(if m.tokenizer.mask.is_some() && own.len() > 1 { " " } else { "" }), words[i + 1..to].join(" "));
        let pass = m.forward(hidden.trim(), None, false).map_err(|e| e.to_string())?;
        let n = pass.encoding.ids.len();
        let logits = pass.states.last().and_then(|s| m.vocab_logits(s, n)).unwrap_or_default();
        let v = logits.len() / n.max(1);
        let places: Vec<usize> = (0..n).filter(|t| Some(pass.encoding.ids[*t]) == m.tokenizer.mask).collect();
        if places.len() != own.len() || v == 0 {
            pieces.push(shown(format!("{space}{word}")));
            continue;
        }
        let each: Vec<measure2::Scored> = places.iter().zip(&own).map(|(t, id)| measure2::read_row(&logits[t * v..(t + 1) * v], *id, a.keep)).collect();
        pieces.push(Piece {
            text: format!("{space}{word}"),
            nats: each.iter().map(|s| s.nats).sum(),
            rank: each.iter().map(|s| s.rank).max().unwrap_or(1),
            doubt: each.iter().map(|s| s.doubt).sum(),
            expected: each[0].expected.iter().map(|(i, p)| (m.tokenizer.display(*i), *p)).collect(),
        });
    }
    if pieces.iter().all(|p| p.rank == 0) {
        return Err(tr("The text gave no words to hide."));
    }
    let lost = lost(&a.text, &|c| m.tokenizer.decode(&m.tokenizer.body(c), &[]));
    Ok(Reading { pieces, lost, cut_from: (words.len() > read).then_some(words.len()), ..Default::default() }.group())
}

/// Words the two readings price most differently: (word, bits in `a`, bits in `b`), widest first.
/// Empty when they are not readings of the same words.
pub fn apart(a: &Reading, b: &Reading) -> Vec<(String, f64, f64)> {
    let of = |r: &Reading| -> Vec<(String, f64)> { r.words.iter().map(|w| (r.span_text(w).trim().to_string(), r.span_bits(w))).collect() };
    let (a, b) = (of(a), of(b));
    if a.len() != b.len() {
        return Vec::new();
    }
    let mut out: Vec<(String, f64, f64)> = a.into_iter().zip(b).filter(|(x, y)| !x.0.is_empty() || !y.0.is_empty()).map(|(x, y)| (if x.0 == y.0 { x.0 } else { format!("{} / {}", x.0, y.0) }, x.1, y.1)).collect();
    out.sort_by(|x, y| (y.1 - y.2).abs().total_cmp(&(x.1 - x.2).abs()));
    out
}

/// Bits a text costs under the model's plain next-word guess, for callers that need one number.
pub fn quick_bits(e: &Engine, text: &str) -> Result<f64, String> {
    let ids = ids_of(e, text);
    let l = inspect::perplexity(&e.model, &ids, 1024).map_err(|x| x.to_string())?.losses;
    Ok(l.iter().map(|x| f64::from(*x)).sum::<f64>() / std::f64::consts::LN_2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_and_sentences_cover_the_text_once() {
        let p = ["The", " cat", "s", " sat", ".", " Did", " they", "?", "\n", "人", "人", " x"];
        let w = words(&p);
        let joined: Vec<String> = w.iter().map(|r| p[r.clone()].concat()).collect();
        assert_eq!(joined, ["The", " cats", " sat.", " Did", " they?\n", "人", "人", " x"]);
        let s = sentences(&p, &w);
        assert_eq!(s.iter().map(|r| p[r.clone()].concat()).collect::<Vec<_>>(), ["The cats sat.", " Did they?\n", "人人 x"]);
        // One letter at a time, as a character model reads.
        let c = ["a", "b", " ", "c", ".", " ", "d"];
        assert_eq!(words(&c).iter().map(|r| c[r.clone()].concat()).collect::<Vec<_>>(), ["ab ", "c. ", "d"]);
    }

    #[test]
    fn a_reading_adds_up() {
        let e = std::sync::Arc::new(crate::views::creative5::depth_parts::tiny_engine());
        let text = "The harbour was quiet. Two boats came in before noon, and one of them left again.";
        let r = read(&Probe::Llm(e.clone()), &Ask { text: text.into(), ..Default::default() }, &|_| {}).unwrap();
        let sum = |g: &[Range<usize>]| g.iter().map(|w| r.span_bits(w)).sum::<f64>();
        assert!((sum(&r.words) - r.bits()).abs() < 1e-6 && (sum(&r.sentences) - r.bits()).abs() < 1e-6);
        // The older whole-text measurement gives the same total.
        let whole = quick_bits(&e, text).unwrap();
        assert!((whole - r.bits()).abs() < 1e-2 * whole, "{whole} {}", r.bits());
        let (lo, hi) = r.range();
        assert!(lo < r.perplexity() && r.perplexity() < hi);
        assert!(apart(&r, &r).iter().all(|x| x.1 == x.2));
    }

    #[test]
    fn a_translator_and_a_masked_encoder_can_be_surprised() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures");
        let m = std::sync::Arc::new(modeldive_engine::seq2seq::open(&fixtures.join("runners3/t5_v1_1")).unwrap());
        let ask = Ask { text: "a small text".into(), source: "a text".into(), ..Default::default() };
        let r = read(&Probe::S2s(m.clone()), &ask, &|_| {}).unwrap();
        // By hand: the chance of the first target token right after the start token.
        let first = m.first_logits_ids(&m.tokenize("a text").1, m.gen.decoder_start).unwrap();
        let id = m.tokenize("a small text").1[0];
        let p = modeldive_engine::model::softmax_vec(&first)[id as usize];
        assert!((r.pieces[0].nats + p.ln()).abs() < 1e-3, "{} {}", r.pieces[0].nats, -p.ln());
        let enc = std::sync::Arc::new(modeldive_engine::encoder::open(&fixtures.join("runners1/bert_mlm")).unwrap());
        let r = read(&Probe::Enc(enc), &Ask { text: "the cat sat on the mat".into(), ..Default::default() }, &|_| {}).unwrap();
        assert_eq!(r.words.len(), 6);
        assert!(r.pieces.iter().any(|p| p.nats > 0.0));
    }
}
