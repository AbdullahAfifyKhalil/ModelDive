//! Tokenization space (3-D): text → bytes → BPE merges → token ids → embedding rows, as one
//! structure you can walk through, rebuilt live as you type. Every UTF-8 byte is a block on the
//! floor; above each token rises its merge tree, rebuilt from the tokenizer's own merge ranks
//! (leaves = byte-level symbols, each join = one learned merge, lower rank = learned earlier);
//! the root carries the token id and, above it, a panel with the start of that token's embedding
//! row. Special tokens, whitespace-carrying tokens and multi-byte characters (Arabic, CJK,
//! emoji: several bytes under one character) are coloured apart. Behind it stands a forest of
//! the vocabulary (an even sample of ids, height = merge depth). A second tokenizer (the
//! comparison model) gets its own row in front. The scene builder is public so the headset can
//! reuse it (`View::scene`).

use std::collections::HashMap;

use modeldive_core::{obj, Json};
use modeldive_engine::enc_tok::EncoderTokenizer;
use modeldive_engine::encoder::Encoder;
use modeldive_engine::s2s_tok::S2sTokenizer;
use modeldive_engine::seq2seq::Seq2Seq;
use modeldive_engine::Tokenizer;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui, Theme};

use super::f3d::{mix, rgb, scene_spec, short, Stage};
use super::probe::{need_probe, Probe};
use super::{ActionSpec, View};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Tokenization space";

/// One node of a token's merge tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Merge {
    pub text: String,
    pub depth: usize,
    pub kids: Option<(usize, usize)>,
    pub rank: Option<usize>,
}

/// How BPE made a vocabulary string, from the shared builder (`xr::spaces::merge_tree`, the
/// headset's): leaves first, then each merge with its children, depth and rank. Strings that are
/// not one vocabulary entry give their characters only.
pub fn merge_tree(tok: &Tokenizer, raw: &str) -> Vec<Merge> {
    let Some(id) = tok.id(raw) else { return raw.chars().map(|c| Merge { text: c.to_string(), depth: 0, kids: None, rank: None }).collect() };
    let t = crate::xr::spaces::merge_tree(tok, id);
    let mut nodes: Vec<Merge> = t.leaves.iter().map(|c| Merge { text: c.clone(), depth: 0, kids: None, rank: None }).collect();
    for (a, b, rank, text) in t.merges {
        let depth = nodes[a].depth.max(nodes[b].depth) + 1;
        nodes.push(Merge { text, depth, kids: Some((a, b)), rank: Some(rank) });
    }
    nodes
}

/// What a token is, for colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sort {
    Special,
    Space,
    MultiByte,
    Plain,
}

pub fn sort_of(tok: &Tokenizer, id: u32, raw: &str, text: &str) -> Sort {
    if tok.eos.contains(&id) || tok.bos == Some(id) || (raw.starts_with('<') && raw.ends_with('>') && raw.len() > 2) {
        Sort::Special
    } else if text.chars().any(|c| c.len_utf8() > 1) || text.contains('\u{fffd}') {
        Sort::MultiByte
    } else if raw.starts_with(['Ġ', 'Ċ', '▁', ' ']) || text.starts_with(char::is_whitespace) {
        Sort::Space
    } else {
        Sort::Plain
    }
}

/// The token row of one tokenizer.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub ids: Vec<u32>,
    pub raw: Vec<String>,
    pub text: Vec<String>,
    pub bytes: Vec<usize>,
}

pub fn tokenize(tok: &Tokenizer, text: &str) -> Row {
    let ids = tok.encode(text);
    let raw: Vec<String> = ids.iter().map(|&i| tok.token(i).to_string()).collect();
    let words: Vec<String> = ids.iter().map(|&i| tok.decode(&[i], false)).collect();
    let byte_level = tok.merge_count() > 0 && tok.token(tok.id(&tok.byte_char(b' ').to_string()).unwrap_or(u32::MAX)).chars().count() == 1;
    let bytes = raw.iter().zip(&words).map(|(r, w)| if byte_level && !(r.starts_with('<') && r.ends_with('>')) { r.chars().count() } else { w.len().max(1) }).collect();
    Row { ids, raw, text: words, bytes }
}

fn sort_colour(th: &Theme, s: Sort) -> [u8; 3] {
    match s {
        Sort::Special => rgb(th.warning),
        Sort::Space => rgb(th.palette[2]),
        Sort::MultiByte => rgb(th.palette[3]),
        Sort::Plain => rgb(th.series),
    }
}

/// Tokenizer interface for building the 3-D tokenization space: BPE / RWKV (`Tokenizer`),
/// encoder WordPiece / Unigram / BPE (`EncoderTokenizer`), or seq2seq SentencePiece (`S2sTokenizer`).
enum Vocab<'a> {
    Bpe(&'a Tokenizer),
    Enc(&'a EncoderTokenizer, HashMap<&'a str, u32>, Vec<u32>),
    S2s(&'a S2sTokenizer, HashMap<&'a str, u32>),
}

impl<'a> Vocab<'a> {
    fn from_bpe(tok: &'a Tokenizer) -> Self {
        Vocab::Bpe(tok)
    }

    fn from_enc(tok: &'a EncoderTokenizer) -> Self {
        let mut map = HashMap::with_capacity(tok.vocab_size());
        for i in 0..tok.vocab_size() as u32 {
            map.entry(tok.token(i)).or_insert(i);
        }
        Vocab::Enc(tok, map, tok.special_ids())
    }

    fn from_s2s(tok: &'a S2sTokenizer) -> Self {
        let mut map = HashMap::with_capacity(tok.vocab_size());
        for i in 0..tok.vocab_size() as u32 {
            map.entry(tok.token(i)).or_insert(i);
        }
        Vocab::S2s(tok, map)
    }

    fn vocab_size(&self) -> usize {
        match self {
            Vocab::Bpe(t) => t.vocab_size(),
            Vocab::Enc(t, ..) => t.vocab_size(),
            Vocab::S2s(t, ..) => t.vocab_size(),
        }
    }

    fn token(&self, id: u32) -> &str {
        match self {
            Vocab::Bpe(t) => t.token(id),
            Vocab::Enc(t, ..) => t.token(id),
            Vocab::S2s(t, ..) => t.token(id),
        }
    }

    fn id(&self, token: &str) -> Option<u32> {
        match self {
            Vocab::Bpe(t) => t.id(token),
            Vocab::Enc(_, map, _) | Vocab::S2s(_, map) => map.get(token).copied(),
        }
    }

    fn merge_count(&self) -> usize {
        match self {
            Vocab::Bpe(t) => t.merge_count(),
            Vocab::Enc(..) | Vocab::S2s(..) => 0,
        }
    }

    fn is_byte_level(&self) -> bool {
        match self {
            Vocab::Bpe(t) => t.merge_count() > 0 && t.token(t.id(&t.byte_char(b' ').to_string()).unwrap_or(u32::MAX)).chars().count() == 1,
            Vocab::Enc(..) | Vocab::S2s(..) => false,
        }
    }

    fn is_special(&self, id: u32, raw: &str) -> bool {
        let bracketed = (raw.starts_with('<') && raw.ends_with('>') && raw.len() > 2) || (raw.starts_with('[') && raw.ends_with(']') && raw.len() > 2);
        match self {
            Vocab::Bpe(t) => t.eos.contains(&id) || t.bos == Some(id) || (raw.starts_with('<') && raw.ends_with('>') && raw.len() > 2),
            Vocab::Enc(_, _, sp) => sp.contains(&id) || bracketed,
            Vocab::S2s(..) => bracketed,
        }
    }

    fn sort(&self, id: u32, raw: &str, text: &str) -> Sort {
        if self.is_special(id, raw) {
            Sort::Special
        } else if text.chars().any(|c| c.len_utf8() > 1) || text.contains('\u{fffd}') {
            Sort::MultiByte
        } else if raw.starts_with(['Ġ', 'Ċ', '▁', ' ']) || text.starts_with(char::is_whitespace) {
            Sort::Space
        } else {
            Sort::Plain
        }
    }

    fn is_wordpiece(&self, row: &Row) -> bool {
        row.raw.iter().any(|r| r.starts_with("##")) || self.id("##s").is_some() || (0..self.vocab_size() as u32).any(|i| self.token(i).starts_with("##"))
    }

    fn tokenize(&self, text: &str) -> Row {
        match self {
            Vocab::Bpe(t) => tokenize(t, text),
            Vocab::Enc(t, ..) => {
                let enc = t.encode(text, None);
                let ids = enc.ids;
                let raw = enc.pieces;
                let words: Vec<String> = ids.iter().map(|&i| t.display(i)).collect();
                let bytes = raw.iter().zip(&words).map(|(r, w)| if (r.starts_with('[') && r.ends_with(']')) || (r.starts_with('<') && r.ends_with('>')) { r.len().max(1) } else { w.len().max(1) }).collect();
                Row { ids, raw, text: words, bytes }
            }
            Vocab::S2s(t, ..) => {
                let (_, ids) = t.encode(text, None);
                let raw: Vec<String> = ids.iter().map(|&i| t.token(i).to_string()).collect();
                let words: Vec<String> = ids.iter().map(|&i| t.display(i)).collect();
                let bytes = raw.iter().zip(&words).map(|(r, w)| if (r.starts_with('[') && r.ends_with(']')) || (r.starts_with('<') && r.ends_with('>')) { r.len().max(1) } else { w.len().max(1) }).collect();
                Row { ids, raw, text: words, bytes }
            }
        }
    }

    fn merge_tree(&self, raw: &str) -> Vec<Merge> {
        match self {
            Vocab::Bpe(t) => merge_tree(t, raw),
            Vocab::Enc(..) | Vocab::S2s(..) => raw.chars().map(|c| Merge { text: c.to_string(), depth: 0, kids: None, rank: None }).collect(),
        }
    }
}

/// Source model for the 3-D tokenization space (vocabulary + optional embedding table).
enum TokModel<'a> {
    Lm(&'a Engine),
    Enc(&'a Encoder),
    S2s(&'a Seq2Seq),
}

impl<'a> TokModel<'a> {
    fn from_probe(p: &'a Probe) -> Self {
        match p {
            Probe::Llm(e) => TokModel::Lm(e),
            Probe::Enc(e) => TokModel::Enc(e),
            Probe::S2s(s) => TokModel::S2s(s),
        }
    }

    fn vocab(&self) -> Vocab<'a> {
        match self {
            TokModel::Lm(e) => Vocab::from_bpe(&e.tokenizer),
            TokModel::Enc(e) => Vocab::from_enc(&e.tokenizer),
            TokModel::S2s(s) => Vocab::from_s2s(s.tokenizer()),
        }
    }

    fn embed_row(&self, id: u32) -> Option<(Vec<f32>, usize)> {
        match self {
            TokModel::Lm(e) => {
                let emb = &e.model.embed;
                if (id as usize) < emb.rows {
                    let mut v = vec![0f32; emb.cols];
                    emb.row(id as usize, &mut v);
                    let cols = emb.cols;
                    v.truncate(32);
                    Some((v, cols))
                } else {
                    None
                }
            }
            TokModel::Enc(e) => e.token_vector(id).map(|mut v| {
                let cols = v.len();
                v.truncate(32);
                (v, cols)
            }),
            TokModel::S2s(s) => {
                let mut v = s.embedding(id);
                if v.is_empty() {
                    None
                } else {
                    let cols = v.len();
                    v.truncate(32);
                    Some((v, cols))
                }
            }
        }
    }
}

/// The tokenization scene for `text` (and a second tokenizer in front when given).
pub fn build_scene(th: &Theme, main: &Engine, other: Option<(&Engine, String)>, text: &str, forest: usize) -> (Scene, Vec<Row>) {
    build_scene_for(th, TokModel::Lm(main), other.map(|(e, n)| (TokModel::Lm(e), n)), text, forest)
}

fn build_scene_for(th: &Theme, main: TokModel<'_>, other: Option<(TokModel<'_>, String)>, text: &str, forest: usize) -> (Scene, Vec<Row>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut rows = Vec::new();
    let main_vocab = main.vocab();
    let other_vocab = other.as_ref().map(|(m, _)| m.vocab());
    let mut towers: Vec<(&TokModel<'_>, &Vocab<'_>, String, f32)> = vec![(&main, &main_vocab, String::new(), 0.0)];
    if let (Some((m, name)), Some(v)) = (&other, &other_vocab) {
        towers.push((m, v, name.clone(), 0.55));
    }
    let bw = 0.032f32;
    for (ti, (m, tok, name, z)) in towers.iter().enumerate() {
        let row = tok.tokenize(text);
        let byte_level = tok.is_byte_level();
        let total: usize = row.bytes.iter().sum::<usize>().max(1);
        let mut x = -(total as f32) * bw / 2.0;
        let tb = text.as_bytes();
        let mut at = 0usize;
        let mut spans: Vec<(f32, f32)> = Vec::new();
        for (k, &id) in row.ids.iter().enumerate() {
            let nb = row.bytes[k];
            spans.push((x, nb as f32 * bw));
            let sort = tok.sort(id, &row.raw[k], &row.text[k]);
            let c = sort_colour(th, sort);
            let piece_bytes = if sort == Sort::Special { row.raw[k].as_bytes() } else { row.text[k].as_bytes() };
            // Bytes on the floor.
            for b in 0..nb {
                let byte = if byte_level { tb.get(at + b).copied() } else { piece_bytes.get(b).copied() };
                let lead = byte.is_some_and(|v| v & 0xC0 != 0x80);
                let label = byte.map_or(String::new(), |v| format!("{v:02X}"));
                nodes.push(Node::cube(format!("y{ti}_{k}_{b}"), "byte", [x + (b as f32 + 0.5) * bw, 0.0, *z], [bw * 0.42, 0.008, 0.018], if lead { mix(th.surface, th.ink, 0.25) } else { mix(th.surface, th.ink, 0.1) }).label(if nb <= 6 { label.clone() } else { String::new() }).pick(Pick { token: Some(k), unit: Some(at + b), ..Default::default() }).info(trf("Byte {} of the text: 0x{}{}", &[&(at + b), &label, &if lead { String::new() } else { format!(" {}", tr(" (continues a multi-byte character)").trim_start()) }])));
            }
            // The merge tree above the token's bytes.
            let tree = tok.merge_tree(&row.raw[k]);
            let leaves = tree.iter().filter(|n| n.kids.is_none()).count().max(1);
            let span = nb as f32 * bw;
            let mut px: Vec<f32> = Vec::new();
            let mut li = 0usize;
            let mut top = 0usize;
            for (mi, node) in tree.iter().enumerate() {
                let p = match node.kids {
                    None => {
                        li += 1;
                        x + span * (li as f32 - 0.5) / leaves as f32
                    }
                    Some((a, b)) => (px[a] + px[b]) / 2.0,
                };
                px.push(p);
                top = top.max(node.depth);
                let y = 0.06 + node.depth as f32 * 0.05;
                let nid = format!("m{ti}_{k}_{mi}");
                let info = match node.rank {
                    Some(r) => trf("Merge “{}” (merge rank {})", &[&node.text, &r]),
                    None => trf("Symbol “{}”", &[&node.text]),
                };
                nodes.push(Node::sphere(nid.clone(), "merge", [p, y, *z], if node.kids.is_some() { 0.009 } else { 0.006 }, mix(th.sequential(0.2 + 0.1 * node.depth as f32), c.map(|v| v as f32 / 255.0).into_color(), 0.5)).pick(Pick { token: Some(k), ..Default::default() }).info(info));
                if let Some((a, b)) = node.kids {
                    for ch in [a, b] {
                        edges.push(Edge::new(format!("me{ti}_{k}_{mi}_{ch}"), format!("m{ti}_{k}_{ch}"), nid.clone(), 0.35, c));
                    }
                }
            }
            // The id, and the start of its embedding row.
            let cx = x + span / 2.0;
            let ytop = 0.06 + top as f32 * 0.05 + 0.07;
            let id_node = format!("t{ti}_{k}");
            nodes.push(Node::sphere(id_node.clone(), "token", [cx, ytop, *z], 0.016, c).label(format!("{id}")).pick(Pick { token: Some(k), unit: Some(id as usize), ..Default::default() }).info(trf("Token {}: id {}, “{}” (stored as “{}”), {} bytes, {} merges", &[&k, &id, &row.text[k], &row.raw[k], &nb, &tree.iter().filter(|n| n.kids.is_some()).count()])));
            if let Some(&root) = tree.len().checked_sub(1).as_ref() {
                edges.push(Edge::new(format!("tr{ti}_{k}"), format!("m{ti}_{k}_{root}"), id_node.clone(), 0.5, c));
            }
            if let Some((v, cols)) = m.embed_row(id) {
                let mut p = Node::panel(format!("e{ti}_{k}"), [cx, ytop + 0.08, *z], span.max(0.03) * 0.9, 0.06).heat(4, 8, &v).info(trf("Embedding row of id {} (first 32 of {} values)", &[&id, &cols]));
                p.pick = Pick { token: Some(k), unit: Some(id as usize), ..Default::default() };
                nodes.push(p);
                edges.push(Edge::new(format!("te{ti}_{k}"), id_node, format!("e{ti}_{k}"), 0.3, rgb(th.muted)));
            }
            x += span;
            if byte_level || sort != Sort::Special {
                at += nb;
            }
        }
        if tok.merge_count() == 0 && !bytes_only(tok) {
            lattice(th, tok, &row, &spans, *z, ti, &mut nodes);
        }
        if !name.is_empty() {
            nodes.push(Node::sphere(format!("name{ti}"), "label", [-(total as f32) * bw / 2.0 - 0.08, 0.0, *z], 0.006, rgb(th.muted)).label(name.clone()));
        }
        rows.push(row);
    }
    // The vocabulary forest: an even sample of ids, by merge depth (or piece length when there are no merges).
    let tok = &main_vocab;
    let has_merges = tok.merge_count() > 0;
    let v = tok.vocab_size().max(1);
    let n = forest.min(v);
    for s in 0..n {
        let id = (s * v / n.max(1)) as u32;
        let raw = tok.token(id);
        let depth = if has_merges {
            tok.merge_tree(raw).last().map_or(0, |m| m.depth)
        } else {
            raw.trim_start_matches("##").trim_start_matches('▁').chars().count().min(12)
        };
        let sort = tok.sort(id, raw, raw);
        let a = s as f32 / n as f32;
        nodes.push(Node::sphere(format!("v{id}"), "vocab", [(a - 0.5) * 2.4, 0.02 + depth as f32 * 0.035, -0.6 - 0.15 * ((s * 7) % 5) as f32], 0.006, sort_colour(th, sort)).alpha(0.7).pick(Pick { unit: Some(id as usize), ..Default::default() }).info(trf("Vocabulary id {}: “{}”, merge depth {}", &[&id, &raw, &depth])));
    }
    (Scene { source: SOURCE.into(), style: "tokenization".into(), title: tr("Tokenization space"), family: "text".into(), nodes, edges, timeline: None }, rows)
}

/// Tokenizers without merges (WordPiece, SentencePiece Unigram): the lattice of every vocabulary
/// piece that fits inside each word, stacked by length in front of the bytes, the pieces the
/// tokenizer chose lit in their token's colour. WordPiece takes the longest piece from the left
/// (continuations carry "##"); Unigram picks the most probable path through this lattice.
fn lattice(th: &Theme, tok: &Vocab<'_>, row: &Row, spans: &[(f32, f32)], z: f32, ti: usize, nodes: &mut Vec<Node>) {
    let wordpiece = tok.is_wordpiece(row);
    // Words: (first token, tokens' (start char, end char)), chars with their x places.
    let mut w = 0usize;
    let mut k = 0usize;
    let mut drawn = 0usize;
    while k < row.ids.len() {
        if row.raw[k].starts_with('[') || (row.raw[k].starts_with('<') && row.raw[k].ends_with('>')) {
            k += 1;
            continue;
        }
        let starts = |r: &str| if wordpiece { !r.starts_with("##") } else { r.starts_with('▁') };
        let mut end = k + 1;
        while end < row.ids.len() && !starts(&row.raw[end]) && !(row.raw[end].starts_with('[') || row.raw[end].starts_with('<')) {
            end += 1;
        }
        let mut chars: Vec<char> = Vec::new();
        let mut xs: Vec<(f32, f32)> = Vec::new();
        let mut chosen: Vec<(usize, usize, usize)> = Vec::new();
        for t in k..end {
            let core: Vec<char> = row.raw[t].strip_prefix("##").unwrap_or(&row.raw[t]).chars().collect();
            let (x0, span) = spans[t];
            let n = core.len().max(1);
            if !core.is_empty() {
                chosen.push((chars.len(), chars.len() + core.len(), t));
            }
            for (i, c) in core.iter().enumerate() {
                chars.push(*c);
                xs.push((x0 + span * i as f32 / n as f32, span / n as f32));
            }
        }
        let n = chars.len();
        let max_len = chosen.iter().map(|c| c.1 - c.0).max().unwrap_or(0).max(16);
        for i in 0..n {
            for j in i + 1..=(i + max_len).min(n) {
                let piece: String = chars[i..j].iter().collect();
                let key = if wordpiece && i > 0 { format!("##{piece}") } else { piece.clone() };
                let Some(id) = tok.id(&key) else { continue };
                if drawn >= 600 {
                    return;
                }
                drawn += 1;
                let used = chosen.iter().find(|c| c.0 == i && c.1 == j).map(|c| c.2);
                let (x0, x1) = (xs[i].0, xs[j - 1].0 + xs[j - 1].1);
                let c = used.map_or(rgb(th.muted), |t| sort_colour(th, tok.sort(row.ids[t], &row.raw[t], &row.text[t])));
                let h = (j - i) as f32;
                let mut nd = Node::cube(format!("lat{ti}_{w}_{i}_{j}"), "lattice", [(x0 + x1) / 2.0, 0.02 + 0.022 * h, z + 0.07], [((x1 - x0) / 2.0 - 0.002).max(0.002), 0.006, if used.is_some() { 0.008 } else { 0.004 }], c).info(if used.is_some() { trf("Vocabulary piece “{}” (id {}): the one the tokenizer chose here", &[&crate::xr::spaces::show(&key), &id]) } else { trf("Vocabulary piece “{}” (id {}): fits here but was not chosen", &[&crate::xr::spaces::show(&key), &id]) });
                if used.is_none() {
                    nd = nd.alpha(0.45);
                } else {
                    nd.label = crate::xr::spaces::show(&key);
                }
                nodes.push(nd);
            }
        }
        w += 1;
        k = end;
    }
    if drawn > 0 {
        let x = spans.first().map_or(0.0, |s| s.0) - 0.08;
        nodes.push(Node::sphere(format!("latname{ti}"), "label", [x, 0.08, z + 0.07], 0.006, rgb(th.muted)).label(if wordpiece { tr("WordPiece: longest piece from the left") } else { tr("Unigram lattice: most probable path") }));
    }
}

/// A vocabulary of single bytes only (a small model taught from scratch): there is nothing to choose
/// between, so no lattice of pieces is drawn.
fn bytes_only(tok: &Vocab) -> bool {
    let n = tok.vocab_size();
    (0..n.min(2000)).all(|i| {
        let t = tok.token(i as u32);
        t.starts_with('<') || t.chars().count() <= 1
    })
}

trait IntoColor {
    fn into_color(self) -> modeldive_ui::canvas::Color;
}
impl IntoColor for [f32; 3] {
    fn into_color(self) -> modeldive_ui::canvas::Color {
        modeldive_ui::canvas::Color { r: self[0], g: self[1], b: self[2], a: 1.0 }
    }
}

pub struct TokSpace {
    text: String,
    chat: bool,
    forest: usize,
    rows: Vec<Row>,
    stage: Stage,
}

impl Default for TokSpace {
    fn default() -> Self {
        TokSpace { text: "Hello world! مرحبا بالعالم 👋 tokenization".into(), chat: false, forest: 1500, rows: Vec::new(), stage: Stage::default() }
    }
}

impl TokSpace {
    fn input(&self, p: &Probe) -> String {
        if let Probe::Llm(e) = p {
            if self.chat && e.tokenizer.id("<|im_start|>").is_some() {
                return format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", self.text);
            }
        }
        self.text.clone()
    }
}

impl View for TokSpace {
    fn name(&self) -> &'static str {
        mark("Tokenization space")
    }
    fn group(&self) -> &'static str {
        "Model"
    }
    fn section(&self) -> super::Section {
        super::Section::Understand
    }
    fn hint(&self) -> &'static str {
        mark("Walk through how text becomes bytes, merges, token ids and embedding rows, live as you type")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Encoder | crate::ModelKind::Translation | crate::ModelKind::Unknown)
    }
    fn reset(&mut self) {
        self.rows.clear();
        self.stage = Stage::default();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Tokenization space for {:?}{}.\n", self.text, if self.chat { " (chat template)" } else { "" });
        for (i, r) in self.rows.iter().enumerate() {
            s += &format!("Tokenizer {}: {} tokens, {} bytes: {}\n", i + 1, r.ids.len(), r.bytes.iter().sum::<usize>(), r.ids.iter().zip(&r.text).map(|(id, t)| format!("{id}:{t:?}")).collect::<Vec<_>>().join(" "));
        }
        s + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! { "text" => self.text.clone(), "chat" => self.chat, "tokenizers" => Json::Array(self.rows.iter().map(|r| obj! { "ids" => Json::Array(r.ids.iter().map(|&i| Json::from(i as i64)).collect()), "tokens" => Json::Array(r.text.iter().map(|t| Json::from(t.clone())).collect()), "stored" => Json::Array(r.raw.iter().map(|t| Json::from(t.clone())).collect()), "bytes" => Json::Array(r.bytes.iter().map(|&b| Json::from(b)).collect()) }).collect()) }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("tokenize", mark("Tokenize the text"), "Show `text` as bytes, merge trees, token ids and embedding rows in 3-D (and the comparison model's tokenizer in front when one is open).").str("text", "The text.").req().bool("chat", "Wrap it in the model's chat template first.").int("forest", "How many vocabulary entries the background forest shows (default 1500)."),
            scene_spec("The tokenization structure: select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "tokenize" => {
                if let Some(t) = args.get("text").and_then(Json::as_str) {
                    self.text = t.to_string();
                }
                if let Some(c) = args.get("chat").and_then(Json::as_bool) {
                    self.chat = c;
                }
                if let Some(f) = args.get("forest").and_then(Json::as_i64) {
                    self.forest = f.clamp(0, 200_000) as usize;
                }
                Some(format!("tokenizing {:?}", short(&self.text, 40)))
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(p) = &target.prompt {
            if !p.trim().is_empty() {
                self.text = p.clone();
            }
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("Tokenization space"), &tr("Type below: the text is split into bytes (floor), joined by the tokenizer's learned merges (the trees, lower rank = learned earlier) into tokens (ids on top) whose embedding rows float above. Yellow = special tokens, green = tokens carrying a space, purple = multi-byte characters. Behind: a sample of the vocabulary by merge depth."));
        let Some(probe) = need_probe(ui, ctx, body) else { return };
        let other = ctx.other.as_mut().and_then(|o| {
            let name = modeldive_core::source::display_name(&o.path);
            let p = match o.kind {
                crate::ModelKind::Encoder => match o.encoder() {
                    crate::Runner::Ready(e) => Some(Probe::Enc(e)),
                    _ => None,
                },
                crate::ModelKind::Translation => match o.translator() {
                    crate::Runner::Ready(s) => Some(Probe::S2s(s)),
                    _ => None,
                },
                _ => o.engine().map(Probe::Llm),
            };
            p.map(|p| (p, name))
        });
        let mut y = body.y;
        let cw = super::button_width(ui, &tr("Chat template"), 120.0) + 24.0;
        crate::components::act::text_field(ui, "tokenize", id("tokspace-text"), ui.at(body, 0.0, (body.w - cw - 12.0).max(120.0), y, 30.0), &mut self.text, &tr("Text"));
        crate::components::act::checkbox(ui, "tokenize", ui.at(body, body.w - cw, cw, y + 4.0, 22.0), &tr("Chat template"), &mut self.chat);
        y += 38.0;
        if let Some(r0) = self.rows.first() {
            let mut line = trf("{} tokens from {} bytes", &[&r0.ids.len(), &r0.bytes.iter().sum::<usize>()]);
            if let Some(r1) = self.rows.get(1) {
                line += &format!(" · {}", trf("comparison tokenizer: {} tokens", &[&r1.ids.len()]));
            }
            ui.label(ui.at(body, 0.0, body.w, y, 16.0), &line, 12.0, Font::Regular, t.ink2);
        }
        y += 24.0;
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        let input = self.input(&probe);
        let model_tag = ctx.model.as_ref().map_or(String::new(), |m| m.path.display().to_string());
        let key = format!("{model_tag}:{input}:{}:{}:{}", self.forest, other.as_ref().map_or(String::new(), |o| o.1.clone()), t.dark);
        if key != self.stage.s3.key {
            let (s, rows) = build_scene_for(t, TokModel::from_probe(&probe), other.as_ref().map(|(p, n)| (TokModel::from_probe(p), n.clone())), &input, self.forest);
            self.rows = rows;
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, stage, &[], false);
    }
}

#[cfg(test)]
mod tests {
    fn lattice_of(dir: &str, text: &str) -> Vec<crate::xr::scene::Node> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures").join(dir);
        let enc = modeldive_engine::enc_tok::EncoderTokenizer::open(&root).expect("encoder tokenizer");
        let vocab = super::Vocab::from_enc(&enc);
        let row = vocab.tokenize(text);
        let spans: Vec<(f32, f32)> = (0..row.ids.len()).map(|k| (k as f32 * 0.1, 0.1)).collect();
        let mut nodes = Vec::new();
        super::lattice(&modeldive_ui::Theme::dark(), &vocab, &row, &spans, 0.0, 0, &mut nodes);
        nodes
    }

    #[test]
    fn lattice_lights_the_chosen_pieces_for_wordpiece_and_unigram() {
        for (dir, text) in [("runners1/bert_cls", "the movie was great"), ("runners2/tok_uni_metaspace", "hello world")] {
            let nodes = lattice_of(dir, text);
            let chosen = nodes.iter().filter(|n| n.kind == "lattice" && !n.label.is_empty()).count();
            let other = nodes.iter().filter(|n| n.kind == "lattice" && n.label.is_empty()).count();
            let label = nodes.iter().find(|n| n.kind == "label").map(|n| n.label.as_str()).unwrap_or("");
            assert!(chosen >= 1, "{dir}: no chosen piece");
            assert!(other >= 1, "{dir}: no alternative pieces in lattice");
            assert!(!label.is_empty(), "{dir}: missing lattice label");
            eprintln!("{dir}: {chosen} chosen, {other} other pieces ({label})");
        }
    }

    #[test]
    fn bert_encoder_builds_tokenization_scene_with_lattice_and_embeddings() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures/runners1/bert_cls");
        let enc = modeldive_engine::encoder::Encoder::open(&root).expect("bert encoder");
        let (scene, rows) = super::build_scene_for(&modeldive_ui::Theme::dark(), super::TokModel::Enc(&enc), None, "the movie was great", 50);
        assert_eq!(rows.len(), 1);
        assert!(scene.nodes.iter().any(|n| n.kind == "lattice" && !n.label.is_empty()));
        assert!(scene.nodes.iter().any(|n| n.id.starts_with("e0_")));
        assert!(scene.nodes.iter().any(|n| n.kind == "vocab"));
    }

    #[test]
    fn colour_mixing_is_bounded() {
        let c = super::IntoColor::into_color([0.2, 0.4, 0.6]);
        assert!((c.g - 0.4).abs() < 1e-6);
    }
}
