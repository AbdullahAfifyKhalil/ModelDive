//! A model laid out in pieces that can be picked up: every block of its repeated parts and every
//! layer beside them, whatever kind of model it is. Pieces are taken off, put elsewhere, doubled,
//! swapped, turned down, thinned out, shaken, or changed number by number; `edits` says all of
//! that as changes of the weights.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use modeldive_core::edited::{alike, numbered, stacks, Block, Change, Edits, Stack};
use modeldive_core::{Json, Source, TensorInfo};

/// More pieces than this beside the blocks are gathered by the part they belong to.
const LOOSE_MAX: usize = 48;

/// Tensors whose output goes straight into the stream a block adds to: turning a block down turns
/// these down, so that at 0 the block adds nothing.
const WRITERS: [&str; 26] = [
    "self_attn.dense", "fc_out",
    "o_proj", "down_proj", "c_proj", "dense_4h_to_h", "output.dense", "attention.dense", "fc2", "out_proj", "proj_out", "to_out.0", "linear2", "dense.linear", "mlp.dense2", "feed_forward.w_2", "layer.0.SelfAttention.o", "layer.1.EncDecAttention.o",
    "DenseReluDense.wo", "attn_output", "ffn_down", "attn.proj", "mlp.proj", "lin2", "out_lin", "ff.net.2",
];

fn writes(rest: &str) -> bool {
    WRITERS.iter().any(|w| rest.contains(w)) || rest.contains("experts.") && rest.contains(".w2")
}

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// Its own for as long as the table lives.
    pub id: u32,
    /// The repeated part it is a block of, whose blocks can change places.
    pub stack: Option<usize>,
    pub block: Block,
    /// What its tensors' names start with, in the model they come from.
    pub root: String,
    /// The bias an exporter gave a name of its own (`onnx::Conv_37`): part of this layer.
    pub bias: Option<String>,
    /// What it is called on the screen.
    pub name: String,
    pub numel: u64,
    /// 1 as it is, 0 silent, more than 1 louder.
    pub level: f32,
    /// Random numbers added, as a share of the weights' own spread.
    pub noise: f32,
    /// This share of its smallest weights set to zero.
    pub prune: f32,
    pub seed: u64,
    /// The piece whose weights it has instead of its own.
    pub wears: Option<String>,
    /// Changes of single tensors, by what follows the root.
    pub fine: BTreeMap<String, Vec<Change>>,
    /// Left out (blocks) or silenced (everything else).
    pub off: bool,
}

/// What the rest of a bias with a name of its own is called.
const BIAS: &str = ".bias";
/// Between the name of a list that goes with a block and what follows the number in it.
const BESIDE: char = '\u{1}';

impl Piece {
    /// Its tensors in `tensors`: (what follows the root, tensor).
    pub fn tensors<'a>(&self, tensors: &'a [TensorInfo]) -> Vec<(&'a str, &'a TensorInfo)> {
        let mut v = tensors_of(tensors, &self.root);
        if let Some(b) = &self.bias {
            v.extend(tensors.iter().find(|t| t.name == *b).map(|t| (BIAS, t)));
        }
        v
    }
    /// The whole name of one of its tensors.
    pub fn full(&self, rest: &str) -> String {
        match &self.bias {
            Some(b) if rest == BIAS => b.clone(),
            _ if rest.contains(BESIDE) => {
                let (list, rest) = rest.split_once(BESIDE).unwrap_or(("", rest));
                format!("{list}{}{rest}", self.block.index)
            }
            _ => format!("{}{rest}", self.root),
        }
    }
    pub fn touched(&self) -> bool {
        self.off || self.level != 1.0 || self.noise > 0.0 || self.prune > 0.0 || self.wears.is_some() || self.fine.values().any(|v| !v.is_empty()) || self.block.model.is_some()
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Table {
    pub stacks: Vec<Stack>,
    /// Bottom to top: the way in, the blocks, the way out.
    pub pieces: Vec<Piece>,
    next: u32,
}

/// A place a piece can be put down on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spot {
    Bin,
    /// Before this piece of the same part.
    Before(u32),
    /// After the last block of a part.
    End(usize),
    /// Changes places (or weights) with this piece.
    With(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// A model needs at least one block of a part.
    LastOne,
    /// The two are not of one shape.
    Shapes,
    /// It cannot stand there.
    Nowhere,
    /// It is turned down to nothing, so nothing written into it comes out.
    Silent,
    Same,
}

/// The tensors of a piece in `tensors`: (what follows the root, tensor).
pub fn tensors_of<'a>(tensors: &'a [TensorInfo], root: &str) -> Vec<(&'a str, &'a TensorInfo)> {
    tensors.iter().filter_map(|t| t.name.strip_prefix(root).filter(|r| r.is_empty() || r.starts_with(['.', '/', '_']) || root.ends_with(['.', '/'])).map(|r| (r, t))).collect()
}

fn starts(name: &str, root: &str) -> bool {
    name.strip_prefix(root).is_some_and(|r| r.is_empty() || r.starts_with(['.', '/', '_']))
}

fn module(name: &str, depth: usize) -> &str {
    name.match_indices(['.', '/']).nth(depth).map_or_else(|| name.rfind(['.', '/']).map_or(name, |i| &name[..i]), |(i, _)| &name[..i])
}

/// Where a layer beside the blocks stands: 0 on the way in, 1 on the way out, 2 at its end.
fn side(name: &str) -> usize {
    let n = name.to_ascii_lowercase();
    let has = |v: &[&str]| v.iter().any(|k| n.contains(k));
    let leaf = n.rsplit(['.', '/']).next().unwrap_or("");
    if ["lm_head", "classifier", "head", "heads", "score", "qa_outputs", "output"].contains(&leaf) {
        2
    } else if has(&["lm_head", "classifier", "head", "logits", "ln_f", "final", "output_norm", "score", "qa_outputs", "pooler", "conv_out", "proj_out", "post_"]) {
        1
    } else {
        usize::from(!has(&["embed", "wte", "wpe", "patch", "token", "input", "stem", "conv_in", "conv1", "in_layer", "feature_extractor", "pre_", "shared", "pos", "cls", "scaler", "time_"]))
    }
}

fn floats(t: &TensorInfo) -> bool {
    t.readable && !t.dtype.starts_with('i') && !t.dtype.starts_with('u') && !t.dtype.starts_with('I') && !t.dtype.starts_with('U') && t.dtype != "bool" && t.dtype != "BOOL"
}

impl Table {
    pub fn new(tensors: &[TensorInfo]) -> Table {
        let all = stacks(tensors);
        let of_stack = |name: &str| -> Option<(usize, usize)> { numbered(name).and_then(|(p, n, _)| all.iter().position(|s| s.prefixes().any(|q| q == p)).map(|s| (s, n))) };
        // Loose layers by the module they are in; by a wider one when there are very many.
        let names: Vec<&str> = tensors.iter().filter(|t| floats(t) && of_stack(&t.name).is_none()).map(|t| t.name.as_str()).collect();
        let depth = (0..8).rev().find(|&d| names.iter().map(|n| module(n, d)).collect::<BTreeSet<_>>().len() <= LOOSE_MAX).unwrap_or(0);
        let mut table = Table { stacks: all.clone(), pieces: Vec::new(), next: 1 };
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        for t in tensors.iter().filter(|t| floats(t)) {
            let (root, stack, index) = match of_stack(&t.name) {
                Some((s, n)) => (format!("{}{n}", all[s].prefix), Some(s), n),
                None => (module(&t.name, depth).to_string(), None, 0),
            };
            let at = *seen.entry(root.clone()).or_insert_with(|| {
                let id = table.next;
                table.next += 1;
                table.pieces.push(Piece { id, stack, block: Block::own(index), name: root.clone(), root, bias: None, numel: 0, level: 1.0, noise: 0.0, prune: 0.0, seed: u64::from(id), wears: None, fine: BTreeMap::new(), off: false });
                table.pieces.len() - 1
            });
            table.pieces[at].numel += t.numel();
        }
        // Headers are often in the alphabet's order: blocks go by their number, and what is beside
        // them by what its name says. Without blocks the file's own order is the way through.
        if !all.is_empty() {
            let first = |s: usize| table.pieces.iter().position(|p| p.stack == Some(s)).unwrap_or(0);
            let places: Vec<usize> = (0..all.len()).map(first).collect();
            let mut keyed: Vec<((usize, usize, usize), Piece)> = table
                .pieces
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let key = match p.stack {
                        Some(s) => (1, places[s], p.block.index),
                        None => (side(&p.name) * 2, i, 0),
                    };
                    (key, p.clone())
                })
                .collect();
            keyed.sort_by_key(|k| k.0);
            table.pieces = keyed.into_iter().map(|k| k.1).collect();
        }
        for p in &mut table.pieces {
            if p.stack.is_some_and(|s| !all[s].movable(tensors)) {
                p.stack = None;
            }
        }
        table
    }

    /// Put the layers of a model without blocks in the order its graph runs them, and call the ones
    /// an exporter only numbered (`onnx::Conv_37`) by what they do.
    pub fn follow(&mut self, graph: &Json) {
        if !self.stacks.is_empty() {
            return;
        }
        let mut count: BTreeMap<String, usize> = BTreeMap::new();
        let mut first: BTreeMap<&str, (usize, usize, String)> = BTreeMap::new();
        for (i, n) in graph.get("nodes").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
            let op = n.get("op").and_then(Json::as_str).unwrap_or("");
            let held: Vec<(usize, &str)> = n.get("inputs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).enumerate().filter(|(_, s)| self.pieces.iter().any(|p| starts(s, &p.root))).collect();
            if held.is_empty() {
                continue;
            }
            let k = count.entry(op.to_string()).or_insert(0);
            *k += 1;
            for (j, s) in held {
                let part = if j == 0 { "" } else if j == 1 { " weight" } else if j == 2 { " bias" } else { " extra" };
                first.entry(s).or_insert((i, j, format!("{op} {k}{part}")));
            }
        }
        let place = |p: &Piece| first.iter().filter(|(s, _)| starts(s, &p.root)).map(|(_, v)| v).min().cloned();
        let mut keyed: Vec<((usize, usize), Piece)> = Vec::with_capacity(self.pieces.len());
        for mut p in std::mem::take(&mut self.pieces) {
            let at = place(&p);
            if let Some((_, _, name)) = at.as_ref().filter(|_| p.root.contains("::")) {
                p.name.clone_from(name);
            }
            keyed.push((at.map_or((usize::MAX, 0), |a| (a.0, a.1)), p));
        }
        keyed.sort_by_key(|k| k.0);
        // A layer and its bias are one piece.
        let mut out: Vec<((usize, usize), Piece)> = Vec::with_capacity(keyed.len());
        for (at, p) in keyed {
            match out.last_mut().filter(|(b, w)| at.1 == 2 && b.1 == 1 && b.0 == at.0 && w.bias.is_none() && p.root.contains("::")) {
                Some((_, w)) => {
                    w.numel += p.numel;
                    w.name = w.name.trim_end_matches(" weight").to_string();
                    w.bias = Some(p.root);
                }
                None => out.push((at, p)),
            }
        }
        self.pieces = out.into_iter().map(|k| k.1).collect();
    }

    pub fn get(&self, id: u32) -> Option<&Piece> {
        self.pieces.iter().find(|p| p.id == id)
    }
    pub fn get_mut(&mut self, id: u32) -> Option<&mut Piece> {
        self.pieces.iter_mut().find(|p| p.id == id)
    }

    /// The blocks of a part that are in the model, in order.
    pub fn blocks(&self, stack: usize) -> impl Iterator<Item = &Piece> {
        self.pieces.iter().filter(move |p| p.stack == Some(stack) && !p.off)
    }

    /// Whether two pieces can take each other's place (or weights).
    pub fn fits(&self, tensors: &[TensorInfo], a: u32, b: u32) -> bool {
        let (Some(a), Some(b)) = (self.get(a), self.get(b)) else { return false };
        if a.stack.is_some() || b.stack.is_some() {
            return a.stack == b.stack;
        }
        let shapes = |p: &Piece| p.tensors(tensors).into_iter().map(|(r, t)| (r.to_string(), t.shape.clone())).collect::<BTreeMap<_, _>>();
        shapes(a) == shapes(b)
    }

    /// Put a piece down.
    pub fn put(&mut self, tensors: &[TensorInfo], id: u32, spot: Spot) -> Result<(), Refused> {
        let at = self.pieces.iter().position(|p| p.id == id).ok_or(Refused::Nowhere)?;
        let stack = self.pieces[at].stack;
        match spot {
            Spot::Bin => {
                if self.pieces[at].off {
                    return Err(Refused::Same);
                }
                if stack.is_some_and(|s| self.blocks(s).count() < 2) {
                    return Err(Refused::LastOne);
                }
                self.pieces[at].off = true;
            }
            Spot::Before(to) if to == id => {
                if !self.pieces[at].off {
                    return Err(Refused::Same);
                }
                self.pieces[at].off = false;
            }
            Spot::Before(to) => {
                if stack.is_none() || self.get(to).and_then(|p| p.stack) != stack {
                    return Err(Refused::Nowhere);
                }
                let mut p = self.pieces.remove(at);
                p.off = false;
                let to = self.pieces.iter().position(|p| p.id == to).unwrap_or(at);
                self.pieces.insert(to, p);
                if to == at && !self.pieces[at].off {
                    return Ok(());
                }
            }
            Spot::End(s) => {
                if stack != Some(s) {
                    return Err(Refused::Nowhere);
                }
                let mut p = self.pieces.remove(at);
                p.off = false;
                let to = self.pieces.iter().rposition(|p| p.stack == Some(s)).map_or(at, |i| i + 1);
                self.pieces.insert(to, p);
            }
            Spot::With(to) => {
                if to == id {
                    return Err(Refused::Same);
                }
                if !self.fits(tensors, id, to) {
                    return Err(Refused::Shapes);
                }
                let b = self.pieces.iter().position(|p| p.id == to).ok_or(Refused::Nowhere)?;
                if stack.is_some() {
                    self.pieces.swap(at, b);
                } else {
                    // Layers beside the blocks stay where they are and take each other's weights.
                    let own = |p: &Piece| p.wears.clone().unwrap_or_else(|| p.root.clone());
                    let (x, y) = (own(&self.pieces[at]), own(&self.pieces[b]));
                    let wear = |p: &mut Piece, w: String| p.wears = (w != p.root).then_some(w);
                    wear(&mut self.pieces[at], y);
                    wear(&mut self.pieces[b], x);
                }
            }
        }
        Ok(())
    }

    /// Another of the same block, right after it.
    pub fn double(&mut self, id: u32) -> Result<u32, Refused> {
        let at = self.pieces.iter().position(|p| p.id == id).ok_or(Refused::Nowhere)?;
        if self.pieces[at].stack.is_none() {
            return Err(Refused::Nowhere);
        }
        let mut p = self.pieces[at].clone();
        p.id = self.next;
        p.seed = u64::from(p.id);
        // The copy of a block that was taken out stands in the model.
        p.off = false;
        self.next += 1;
        let id = p.id;
        self.pieces.insert(at + 1, p);
        Ok(id)
    }

    /// A block of another model (`donor`: its number in `Edits::donors`), before a block of this one.
    pub fn graft(&mut self, own: &[TensorInfo], other: &[TensorInfo], donor: usize, index: usize, before: Option<u32>, stack: usize) -> Result<u32, Refused> {
        let s = self.stacks.get(stack).ok_or(Refused::Nowhere)?;
        if !s.prefixes().all(|p| alike(own, 0, other, index, p)) {
            return Err(Refused::Shapes);
        }
        let like = self.pieces.iter().find(|p| p.stack == Some(stack)).ok_or(Refused::Nowhere)?.clone();
        let root = format!("{}{index}", s.prefix);
        let id = self.next;
        self.next += 1;
        let p = Piece { id, block: Block { model: Some(donor), index }, name: root.clone(), root, level: 1.0, noise: 0.0, prune: 0.0, seed: u64::from(id), wears: None, fine: BTreeMap::new(), off: false, ..like };
        let to = before.and_then(|b| self.pieces.iter().position(|p| p.id == b)).or_else(|| self.pieces.iter().rposition(|p| p.stack == Some(stack)).map(|i| i + 1)).unwrap_or(0);
        self.pieces.insert(to, p);
        Ok(id)
    }

    /// Whether a part's blocks stand as they did.
    fn in_order(&self, stack: usize) -> bool {
        self.blocks(stack).map(|p| p.block).eq((0..self.stacks[stack].blocks).map(Block::own))
    }

    pub fn touched(&self) -> bool {
        self.pieces.iter().any(Piece::touched) || (0..self.stacks.len()).any(|s| self.blocks(s).next().is_some() && !self.in_order(s))
    }

    /// Where the blocks of a part come from, in their order now.
    pub fn arrangement(&self, stack: usize) -> Vec<Block> {
        self.blocks(stack).map(|p| p.block).collect()
    }

    /// The piece a tensor of the changed model belongs to, and what follows its root: a change
    /// kept there goes wherever the piece goes.
    pub fn locate(&self, now: &str) -> Option<(u32, String)> {
        if let Some((prefix, n, rest)) = numbered(now) {
            if let Some(s) = self.stacks.iter().position(|s| s.prefixes().any(|p| p == prefix)) {
                if let Some(p) = self.blocks(s).nth(n) {
                    let own = if self.stacks[s].prefix == prefix { rest.to_string() } else { format!("{prefix}{BESIDE}{rest}") };
                    return Some((p.id, own));
                }
            }
        }
        if let Some(p) = self.pieces.iter().find(|p| p.bias.as_deref() == Some(now)) {
            return Some((p.id, BIAS.to_string()));
        }
        self.pieces.iter().filter(|p| p.stack.is_none()).filter_map(|p| now.strip_prefix(p.root.as_str()).filter(|r| r.is_empty() || r.starts_with(['.', '/', '_'])).map(|r| (p, r))).max_by_key(|(p, _)| p.root.len()).map(|(p, r)| (p.id, r.to_string()))
    }

    /// A piece's tensors: one whose name fits two pieces (`head_dist.weight`: `head`, `head_dist`)
    /// belongs to the one whose name says more of it.
    pub fn tensors<'a>(&self, p: &Piece, all: &'a [TensorInfo]) -> Vec<(&'a str, &'a TensorInfo)> {
        let mut v = p.tensors(all);
        if p.stack.is_none() {
            v.retain(|(_, t)| self.pieces.iter().filter(|q| q.stack.is_none() && starts(&t.name, &q.root)).all(|q| q.root.len() <= p.root.len()) || p.bias.as_deref() == Some(t.name.as_str()));
        }
        v
    }

    /// A change of one tensor of a piece, as it stands on the table: a piece turned down is turned
    /// down after its numbers were changed, so what is written is what will come out.
    pub fn fine(&mut self, id: u32, rest: &str, c: Change, all: &[TensorInfo]) -> Result<(), Refused> {
        let Some(p) = self.get(id) else { return Err(Refused::Nowhere) };
        let mine = self.tensors(p, all);
        let turned = !mine.iter().any(|(r, _)| writes(r)) || writes(rest);
        let k = if p.off { 0.0 } else if turned { p.level } else { 1.0 };
        let c = match c {
            _ if k == 1.0 => c,
            Change::Set(_) | Change::Add(_) | Change::Low { .. } if k.abs() < 1e-3 => return Err(Refused::Silent),
            Change::Set(v) => Change::Set(v.into_iter().map(|(i, x)| (i, x / k)).collect()),
            Change::Add(v) => Change::Add(Arc::new(v.iter().map(|x| x / k).collect())),
            Change::Low { a, b, r, scale } => Change::Low { a, b, r, scale: scale / k },
            c => c,
        };
        if let Some(p) = self.get_mut(id) {
            p.fine.entry(rest.to_string()).or_default().push(c);
        }
        Ok(())
    }

    /// Everything done on the table, as changes of the model's weights.
    pub fn edits(&self, path: &Path, own: &[TensorInfo], donors: &[Arc<dyn Source>]) -> Edits {
        let mut e = Edits { path: path.to_path_buf(), donors: donors.to_vec(), ..Default::default() };
        let mut now: BTreeMap<u32, usize> = BTreeMap::new();
        for (i, s) in self.stacks.iter().enumerate().filter(|(i, _)| self.blocks(*i).next().is_some()) {
            self.blocks(i).enumerate().for_each(|(n, p)| {
                now.insert(p.id, n);
            });
            if !self.in_order(i) {
                for p in s.prefixes() {
                    e.order.insert(p.to_string(), self.arrangement(i));
                }
            }
        }
        for p in self.pieces.iter().filter(|p| p.touched() && !(p.off && p.stack.is_some())) {
            let from = match p.block.model {
                None => own,
                Some(d) => donors.get(d).map_or(own, |s| s.tensors()),
            };
            // Every list that goes with a block, under the number the block has now.
            let roots: Vec<(String, String, &str)> = match p.stack {
                Some(s) => self.stacks[s].prefixes().map(|q| (format!("{q}{}", p.block.index), format!("{q}{}", now.get(&p.id).copied().unwrap_or(0)), q)).collect(),
                None => vec![(p.root.clone(), p.root.clone(), "")],
            };
            let level = if p.off { 0.0 } else { p.level };
            for (was, is, list) in roots {
                let beside = p.stack.is_some_and(|s| self.stacks[s].prefix != list);
                let key = |rest: &str| if beside { format!("{list}{BESIDE}{rest}") } else { rest.to_string() };
                let all = if p.stack.is_some() { tensors_of(from, &was) } else { self.tensors(p, from) };
                let parts: Vec<(&str, &TensorInfo)> = all.into_iter().filter(|(_, t)| floats(t)).collect();
                let writers = parts.iter().any(|(r, _)| writes(r));
                for (rest, t) in parts {
                    let mut c = Vec::new();
                    if let Some(w) = &p.wears {
                        let name = self.pieces.iter().find(|q| q.root == *w).map_or_else(|| format!("{w}{rest}"), |q| q.full(&key(rest)));
                        c.push(Change::From { model: None, name });
                    }
                    if t.shape.len() > 1 {
                        if p.prune > 0.0 {
                            c.push(Change::Prune(p.prune));
                        }
                        if p.noise > 0.0 {
                            c.push(Change::Noise { share: p.noise, seed: p.seed });
                        }
                    }
                    c.extend(p.fine.get(&key(rest)).into_iter().flatten().cloned());
                    if level != 1.0 && (!writers || writes(rest)) {
                        c.push(Change::Scale(level));
                    }
                    if !c.is_empty() {
                        e.changes.insert(if p.stack.is_some() { format!("{is}{rest}") } else { p.full(rest) }, c);
                    }
                }
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Vec<TensorInfo> {
        let mut v = vec![TensorInfo::new("lm_head.weight", vec![8, 4], "float32", 128), TensorInfo::new("model.embed_tokens.weight", vec![8, 4], "float32", 128)];
        for l in [0, 1, 10, 11, 2, 3, 4, 5, 6, 7, 8, 9] {
            v.push(TensorInfo::new(format!("model.layers.{l}.mlp.down_proj.weight"), vec![4, 6], "float32", 96));
            v.push(TensorInfo::new(format!("model.layers.{l}.mlp.up_proj.weight"), vec![6, 4], "float32", 96));
        }
        v
    }

    fn order(t: &Table) -> Vec<usize> {
        t.arrangement(0).iter().map(|b| b.index).collect()
    }

    #[test]
    fn a_table_is_laid_out_the_way_the_model_runs() {
        let t = Table::new(&model());
        assert_eq!(t.pieces.len(), 14);
        assert_eq!((t.pieces[0].name.as_str(), t.pieces[13].name.as_str()), ("model.embed_tokens", "lm_head"));
        assert_eq!(order(&t), (0..12).collect::<Vec<_>>());
        assert!(!t.touched() && t.edits(Path::new("x"), &model(), &[]).is_empty());
    }

    #[test]
    fn pieces_are_taken_off_moved_and_doubled() {
        let (m, mut t) = (model(), Table::new(&model()));
        let id = |t: &Table, b: usize| t.pieces.iter().find(|p| p.stack == Some(0) && p.block.index == b).unwrap().id;
        let (a, b, c) = (id(&t, 0), id(&t, 5), id(&t, 11));
        t.put(&m, b, Spot::Bin).unwrap();
        t.put(&m, c, Spot::Before(a)).unwrap();
        t.double(a).unwrap();
        assert_eq!(order(&t), [11, 0, 0, 1, 2, 3, 4, 6, 7, 8, 9, 10]);
        t.put(&m, b, Spot::End(0)).unwrap();
        assert_eq!(order(&t).last(), Some(&5));
        t.get_mut(c).unwrap().level = 0.0;
        let e = t.edits(Path::new("x"), &m, &[]);
        // Silencing a block silences what it writes, under the number it has now.
        assert!(e.changes.contains_key("model.layers.0.mlp.down_proj.weight") && e.changes.len() == 1);
        assert_eq!(e.order["model.layers."].len(), 13);
        // A change learned by the block that stands first belongs to that block.
        assert_eq!(t.locate("model.layers.0.mlp.up_proj.weight"), Some((c, ".mlp.up_proj.weight".into())));
    }

    #[test]
    fn layers_beside_the_blocks_take_each_others_weights() {
        let (m, mut t) = (model(), Table::new(&model()));
        let (a, b) = (t.pieces[0].id, t.pieces[13].id);
        assert_eq!(t.put(&m, a, Spot::Before(t.pieces[2].id)), Err(Refused::Nowhere));
        t.put(&m, a, Spot::With(b)).unwrap();
        assert_eq!(t.edits(Path::new("x"), &m, &[]).changes.len(), 2);
        t.put(&m, b, Spot::With(a)).unwrap();
        assert!(!t.touched());
        t.put(&m, a, Spot::Bin).unwrap();
        assert_eq!(t.edits(Path::new("x"), &m, &[]).changes.len(), 1);
        assert_eq!(t.put(&m, a, Spot::With(t.pieces[1].id)), Err(Refused::Shapes));
    }

    #[test]
    fn the_last_block_stays() {
        let (m, mut t) = (model(), Table::new(&model()));
        let ids: Vec<u32> = t.blocks(0).map(|p| p.id).collect();
        for i in &ids[1..] {
            t.put(&m, *i, Spot::Bin).unwrap();
        }
        assert_eq!(t.put(&m, ids[0], Spot::Bin), Err(Refused::LastOne));
    }

    #[test]
    fn a_layer_and_the_bias_an_exporter_only_numbered_are_one_piece() {
        let m = vec![TensorInfo::new("onnx::Conv_33", vec![2, 1, 3, 3], "float32", 72), TensorInfo::new("onnx::Conv_34", vec![2], "float32", 8), TensorInfo::new("fc.weight", vec![2, 2], "float32", 16)];
        let mut t = Table::new(&m);
        t.follow(&Json::parse(r#"{"nodes":[{"op":"Conv","inputs":["x","onnx::Conv_33","onnx::Conv_34"]},{"op":"Gemm","inputs":["y","fc.weight"]}]}"#).unwrap());
        assert_eq!(t.pieces.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["Conv 1", "fc"]);
        assert_eq!(t.pieces[0].numel, 20);
        assert_eq!(t.pieces[0].tensors(&m).len(), 2);
        let (id, rest) = t.locate("onnx::Conv_34").unwrap();
        assert_eq!((id, t.pieces[0].full(&rest)), (t.pieces[0].id, "onnx::Conv_34".to_string()));
        t.get_mut(id).unwrap().off = true;
        let e = t.edits(Path::new("x"), &m, &[]);
        assert_eq!(e.changes.keys().collect::<Vec<_>>(), ["onnx::Conv_33", "onnx::Conv_34"]);
    }

    #[test]
    fn a_longer_name_a_level_and_a_list_beside_keep_their_own_changes() {
        // `head` and `head_dist` are two layers.
        let m = vec![TensorInfo::new("head.weight", vec![4, 4], "float32", 64), TensorInfo::new("head_dist.weight", vec![4, 4], "float32", 64)];
        let mut t = Table::new(&m);
        let id = t.pieces.iter().find(|p| p.root == "head").unwrap().id;
        t.get_mut(id).unwrap().level = 0.5;
        // What is written into a piece turned down to a half comes out as written.
        t.fine(id, ".weight", Change::Set(vec![(0, 1.0)]), &m).unwrap();
        let e = t.edits(Path::new("x"), &m, &[]);
        assert_eq!(e.changes.keys().collect::<Vec<_>>(), ["head.weight"]);
        assert_eq!(e.changes["head.weight"], [Change::Set(vec![(0, 2.0)]), Change::Scale(0.5)]);
        t.get_mut(id).unwrap().off = true;
        assert_eq!(t.fine(id, ".weight", Change::Set(vec![(0, 1.0)]), &m), Err(Refused::Silent));
        // Two lists that go together: a change of one is not a change of the other.
        let mut m = Vec::new();
        for l in 0..3 {
            m.push(TensorInfo::new(format!("attention_layers.{l}.weight"), vec![4, 4], "float32", 64));
            m.push(TensorInfo::new(format!("attention_layernorms.{l}.weight"), vec![4], "float32", 16));
        }
        let mut t = Table::new(&m);
        let (id, rest) = t.locate("attention_layernorms.1.weight").unwrap();
        t.fine(id, &rest, Change::Scale(2.0), &m).unwrap();
        assert_eq!(t.edits(Path::new("x"), &m, &[]).changes.keys().collect::<Vec<_>>(), ["attention_layernorms.1.weight"]);
        assert_eq!(t.get(id).unwrap().full(&rest), "attention_layernorms.1.weight");
    }

    #[test]
    fn what_a_block_writes_is_known_in_every_family() {
        for w in [".self_attn.dense.weight", ".mlp.fc_out.weight", ".block_sparse_moe.experts.3.w2.weight", ".mlp.down_proj.weight"] {
            assert!(writes(w), "{w}");
        }
        assert!(!writes(".mlp.w2.weight") && !writes(".self_attn.q_proj.weight"));
    }
}
