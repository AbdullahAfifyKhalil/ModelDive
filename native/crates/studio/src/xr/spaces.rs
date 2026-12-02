//! Round seven: the tokenization space and the embedding space as parts of a scene (the shared
//! scene protocol — the headset page draws them, and the desktop 3-D views can call the same
//! builders instead of keeping their own).
//!
//! Tokenization: for each token, its characters and the BPE merges that joined them, in the order
//! the tokenizer learned them (`Tokenizer::merge_rank`, replayed inside the token), up to the
//! token itself. Tokenizers without a merge table (SentencePiece unigram, WordPiece, added and
//! special tokens) give the characters only.
//!
//! Embedding: the whole vocabulary as one `cloud` node (three coordinates per token id on the
//! embedding table's main directions, token texts in `info` separated by `\u{1}`), each shown
//! token's own place, the nearest neighbours of the token on stage (cosine, over the real
//! rows), and that token's residual stream after every layer in the same coordinates.
//! Nodes carry their embedding coordinates in `values` so a client may lay the space out itself.

use modeldive_engine::tokenizer::Tokenizer;

use super::scene::{Edge, Node, Pick};
use crate::lang::tr;

/// A token's characters and the merges that built it: nodes are the leaves (0..leaves.len())
/// followed by the merges in the order they happen; a merge names its two children, its rank in
/// the tokenizer's table and the text it makes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergeTree {
    pub leaves: Vec<String>,
    pub merges: Vec<(usize, usize, usize, String)>,
}

/// Replay BPE on the token's own characters: always the adjacent pair learned earliest.
pub fn merge_tree(tok: &Tokenizer, id: u32) -> MergeTree {
    let mut sym: Vec<(usize, String)> = tok.token(id).chars().enumerate().map(|(i, c)| (i, c.to_string())).collect();
    let leaves: Vec<String> = sym.iter().map(|x| x.1.clone()).collect();
    let mut merges = Vec::new();
    while sym.len() > 1 {
        let Some((rank, i)) = (0..sym.len() - 1).filter_map(|i| tok.merge_rank(&sym[i].1, &sym[i + 1].1).map(|r| (r, i))).min() else { break };
        let text = format!("{}{}", sym[i].1, sym[i + 1].1);
        merges.push((sym[i].0, sym[i + 1].0, rank, text.clone()));
        sym[i] = (leaves.len() + merges.len() - 1, text);
        sym.remove(i + 1);
    }
    MergeTree { leaves, merges }
}

/// Byte-level markers made readable (Ġ = a space, Ċ = a new line, ▁ = SentencePiece's space).
pub fn show(s: &str) -> String {
    s.chars().map(|c| match c { 'Ġ' | '▁' => '␣', 'Ċ' => '↵', c if c.is_control() => '·', c => c }).collect()
}

/// Token `i`'s tree in front of its place `at` (characters lowest and furthest out). Nodes
/// `ch{i}.{j}` (kind char) and `mg{i}.{k}` (kind merge) carry [centre 0..1 across the token,
/// level, leaves] in `values`; the root joins the scene's token node `t{i}`.
pub fn tokenization(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, i: usize, id: u32, tree: &MergeTree, at: [f32; 3]) {
    let n = tree.leaves.len();
    if n == 0 || n > 48 {
        return;
    }
    // Per node: (first leaf, last leaf, level).
    let mut span: Vec<(usize, usize, usize)> = (0..n).map(|j| (j, j, 0)).collect();
    for (a, b, _, _) in &tree.merges {
        let (x, y) = (span[*a], span[*b]);
        span.push((x.0.min(y.0), x.1.max(y.1), x.2.max(y.2) + 1));
    }
    let top = span.iter().map(|s| s.2).max().unwrap_or(0) + 1;
    let place = |s: (usize, usize, usize)| {
        let c = (s.0 + s.1 + 1) as f32 / (2 * n) as f32;
        ([at[0] + (c - 0.5) * 0.012 * n as f32, at[1] - 0.012 * (top - s.2) as f32, at[2] + 0.02 * (top - s.2) as f32], vec![c, s.2 as f32, n as f32])
    };
    let pick = Pick { token: Some(i), ..Default::default() };
    for (j, ch) in tree.leaves.iter().enumerate() {
        let (p, v) = place(span[j]);
        nodes.push(Node::sphere(format!("ch{i}.{j}"), "char", p, 0.004, [170, 180, 200]).label(show(ch)).pick(pick.clone()).bars(&v).info(format!("{} {} · U+{:04X}", tr("character"), j, ch.chars().next().map(|c| c as u32).unwrap_or(0))));
    }
    let mut used = vec![false; n + tree.merges.len()];
    for (k, (a, b, rank, text)) in tree.merges.iter().enumerate() {
        let me = n + k;
        let (p, v) = place(span[me]);
        nodes.push(Node::sphere(format!("mg{i}.{k}"), "merge", p, 0.005, [120, 200, 170]).label(show(text)).pick(pick.clone()).bars(&v).info(format!("{} #{rank}: “{}” + “{}”", tr("merge"), show(&node_text(tree, *a)), show(&node_text(tree, *b)))));
        for (side, child) in [("a", *a), ("b", *b)] {
            used[child] = true;
            edges.push(Edge::new(format!("me{i}.{k}{side}"), child_id(i, n, child), format!("mg{i}.{k}"), 0.5, [120, 200, 170]));
        }
    }
    // What is left unmerged goes straight to the token (the root, or every character when the
    // tokenizer has no merge table for it).
    for (c, u) in used.iter().enumerate() {
        if !u {
            edges.push(Edge::new(format!("mt{i}.{c}"), child_id(i, n, c), format!("t{i}"), 0.6, [255, 190, 90]));
        }
    }
    let _ = id;
}

fn child_id(i: usize, n: usize, c: usize) -> String {
    if c < n { format!("ch{i}.{c}") } else { format!("mg{i}.{}", c - n) }
}

fn node_text(tree: &MergeTree, c: usize) -> String {
    if c < tree.leaves.len() { tree.leaves[c].clone() } else { tree.merges[c - tree.leaves.len()].3.clone() }
}

/// Embedding coordinates → the flat place used when a client does not lay the space out itself
/// (the same disc as the star sample under the tower).
pub fn flat(g: [f32; 3]) -> [f32; 3] {
    [g[0] * 0.12, -0.25 + g[2] * 0.05, g[1] * 0.12]
}

/// The whole vocabulary: `xyz` holds three coordinates per token id.
pub fn cloud(xyz: &[f32], texts: &str) -> Node {
    let mut n = Node::sphere("EMB", "cloud", [0.0, -0.25, 0.0], 0.0, [150, 170, 220]).alpha(0.0).info(texts);
    n.values = xyz.to_vec();
    n.label = tr("Embedding space");
    n
}

/// A place in the embedding space (a token's row, a neighbour, a residual state).
pub fn star(id: String, kind: &'static str, g: [f32; 3], size: f32, color: [u8; 3]) -> Node {
    Node::sphere(id, kind, flat(g), size, color).bars(&g)
}

/// The `k` rows closest to row `id` by cosine (the row itself left out).
pub fn neighbours(row: &dyn Fn(usize, &mut [f32]), rows: usize, d: usize, id: usize, k: usize) -> Vec<(usize, f32)> {
    let mut q = vec![0f32; d];
    row(id.min(rows.saturating_sub(1)), &mut q);
    let qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let mut buf = vec![0f32; d];
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for i in 0..rows {
        if i == id {
            continue;
        }
        row(i, &mut buf);
        let (mut dot, mut nn) = (0f32, 0f32);
        for (a, b) in buf.iter().zip(&q) {
            dot += a * b;
            nn += a * a;
        }
        let c = dot / (nn.sqrt().max(1e-12) * qn);
        if best.len() < k || c > best[best.len() - 1].1 {
            best.push((i, c));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            best.truncate(k);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_by_cosine() {
        let rows: Vec<[f32; 2]> = vec![[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0], [2.0, 0.1]];
        let f = |i: usize, o: &mut [f32]| o.copy_from_slice(&rows[i]);
        let n = neighbours(&f, rows.len(), 2, 0, 2);
        assert_eq!(n.iter().map(|x| x.0).collect::<Vec<_>>(), vec![4, 1], "{n:?}");
        assert!(n[0].1 > 0.99 && n[1].1 > 0.98);
    }

    #[test]
    fn tree_nodes_and_edges() {
        // "ab" + "c": two merges, the first learned earlier.
        let tree = MergeTree { leaves: vec!["a".into(), "b".into(), "c".into()], merges: vec![(0, 1, 5, "ab".into()), (3, 2, 9, "abc".into())] };
        let (mut nodes, mut edges) = (Vec::new(), Vec::new());
        tokenization(&mut nodes, &mut edges, 7, 42, &tree, [0.0, 0.0, 0.0]);
        assert_eq!(nodes.iter().filter(|n| n.kind == "char").count(), 3);
        assert_eq!(nodes.iter().filter(|n| n.kind == "merge").count(), 2);
        assert_eq!(edges.iter().filter(|e| e.b == "t7").count(), 1, "only the root joins the token");
        assert!(edges.iter().any(|e| e.a == "mg7.0" && e.b == "mg7.1"));
        let root = nodes.iter().find(|n| n.id == "mg7.1").unwrap();
        assert_eq!(root.values, vec![0.5, 2.0, 3.0]);
        assert!(root.info.contains("#9"));
    }
}
