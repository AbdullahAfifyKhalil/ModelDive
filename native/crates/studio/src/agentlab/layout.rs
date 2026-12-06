//! Auto-layout of a run's graph: columns by longest path over forward wires (a wire to an earlier
//! node — a result flowing back — does not push columns), rows ordered by the mean row of each
//! node's sources (two sweeps), in graph units (one card = `CARD_W` × its height).

use super::Run;

pub const CARD_W: f32 = 176.0;
pub const GAP_X: f32 = 64.0;
pub const GAP_Y: f32 = 16.0;

/// Height of a node's card: title bar + one row per port line + chips.
pub fn card_h(n: &super::Node) -> f32 {
    let rows = n.ins.len().max(n.outs.len()).max(1) as f32;
    34.0 + rows * 15.0 + if n.chips.is_empty() { 4.0 } else { 20.0 }
}

/// Top-left position of every node.
pub fn layout(run: &Run) -> Vec<(f32, f32)> {
    let n = run.nodes.len();
    let mut col = vec![0usize; n];
    // Nodes are added in time order, so forward wires go from lower to higher ids.
    let mut ins: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &run.edges {
        if e.from < e.to {
            ins[e.to].push(e.from);
        }
    }
    for i in 0..n {
        col[i] = ins[i].iter().map(|&f| col[f] + 1).max().unwrap_or(0);
    }
    let cols = col.iter().copied().max().map(|c| c + 1).unwrap_or(0);
    let mut by_col: Vec<Vec<usize>> = vec![Vec::new(); cols];
    for i in 0..n {
        by_col[col[i]].push(i);
    }
    let mut rank = vec![0.0f32; n];
    for c in &by_col {
        for (k, &i) in c.iter().enumerate() {
            rank[i] = k as f32;
        }
    }
    for _ in 0..2 {
        for c in by_col.iter_mut().skip(1) {
            let key: Vec<(usize, f32)> = c.iter().map(|&i| (i, if ins[i].is_empty() { rank[i] } else { ins[i].iter().map(|&f| rank[f]).sum::<f32>() / ins[i].len() as f32 })).collect();
            let mut key = key;
            key.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
            *c = key.iter().map(|k| k.0).collect();
            for (k, &i) in c.iter().enumerate() {
                rank[i] = k as f32;
            }
        }
    }
    let mut pos = vec![(0.0, 0.0); n];
    for (ci, c) in by_col.iter().enumerate() {
        // Centre each column on the tallest one.
        let mut y = 0.0;
        for &i in c {
            pos[i] = (ci as f32 * (CARD_W + GAP_X), y);
            y += card_h(&run.nodes[i]) + GAP_Y;
        }
    }
    let tallest = by_col.iter().map(|c| c.iter().map(|&i| card_h(&run.nodes[i]) + GAP_Y).sum::<f32>()).fold(0.0, f32::max);
    for c in &by_col {
        let h: f32 = c.iter().map(|&i| card_h(&run.nodes[i]) + GAP_Y).sum();
        let dy = (tallest - h) / 2.0;
        for &i in c {
            pos[i].1 += dy;
        }
    }
    pos
}

/// `layout`, with long chains of columns folded into bands stacked top to bottom so the graph
/// fills an area of this width/height `aspect` (a wide run is otherwise a thin strip).
pub fn layout_fit(run: &Run, aspect: f32) -> Vec<(f32, f32)> {
    let mut pos = layout(run);
    if pos.is_empty() {
        return pos;
    }
    let colw = CARD_W + GAP_X;
    let cols = (pos.iter().map(|p| p.0).fold(0.0, f32::max) / colw).round() as usize + 1;
    let h = pos.iter().enumerate().map(|(i, p)| p.1 + card_h(&run.nodes[i])).fold(0.0, f32::max) + GAP_Y * 4.0;
    let mut best = (1usize, f32::MAX);
    for b in 1..=cols {
        let per = cols.div_ceil(b);
        let a = per as f32 * colw / (h * b as f32);
        let d = (a.ln() - aspect.max(0.1).ln()).abs();
        if d < best.1 {
            best = (b, d);
        }
    }
    let per = cols.div_ceil(best.0);
    for p in pos.iter_mut() {
        let c = (p.0 / colw).round() as usize;
        let band = c / per;
        p.0 = (c % per) as f32 * colw;
        p.1 += band as f32 * h;
    }
    pos
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentlab::{Kind, Node, Run};

    #[test]
    fn columns_follow_wires_and_cards_do_not_overlap() {
        let mut r = Run::new("t", "t");
        for i in 0..6 {
            r.add(Node::new(0, Kind::Tool, &format!("n{i}"), i as f64));
        }
        r.wire(0, 1, "", "", 0.0);
        r.wire(0, 2, "", "", 0.0);
        r.wire(1, 3, "", "", 0.0);
        r.wire(2, 3, "", "", 0.0);
        r.wire(3, 1, "back", "", 0.0);
        r.wire(3, 4, "", "", 0.0);
        let p = layout(&r);
        assert!(p[1].0 > p[0].0 && p[3].0 > p[1].0 && p[4].0 > p[3].0);
        assert_eq!(p[1].0, p[2].0);
        let h = card_h(&r.nodes[1]);
        assert!((p[1].1 - p[2].1).abs() >= h);
    }
}
