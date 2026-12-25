//! A small network as one picture you can stand in front of: what goes in on the left, every
//! step that changes the numbers in the middle, the answer on the right. Used for the live
//! network when it is small; large ones are walked through (`halls::cnn`).

use super::halls::CnnStage;
use super::scene::{tint, Edge, Node, Pick, Scene};
use crate::lang::{mark, tr};

/// More steps than this do not fit in one view.
pub const MAX_STAGES: usize = 10;
/// Values shown as separate points; longer outputs are shown as a picture.
const MAX_UNITS: usize = 64;

/// One step of the network.
#[derive(Clone, Debug, Default)]
pub struct NetStage {
    pub op: String,
    pub stage: CnnStage,
    /// The output itself when it is one short row of numbers.
    pub units: Vec<f32>,
}

/// What the network was given.
#[derive(Clone, Debug, Default)]
pub struct NetInput {
    pub words: Vec<String>,
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f32>,
}

/// Steps that only move, cut or relabel numbers: nothing to look at.
pub fn plumbing(op: &str) -> bool {
    matches!(
        op,
        "Dropout" | "Constant" | "ConstantOfShape" | "Shape" | "Size" | "Unsqueeze" | "Squeeze" | "Reshape" | "Flatten" | "Expand" | "Cast" | "Slice" | "Range" | "Identity" | "Transpose" | "Split" | "Pad" | "Where" | "Equal" | "Concat" | "Tile"
    )
}

/// What a step does, in a plain sentence.
pub fn sentence(op: &str) -> &'static str {
    match op {
        "Conv" => mark("Looks for small patterns everywhere in the picture"),
        "ConvTranspose" | "Resize" | "Upsample" => mark("Draws it larger again"),
        "Relu" | "LeakyRelu" | "Gelu" | "Elu" | "Selu" | "HardSwish" | "Clip" => mark("Keeps the strong signals and quiets the rest"),
        "MaxPool" | "AveragePool" | "GlobalAveragePool" | "GlobalMaxPool" | "ReduceMean" => mark("Makes it smaller and keeps what matters"),
        "Gemm" | "MatMul" => mark("Mixes all the numbers together with learned weights"),
        "LSTM" | "GRU" | "RNN" => mark("Reads step by step and remembers what came before"),
        "Gather" => mark("Turns each word into numbers the model can work with"),
        "Softmax" | "Sigmoid" | "LogSoftmax" => mark("Turns scores into chances"),
        "BatchNormalization" | "LayerNormalization" | "InstanceNormalization" | "GroupNormalization" => mark("Evens out the numbers"),
        _ => mark("A small calculation on the numbers"),
    }
}

/// What to call a step: what it is for, not the name of its formula.
pub fn title(op: &str) -> String {
    match op {
        "Conv" => tr("Pattern layer"),
        "ConvTranspose" | "Resize" | "Upsample" => tr("Enlarging layer"),
        "MaxPool" | "AveragePool" | "GlobalAveragePool" | "GlobalMaxPool" | "ReduceMean" => tr("Shrinking layer"),
        "Gemm" | "MatMul" => tr("Dense layer"),
        "LSTM" | "GRU" | "RNN" => format!("{} · {op}", tr("Memory layer")),
        "Gather" => tr("Word table"),
        "Softmax" => tr("Attention"),
        _ => op.to_string(),
    }
}

/// Orange above zero, blue below, brighter the stronger.
fn heatcol(t: f32) -> [u8; 3] {
    let a = t.abs().clamp(0.0, 1.0).sqrt();
    let to = if t >= 0.0 { [255.0, 176.0, 74.0] } else { [92.0, 158.0, 255.0] };
    let from = [52.0, 62.0, 84.0];
    std::array::from_fn(|i| (from[i] + (to[i] - from[i]) * a) as u8)
}

/// `reached`: how many of the stages the replay has got to; the rest wait, faint.
pub fn network(source: &str, model: &str, input: &NetInput, stages: &[NetStage], reached: usize, chosen: Option<usize>, classes: &[(String, f32)]) -> Scene {
    let n = stages.len().min(MAX_STAGES);
    let slots = n + 1 + usize::from(!classes.is_empty());
    let dx = (3.0 / slots as f32).clamp(0.28, 0.5);
    let at = |slot: usize| (slot as f32 - (slots as f32 - 1.0) / 2.0) * dx;
    let mut nodes = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();
    // The input.
    let mut before: Vec<(String, f32)> = Vec::new();
    if !input.words.is_empty() {
        let k = input.words.len().min(24);
        let dy = (0.9 / k as f32).min(0.09);
        // Letters stand in the words they make; whole words stand one below the other.
        let letters = input.words.iter().all(|w| w.chars().count() <= 1);
        let rows: Vec<&[String]> = if letters { input.words[..k].split(|w| w.trim().is_empty()).filter(|w| !w.is_empty()).collect() } else { input.words[..k].chunks(1).collect() };
        let (mut i, tall) = (0, rows.len() as f32);
        let longest = rows.iter().map(|r| r.len()).max().unwrap_or(1) as f32;
        let (key, line) = if letters { ((dx * 1.1 / longest).min(0.085), 0.13) } else { (dx * 0.7, dy) };
        for (r, c, w) in rows.iter().enumerate().flat_map(|(r, row)| row.iter().enumerate().map(move |(c, w)| (r, c, w))) {
            let shown = w.as_str();
            let x = at(0) + (c as f32 - (rows[r].len() as f32 - 1.0) / 2.0) * key;
            nodes.push(Node::cube(format!("I{i}"), "block", [x, ((tall - 1.0) / 2.0 - r as f32) * line, 0.0], [key * 0.44, if letters { key * 0.55 } else { line * 0.42 }, 0.02], [96, 210, 190]).label(shown).info(format!("{} · {}", tr("What goes in"), shown)));
            before.push((format!("I{i}"), 1.0));
            i += 1;
        }
    } else if input.rows * input.cols > 0 && input.values.len() >= input.rows * input.cols {
        let wide = (dx * 0.92).min(0.42);
        let mut panel = if input.rows == 1 || input.cols == 1 { Node::panel("I0", [at(0), 0.0, 0.0], wide, 0.26).bars(&input.values) } else { Node::panel("I0", [at(0), 0.0, 0.0], wide, wide * input.rows as f32 / input.cols as f32).heat(input.rows, input.cols, &input.values) };
        panel = panel.label(tr("What goes in"));
        nodes.push(panel);
        before.push(("I0".into(), 1.0));
    }
    let widest = stages.iter().filter_map(|s| s.stage.chw.map(|c| c.2.max(c.1))).max().unwrap_or(1).max(1) as f32;
    for (i, s) in stages.iter().take(n).enumerate() {
        let (x, waiting) = (at(i + 1), i >= reached);
        let fade = if waiting { 0.18 } else { 1.0 };
        let pick = Pick { layer: Some(s.stage.index), ..Default::default() };
        let info = format!("{} · {} · {}", tr(sentence(&s.op)), s.op, s.stage.info);
        let edge_tint = if chosen == Some(i) { [255, 176, 64] } else { tint(i as f32 / n.max(1) as f32) };
        let mut here: Vec<(String, f32)> = Vec::new();
        let (mh, mw) = s.stage.map_hw;
        if s.stage.chw.is_some() && mh * mw > 0 && !s.stage.maps.is_empty() {
            // Feature maps: the strongest channels one behind the other, the strongest in front.
            let rel = s.stage.chw.map_or(1.0, |c| (c.2.max(c.1) as f32 / widest).sqrt()).clamp(0.3, 1.0);
            let w = (dx * 0.78).min(0.38) * rel;
            for (k, (ch, m)) in s.stage.maps.iter().filter(|(_, m)| m.len() >= mh * mw).take(5).enumerate().collect::<Vec<_>>().into_iter().rev() {
                let mut p = Node::panel(format!("C{i}.{ch}"), [x + k as f32 * 0.03, k as f32 * 0.075, -(k as f32) * 0.09], w, w * mh as f32 / mw.max(1) as f32).heat(mh, mw, m).pick(Pick { unit: Some(*ch), ..pick.clone() }).alpha(fade).info(info.clone());
                if k == 0 {
                    p = p.label(title(&s.op));
                    here.push((p.id.clone(), 1.0));
                }
                nodes.push(p);
            }
        } else if (1..=MAX_UNITS).contains(&s.units.len()) {
            // A short row of numbers: a point each, in one or more columns.
            let count = s.units.len();
            let top = s.units.iter().fold(1e-9f32, |a, v| a.max(v.abs()));
            let cols = count.div_ceil(16);
            let rows = count.div_ceil(cols);
            let dy = (1.0 / rows as f32).min(0.085);
            for (k, v) in s.units.iter().enumerate() {
                let (c, r) = (k / rows, k % rows);
                let t = v / top;
                let p = [x + (c as f32 - (cols as f32 - 1.0) / 2.0) * dy.min(dx * 0.8 / cols as f32), ((rows as f32 - 1.0) / 2.0 - r as f32) * dy, 0.0];
                let mut u = Node::sphere(format!("U{i}.{k}"), "unit", p, dy.min(0.075) * (0.2 + 0.2 * t.abs()), if waiting { [60, 70, 90] } else { heatcol(t) }).pick(Pick { unit: Some(k), ..pick.clone() }).alpha(fade).info(format!("{} · {} · #{k} = {v:.3}", tr(sentence(&s.op)), s.op));
                u.values = vec![*v];
                if k == 0 {
                    u = u.label(title(&s.op));
                }
                here.push((u.id.clone(), t.abs()));
                nodes.push(u);
            }
        } else {
            let (rows, cols, vals) = (s.stage.thumb.0, s.stage.thumb.1, &s.stage.thumb.2);
            let (r, c) = (rows.max(1) as f32, cols.max(1) as f32);
            let w = (dx * 0.86).min(0.36);
            let mut p = Node::panel(format!("C{i}.0"), [x, 0.0, 0.0], w, if matches!(s.op.as_str(), "LSTM" | "GRU" | "RNN") { w * 1.4 } else { (w * r / c).clamp(w * 0.3, w * 2.0) }).label(title(&s.op)).pick(pick).alpha(fade).info(info);
            if rows * cols > 0 && vals.len() >= rows * cols {
                p = p.heat(rows, cols, vals);
            }
            here.push((p.id.clone(), 1.0));
            nodes.push(p);
        }
        link(&mut edges, i, &before, &here, edge_tint);
        before = here;
    }
    // The answer: a bar for each likely label, the best on top.
    let k = classes.len().min(8);
    let mut last = Vec::new();
    for (i, (name, p)) in classes.iter().take(k).enumerate() {
        let w = 0.02 + 0.32 * p.clamp(0.0, 1.0);
        let mut bar = Node::cube(format!("K{i}"), "logit", [at(slots - 1) + w * 0.5, ((k as f32 - 1.0) / 2.0 - i as f32) * 0.12, 0.0], [w * 0.5, 0.036, 0.036], if i == 0 { [255, 176, 64] } else { [110, 150, 205] })
            .label(format!("{} {:.0}%", name.chars().take(20).collect::<String>(), p * 100.0))
            .info(format!("{} · {name} {:.1}%", tr("Answer"), p * 100.0));
        bar.values = vec![*p];
        last.push((bar.id.clone(), *p));
        nodes.push(bar);
    }
    link(&mut edges, n, &before, &last, [255, 176, 64]);
    Scene { source: source.into(), style: String::new(), title: model.into(), family: "network".into(), nodes, edges, timeline: Some((n, reached.min(n))) }
}

/// Threads from the strongest points of one step to the strongest of the next.
fn link(edges: &mut Vec<Edge>, i: usize, a: &[(String, f32)], b: &[(String, f32)], color: [u8; 3]) {
    let best = |v: &[(String, f32)], n: usize| {
        let mut v = v.to_vec();
        v.sort_by(|x, y| y.1.total_cmp(&x.1));
        v.truncate(n);
        v
    };
    let (a, b) = (best(a, 7), best(b, 7));
    for (x, s) in &a {
        for (y, t) in &b {
            edges.push(Edge::new(format!("w{i}.{x}.{y}"), x.clone(), y.clone(), (0.08 + 0.6 * s * t).clamp(0.05, 0.7), color));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_network_reads_from_the_input_to_the_answer() {
        let st = |op: &str, units: Vec<f32>| NetStage { op: op.into(), stage: CnnStage { label: op.into(), ..Default::default() }, units };
        let input = NetInput { rows: 2, cols: 2, values: vec![0.0, 1.0, 1.0, 0.0], ..Default::default() };
        let s = network("Live network", "net", &input, &[st("Gemm", vec![1.0, -2.0, 0.5]), st("Relu", vec![1.0, 0.0])], 1, None, &[("7".into(), 0.9)]);
        let x = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().p[0];
        assert!(x("I0") < x("U0.0") && x("U0.0") < x("U1.0") && x("U1.0") < x("K0"));
        assert!(s.nodes.iter().find(|n| n.id == "U1.0").unwrap().alpha < 0.5, "a step not reached yet waits faintly");
        assert_eq!(s.timeline, Some((2, 1)));
        let ids: std::collections::HashSet<_> = s.nodes.iter().map(|n| n.id.as_str()).collect();
        assert!(s.edges.iter().all(|e| ids.contains(e.a.as_str()) && ids.contains(e.b.as_str())));
        assert!(plumbing("Constant") && !plumbing("Conv"));
    }
}
