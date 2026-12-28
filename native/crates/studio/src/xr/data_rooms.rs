//! Round nine: rooms for the views that give the headset no scene of their own but do publish
//! what they show (`View::data`): Math and Agent lab. The room is laid out from that data alone
//! (plain JSON in, a scene out, unit-tested), so the desktop view is untouched.
//!
//! Math — the gallery (style `formulas`): a bay per block of the derivation along the walk, a
//! plate per equation on its wall (the plain-text formula as its label, its title and the
//! tensors it names in its info), the equation on show lit; when a block has been walked on a
//! real input, a pedestal per stage in the aisle carrying the first values of that stage and
//! how far they stand from the engine's own.
//!
//! Agent lab — the run in time (style `agents`): time runs along the walk, a lane per kind of
//! step (model call, tool, …), a block per step from its start to its end as thick as the
//! tokens it used and coloured by how it ended, a pillar per model as tall as its share of the
//! tokens, the playhead as a gate. The view publishes how many wires a run has, not the wires
//! themselves, so steps are joined in time order within a lane only.

use std::sync::Arc;

use modeldive_core::Json;

use super::facade::Weight;
use super::scene::{Edge, Node, Pick, Scene};
use crate::lang::{tr, tr_dyn, trf};

fn text(j: &Json, k: &str) -> String {
    j.get(k).and_then(Json::as_str).unwrap_or("").to_string()
}

fn num(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0)
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() > n {
        s.chars().take(n.saturating_sub(1)).chain(std::iter::once('…')).collect()
    } else {
        s.to_string()
    }
}

/// A formula as a line of text: the layout commands dropped, the common ones as their signs.
pub fn plain(tex: &str) -> String {
    let mut s = tex.to_string();
    for (a, b) in [("\\leftarrow", "←"), ("\\rightarrow", "→"), ("\\top", "ᵀ"), ("\\left", ""), ("\\right", ""), ("\\qquad", "  "), ("\\quad", "  "), ("\\,", " "), ("\\;", " "), ("\\!", ""), ("\\leftarrow", "←"), ("\\rightarrow", "→"), ("\\to", "→"), ("\\cdot", "·"), ("\\times", "×"), ("\\ell", "ℓ"), ("\\odot", "⊙"), ("\\top", "ᵀ"), ("\\sigma", "σ"), ("\\theta", "θ"), ("\\phi", "φ"), ("\\alpha", "α"), ("\\beta", "β"), ("\\gamma", "γ"), ("\\epsilon", "ε"), ("\\sum", "Σ"), ("\\sqrt", "√"), ("\\frac", ""), ("\\begin{pmatrix}", "["), ("\\end{pmatrix}", "]"), ("\\\\", "; "), ("\\operatorname", ""), ("\\mathrm", ""), ("\\text", ""), ("\\mathbf", ""), ("\\,", " ")] {
        s = s.replace(a, b);
    }
    // What is left of a command is its name; braces become brackets only where they group a fraction.
    let s = s.replace("}{", ")/(").replace('{', "(").replace('}', ")").replace('\\', "").replace('&', " ");
    let mut out = String::new();
    for w in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
    }
    out
}

/// The room for a view's published data, when it has one.
pub fn room(view: &str, model: &str, data: &Json, weights: &dyn Fn(&str) -> Option<Arc<Weight>>) -> Option<Scene> {
    match view {
        "Math" => math(model, data, weights),
        "Agent lab" => agents(data),
        _ => None,
    }
}

pub const MATH_BLOCKS: usize = 96;
pub const MATH_EQUATIONS: usize = 12;

pub fn math(model: &str, data: &Json, weights: &dyn Fn(&str) -> Option<Arc<Weight>>) -> Option<Scene> {
    let d = data.get("derivation")?;
    let blocks = d.get("blocks").and_then(Json::as_array)?;
    if blocks.is_empty() {
        return None;
    }
    let shown_eq = data.at(&["scene", "equation"]).and_then(Json::as_str).unwrap_or("");
    let shown_layer = data.at(&["scene", "layer"]).and_then(Json::as_f64).map(|v| v as usize);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let bay = 0.9f32;
    let count = blocks.len().min(MATH_BLOCKS);
    let plates: usize = blocks.iter().take(count).map(|b| b.get("equations").and_then(Json::as_array).map_or(0, |e| e.len().min(MATH_EQUATIONS))).sum();
    nodes.push(Node::sphere("entry", "label", [0.0, 1.5, 0.6], 0.03, [150, 190, 255]).label(clip(&text(d, "title"), 60)).info(format!("{} · {}", model, text(d, "family"))));
    for (bi, b) in blocks.iter().take(count).enumerate() {
        let z = -(bi as f32) * bay;
        let layer = b.get("layer").and_then(Json::as_f64).map(|v| v as usize);
        let lit = layer.is_some() && layer == shown_layer;
        let eqs = b.get("equations").and_then(Json::as_array).unwrap_or(&[]);
        let id = format!("S{bi}");
        nodes.push(
            Node::cube(id.clone(), "stage", [0.0, 0.0, z], [1.05, 0.012, bay * 0.46], if lit { [255, 176, 64] } else { [70, 84, 110] })
                .label(clip(&text(b, "title"), 40))
                .pick(Pick { layer, ..Default::default() })
                .alpha(if lit { 0.95 } else { 0.6 })
                .info(trf("{} equations", &[&eqs.len()])),
        );
        if bi > 0 {
            edges.push(Edge::new(format!("w{bi}"), format!("S{}", bi - 1), id.clone(), 0.4, [120, 140, 170]));
        }
        // Equations on the two walls, alternating, lowest first.
        for (ei, e) in eqs.iter().take(MATH_EQUATIONS).enumerate() {
            let side = if ei % 2 == 0 { -1.0 } else { 1.0 };
            let row = (ei / 2) as f32;
            let on = lit && text(e, "id") == shown_eq;
            let mut tensors: Vec<String> = Vec::new();
            for t in e.get("symbols").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|s| s.get("tensor").and_then(Json::as_str)) {
                if !tensors.iter().any(|x| x == t) {
                    tensors.push(t.to_string());
                }
            }
            let mut info = vec![text(e, "title"), text(e, "latex")];
            if !tensors.is_empty() {
                info.push(format!("{}: {}", tr("tensors"), tensors.join(", ")));
            }
            let p = text(e, "paradigm");
            if !p.is_empty() {
                info.push(p);
            }
            let half = [0.012, 0.17, bay * 0.4];
            let mut plate = Node::cube(format!("Q{bi}.{ei}"), "equation", [side * 1.0, 0.5 + row * 0.42, z], half, if on { [255, 220, 120] } else { [120, 150, 210] })
                .label(clip(&plain(&text(e, "latex")), 44))
                .pick(Pick { layer, unit: Some(ei), ..Default::default() })
                .alpha(if on { 1.0 } else { 0.8 })
                .info(info.join(" · "));
            // On the plate: the weights the equation multiplies by.
            plate.cells = super::facade::plate(half, plate.color, (super::facade::ALL / plates.max(1)).clamp(24, 160), &tensors.iter().filter_map(|t| weights(t)).collect::<Vec<_>>());
            nodes.push(plate);
        }
    }
    // The walk on a real input: a pedestal per stage with its first values.
    if let Some(w) = data.get("walk") {
        let layer = num(w, "layer") as usize;
        let at = blocks.iter().take(count).position(|b| b.get("layer").and_then(Json::as_f64).map(|v| v as usize) == Some(layer)).unwrap_or(0);
        let z = -(at as f32) * bay;
        let stages = w.get("stages").and_then(Json::as_array).unwrap_or(&[]);
        let n = stages.len().clamp(1, 40);
        for (si, s) in stages.iter().take(n).enumerate() {
            let x = -0.7 + 1.4 * (si as f32 + 0.5) / n as f32;
            let vals: Vec<f32> = s.get("values").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).unwrap_or_default();
            let err = s.get("engine_max_abs_diff").and_then(Json::as_f64);
            let size = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
            let h = 0.06 + 0.3 * (size / (1.0 + size));
            let ok = err.is_none_or(|e| e < 1e-2);
            let mut n = Node::cube(format!("K{si}"), "value", [x, h, z], [0.5 / n as f32, h, 0.06], if ok { [120, 220, 160] } else { [255, 110, 90] })
                .label(clip(&text(s, "id"), 16))
                .pick(Pick { layer: Some(layer), unit: Some(si), ..Default::default() })
                .info(format!("{} · {} {} · {}", text(s, "latex"), tr("width"), num(s, "width") as usize, err.map_or_else(|| tr("not checked against the engine"), |e| format!("{} {e:.2e}", tr("largest difference from the engine")))));
            if !vals.is_empty() {
                n = n.bars(&vals);
            }
            nodes.push(n);
            if si > 0 {
                edges.push(Edge::new(format!("k{si}"), format!("K{}", si - 1), format!("K{si}"), 0.6, [120, 220, 160]));
            }
        }
    }
    if let Some(w) = data.get("whole") {
        let facts = [("params", tr("parameters")), ("active_params", tr("active parameters")), ("flops_per_token_1k", tr("operations per token at 1,024 tokens")), ("kv_bytes_per_token", tr("KV cache bytes per token"))];
        let rows: Vec<String> = facts.iter().filter(|(k, _)| w.get(k).is_some()).map(|(k, name)| format!("{name}: {:.3e}", num(w, k))).collect();
        nodes.push(Node::panel("P.whole", [0.0, 1.9, -(count as f32) * bay], 0.6, 0.2).label(tr("The whole model in numbers")).info(rows.join(" · ")));
    }
    Some(Scene { source: "Math".into(), style: "formulas".into(), title: format!("{} — {}", model, trf("{} blocks of equations", &[&count])), family: "math".into(), nodes, edges, timeline: None })
}

pub const AGENT_STEPS: usize = 400;

fn kind_colour(state: &str, lane: usize) -> [u8; 3] {
    match state {
        "failed" | "error" => [255, 100, 90],
        "running" => [255, 200, 90],
        "waiting" | "queued" => [150, 160, 180],
        _ => [[110, 170, 255], [120, 220, 160], [200, 140, 255], [255, 170, 110], [110, 220, 230], [230, 200, 110]][lane % 6],
    }
}

pub fn agents(data: &Json) -> Option<Scene> {
    let steps = data.get("nodes").and_then(Json::as_array).filter(|s| !s.is_empty())?;
    let duration = num(data, "duration").max(1e-6) as f32;
    let playhead = num(data, "playhead") as f32;
    let length = 6.0f32;
    let zt = |t: f32| -length * (t / duration).clamp(0.0, 1.0);
    // Lanes: one per kind of step, in order of first appearance.
    let mut lanes: Vec<String> = Vec::new();
    for s in steps.iter().take(AGENT_STEPS) {
        let k = text(s, "kind");
        if !lanes.contains(&k) {
            lanes.push(k);
        }
    }
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let lane_x = |i: usize| -0.9 + 1.8 * (i as f32 + 0.5) / lanes.len().max(1) as f32;
    for (i, k) in lanes.iter().enumerate() {
        let n = steps.iter().filter(|s| text(s, "kind") == *k).count();
        nodes.push(Node::cube(format!("S{i}"), "stage", [lane_x(i), 0.0, -length / 2.0], [0.8 / lanes.len().max(1) as f32, 0.006, length / 2.0], [60, 72, 96]).label(format!("{} · {n}", tr_dyn(k))).alpha(0.5).info(trf("{} steps of this kind", &[&n])));
    }
    let top_tokens = steps.iter().map(|s| num(s, "tokens")).fold(1.0, f64::max) as f32;
    let mut last: Vec<Option<String>> = vec![None; lanes.len()];
    for s in steps.iter().take(AGENT_STEPS) {
        let lane = lanes.iter().position(|k| *k == text(s, "kind")).unwrap_or(0);
        let (t0, t1) = (num(s, "t0") as f32, s.get("t1").and_then(Json::as_f64).map_or(playhead, |v| v as f32));
        let (z0, z1) = (zt(t0), zt(t1.max(t0)));
        let tokens = num(s, "tokens") as f32;
        let h = 0.03 + 0.35 * (tokens / top_tokens).sqrt();
        let state = text(s, "state");
        let id = format!("n{}", num(s, "id") as i64);
        nodes.push(
            Node::cube(id.clone(), "step", [lane_x(lane), h, (z0 + z1) / 2.0], [0.5 / lanes.len().max(1) as f32, h, ((z0 - z1) / 2.0).max(0.012)], kind_colour(&state, lane))
                .label(clip(&text(s, "title"), 28))
                .pick(Pick { unit: Some(num(s, "id") as usize), ..Default::default() })
                .info(format!("{} · {} · {} · {:.1}–{:.1} s · {} {}", tr_dyn(&text(s, "kind")), tr_dyn(&state), text(s, "model"), t0, t1, tokens as u64, tr("tokens"))),
        );
        if let Some(prev) = last[lane].replace(id.clone()) {
            edges.push(Edge::new(format!("e{id}"), prev, id, 0.3, [130, 150, 180]).arc(0.05));
        }
    }
    // The models at the far end: a pillar each, as tall as its share of the tokens.
    if let Some(models) = data.get("models").and_then(Json::as_array) {
        let total: f64 = models.iter().map(|m| num(m, "input_tokens") + num(m, "output_tokens")).sum::<f64>().max(1.0);
        for (i, m) in models.iter().take(12).enumerate() {
            let used = num(m, "input_tokens") + num(m, "output_tokens");
            let h = 0.05 + 1.2 * (used / total) as f32;
            let x = -0.9 + 1.8 * (i as f32 + 0.5) / models.len().clamp(1, 12) as f32;
            nodes.push(
                Node::cube(format!("K{i}"), "class", [x, h, -length - 0.5], [0.08, h, 0.08], [255, 190, 90])
                    .label(clip(&text(m, "model"), 24))
                    .info(format!("{} · {} {} · {} {} · {} {}", text(m, "role"), num(m, "requests") as u64, tr("requests"), num(m, "input_tokens") as u64, tr("tokens in"), num(m, "output_tokens") as u64, tr("tokens out")))
                    .bars(&[(used / total) as f32]),
            );
        }
    }
    // The gate you walk through: a frame, not a pane in front of what comes after it.
    let mut now = Node::cube("NOW", "marker", [0.0, 0.8, zt(playhead)], [1.0, 0.006, 0.006], [255, 176, 64]).label(format!("{playhead:.1} s")).info(format!("{} · {} ${:.4} · {} {}", tr("playhead"), tr("cost"), num(data, "cost_usd"), num(data, "wires") as u64, tr("wires")));
    now.cells = [-1.0f32, 1.0].map(|x| super::scene::Cell { d: [x, -0.4, 0.0], h: [0.006, 0.4, 0.006], c: [255, 176, 64] }).to_vec();
    nodes.push(now);
    if let Some(log) = data.get("log").and_then(Json::as_array) {
        let lines: Vec<String> = log.iter().rev().take(6).rev().filter_map(|l| l.as_str().map(|s| clip(s, 90))).collect();
        if !lines.is_empty() {
            nodes.push(Node::panel("P.log", [1.4, 1.2, -1.0], 0.5, 0.3).label(tr("Latest events")).info(lines.join(" · ")));
        }
    }
    let title = text(data, "title");
    Some(Scene { source: "Agent lab".into(), style: "agents".into(), title: if title.is_empty() { tr("Agent lab") } else { title }, family: "agents".into(), nodes, edges, timeline: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_room_has_a_bay_per_block_and_a_plate_per_equation() {
        let data = Json::parse(
            r#"{"derivation":{"title":"Tiny","family":"llama","blocks":[
                {"layer":0,"title":"Attention","equations":[{"id":"q","title":"Queries","latex":"q = W_Q x","symbols":[{"id":"w","tensor":"l0.q"},{"id":"x","tensor":null}],"paradigm":"attention"},{"id":"a","title":"Weights","latex":"a = softmax(qk)"}]},
                {"layer":1,"title":"MLP","equations":[{"id":"m","title":"MLP","latex":"y = W_d act(W_u x)","symbols":[{"tensor":"l1.up"},{"tensor":"l1.down"},{"tensor":"l1.up"}]}]}]},
              "scene":{"layer":0,"equation":"a","latex":"a = softmax(qk)","tensors":[]},
              "walk":{"layer":1,"token":2,"stages":[{"id":"x","latex":"x","width":4,"values":[1,-2,0.5,0],"engine_max_abs_diff":1e-6},{"id":"y","latex":"y","width":4,"values":[0.1,0.2],"engine_max_abs_diff":0.5}],"max_err":0.5},
              "whole":{"params":1000,"active_params":900}}"#,
        )
        .unwrap();
        let s = math("tiny", &data, &|t| (t == "l1.up").then(|| Arc::new(Weight { rows: 2, cols: 2, v: vec![1.0, -0.5, 0.2, 0.0], filter: None }))).unwrap();
        assert_eq!(s.style, "formulas");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "stage").count(), 2);
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "equation").count(), 3);
        let lit = s.nodes.iter().find(|n| n.id == "Q0.1").unwrap();
        assert_eq!(lit.color, [255, 220, 120], "the equation on show is lit");
        assert_eq!(lit.label, "a = softmax(qk)");
        // The plate of an equation with weights is built of them.
        let mlp = s.nodes.iter().find(|n| n.id == "Q1.0").unwrap();
        assert!(mlp.cells.len() == 4 + 2 * 4 && mlp.info.contains("l1.up, l1.down") && lit.cells.len() == 4, "{} {}", mlp.cells.len(), mlp.info);
        assert_eq!(plain("h \\leftarrow h + W_O\\,[o_1]"), "h ← h + W_O [o_1]");
        assert_eq!(plain("y = \\frac{x}{\\sqrt{d}}"), "y = (x)/(√(d))");
        // The walk stands in the bay of its layer; the stage that disagrees with the engine is red.
        let k0 = s.nodes.iter().find(|n| n.id == "K0").unwrap();
        let k1 = s.nodes.iter().find(|n| n.id == "K1").unwrap();
        assert_eq!(k0.values, vec![1.0, -2.0, 0.5, 0.0]);
        assert!((k0.p[2] + 0.9).abs() < 1e-5 && k1.color == [255, 110, 90] && k0.color == [120, 220, 160]);
        assert!(s.nodes.iter().any(|n| n.id == "P.whole" && n.info.contains("1.000e3")));
        assert!(math("tiny", &Json::object(), &|_| None).is_none());
    }

    #[test]
    fn agent_room_puts_steps_in_time_and_lanes() {
        let data = Json::parse(
            r#"{"title":"Run","duration":10,"playhead":5,"wires":3,"cost_usd":0.01,
              "nodes":[{"id":1,"kind":"model","title":"Plan","state":"done","model":"m1","t0":0,"t1":2,"tokens":100},
                       {"id":2,"kind":"tool","title":"Search","state":"failed","model":"","t0":2,"t1":3,"tokens":0},
                       {"id":3,"kind":"model","title":"Answer","state":"running","model":"m1","t0":3,"t1":null,"tokens":400}],
              "models":[{"model":"m1","role":"main","requests":2,"input_tokens":300,"output_tokens":200}],
              "log":["0:01 m1 call → ok"]}"#,
        )
        .unwrap();
        let s = agents(&data).unwrap();
        assert_eq!(s.style, "agents");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "stage").count(), 2, "two lanes");
        let (a, b, c) = (s.nodes.iter().find(|n| n.id == "n1").unwrap(), s.nodes.iter().find(|n| n.id == "n2").unwrap(), s.nodes.iter().find(|n| n.id == "n3").unwrap());
        assert!(a.p[2] > b.p[2] && b.p[2] > c.p[2], "later steps stand further along the walk");
        assert!(a.p[0] == c.p[0] && a.p[0] != b.p[0], "steps of one kind share a lane");
        assert_eq!(b.color, [255, 100, 90]);
        // The running step ends at the playhead; the biggest step is the tallest.
        let half = c.box_size.unwrap();
        assert!((c.p[2] - half[2] - -3.0).abs() < 1e-4 && half[1] > a.box_size.unwrap()[1]);
        assert_eq!(s.edges.len(), 1, "joined in time order within a lane");
        assert!(s.nodes.iter().any(|n| n.id == "K0" && n.values == vec![1.0]));
        assert!(agents(&Json::object()).is_none());
        // Nothing has run yet: no empty hall with a gate in it.
        assert!(agents(&Json::parse(r#"{"nodes":[],"duration":0}"#).unwrap()).is_none());
    }
}
