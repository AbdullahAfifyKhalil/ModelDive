//! Per-family headset scenes built from real engine data (ROADMAP 6k round two). The views copy
//! what their run measured into these plain structs; the builders lay it out in metres and attach
//! the values themselves to the nodes (`Node::values`, `Node::grid`, `Node::info`) so the headset
//! can draw charts, heatmaps and tensor slices in place. Level of detail: every layer and head up
//! to `MAX_LAYERS` × `MAX_HEADS` (Qwen2.5-1.5B = 28 × 12 fits whole), every token up to
//! `MAX_TOKENS` (older ones are thinned, the newest kept), stars capped by the caller.

use super::scene::{tint, Edge, Node, Pick, Scene};
use crate::lang::{mark, tr, trf};

pub const MAX_LAYERS: usize = 160;
pub const MAX_HEADS: usize = 96;
pub const MAX_TOKENS: usize = 256;
/// Token columns that get lattice edges (their strongest look per layer).
pub const LATTICE_TOKENS: usize = 96;

/// One token of a text run.
#[derive(Clone, Debug, Default)]
pub struct TextToken {
    pub text: String,
    pub prompt: bool,
    pub special: bool,
    pub p: f32,
    pub entropy: f32,
    pub alternatives: Vec<(String, f32)>,
}

/// The inside of the step on stage (what the engine measured for that token).
#[derive(Clone, Debug, Default)]
pub struct TextStep {
    /// Attention over earlier positions (late layers, averaged over heads).
    pub focus: Vec<f32>,
    /// Per attention layer: each head's largest weight.
    pub heads: Vec<(usize, Vec<f32>)>,
    /// Per attention layer: the positions it looked at most (averaged over heads).
    pub layer_top: Vec<(usize, Vec<(usize, f32)>)>,
    /// Logit lens: (state index, 0 = embedding; guess; probability).
    pub lens: Vec<(usize, String, f32)>,
    pub experts: Vec<(usize, Vec<(usize, f32)>)>,
    /// Residual stream size after the embedding and each layer.
    pub norms: Vec<f32>,
    /// Recurrent layers: (layer, half-life, kept, gate, lane).
    pub memory: Vec<(usize, f32, f32, f32, Vec<f32>)>,
    pub seconds: f64,
    /// Per attention layer, per head: its strongest positions (position, weight).
    pub head_top: Vec<(usize, Vec<Vec<(usize, f32)>>)>,
    /// Per attention layer: each head's output size.
    pub head_out: Vec<Vec<f32>>,
    /// Residual stream per state (embedding first) and MLP output per layer: full hidden vectors.
    pub residual: Vec<Vec<f32>>,
    pub ffn: Vec<Vec<f32>>,
    /// Logit lens top five per state.
    pub lens_top: Vec<(usize, Vec<(String, f32)>)>,
    /// KV cache: per layer, each cached key's size.
    pub kv: Vec<Vec<f32>>,
    /// Round four: per dense layer, the strongest MLP intermediate neurons for this token:
    /// (layer, width, [(neuron, act, gate, up, DLA — NaN when not attributed)]).
    pub neurons: Vec<(usize, usize, Vec<(u32, f32, f32, f32, f32)>)>,
    /// Per attention layer: this token's raw K and V (sampled).
    pub kv_raw: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per attention layer: each head's direct logit attribution to the chosen token.
    pub head_dla: Vec<Vec<f32>>,
    /// One backward pass for this token, when run: |grad| per state and grad × act per state.
    pub grad: Option<(Vec<f32>, Vec<Vec<f32>>)>,
}

/// One weight matrix of a layer, summarised as a terrain: block means of |w| on a grid.
#[derive(Clone, Debug, Default)]
pub struct WeightMap {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub grid: (usize, usize),
    pub mean_abs: Vec<f32>,
    pub info: String,
    /// Simulated 4-bit round-trip error per weight block (relative RMS), on the same grid.
    pub quant: Vec<f32>,
}

/// A text model's run, as the headset draws it.
#[derive(Clone, Debug, Default)]
pub struct TextRun {
    pub model: String,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub tokens: Vec<TextToken>,
    pub shown: usize,
    /// The token on stage (index into tokens) and its step.
    pub stage: Option<(usize, TextStep)>,
    /// The app's selection.
    pub layer: Option<usize>,
    pub head: Option<usize>,
    /// Bytes per K/V value in the cache (2 for f16).
    pub kv_bytes: usize,
    /// Per shown token: residual stream size per state, and its direction as a colour
    /// (a fixed random 3-D projection of the hidden vector), when the vector is kept.
    pub stream: Vec<(Vec<f32>, Vec<[u8; 3]>)>,
    /// Per token (those with a stream): per attention layer, the position it looked at most
    /// (averaged over heads) and that weight — the lattice between the columns.
    pub tops: Vec<Vec<(usize, usize, f32)>>,
    /// The chosen neuron (unit) across the kept tokens: (token, MLP output at that channel).
    pub neuron: Option<(usize, usize, Vec<(usize, f32)>)>,
    /// The chosen layer's weights.
    pub weights: Vec<WeightMap>,
    /// What parts are coloured by: default, activation, dla, gradient, quant or kv.
    pub colour_by: String,
    /// Per layer: simulated 4-bit quantisation error (relative RMS), when measured.
    pub quant: Vec<f32>,
    /// Per attention layer, per head: what the head did over this run (`head_roles`): the role
    /// index into `ROLES` and the share of the run's tokens on which it behaved that way.
    pub head_roles: Vec<Vec<(u8, f32)>>,
}

/// What a head was seen doing, from where its strongest attention went on every token of the
/// run: back one position, to the first position (the sink), to itself, to the token after an
/// earlier copy of the current token (induction), to an earlier copy of the current token, to
/// some other single token, or nowhere in particular (no weight above 0.3).
pub const ROLES: [&str; 7] = [mark("previous token"), mark("first token (sink)"), mark("itself"), mark("induction"), mark("same token earlier"), mark("one other token"), mark("diffuse")];

/// Classify every head from the run. `passes`: per token, the position its pass stood at and
/// per attention layer (layer, per head its strongest positions with weights). `ids`: the token
/// at every position.
pub fn head_roles(passes: &[(usize, &[(usize, Vec<Vec<(usize, f32)>>)])], ids: &[u32], layers: usize) -> Vec<Vec<(u8, f32)>> {
    let mut votes: Vec<Vec<[f32; 7]>> = vec![Vec::new(); layers];
    for (p, per_layer) in passes {
        for (l, heads) in per_layer.iter() {
            let Some(v) = votes.get_mut(*l) else { continue };
            if v.len() < heads.len() {
                v.resize(heads.len(), [0.0; 7]);
            }
            for (h, top) in heads.iter().enumerate() {
                let Some(&first) = top.first() else { continue };
                // The first position is where attention rests when a head has nothing to read (the
                // sink): a head is judged by its strongest look elsewhere when it has one.
                let (q, w) = top.iter().copied().find(|(q, w)| *q != 0 && *w >= 0.12).unwrap_or(first);
                let same = |a: usize, b: usize| ids.get(a).is_some() && ids.get(a) == ids.get(b);
                let role = if w < 0.3 {
                    6
                } else if q == *p && *p > 0 {
                    2
                } else if q + 1 == *p {
                    0
                } else if q >= 1 && q < *p && same(q - 1, *p) {
                    3
                } else if q < *p && same(q, *p) {
                    4
                } else if q == 0 {
                    1
                } else {
                    5
                };
                v[h][role] += 1.0;
            }
        }
    }
    votes.iter().map(|l| l.iter().map(|v| { let total: f32 = v.iter().sum(); let (best, n) = v.iter().enumerate().fold((6, 0f32), |a, (i, x)| if *x > a.1 { (i, *x) } else { a }); (best as u8, if total > 0.0 { n / total } else { 0.0 }) }).collect()).collect()
}

fn pct(p: f32) -> String {
    format!("{:.0}%", p * 100.0)
}

fn clean(s: &str) -> String {
    s.replace('\n', "↵").chars().take(24).collect()
}

/// Text LLMs: the token row, every layer as a slab (width = residual stream size), every head
/// as a sphere on its slab (size and colour = its strongest attention weight), the layer's
/// strongest attention arcs down to the tokens, logit-lens guesses, the KV cache per layer,
/// MoE experts, recurrent state lanes, and panels (top-k logits, attention heatmap, heads
/// heatmap, residual norms, logit lens).
pub fn text(r: &TextRun) -> Scene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let layers = r.layers.clamp(1, MAX_LAYERS);
    let heads = r.heads.min(MAX_HEADS);
    let shown = r.shown.min(r.tokens.len());
    // Tokens along x in front of the tower; thinned when there are many (the newest kept).
    let first = shown.saturating_sub(MAX_TOKENS);
    let span = 1.4f32;
    let tx = |i: usize| -> f32 { let n = (shown - first).max(2) as f32; -span / 2.0 + span * (i - first) as f32 / (n - 1.0) };
    for i in first..shown {
        let t = &r.tokens[i];
        let c = if t.prompt { [150, 190, 255] } else { [255, 190, 90] };
        let alts: Vec<String> = t.alternatives.iter().take(5).map(|(a, p)| format!("“{}” {}", clean(a), pct(*p))).collect();
        let info = if t.prompt { trf("prompt token {}", &[&i]) } else { format!("{} · {} {:.2} · {}", trf("{} sure", &[&pct(t.p)]), tr("entropy"), t.entropy, alts.join(", ")) };
        let mut n = Node::sphere(format!("t{i}"), "token", [tx(i), 0.0, 0.45], if t.prompt { 0.012 } else { 0.016 }, c).label(if t.special { String::new() } else { clean(&t.text) }).pick(Pick { token: Some(i), ..Default::default() }).alpha(if t.special { 0.4 } else { 1.0 }).info(info);
        if !t.alternatives.is_empty() {
            n = n.bars(&t.alternatives.iter().take(10).map(|a| a.1).collect::<Vec<_>>());
        }
        nodes.push(n);
        if i > first {
            edges.push(Edge::new(format!("tr{i}"), format!("t{}", i - 1), format!("t{i}"), 0.2, [110, 120, 150]));
        }
    }
    let step = (1.2 / layers as f32).clamp(0.006, 0.08);
    let y = |l: usize| 0.12 + (l + 1) as f32 * step;
    let stage = r.stage.as_ref();
    let norms = stage.map(|(_, s)| s.norms.clone()).unwrap_or_default();
    let top_norm = norms.iter().cloned().fold(1e-9, f32::max);
    nodes.push(Node::cube("embed", "block", [0.0, 0.12, 0.0], [0.3, step * 0.3, 0.3], [110, 120, 140]).label(tr("embedding")).info(format!("{} {}", tr("hidden size"), r.hidden)));
    let kv_per_layer = shown * r.kv_heads.max(1) * r.head_dim * 2 * r.kv_bytes.max(1);
    for l in 0..layers {
        let lit = r.layer == Some(l);
        let w = norms.get(l + 1).map(|n| 0.12 + 0.2 * (n / top_norm).sqrt()).unwrap_or(0.3);
        let lens = stage.and_then(|(_, s)| s.lens.iter().find(|x| x.0 == l + 1));
        let top = stage.and_then(|(_, s)| s.layer_top.iter().find(|x| x.0 == l));
        let mut info = Vec::new();
        if let Some(n) = norms.get(l + 1) {
            info.push(format!("{} {:.2}", tr("residual norm"), n));
        }
        if let Some((_, g, p)) = lens {
            info.push(format!("{} “{}” {}", tr("guess"), clean(g), pct(*p)));
        }
        if let Some((_, t)) = top {
            info.push(format!("{}: {}", tr("looks at"), t.iter().map(|(k, w)| format!("{}#{} {}", r.tokens.get(*k).map(|t| clean(&t.text)).unwrap_or_default(), k, pct(*w))).collect::<Vec<_>>().join(", ")));
        }
        info.push(format!("{} {} KB", tr("KV cache"), kv_per_layer / 1024));
        let label = match lens {
            Some((_, g, p)) => format!("L{l} · {} {}", clean(g), pct(*p)),
            None => format!("L{l}"),
        };
        let hv = stage.and_then(|(_, s)| s.heads.iter().find(|x| x.0 == l)).map(|x| x.1.clone()).unwrap_or_default();
        let by = colour_of_layer(r, l);
        if let Some((_, what)) = &by {
            info.push(what.clone());
        }
        nodes.push(Node::cube(format!("L{l}"), "layer", [0.0, y(l), 0.0], [w, step * 0.32, w], if lit { [255, 176, 64] } else { by.as_ref().map(|b| b.0).unwrap_or_else(|| tint(l as f32 / layers as f32)) }).label(label).pick(Pick { layer: Some(l), ..Default::default() }).alpha(if lit { 1.0 } else { 0.75 }).info(info.join(" · ")).bars(&hv));
        edges.push(Edge::new(format!("r{l}"), if l == 0 { "embed".to_string() } else { format!("L{}", l - 1) }, format!("L{l}"), 0.3, [140, 150, 170]));
        // Every head of every layer, on a ring around the slab.
        let hn = heads.max(hv.len().min(MAX_HEADS));
        for h in 0..hn {
            let a = h as f32 / hn.max(1) as f32 * std::f32::consts::TAU;
            let v = hv.get(h).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let sel = lit && r.head == Some(h);
            let dla = stage.and_then(|(_, s)| s.head_dla.get(l)).and_then(|d| d.get(h).map(|x| (*x, d.iter().fold(1e-9f32, |a, y| a.max(y.abs())))));
            let c = if sel {
                [255, 230, 120]
            } else if let (true, Some((x, top))) = (r.colour_by == "dla", dla) {
                diverge_rgb(x / top)
            } else {
                [(80.0 + 175.0 * v) as u8, (140.0 + 60.0 * v) as u8, (255.0 - 120.0 * v) as u8]
            };
            let dla_txt = dla.map(|(x, _)| format!(" · DLA {x:+.3}")).unwrap_or_default();
            nodes.push(Node::sphere(format!("H{l}.{h}"), "head", [(w + 0.05) * a.cos(), y(l), (w + 0.05) * a.sin()], 0.004 + 0.01 * v.sqrt(), c).label(format!("L{l} H{h}")).pick(Pick { layer: Some(l), head: Some(h), ..Default::default() }).info(if hv.is_empty() { tr("no attention measured yet") } else { format!("{} {}{dla_txt}", tr("strongest weight"), pct(v)) }).alpha(if hv.is_empty() { 0.4 } else { 1.0 }).bars(&if hv.is_empty() { Vec::new() } else { vec![v] }));
            // What this head was seen doing over the run: in its name, its info and as a
            // second value (the page gives each role its own shape and colour).
            if let (Some(n), Some((role, share))) = (nodes.last_mut(), r.head_roles.get(l).and_then(|x| x.get(h))) {
                if *share > 0.0 {
                    let name = tr(ROLES[(*role as usize).min(6)]);
                    n.label = format!("L{l} H{h} · {name}");
                    n.info = format!("{} · {name} {}", n.info, pct(*share));
                    n.values.truncate(1);
                    if n.values.is_empty() {
                        n.values.push(0.0);
                    }
                    n.values.push((*role as f32 + 1.0) / 8.0);
                    n.values.push(*share);
                }
            }
        }
        // KV cache: a bar behind the slab, as long as the cache.
        if shown > 0 && r.kv_heads > 0 {
            let len = (shown as f32 / 512.0).clamp(0.01, 0.6);
            nodes.push(Node::cube(format!("KV{l}"), "kv", [-w - 0.12 - len * 0.5, y(l), -w], [len * 0.5, step * 0.15, 0.01], [90, 200, 160]).pick(Pick { layer: Some(l), ..Default::default() }).info(format!("{}: {} × {} {} × {} × K,V = {} KB", tr("KV cache"), shown, r.kv_heads, tr("heads"), r.head_dim, kv_per_layer / 1024)).alpha(0.7));
        }
        // The layer's strongest looks, down to the tokens.
        if let Some((_, t)) = top {
            for (j, (k, wt)) in t.iter().take(if lit { 4 } else { 1 }).enumerate() {
                if *k >= first && *k < shown {
                    edges.push(Edge::new(format!("la{l}.{j}"), format!("L{l}"), format!("t{k}"), (0.2 + 0.8 * wt).min(1.0), if lit { [255, 120, 200] } else { [200, 110, 170] }));
                }
            }
        }
    }
    if let Some((i, s)) = stage {
        // Where the token on stage looked (the stage's own arcs).
        let mut order: Vec<usize> = (0..s.focus.len().min(*i)).collect();
        order.sort_by(|a, b| s.focus[*b].total_cmp(&s.focus[*a]));
        for j in order.into_iter().take(6).filter(|j| *j >= first) {
            let w = s.focus[j].clamp(0.0, 1.0);
            edges.push(Edge::new(format!("at{j}"), format!("t{i}"), format!("t{j}"), 0.3 + 0.7 * w, [255, 120, 200]).arc(0.06 + 0.1 * w));
        }
        for (l, ex) in &s.experts {
            for (k, (e, w)) in ex.iter().enumerate().take(8) {
                let a = k as f32 * 0.5;
                nodes.push(Node::sphere(format!("E{l}.{e}"), "expert", [0.42 + 0.03 * a.cos(), y(*l), 0.03 * a.sin()], 0.006 + 0.01 * w, [230, 160, 255]).label(format!("L{l} E{e}")).info(format!("{} {e}: {}", tr("expert"), pct(*w))).pick(Pick { layer: Some(*l), unit: Some(*e), ..Default::default() }));
            }
        }
        for (l, half, kept, gate, lane) in &s.memory {
            nodes.push(Node::panel(format!("M{l}"), [0.55, y(*l), 0.0], 0.2, step * 0.8).label(format!("L{l} {}", tr("state"))).bars(lane).info(format!("{} {:.1} · {} {} · {} {:.2}", tr("half-life"), half, tr("kept"), pct(*kept), tr("gate"), gate)).pick(Pick { layer: Some(*l), ..Default::default() }));
        }
        // Panels to the right: real values in place.
        let px = 0.95;
        let tk = &r.tokens[*i];
        nodes.push(Node::panel("P.logits", [px, 1.1, 0.0], 0.42, 0.24).label(format!("{} “{}”", tr("Top-k next tokens"), clean(&tk.text))).bars(&tk.alternatives.iter().take(10).map(|a| a.1).collect::<Vec<_>>()).info(tk.alternatives.iter().take(10).map(|(a, p)| format!("“{}” {}", clean(a), pct(*p))).collect::<Vec<_>>().join(" · ")).pick(Pick { token: Some(*i), ..Default::default() }));
        // Attention heatmap: layers × positions (each layer's strongest positions).
        let cols = shown.max(1);
        let rows = s.layer_top.len().max(1);
        let mut heat = vec![0f32; rows * cols];
        for (ri, (_, t)) in s.layer_top.iter().enumerate() {
            for (k, w) in t {
                if *k < cols {
                    heat[ri * cols + k] = *w;
                }
            }
        }
        nodes.push(Node::panel("P.attention", [px, 0.82, 0.0], 0.42, 0.24).label(tr("Attention: layers × positions")).heat(rows, cols, &heat).info(trf("{} layers × {} positions, strongest looks per layer", &[&rows, &cols])));
        let hrows = s.heads.len().max(1);
        let hcols = s.heads.iter().map(|h| h.1.len()).max().unwrap_or(1).max(1);
        let mut hh = vec![0f32; hrows * hcols];
        for (ri, (_, v)) in s.heads.iter().enumerate() {
            for (c, x) in v.iter().enumerate() {
                hh[ri * hcols + c] = *x;
            }
        }
        nodes.push(Node::panel("P.heads", [px, 0.54, 0.0], 0.42, 0.24).label(tr("Heads: strongest weight")).heat(hrows, hcols, &hh).info(trf("{} layers × {} heads", &[&hrows, &hcols])));
        nodes.push(Node::panel("P.norms", [px, 0.26, 0.0], 0.42, 0.2).label(tr("Residual stream size per layer")).bars(&s.norms).info(format!("{} {:.0} ms", tr("step"), s.seconds * 1000.0)));
        if !s.lens.is_empty() {
            nodes.push(Node::panel("P.lens", [-px, 0.8, 0.0], 0.42, 0.3).label(tr("Logit lens")).bars(&s.lens.iter().map(|x| x.2).collect::<Vec<_>>()).info(s.lens.iter().map(|(i, g, p)| format!("{}: “{}” {}", if *i == 0 { "emb".to_string() } else { format!("L{}", i - 1) }, clean(g), pct(*p))).collect::<Vec<_>>().join(" · ")));
        }
        if !s.focus.is_empty() {
            nodes.push(Node::panel("P.focus", [-px, 0.42, 0.0], 0.42, 0.2).label(tr("Where it looked")).bars(&s.focus[..s.focus.len().min(shown)]).info(tr("late layers, averaged over heads")));
        }
    }
    dense_text(r, &mut nodes, &mut edges, first, shown, &y, step, &tx);
    // For the page's console: how sure the model was of every token it wrote (values, from the
    // first written token, which `pick.token` names). Not drawn.
    let wrote = r.tokens.iter().take(shown).position(|t| !t.prompt).unwrap_or(shown).max(first);
    if wrote < shown {
        let ps: Vec<f32> = r.tokens[wrote..shown].iter().map(|t| t.p).collect();
        nodes.push(Node::sphere("HUD.run", "label", [0.0, 0.0, 0.0], 0.0, [0, 0, 0]).alpha(0.0).pick(Pick { token: Some(wrote), ..Default::default() }).bars(&ps));
    }
    let title = format!("{} — {}", r.model, if shown == 0 { tr("press Run in the Live view") } else { trf("{} tokens", &[&shown]) });
    Scene { source: "Live".into(), style: "tokens".into(), title, family: if stage.is_some_and(|s| !s.1.memory.is_empty()) { "recurrent".into() } else { "text".into() }, nodes, edges, timeline: (!r.tokens.is_empty()).then_some((r.tokens.len(), shown)) }
}

/// Histogram of values in `bins` bins between min and max.
pub fn histogram(v: &[f32], bins: usize) -> (Vec<f32>, f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for x in v {
        lo = lo.min(*x);
        hi = hi.max(*x);
    }
    let mut h = vec![0f32; bins];
    if v.is_empty() || hi <= lo {
        return (h, lo, hi);
    }
    for x in v {
        let b = (((x - lo) / (hi - lo)) * bins as f32) as usize;
        h[b.min(bins - 1)] += 1.0;
    }
    (h, lo, hi)
}

/// A near-square grid for `n` values.
fn grid_for(n: usize) -> (usize, usize) {
    let c = (n as f32).sqrt().ceil().max(1.0) as usize;
    (n.div_ceil(c), c)
}

/// The dense layer of the text scene: every hidden channel of the residual stream and of the MLP
/// output at every layer as point fields (real values), the stream of every token rising through
/// the layers (size = norm, colour = direction), per-head attention arcs between those streams,
/// logit-lens top five at every layer, the KV cache per layer, head output sizes, histograms,
/// the chosen neuron across tokens, and the chosen layer's weights as terrain.
#[allow(clippy::too_many_arguments)]
fn dense_text(r: &TextRun, nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, first: usize, shown: usize, y: &dyn Fn(usize) -> f32, step: f32, tx: &dyn Fn(usize) -> f32) {
    let layers = r.layers.clamp(1, MAX_LAYERS);
    // Token streams rising through the layers (state 0 = embedding at y(−1)).
    for (i, (norms, cols)) in r.stream.iter().enumerate().skip(first).take(shown - first) {
        let top = norms.iter().cloned().fold(1e-6, f32::max);
        for (l, n) in norms.iter().enumerate().take(layers + 1) {
            let yy = if l == 0 { 0.12 } else { y(l - 1) };
            let c = cols.get(l).copied().unwrap_or([150, 160, 190]);
            nodes.push(Node::sphere(format!("st{i}.{l}"), "stream", [tx(i), yy, 0.45], 0.003 + 0.009 * (n / top).sqrt(), c).alpha(0.85).pick(Pick { token: Some(i), layer: l.checked_sub(1), ..Default::default() }).info(format!("{} {} · {} · {} {:.2}", tr("token"), i, if l == 0 { tr("embedding") } else { format!("L{}", l - 1) }, tr("residual norm"), n)));
            if l > 0 {
                edges.push(Edge::new(format!("sl{i}.{l}"), format!("st{i}.{}", l - 1), format!("st{i}.{l}"), (0.2 + 0.8 * n / top).min(1.0), c));
            }
        }
    }
    // The lattice: every token's strongest look at every layer, from the source's column one
    // state down to this token's column (the newest `LATTICE_TOKENS` columns).
    let streams = |i: usize| i >= first && i < shown && r.stream.get(i).is_some_and(|x| !x.0.is_empty());
    for (i, tops) in r.tops.iter().enumerate().take(shown).skip(first.max(shown.saturating_sub(LATTICE_TOKENS))) {
        if !streams(i) {
            continue;
        }
        for (l, p, w) in tops {
            // Column c holds the pass at position c − 1 (what led to token c), so the keys of
            // position p were written by column p + 1.
            let from = p + 1;
            if *l < layers && from != i && *w >= 0.02 && streams(from) {
                edges.push(Edge::new(format!("ta{i}.{l}"), format!("st{from}.{l}"), format!("st{i}.{}", l + 1), w.clamp(0.05, 1.0), tint(*l as f32 / layers as f32)).arc(0.004));
            }
        }
    }
    let Some((at, s)) = r.stage.as_ref() else { return };
    // Per-head attention arcs from the token on stage to where each head looked, per layer.
    let has_stream = |i: usize| i >= first && i < shown && r.stream.get(i).is_some_and(|x| !x.0.is_empty());
    if has_stream(*at) {
        for (l, heads) in &s.head_top {
            if *l >= layers {
                continue;
            }
            for (h, top) in heads.iter().enumerate() {
                for (k, (p, w)) in top.iter().enumerate().take(2) {
                    // The keys of position p come from column p + 1 (see the lattice above).
                    let p = &(*p + 1);
                    if *w < 0.05 || !has_stream(*p) || *p == *at {
                        continue;
                    }
                    let hue = h as f32 / heads.len().max(1) as f32;
                    edges.push(Edge::new(format!("ha{l}.{h}.{k}"), format!("st{at}.{}", l + 1), format!("st{p}.{}", l + 1), w.clamp(0.05, 1.0), tint(hue)).arc(0.02 + 0.08 * w));
                }
            }
        }
    }
    // Hidden channels as point fields: residual (behind) and MLP output (in front), per layer.
    for (l, v) in s.residual.iter().enumerate().skip(1).take(layers) {
        // Colour-by gradient: the field shows gradient × activation per channel instead.
        let gx = s.grad.as_ref().and_then(|g| g.1.get(l)).filter(|g| r.colour_by == "gradient" && g.len() == v.len());
        let (vals, what) = match gx {
            Some(g) => (g, tr("gradient × activation")),
            None => (v, tr("residual stream")),
        };
        let (gr, gc) = grid_for(vals.len());
        nodes.push(Node::cube(format!("R{}", l - 1), "field", [0.0, y(l - 1) + step * 0.12, -0.12], [0.26, step * 0.1, 0.1], if gx.is_some() { [255, 120, 200] } else { [120, 180, 255] }).heat(gr, gc, vals).pick(Pick { layer: Some(l - 1), ..Default::default() }).info(format!("{what} L{} · {} {} · {}", l - 1, vals.len(), tr("channels"), stats(vals))));
    }
    neurons_text(r, s, nodes, layers, y, step);
    for (l, v) in s.ffn.iter().enumerate().take(layers) {
        if v.is_empty() {
            continue;
        }
        let (gr, gc) = grid_for(v.len());
        nodes.push(Node::cube(format!("F{l}"), "field", [0.0, y(l) - step * 0.12, 0.12], [0.26, step * 0.1, 0.1], [255, 170, 90]).heat(gr, gc, v).pick(Pick { layer: Some(l), ..Default::default() }).info(format!("{} L{l} · {} {} · {}", tr("MLP output"), v.len(), tr("channels"), stats(v))));
    }
    // Logit lens: the top five beside every layer.
    for (i, top) in &s.lens_top {
        let yy = if *i == 0 { 0.12 } else { y(i - 1) };
        let text: Vec<String> = top.iter().map(|(g, p)| format!("{} {}", clean(g), pct(*p))).collect();
        nodes.push(Node::panel(format!("LT{i}"), [-0.62, yy, 0.0], 0.22, (step * 0.9).max(0.03)).label(format!("{} · {}", if *i == 0 { "emb".to_string() } else { format!("L{}", i - 1) }, text.first().cloned().unwrap_or_default())).bars(&top.iter().map(|x| x.1).collect::<Vec<_>>()).info(text.join(" · ")).pick(Pick { layer: i.checked_sub(1), ..Default::default() }));
    }
    // KV cache per layer: each cached key's size, a strip growing with the tokens.
    for (l, k) in s.kv.iter().enumerate().take(layers) {
        if k.is_empty() {
            continue;
        }
        let len = (k.len() as f32 / 256.0).clamp(0.05, 0.6);
        nodes.push(Node::cube(format!("KVs{l}"), "field", [-0.35 - len * 0.5, y(l), -0.3], [len * 0.5, step * 0.12, 0.012], [90, 220, 170]).heat(1, k.len(), k).pick(Pick { layer: Some(l), ..Default::default() }).info(format!("{} L{l}: {} {} · {}", tr("KV cache"), k.len(), tr("positions"), stats(k))));
    }
    let px = 0.95;
    if !s.head_out.is_empty() {
        let rows = s.head_out.len();
        let cols = s.head_out.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut v = vec![0f32; rows * cols];
        for (ri, h) in s.head_out.iter().enumerate() {
            for (c, x) in h.iter().enumerate() {
                v[ri * cols + c] = *x;
            }
        }
        nodes.push(Node::panel("P.headout", [px, 1.38, 0.0], 0.42, 0.24).label(tr("Head output size (what each head wrote)")).heat(rows, cols, &v).info(stats(&v)));
    }
    if let Some(l) = r.layer.filter(|l| *l < layers) {
        if let Some(v) = s.residual.get(l + 1) {
            let (h, lo, hi) = histogram(v, 48);
            nodes.push(Node::panel("P.hist", [-px, 1.15, 0.0], 0.42, 0.2).label(format!("{} L{l}", tr("Residual values"))).bars(&h).info(format!("{lo:.2} … {hi:.2} · {}", stats(v))));
        }
        if let Some(v) = s.ffn.get(l).filter(|v| !v.is_empty()) {
            let (h, lo, hi) = histogram(v, 48);
            nodes.push(Node::panel("P.histf", [-px, 1.4, 0.0], 0.42, 0.2).label(format!("{} L{l}", tr("MLP output values"))).bars(&h).info(format!("{lo:.2} … {hi:.2} · {}", stats(v))));
            // The layer's strongest MLP channels (real values).
            let mut o: Vec<usize> = (0..v.len()).collect();
            o.sort_by(|a, b| v[*b].abs().total_cmp(&v[*a].abs()));
            let top: Vec<usize> = o.into_iter().take(16).collect();
            nodes.push(Node::panel("P.topn", [-px, 0.15, 0.0], 0.42, 0.2).label(format!("{} L{l}", tr("Strongest MLP channels"))).bars(&top.iter().map(|&c| v[c]).collect::<Vec<_>>()).info(top.iter().map(|&c| format!("#{c} {:.2}", v[c])).collect::<Vec<_>>().join(" · ")));
        }
        // Weights as terrain under the chosen layer.
        for (k, w) in r.weights.iter().enumerate() {
            let x = -0.9 + (k % 4) as f32 * 0.6;
            let z = 1.0 + (k / 4) as f32 * 0.6;
            let quant = r.colour_by == "quant" && w.quant.len() == w.mean_abs.len();
            let (vals, info) = if quant { (&w.quant, format!("{} · {} {}", w.info, tr("4-bit error per block"), stats(&w.quant))) } else { (&w.mean_abs, w.info.clone()) };
            nodes.push(Node::cube(format!("W{l}.{}", w.name), "terrain", [x, -0.35, z], [0.25, 0.08, 0.25], if quant { [255, 200, 90] } else { [200, 200, 200] }).heat(w.grid.0, w.grid.1, vals).label(format!("L{l} {}", w.name)).pick(Pick { layer: Some(l), ..Default::default() }).info(info));
        }
    }
    if let Some((l, unit, vals)) = &r.neuron {
        nodes.push(Node::panel("P.neuron", [px, -0.05, 0.0], 0.42, 0.2).label(format!("L{l} #{unit} {}", tr("across tokens"))).bars(&vals.iter().map(|x| x.1).collect::<Vec<_>>()).info(vals.iter().map(|(t, v)| format!("{}: {:.2}", r.tokens.get(*t).map(|x| clean(&x.text)).unwrap_or_default(), v)).take(24).collect::<Vec<_>>().join(" · ")));
    }
}

/// A diverging colour for `v` in −1…1 (blue negative, warm positive).
fn diverge_rgb(v: f32) -> [u8; 3] {
    let v = v.clamp(-1.0, 1.0);
    let k = v.abs().sqrt();
    let mix = |a: f32, b: f32| (a + (b - a) * k) as u8;
    if v >= 0.0 {
        [mix(150.0, 255.0), mix(150.0, 120.0), mix(160.0, 60.0)]
    } else {
        [mix(150.0, 60.0), mix(150.0, 140.0), mix(160.0, 255.0)]
    }
}

/// The layer slab's colour and a line of info under the chosen colour-by (None = default).
fn colour_of_layer(r: &TextRun, l: usize) -> Option<([u8; 3], String)> {
    let s = r.stage.as_ref().map(|x| &x.1);
    let per_layer: Vec<f32> = match r.colour_by.as_str() {
        "activation" => s.map(|s| (0..r.layers).map(|k| s.neurons.iter().find(|n| n.0 == k).map(|n| n.2.iter().fold(0f32, |a, x| a.max(x.1.abs()))).unwrap_or(0.0)).collect())?,
        "dla" => s.map(|s| (0..r.layers).map(|k| s.head_dla.get(k).map(|v| v.iter().sum::<f32>()).unwrap_or(0.0) + s.neurons.iter().find(|n| n.0 == k).map(|n| n.2.iter().filter(|x| x.4.is_finite()).map(|x| x.4).sum::<f32>()).unwrap_or(0.0)).collect())?,
        "gradient" => s.and_then(|s| s.grad.as_ref()).map(|g| g.0.iter().skip(1).cloned().collect())?,
        "quant" => r.quant.clone(),
        "kv" => s.map(|s| s.kv_raw.iter().map(|(k, _)| k.iter().map(|x| x * x).sum::<f32>().sqrt()).collect())?,
        _ => return None,
    };
    let v = *per_layer.get(l)?;
    let top = per_layer.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
    let name = match r.colour_by.as_str() {
        "activation" => tr("strongest neuron"),
        "dla" => tr("direct logit attribution"),
        "gradient" => tr("gradient size"),
        "quant" => tr("4-bit error"),
        _ => tr("raw key size"),
    };
    let rgb = if r.colour_by == "dla" { diverge_rgb(v / top) } else { heat_rgb(v.abs() / top) };
    Some((rgb, format!("{name} {v:.3}")))
}

/// A sequential ramp for 0…1 (dark violet → yellow).
fn heat_rgb(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [(40.0 + 215.0 * t) as u8, (30.0 + 200.0 * t * t) as u8, (110.0 + 60.0 * (1.0 - t)) as u8]
}

/// Round four: the MLP intermediate neurons firing on the token on stage (a sphere per kept
/// neuron in front of each dense layer, size = |act|, colour = sign or DLA), the neurons-firing
/// panel, head DLA heatmap, raw K/V per layer, the gradient and quantisation panels.
fn neurons_text(r: &TextRun, s: &TextStep, nodes: &mut Vec<Node>, layers: usize, y: &dyn Fn(usize) -> f32, step: f32) {
    let top = s.neurons.iter().flat_map(|n| n.2.iter()).fold(1e-9f32, |a, x| a.max(x.1.abs()));
    let top_dla = s.neurons.iter().flat_map(|n| n.2.iter()).filter(|x| x.4.is_finite()).fold(1e-9f32, |a, x| a.max(x.4.abs()));
    let mut all = Vec::new();
    for (l, width, list) in s.neurons.iter().filter(|n| n.0 < layers) {
        let k = list.len().max(1);
        for (j, (i, a, g, u, d)) in list.iter().enumerate() {
            let x = -0.3 + 0.6 * (j as f32 + 0.5) / k as f32;
            let v = (a.abs() / top).sqrt();
            let c = if r.colour_by == "dla" && d.is_finite() { diverge_rgb(d / top_dla) } else if *a >= 0.0 { [255, 200, 90] } else { [90, 170, 255] };
            let dla = if d.is_finite() { format!(" · DLA {d:+.3}") } else { String::new() };
            nodes.push(Node::sphere(format!("N{l}.{i}"), "neuron", [x, y(*l), 0.36], 0.002 + 0.008 * v, c).pick(Pick { layer: Some(*l), unit: Some(*i as usize), ..Default::default() }).label(format!("L{l} #{i}")).info(format!("{} L{l} #{i}/{width}: act {a:+.3} ({} {g:+.3}, {} {u:+.3}){dla}", tr("MLP neuron"), tr("gate"), tr("up"))).bars(&[*a]));
            all.push((*l, *i, *a, *d));
        }
    }
    let px = 0.95;
    if !all.is_empty() {
        all.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        let best: Vec<_> = all.iter().take(16).collect();
        nodes.push(Node::panel("P.neurons", [-px, -0.1, 0.0], 0.42, 0.24).label(tr("Neurons firing on this token")).bars(&best.iter().map(|x| x.2).collect::<Vec<_>>()).info(best.iter().map(|(l, i, a, d)| format!("L{l} #{i} {a:+.2}{}", if d.is_finite() { format!(" (DLA {d:+.2})") } else { String::new() })).collect::<Vec<_>>().join(" · ")));
    }
    if s.head_dla.iter().any(|v| !v.is_empty()) {
        let rows = s.head_dla.len();
        let cols = s.head_dla.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut v = vec![0f32; rows * cols];
        for (ri, h) in s.head_dla.iter().enumerate() {
            for (c, x) in h.iter().enumerate() {
                v[ri * cols + c] = *x;
            }
        }
        nodes.push(Node::panel("P.dla", [px, 1.66, 0.0], 0.42, 0.24).label(tr("Direct logit attribution: layers × heads")).heat(rows, cols, &v).info(stats(&v)));
    }
    for (l, (k, v)) in s.kv_raw.iter().enumerate().take(layers) {
        if k.is_empty() {
            continue;
        }
        let thin = |x: &[f32]| -> Vec<f32> { if x.len() <= 128 { x.to_vec() } else { (0..128).map(|i| x[i * x.len() / 128]).collect() } };
        for (id, vals, z, c) in [("Kr", thin(k), -0.34, [90, 220, 170]), ("Vr", thin(v), -0.37, [170, 140, 255])] {
            nodes.push(Node::cube(format!("{id}{l}"), "field", [-0.62, y(l), z], [0.12, step * 0.1, 0.01], c).heat(1, vals.len(), &vals).pick(Pick { layer: Some(l), ..Default::default() }).info(format!("{} L{l} · {} {} · {}", if id == "Kr" { tr("raw key") } else { tr("raw value") }, vals.len(), tr("values"), stats(&vals))));
        }
    }
    if let Some((norms, _)) = &s.grad {
        nodes.push(Node::panel("P.grad", [-px, -0.38, 0.0], 0.42, 0.2).label(tr("Gradient of this token's logit per layer")).bars(norms).info(stats(norms)));
    }
    if !r.quant.is_empty() {
        nodes.push(Node::panel("P.quant", [px, -0.33, 0.0], 0.42, 0.2).label(tr("4-bit quantisation error per layer")).bars(&r.quant).info(r.quant.iter().enumerate().map(|(l, e)| format!("L{l} {:.1}%", e * 100.0)).collect::<Vec<_>>().join(" · ")));
    }
}

/// One stage of a stack of maps (vision layers, CNN blocks, diffusion steps, audio layers).
#[derive(Clone, Debug, Default)]
pub struct MapLayer {
    pub label: String,
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f32>,
    /// Per-head (or per-channel) values, drawn as spheres beside the map.
    pub heads: Vec<f32>,
    pub info: String,
    pub pick: Pick,
}

/// A stack of heatmap planes, one per stage, going up; heads/channels beside each; the chosen
/// stage lit. Used by vision, CNN, diffusion, audio and two-tower scenes.
pub fn map_stack(source: &str, family: &str, title: &str, stack: &[MapLayer], chosen: Option<usize>, timeline: Option<(usize, usize)>) -> Scene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let n = stack.len().clamp(1, MAX_LAYERS);
    let step = (1.3 / n as f32).clamp(0.02, 0.2);
    for (i, m) in stack.iter().take(MAX_LAYERS).enumerate() {
        let lit = chosen == Some(i);
        let y = 0.1 + i as f32 * step;
        let aspect = if m.rows > 0 { m.cols as f32 / m.rows as f32 } else { 1.0 };
        let (w, d) = if aspect >= 1.0 { (0.4, 0.4 / aspect) } else { (0.4 * aspect, 0.4) };
        let mut node = Node::cube(format!("S{i}"), "map", [0.0, y, 0.0], [w * 0.5, 0.003, d * 0.5], if lit { [255, 176, 64] } else { tint(i as f32 / n as f32) }).label(m.label.clone()).info(m.info.clone()).pick(m.pick.clone()).alpha(if lit { 1.0 } else { 0.85 });
        if m.rows * m.cols > 0 && m.values.len() >= m.rows * m.cols {
            node = node.heat(m.rows, m.cols, &m.values);
        }
        nodes.push(node);
        if i > 0 {
            edges.push(Edge::new(format!("f{i}"), format!("S{}", i - 1), format!("S{i}"), 0.3, [140, 150, 170]));
        }
        let hn = m.heads.len().min(MAX_HEADS);
        let top = m.heads.iter().cloned().fold(1e-9, f32::max);
        for (h, v) in m.heads.iter().take(hn).enumerate() {
            let v = (v / top).clamp(0.0, 1.0);
            let x = w * 0.5 + 0.04 + (h % 16) as f32 * 0.018;
            let z = -d * 0.5 + (h / 16) as f32 * 0.018;
            let mut p = m.pick.clone();
            p.head = Some(h);
            nodes.push(Node::sphere(format!("S{i}.h{h}"), "head", [x, y, z], 0.003 + 0.006 * v, [(80.0 + 175.0 * v) as u8, 170, (255.0 - 120.0 * v) as u8]).pick(p).label(format!("{} {h}", m.label)).info(format!("{:.3}", m.heads[h])));
        }
    }
    Scene { source: source.into(), style: "maps".into(), title: title.into(), family: family.into(), nodes, edges, timeline }
}

/// Simple statistics line for a tensor slice.
pub fn stats(v: &[f32]) -> String {
    if v.is_empty() {
        return String::new();
    }
    let (mut lo, mut hi, mut s) = (f32::INFINITY, f32::NEG_INFINITY, 0f64);
    for x in v {
        lo = lo.min(*x);
        hi = hi.max(*x);
        s += *x as f64;
    }
    format!("min {lo:.3} · max {hi:.3} · mean {:.3}", s / v.len() as f64)
}

/// An intervention's log line in the app's language. The lines are written in English (they are
/// also what the catalog answers); their words are few and fixed, so they are translated word by
/// word and the names, numbers and quoted tokens stay as they are.
pub fn log_line(line: &str) -> String {
    let line = line.replace("away from", "away_from");
    line.split(' ')
        .map(|w| match w {
            "silenced" => tr("silenced"),
            "steered" => tr("steered"),
            "scaled" => tr("scaled"),
            "patched" => tr("patched"),
            "added" => tr("added"),
            "away_from" => tr("away from"),
            "toward" => tr("toward"),
            "channel" => tr("channel"),
            "attention" => tr("attention"),
            "neuron" => tr("neuron"),
            "from" => tr("from"),
            "to" => tr("to"),
            "by" => tr("by"),
            w => w.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run() -> TextRun {
        let tokens = (0..6).map(|i| TextToken { text: format!("w{i}"), prompt: i < 3, p: 0.5, alternatives: vec![("a".into(), 0.5), ("b".into(), 0.2)], ..Default::default() }).collect();
        let step = TextStep {
            focus: vec![0.1, 0.6, 0.2, 0.05, 0.05],
            heads: (0..4).map(|l| (l, vec![0.2, 0.9, 0.4])).collect(),
            layer_top: (0..4).map(|l| (l, vec![(1, 0.7), (0, 0.2)])).collect(),
            lens: vec![(0, "x".into(), 0.1), (4, "y".into(), 0.8)],
            norms: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            ..Default::default()
        };
        TextRun { model: "tiny".into(), layers: 4, heads: 3, kv_heads: 1, head_dim: 8, hidden: 24, tokens, shown: 6, stage: Some((5, step)), layer: Some(2), head: Some(1), kv_bytes: 2, ..Default::default() }
    }

    #[test]
    fn text_scene_has_every_layer_and_head_with_real_values() {
        let s = text(&run());
        assert_eq!(s.family, "text");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "layer").count(), 4);
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "head").count(), 12);
        let h = s.nodes.iter().find(|n| n.id == "H2.1").unwrap();
        assert!(h.info.contains("90%"), "{}", h.info);
        let logits = s.nodes.iter().find(|n| n.id == "P.logits").unwrap();
        assert_eq!(logits.values, vec![0.5, 0.2]);
        let heat = s.nodes.iter().find(|n| n.id == "P.attention").unwrap();
        assert_eq!(heat.grid, Some([4, 6]));
        assert!(s.nodes.iter().any(|n| n.kind == "kv"));
        // Round trip keeps the values.
        let back = Scene::from_json(&modeldive_core::Json::parse(&s.to_json().to_compact()).unwrap());
        assert_eq!(back.nodes.iter().find(|n| n.id == "P.attention").unwrap().grid, Some([4, 6]));
        assert_eq!(back.family, "text");
    }

    #[test]
    fn neurons_kv_dla_and_colour_by() {
        let mut r = run();
        if let Some((_, st)) = r.stage.as_mut() {
            st.neurons = (0..4).map(|l| (l, 64, vec![(7, 2.0, 1.5, 0.9, 0.3), (3, -1.0, -0.5, 1.2, f32::NAN)])).collect();
            st.kv_raw = (0..4).map(|_| (vec![0.5; 300], vec![-0.25; 16])).collect();
            st.head_dla = (0..4).map(|l| vec![0.1 * l as f32, -0.2, 0.05]).collect();
            st.residual = vec![vec![1.0; 24]; 5];
            st.grad = Some((vec![0.1, 0.2, 0.3, 0.4, 0.5], vec![vec![2.0; 24]; 5]));
        }
        let s = text(&r);
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "neuron").count(), 8);
        let n = s.nodes.iter().find(|n| n.id == "N2.7").unwrap();
        assert!(n.info.contains("DLA +0.300") && n.info.contains("+1.500"), "{}", n.info);
        assert_eq!(s.nodes.iter().find(|n| n.id == "Kr1").unwrap().values.len(), 128, "raw K thinned to 128");
        assert_eq!(s.nodes.iter().find(|n| n.id == "Vr1").unwrap().values.len(), 16);
        assert_eq!(s.nodes.iter().find(|n| n.id == "P.dla").unwrap().grid, Some([4, 3]));
        assert_eq!(s.nodes.iter().find(|n| n.id == "P.neurons").unwrap().values, vec![2.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0]);
        // Colour-by: the layer slabs change colour and say why; gradient swaps the field values.
        let plain = s.nodes.iter().find(|n| n.id == "L3").unwrap().color;
        for by in ["activation", "dla", "gradient", "kv"] {
            r.colour_by = by.into();
            let c = text(&r);
            let l3 = c.nodes.iter().find(|n| n.id == "L3").unwrap();
            assert!(l3.color != plain || l3.info.len() > s.nodes.iter().find(|n| n.id == "L3").unwrap().info.len(), "{by}");
            if by == "gradient" {
                assert!(c.nodes.iter().find(|n| n.id == "R1").unwrap().values.iter().all(|v| *v == 2.0 || *v == 0.0), "grad × act replaces the residual");
            }
        }
        r.colour_by = "quant".into();
        r.quant = vec![0.1, 0.2, 0.05, 0.3];
        let q = text(&r);
        assert_eq!(q.nodes.iter().find(|n| n.id == "P.quant").unwrap().values.len(), 4);
    }

    #[test]
    fn big_models_stay_capped() {
        let mut r = run();
        r.layers = 400;
        r.heads = 300;
        let s = text(&r);
        assert!(s.nodes.iter().filter(|n| n.kind == "layer").count() <= MAX_LAYERS);
        assert!(s.nodes.len() < MAX_LAYERS * (MAX_HEADS + 3) + 64);
    }

    #[test]
    fn map_stacks_carry_each_stage_values() {
        let stack: Vec<MapLayer> = (0..3).map(|i| MapLayer { label: format!("L{i}"), rows: 2, cols: 3, values: vec![i as f32; 6], heads: vec![0.1, 0.5], info: stats(&[1.0, 2.0]), pick: Pick { layer: Some(i), ..Default::default() } }).collect();
        let s = map_stack("See", "vision", "t", &stack, Some(1), None);
        assert_eq!(s.family, "vision");
        let m = s.nodes.iter().find(|n| n.id == "S2").unwrap();
        assert_eq!(m.grid, Some([2, 3]));
        assert_eq!(m.values, vec![2.0; 6]);
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "head").count(), 6);
        assert!(m.info.contains("max 2.000"));
    }

    #[test]
    fn big_grids_are_downsampled() {
        let v = vec![1.0; 300 * 300];
        let n = Node::panel("p", [0.0; 3], 0.1, 0.1).heat(300, 300, &v);
        assert!(n.values.len() <= super::super::scene::MAX_VALUES);
        let [r, c] = n.grid.unwrap();
        assert_eq!(r as usize * c as usize, n.values.len());
    }

    #[test]
    fn heads_are_named_by_what_they_did() {
        // Tokens: a b c a b ; passes at positions 1..=4. Head 0 always looks one back, head 1 at the
        // first token, head 2 at the token after the earlier copy (induction, where there is one).
        let ids = [10u32, 11, 12, 10, 11];
        let pass = |p: usize| -> Vec<(usize, Vec<Vec<(usize, f32)>>)> {
            let ind = if p == 3 { 1 } else if p == 4 { 2 } else { 0 };
            vec![(0, vec![vec![(p - 1, 0.8)], vec![(0, 0.9), (p, 0.05)], vec![(ind, 0.7)], vec![(0, 0.1)]])]
        };
        let ps: Vec<_> = (1..5).map(|p| (p, pass(p))).collect();
        let passes: Vec<(usize, &[(usize, Vec<Vec<(usize, f32)>>)])> = ps.iter().map(|(p, v)| (*p, v.as_slice())).collect();
        let r = head_roles(&passes, &ids, 1);
        assert_eq!(r[0][0].0, 0, "previous token");
        assert_eq!(r[0][1].0, 1, "sink");
        assert_eq!(ROLES[r[0][3].0 as usize], "diffuse");
        // Position 3 holds "a" again: the token after the earlier "a" is position 1; position 4 → 2.
        let h2 = head_roles(&passes[2..], &ids, 1)[0][2];
        assert_eq!((ROLES[h2.0 as usize], h2.1), ("induction", 1.0));
    }
}
