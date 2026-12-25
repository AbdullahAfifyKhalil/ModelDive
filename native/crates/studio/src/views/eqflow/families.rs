//! Cards for the model families that have an engine of their own: reinforcement-learning
//! policies, recommenders, graph networks, picture and text towers, forecasters, generators.
//! Each function takes what the family's Live view already holds from its run.

use std::sync::Arc;

use modeldive_engine::gnn::{self, Aggr, Lin, Step};
use modeldive_engine::rl_policy::{self, Algo, Frame, Policy};

use super::build::{largest, softmax, top, Row};
use super::ex::{self, at, var};
use super::{lm, nets, Motion, Stage, Vals};
use crate::lang::{tr, trf};

pub type Fns = (fn(f64) -> f64, fn(&[f64]) -> f64);

/// A name, its formula and the function itself.
type Curve = (&'static str, Fns);

const RELU: Curve = ("\\operatorname{ReLU}", (|x| x.max(0.0), |x| x[0].max(0.0)));
const TANH: Curve = ("\\tanh", (|x| x.tanh(), |x| x[0].tanh()));
const ELU: Curve = ("\\operatorname{ELU}", (|x| if x > 0.0 { x } else { x.exp_m1() }, |x| if x[0] > 0.0 { x[0] } else { x[0].exp_m1() }));
const LEAKY: Curve = ("\\operatorname{LeakyReLU}", (|x| if x > 0.0 { x } else { 0.01 * x }, |x| if x[0] > 0.0 { x[0] } else { 0.01 * x[0] }));
const SIGMOID: Curve = ("\\sigma", (|x| 1.0 / (1.0 + (-x).exp()), |x| 1.0 / (1.0 + (-x[0]).exp())));
const SILU: Curve = ("\\operatorname{SiLU}", (|x| x / (1.0 + (-x).exp()), |x| x[0] / (1.0 + (-x[0]).exp())));

/// Cards whose terms do not give the run's value lose their working and say so.
pub fn settle(mut v: Vec<Stage>) -> Vec<Stage> {
    for s in &mut v {
        if s.calc.is_some() && !nets::agrees(s) {
            s.calc = None;
            s.note.get_or_insert_with(|| tr("The values are the run's own. This model uses a variant whose working is not shown here."));
        }
        if s.calc.is_none() && s.note.is_none() {
            s.note = Some(tr("Both sides are the run's own values. The steps inside this kind of operation are not worked out here."));
        }
    }
    v
}

/// A linear layer: one sum per output.
pub fn dense(id: &str, g: &str, w: &[f32], b: Option<&[f32]>, x: Vals, y: Vec<f32>) -> Stage {
    let n = x.data.len();
    let w: Row = Arc::new(w.to_vec());
    let tx = x.tex.clone();
    let focus = largest(&y);
    let bias = b.filter(|b| !b.is_empty()).map(|b| Arc::new(b.to_vec()));
    Stage::new(id, g, tr("Weigh and add up"), tr("Each result listens to every input: it multiplies each one by a weight of its own and adds up."), &format!("u_i = \\sum_j W_{{i,j}}\\, {tx}_j{}", if bias.is_some() { " + b_i" } else { "" }), "dot-product")
        .product("W", tr("the weights of this output"), x, &tx, Vals::new("u", tr("one sum per output"), y), move |i| w.get(i * n..(i + 1) * n).map(<[f32]>::to_vec).unwrap_or_default(), bias)
        .focus(focus)
}

/// A function applied to every value.
pub fn curve(id: &str, g: &str, f: Curve, x: Vals, y: Vec<f32>) -> Stage {
    let xs = x.data.clone();
    let tx = x.tex.clone();
    let focus = largest(&y);
    let word = f.0.trim_start_matches("\\operatorname").trim_start_matches('\\').replace(['{', '}'], "").replace("sigma", "σ");
    Stage::new(id, g, tr("Bend the values on a curve"), tr("The same small curve is applied to every number. Without a bend like this, many layers would be no better than one."), &format!("h_i = {}({tx}_i)", f.0), "activation")
        .motion(Motion::Curve(f.1 .0, word))
        .input(x)
        .output(Vals::new("h", tr("the values after the curve"), y))
        .focus(focus)
        .calc(move |i, _| Some(ex::fun(f.0, f.1 .1, vec![at(format!("{tx}_{{{i}}}"), *xs.get(i)?, 0, i)])))
}

/// One layer of a stack: weights (outputs × inputs), bias, and the curve after it.
pub struct Fc<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub curve: Option<Curve>,
}

/// A stack of layers from `x`; returns the last values and the card that made them.
pub fn stack(out: &mut Vec<Stage>, id: &str, g: &dyn Fn(usize) -> String, layers: &[Fc], x: Vals) -> Vals {
    let mut x = x;
    for (k, l) in layers.iter().enumerate() {
        let n = x.data.len().max(1);
        let rows = l.w.len() / n;
        let y: Vec<f32> = (0..rows).map(|o| (l.w[o * n..(o + 1) * n].iter().zip(x.data.iter()).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() + l.b.get(o).copied().unwrap_or(0.0) as f64) as f32).collect();
        let me = format!("{id}{k}");
        out.push(dense(&me, &g(k), l.w, Some(l.b), x, y.clone()));
        x = Vals::new("u", tr("one sum per output"), y.clone()).from(&me, 0);
        if let Some(c) = l.curve {
            let h: Vec<f32> = y.iter().map(|&v| (c.1 .0)(v as f64) as f32).collect();
            let me = format!("{id}{k}.act");
            out.push(curve(&me, &g(k), c, x, h.clone()));
            x = Vals::new("h", tr("the values after the curve"), h).from(&me, 0);
        }
    }
    x
}

fn retex(mut v: Vals, tex: &str, label: String) -> Vals {
    v.tex = tex.into();
    v.label = label;
    v
}

/// One step of an episode: from what the agent sees to what it does.
pub fn policy(p: &Policy, frames: &[Frame], i: usize, obs_names: &[String], actions: &[String]) -> Vec<Stage> {
    let f = &frames[i];
    let g = trf("Step {} of the episode", &[&(i + 1)]);
    let mut out = Vec::new();
    let mut x = Vals::new("x", tr("what the agent sees now"), f.obs.clone()).names(obs_names.to_vec());
    if let Some((mean, var_, clip, eps)) = &p.norm {
        let lim = clip.abs();
        let y: Vec<f32> = f.obs.iter().enumerate().map(|(i, &o)| ((o as f64 - mean[i]) / (var_[i].max(0.0) + eps.max(1e-12)).sqrt()).clamp(-lim, lim) as f32).collect();
        let (o, m, v, e) = (f.obs.clone(), mean.clone(), var_.clone(), *eps);
        out.push(
            Stage::new("scale", &g, tr("Bring the numbers to one scale"), tr("Take off the usual value and divide by the usual spread, both measured during training."), "x_i = \\frac{o_i - \\mu_i}{\\sqrt{\\sigma^2_i + \\epsilon}}", "normalisation")
                .motion(Motion::Merge(Arc::new(f.obs.clone()), Arc::new(y.clone())))
                .input(retex(x, "o", tr("what the agent sees now")))
                .input(Vals::new("\\mu", tr("the usual value"), mean.iter().map(|v| *v as f32).collect::<Vec<_>>()))
                .input(Vals::new("\\sigma^2", tr("the usual spread, squared"), var_.iter().map(|v| *v as f32).collect::<Vec<_>>()))
                .output(Vals::new("x", tr("the same, on one scale"), y.clone()))
                .calc(move |i, _| Some(ex::min(vec![ex::max(vec![ex::div(ex::sub(at("o", *o.get(i)?, 0, i), at("\\mu", m[i], 1, i)), ex::sqrt(ex::add(vec![at("\\sigma^2", v[i], 2, i), var("\\epsilon", e)]))), ex::n(-lim)]), ex::n(lim)]))),
        );
        x = Vals::new("x", tr("the same, on one scale"), y).from("scale", 0);
    }
    let d = &f.decision;
    let act = match p.act {
        rl_policy::Act::Tanh => TANH,
        rl_policy::Act::Relu => RELU,
        rl_policy::Act::Elu => ELU,
        rl_policy::Act::LeakyRelu => LEAKY,
    };
    let name = |k: usize| actions.get(k).cloned().unwrap_or_else(|| k.to_string());
    if p.onnx.is_some() || p.actor.layers.is_empty() {
        out.push(Stage::new("net", &g, tr("Ask the network"), tr("The network turns what the agent sees into one score per action."), "p = f(x)", "functions-graphs").input(x).output(Vals::new("p", tr("what the network says"), if d.probs.is_empty() { d.action.clone() } else { d.probs.clone() })));
        return settle(out);
    }
    let last = p.head.is_some();
    let n = p.actor.layers.len();
    let layers: Vec<Fc> = p.actor.layers.iter().enumerate().map(|(k, l)| Fc { w: &l.w, b: &l.b, curve: (k + 1 < n || last).then_some(act) }).collect();
    let seen = x.clone();
    let mut y = stack(&mut out, "a", &|k| trf("Policy network · layer {}", &[&(k + 1)]), &layers, x);
    if let Some(h) = &p.head {
        y = stack(&mut out, "head", &|_| tr("Policy network · output"), &[Fc { w: &h.w, b: &h.b, curve: None }], y);
    }
    let g_act = tr("Choosing the action");
    let names: Vec<String> = (0..y.data.len()).map(name).collect();
    if p.discrete() {
        let chosen = d.action.first().copied().unwrap_or(0.0) as usize;
        let (tex, scores) = if p.algo == Algo::Dqn { ("Q", y.data.clone()) } else { ("p", Arc::new(d.probs.clone())) };
        let from = if p.algo == Algo::Dqn {
            retex(y, "Q", tr("expected return of each action")).names(names.clone())
        } else {
            out.push(lm::softmax_stage("odds", &g_act, tr("Turn scores into odds"), tr("Softmax makes the scores into chances that add up to 100%."), retex(y, "z", tr("score of each action")).names(names.clone()), Vals::new("p", tr("chance of each action"), d.probs.clone()).names(names.clone()), None, "softmax"));
            Vals::new("p", tr("chance of each action"), d.probs.clone()).names(names.clone()).from("odds", 0)
        };
        let s2 = scores.clone();
        out.push(
            Stage::new("pick", &g_act, trf("Take the best: {}", &[&name(chosen)]), tr("The action with the largest number is done in the world."), &format!("a^* = \\arg\\max_a {tex}_a"), "sampling")
                .motion(Motion::Bars { before: scores.clone(), after: scores.clone(), names, hot: Some(chosen) })
                .input(from)
                .output(Vals::one(&format!("{tex}_{{a^*}}"), trf("the largest: {}", &[&name(chosen)]), scores.get(chosen).copied().unwrap_or(0.0)))
                .calc(move |_, _| Some(ex::max(s2.iter().enumerate().map(|(j, v)| at(format!("{tex}_{{{j}}}"), *v, 0, j)).collect()))),
        );
    } else {
        let (lo, hi) = p.bounds;
        let mu = y.data.clone();
        let squash = matches!(p.algo, Algo::Td3 | Algo::Sac);
        out.push(
            Stage::new("pick", &g_act, tr("Fit it into the allowed range"), if squash { tr("The network's number is squashed between −1 and 1 and stretched to the range the machine accepts.") } else { tr("The network's number is the middle of what it would try. It is cut to the range the machine accepts.") }, if squash { "a = l + \\frac{(\\tanh(\\mu) + 1)(h - l)}{2}" } else { "a = \\min(\\max(\\mu, l), h)" }, if squash { "activation" } else { "functions-graphs" })
                .input(retex(y, "\\mu", tr("the network's number")).names(names.clone()))
                .motion(if squash { Motion::Curve(TANH.1 .0, "tanh".into()) } else { Motion::Merge(mu.clone(), Arc::new(d.action.clone())) })
                .output(Vals::new("a", tr("what the agent does"), d.action.clone()).names(names))
                .calc(move |i, _| {
                    let m = at("\\mu", *mu.get(i)?, 0, i);
                    Some(if squash { ex::add(vec![var("l", lo), ex::div(ex::mul(vec![ex::add(vec![ex::fun("\\tanh", TANH.1 .1, vec![m]), ex::n(1.0)]), ex::sub(var("h", hi), var("l", lo))]), ex::n(2.0))]) } else { ex::min(vec![ex::max(vec![m, var("l", lo)]), var("h", hi)]) })
                }),
        );
    }
    // The critic, and what the step brought.
    if let (Some(c), Some(v)) = (&p.critic, d.value) {
        let n = c.layers.len();
        let mut layers: Vec<Fc> = c.layers.iter().enumerate().map(|(k, l)| Fc { w: &l.w, b: &l.b, curve: (k + 1 < n || p.value_head.is_some()).then_some(act) }).collect();
        if let Some(h) = &p.value_head {
            layers.push(Fc { w: &h.w, b: &h.b, curve: None });
        }
        let from = out.len();
        stack(&mut out, "v", &|k| trf("Value network · layer {}", &[&(k + 1)]), &layers, seen);
        if let Some(s) = out.last_mut().filter(|_| from < usize::MAX) {
            s.title = tr("How good is this moment?");
            s.plain = tr("The value network guesses how much reward is still to come from here. It guides training; it does not choose the action.");
            s.output.label = trf("the value estimate, {} in the run", &[&ex::num(v as f64)]);
            s.off_by = s.output.data.first().map(|x| (x - v).abs());
        }
    }
    let before = if i > 0 { frames[i - 1].ret } else { 0.0 };
    let (r, total) = (f.reward, f.ret);
    out.push(
        Stage::new("reward", &tr("The world answers"), tr("Add the reward"), tr("The world gives a reward for the step. The sum over the episode, the return, is what training tries to make large."), "R_t = R_{t-1} + r_t", "loss")
            .input(Vals::one("R_{t-1}", tr("return so far"), before as f32))
            .input(Vals::one("r_t", tr("reward of this step"), r as f32))
            .motion(Motion::Terms)
            .output(Vals::one("R_t", tr("return now"), total as f32))
            .calc(move |_, _| Some(ex::add(vec![at("R_{t-1}", before, 0, 0), at("r_t", r, 1, 0)]))),
    );
    settle(out)
}

/// Two vectors, one number: Σ a_j b_j (+ bias).
pub fn meet(id: &str, g: &str, title: String, plain: String, a: Vals, b: Vals, extra: Vec<(&'static str, f32)>, y: Vals, idea: &'static str) -> Stage {
    let (x, z) = (a.data.clone(), b.data.clone());
    let (ta, tb) = (a.tex.clone(), b.tex.clone());
    let formula = format!("{} = \\sum_j {ta}_j\\, {tb}_j{}", y.tex, extra.iter().map(|e| format!(" + {}", e.0)).collect::<String>());
    Stage::new(id, g, title, plain, &formula, idea).input(a).input(b).output(y).calc(move |_, k| {
        let mut e = super::build::dot(&ta, &tb, &x, &z, k);
        if let ex::Ex::Add(v) = &mut e {
            v.extend(extra.iter().map(|(t, x)| var(*t, *x)));
        }
        Some(e)
    })
}

pub(super) fn lin(l: &Lin) -> (&[f32], &[f32]) {
    (&l.w, l.b.as_deref().unwrap_or(&[]))
}

pub(super) fn act_curve(a: gnn::Act) -> Option<Curve> {
    Some(match a {
        gnn::Act::Relu => RELU,
        gnn::Act::Elu(1.0) => ELU,
        gnn::Act::Leaky(s) if (s - 0.01).abs() < 1e-6 => LEAKY,
        gnn::Act::Tanh => TANH,
        gnn::Act::Sigmoid => SIGMOID,
        gnn::Act::Silu => SILU,
        _ => return None,
    })
}


/// From the scores to the class: shares, and the best.
pub fn answer(out: &mut Vec<Stage>, g: &str, z: Vals, names: Vec<String>) {
    let p = softmax(&z.data);
    let _ = top(&p);
    out.push(lm::softmax_stage("answer", g, tr("Turn scores into percentages"), tr("Softmax makes every score positive and makes them add up to 100%. The largest score gets the largest share."), retex(z, "z", tr("the scores")).names(names.clone()), Vals::new("p", tr("the model's answer, one share per class"), p).names(names), None, "softmax"));
}

/// The message a node receives over one edge: who sent it, its share, its values.
struct Mail {
    from: Vec<usize>,
    share: Vec<f32>,
}

fn incoming(g: &gnn::Graph, node: usize, loops: bool) -> Vec<usize> {
    let mut v: Vec<usize> = (0..g.edges()).filter(|&e| g.dst[e] as usize == node && !(loops && g.src[e] == g.dst[e])).map(|e| g.src[e] as usize).collect();
    if loops {
        v.push(node);
    }
    v
}

fn node_name(g: &gnn::Graph, i: usize) -> String {
    g.names.get(i).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| i.to_string())
}

/// The card where neighbours' messages meet: one column per output feature.
#[allow(clippy::too_many_arguments)]
fn gather(id: &str, g: &str, title: String, plain: String, formula: &str, idea: &'static str, data: &gnn::Graph, mail: &Mail, share_tex: &str, m: &[f32], w: usize, extra: Option<Vec<f32>>, y: Vals) -> Stage {
    let k = mail.from.len();
    let names: Vec<String> = mail.from.iter().map(|&j| node_name(data, j)).collect();
    // Rows are neighbours, columns the features of their messages.
    let table: Arc<Vec<f32>> = Arc::new(mail.from.iter().flat_map(|&j| m[j * w..(j + 1) * w].iter().copied()).collect());
    let (share, t2, tex) = (mail.share.clone(), table.clone(), share_tex.to_string());
    let focus = largest(&y.data);
    Stage::new(id, g, title, plain, formula, idea)
        .input(Vals::new(share_tex, tr("the share of each neighbour"), mail.share.clone()).names(names.clone()))
        .input(Vals::grid("m", tr("the messages: one row per neighbour"), k, table.as_ref().clone()).names(names))
        .output(y)
        .focus(focus)
        .calc(move |i, _| {
            let mut t: Vec<ex::Ex> = (0..k).map(|j| ex::mul(vec![at(format!("{tex}_{{{j}}}"), share[j], 0, j), at(format!("m_{{{j},{i}}}"), t2[j * w + i], 1, j * w + i)])).collect();
            if let Some(b) = extra.as_ref().and_then(|b| b.get(i)) {
                t.push(var("b", *b));
            }
            Some(ex::add(t))
        })
}

/// A graph network, followed for one node (or, after pooling, for the graph it is in).
pub fn graph(model: &gnn::Gnn, data: &gnn::Graph, tr_: &gnn::Trace, node: usize, classes: &[String]) -> Vec<Stage> {
    let mut out: Vec<Stage> = Vec::new();
    let node = node.min(data.n.saturating_sub(1));
    let mut h: Vec<f32> = data.x.clone();
    let mut w = data.f;
    let mut row = node;
    let mut x = Vals::new("x", trf("what is known about node {}", &[&node_name(data, node)]), data.row(node).to_vec());
    let mut pooled = false;
    for (k, (s, l)) in model.steps.iter().zip(&tr_.layers).enumerate() {
        if l.values.len() < l.rows * l.width || l.width == 0 {
            break;
        }
        let g = trf("Layer {} · {}", &[&(k + 1), &l.kind]);
        let id = format!("s{k}");
        if matches!(s, Step::Pool(_)) {
            row = data.batch_of(node);
            pooled = true;
        }
        let y = l.values.get(row * l.width..(row + 1) * l.width).unwrap_or(&[]).to_vec();
        let ylab = if pooled { tr("the graph's new values") } else { tr("the node's new values") };
        let made = Vals::new("h", ylab, y.clone());
        one(&mut out, model, data, tr_, k, s, &id, &g, (&h, w, row), x, made);
        x = Vals::new("h", tr("from the layer before"), y).from(&id, 0);
        h = l.values.clone();
        w = l.width;
    }
    if model.task != gnn::Task::Link && !out.is_empty() && !matches!(model.steps.last(), Some(Step::LogSoftmax)) {
        let names = (0..x.data.len()).map(|c| classes.get(c).cloned().unwrap_or_else(|| c.to_string())).collect();
        answer(&mut out, &tr("The answer"), x, names);
    } else if model.task == gnn::Task::Link {
        if let (Some(l), Some(&j)) = (tr_.output(), incoming(data, node, false).first()) {
            let zj = l.values.get(j * l.width..(j + 1) * l.width).unwrap_or(&[]).to_vec();
            let g = tr("The answer");
            let s: f32 = x.data.iter().zip(&zj).map(|(a, b)| a * b).sum();
            out.push(meet("pair", &g, trf("Are {} and {} linked?", &[&node_name(data, node), &node_name(data, j)]), tr("Multiply the two nodes' values pairwise and add up. Nodes that point the same way get a high score."), retex(x, "z_u", tr("this node")), Vals::new("z_v", tr("the other node"), zj), vec![], Vals::one("s", tr("the score of the link"), s), "dot-product"));
            out.push(curve("chance", &g, SIGMOID, Vals::one("s", tr("the score of the link"), s).from("pair", 0), vec![(1.0 / (1.0 + (-(s as f64)).exp())) as f32]));
        }
    }
    settle(out)
}

#[allow(clippy::too_many_arguments)]
fn one(out: &mut Vec<Stage>, model: &gnn::Gnn, data: &gnn::Graph, tr_: &gnn::Trace, k: usize, s: &Step, id: &str, g: &str, (h, w, row): (&[f32], usize, usize), x: Vals, made: Vals) {
    let y = made.data.as_ref().clone();
    let plain_card = |x: Vals, made: Vals, formula: &str| Stage::new(id, g, trf("Layer {}: {}", &[&(k + 1), &s.kind()]), tr("The values before this step and after it."), formula, "functions-graphs").input(x).output(made);
    let deg = |i: usize, loops: bool| incoming(data, i, loops).len().max(1) as f32;
    match s {
        Step::Gcn { lin: l, bias, self_loops, normalize, .. } => {
            let xw = l.apply(h, data.n);
            let mine = xw[row * l.out..(row + 1) * l.out].to_vec();
            let me = format!("{id}.m");
            out.push(dense(&me, g, &l.w, l.b.as_deref(), x, mine));
            if let Some(s) = out.last_mut() {
                s.title = tr("Prepare the message");
                s.plain = tr("Every node turns its values into a message with the same shared weights. This is the followed node's own message.");
                s.formula = s.formula.replacen("u_i", "m_i", 1);
                s.output.tex = "m".into();
            }
            let from = incoming(data, row, *self_loops);
            let share: Vec<f32> = from.iter().map(|&j| if *normalize { 1.0 / (deg(j, *self_loops) * deg(row, *self_loops)).sqrt() } else { 1.0 }).collect();
            if *normalize && !from.is_empty() {
                let d: Vec<f32> = from.iter().map(|&j| deg(j, *self_loops)).collect();
                let (di, d2) = (deg(row, *self_loops), d.clone());
                let names: Vec<String> = from.iter().map(|&j| node_name(data, j)).collect();
                out.push(
                    Stage::new(&format!("{id}.c"), g, tr("How much each neighbour counts"), tr("A neighbour with many links of its own counts less, so popular nodes do not drown out the rest."), "c_j = \\frac{1}{\\sqrt{d_j\\, d}}", "graphs")
                        .motion(Motion::Merge(Arc::new(d.clone()), Arc::new(share.clone())))
                        .input(Vals::new("d_j", tr("links of each neighbour"), d).names(names.clone()))
                        .input(Vals::one("d", tr("links of this node"), di))
                        .output(Vals::new("c", tr("the share of each neighbour"), share.clone()).names(names))
                        .calc(move |i, _| Some(ex::div(ex::n(1.0), ex::sqrt(ex::mul(vec![at("d_j", *d2.get(i)?, 0, i), at("d", di, 1, 0)]))))),
                );
            }
            out.push(gather(id, g, tr("Listen to the neighbours"), tr("Add up the neighbours' messages, each times its share. This is how news travels along the links."), "h_i = \\sum_j c_j\\, m_{j,i} + b_i", "graphs", data, &Mail { from, share }, "c", &xw, l.out, bias.clone(), made));
        }
        Step::Sage { lin_l, lin_r, aggr, normalize: false, project: None, .. } if *aggr != Aggr::Lstm => {
            let agg = gnn::aggregate(h, w, &data.src, &data.dst, data.n, *aggr);
            let mine = agg[row * w..(row + 1) * w].to_vec();
            let from = incoming(data, row, false);
            let me = format!("{id}.a");
            if *aggr == Aggr::Max {
                out.push(Stage::new(&me, g, tr("Listen to the neighbours"), tr("For each feature keep the largest value any neighbour has."), "a_i = \\max_j x_{j,i}", "graphs").input(x.clone()).output(Vals::new("a", tr("the neighbours together"), mine.clone())));
            } else {
                let c = if *aggr == Aggr::Mean { 1.0 / from.len().max(1) as f32 } else { 1.0 };
                let share = vec![c; from.len()];
                out.push(gather(&me, g, tr("Listen to the neighbours"), if *aggr == Aggr::Mean { tr("Take the average of the neighbours: each one counts the same.") } else { tr("Add up what all neighbours have.") }, "a_i = \\sum_j c_j\\, m_{j,i}", "graphs", data, &Mail { from, share }, "c", h, w, None, Vals::new("a", tr("the neighbours together"), mine.clone())));
            }
            let a = Vals::new("a", tr("the neighbours together"), mine.clone()).from(&me, 0);
            let l = lin_l.apply(&mine, 1);
            let Some(r) = lin_r else {
                out.push(dense(id, g, &lin_l.w, lin_l.b.as_deref(), a, y));
                return;
            };
            out.push(dense(&format!("{id}.l"), g, &lin_l.w, lin_l.b.as_deref(), a, l.clone()));
            let own = r.apply(&x.data, 1);
            out.push(dense(&format!("{id}.r"), g, &r.w, r.b.as_deref(), x, own.clone()));
            out.push(lm::add_stage(id, g, tr("Put the two together"), tr("What the neighbours say plus what the node already knows."), Vals::new("u", tr("from the neighbours"), l).from(&format!("{id}.l"), 0), Vals::new("v", tr("from the node itself"), own).from(&format!("{id}.r"), 0), made, "vectors"));
        }
        Step::Gat { lin: l, heads, ch, concat, bias, res: None, .. } => {
            let xw = l.apply(h, data.n);
            let Some(a) = tr_.attention.iter().find(|a| a.step == k) else {
                out.push(plain_card(x, made, "h = f(x)"));
                return;
            };
            let head = if *concat { largest(&y) / (*ch).max(1) } else { 0 };
            let g = &trf("{} · head {}", &[&g, &(head + 1)]);
            let wd = heads * ch;
            let me = format!("{id}.m");
            out.push(dense(&me, g, &l.w, l.b.as_deref(), x, xw[row * wd..(row + 1) * wd].to_vec()));
            let edges: Vec<usize> = (0..a.dst.len()).filter(|&e| a.dst[e] as usize == row).collect();
            let from: Vec<usize> = edges.iter().map(|&e| a.src[e] as usize).collect();
            let share: Vec<f32> = edges.iter().map(|&e| a.alpha[e * heads + head]).collect();
            // This head's slice of every message.
            let m: Vec<f32> = (0..data.n).flat_map(|i| xw[i * wd + head * ch..i * wd + (head + 1) * ch].iter().copied()).collect();
            let part = if *concat { y[head * ch..(head + 1) * ch].to_vec() } else { y.clone() };
            if *concat || *heads == 1 {
                let b = bias.as_ref().map(|b| b.iter().skip(head * ch).take(*ch).copied().collect());
                out.push(gather(id, g, tr("Listen to the neighbours, some more than others"), tr("The network itself worked out how much attention each neighbour deserves. The shares add up to 100%."), "h_i = \\sum_j \\alpha_j\\, m_{j,i} + b_i", "attention", data, &Mail { from, share }, "\\alpha", &m, *ch, b, Vals::new("h", tr("the node's new values"), part)));
            } else {
                // The heads are averaged: show the average itself.
                let per: Vec<Vec<f32>> = (0..*heads).map(|q| (0..*ch).map(|p| edges.iter().map(|&e| a.alpha[e * heads + q] * xw[a.src[e] as usize * wd + q * ch + p]).sum()).collect()).collect();
                let (all, hs, c, b) = (per.concat(), *heads, *ch, bias.clone());
                out.push(
                    Stage::new(id, g, tr("Average the heads"), tr("Each head listened to the neighbours in its own way. Their results are averaged."), "h_i = \\frac{1}{H} \\sum_h m_{h,i} + b_i", "attention")
                        .input(Vals::grid("m", tr("one row per head"), hs, all.clone()))
                        .output(Vals::new("h", tr("the node's new values"), part))
                        .calc(move |i, _| {
                            let mean = ex::div(ex::add((0..hs).map(|q| at(format!("m_{{{q},{i}}}"), all[q * c + i], 0, q * c + i)).collect()), ex::n(hs as f64));
                            Some(match b.as_ref().and_then(|b| b.get(i)) {
                                Some(b) => ex::add(vec![mean, var("b", *b)]),
                                None => mean,
                            })
                        }),
                );
            }
        }
        Step::Gin { mlp, eps, edge: false, .. } => {
            let agg = gnn::aggregate(h, w, &data.src, &data.dst, data.n, Aggr::Sum);
            let near = agg[row * w..(row + 1) * w].to_vec();
            let e = 1.0 + *eps;
            let sum: Vec<f32> = near.iter().zip(x.data.iter()).map(|(a, b)| a + e * b).collect();
            let (n2, x2) = (near.clone(), x.data.clone());
            let me = format!("{id}.s");
            out.push(
                Stage::new(&me, g, tr("Add the neighbours to yourself"), tr("The node's own values plus the sum over its neighbours. A sum, unlike an average, keeps how many there were."), "s_i = (1 + \\epsilon)\\, x_i + \\sum_j x_{j,i}", "graphs")
                    .motion(Motion::Merge(x.data.clone(), Arc::new(near.clone())))
                    .input(retex(x, "x", tr("the node itself")))
                    .input(Vals::new("a", tr("sum over the neighbours"), near))
                    .output(Vals::new("s", tr("both together"), sum.clone()))
                    .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![var("1+\\epsilon", e), at("x", *x2.get(i)?, 0, i)]), at("a", *n2.get(i)?, 1, i)]))),
            );
            let mut layers: Vec<Fc> = Vec::new();
            for m in mlp {
                match m {
                    Step::Linear(l) => layers.push(Fc { w: &l.w, b: lin(l).1, curve: None }),
                    Step::Act(a) if !layers.is_empty() && act_curve(*a).is_some() => layers.last_mut().unwrap().curve = act_curve(*a),
                    _ => {
                        out.push(plain_card(Vals::new("s", tr("both together"), sum).from(&me, 0), made, "h = \\operatorname{MLP}(s)"));
                        return;
                    }
                }
            }
            let at_ = out.len();
            stack(out, &format!("{id}.f"), &|_| g.to_string(), &layers, Vals::new("s", tr("both together"), sum).from(&me, 0));
            if out.len() > at_ {
                out.last_mut().unwrap().id = id.to_string();
            }
        }
        Step::Linear(l) => out.push(dense(id, g, &l.w, l.b.as_deref(), x, y)),
        Step::Act(a) if act_curve(*a).is_some() => out.push(curve(id, g, act_curve(*a).unwrap(), x, y)),
        Step::Norm { mean, var: v, w: gw, b, eps } if mean.len() >= w && v.len() >= w => {
            let (x2, m, v2, gw, b, e) = (x.data.clone(), mean.clone(), v.clone(), gw.clone(), b.clone(), *eps);
            out.push(
                Stage::new(id, g, tr("Bring the numbers to one scale"), tr("Take off the usual value and divide by the usual spread, both measured during training."), "h_i = \\gamma_i \\frac{x_i - \\mu_i}{\\sqrt{\\sigma^2_i + \\epsilon}} + \\beta_i", "normalisation")
                    .motion(Motion::Merge(x.data.clone(), made.data.clone()))
                    .input(retex(x, "x", tr("from the layer before")))
                    .input(Vals::new("\\mu", tr("the usual value"), mean.clone()))
                    .input(Vals::new("\\sigma^2", tr("the usual spread, squared"), v.clone()))
                    .output(made)
                    .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![var("\\gamma", gw.get(i).copied().unwrap_or(1.0)), ex::div(ex::sub(at("x", *x2.get(i)?, 0, i), at("\\mu", m[i], 1, i)), ex::sqrt(ex::add(vec![at("\\sigma^2", v2[i], 2, i), var("\\epsilon", e)])))]), var("\\beta", b.get(i).copied().unwrap_or(0.0))]))),
            );
        }
        Step::Pool(p) => {
            let nodes: Vec<usize> = (0..data.n).filter(|&i| data.batch_of(i) == row).collect();
            let t: Vec<f32> = nodes.iter().flat_map(|&i| h[i * w..(i + 1) * w].iter().copied()).collect();
            let (n, how, t2) = (nodes.len(), *p, t.clone());
            let names: Vec<String> = nodes.iter().map(|&i| node_name(data, i)).collect();
            out.push(
                Stage::new(id, g, tr("Many nodes become one graph"), match how {
                    gnn::Pool::Max => tr("For each feature keep the largest value any node has."),
                    gnn::Pool::Mean => tr("Average every feature over all nodes of the graph."),
                    _ => tr("Add up every feature over all nodes of the graph."),
                }, match how {
                    gnn::Pool::Max => "h_i = \\max_n x_{n,i}",
                    gnn::Pool::Mean => "h_i = \\frac{1}{N} \\sum_n x_{n,i}",
                    _ => "h_i = \\sum_n x_{n,i}",
                }, "graphs")
                .input(Vals::grid("x", tr("one row per node"), n, t).names(names).linked(&format!("s{}", k.wrapping_sub(1)), |i, _| i))
                .output(made)
                .calc(move |i, _| {
                    let v: Vec<ex::Ex> = (0..n).map(|j| at(format!("x_{{{j},{i}}}"), t2[j * w + i], 0, j * w + i)).collect();
                    Some(match how {
                        gnn::Pool::Max => ex::max(v),
                        gnn::Pool::Mean => ex::div(ex::add(v), ex::n(n as f64)),
                        _ => ex::add(v),
                    })
                }),
            );
        }
        _ => out.push(plain_card(x, made, "h = f(x)")),
    }
    let _ = model;
}
