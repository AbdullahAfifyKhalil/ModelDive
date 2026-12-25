//! A language model writing one token: from the token read, through the chosen layer and head,
//! to the odds of the next token and the draw that picks it. Every number comes from the token's
//! own pass (`modeldive_engine::math::token`).

use std::sync::Arc;

use modeldive_engine::inspect::{Rng, Sampling};
use modeldive_engine::linear::Linear;
use modeldive_engine::math::token::{norm_parts, Detail, Ff, Follow};
use modeldive_engine::model::{FeedForward, Model, Routing};
use modeldive_engine::ops::{Activation, Norm, NormKind, RopeStyle};

use super::build::{dot, largest, softmax_ex, sub_tex, top, with_bias, Row};
use super::ex::{self, at, var, Ex};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};
use crate::Engine;

/// The token on stage and how it came to be.
pub struct Now<'a> {
    /// Texts of the tokens read so far (the last one is being read).
    pub texts: &'a [String],
    /// The token that followed, if it exists yet, and whether the model wrote it.
    pub next: Option<(u32, bool)>,
    /// How many tokens the model had written before it.
    pub drawn: usize,
    pub sampling: &'a Sampling,
}

type Get = fn(&Model, usize, usize) -> Option<&Linear>;

/// Row i of a weight matrix of the model, as stored, when it is asked for.
fn weight(e: &Arc<Engine>, li: usize, k: usize, get: Get, off: usize) -> impl Fn(usize) -> Vec<f32> + Send + Sync + Clone + 'static {
    let e = e.clone();
    move |i| {
        let Some(l) = get(&e.model, li, k) else { return Vec::new() };
        let mut row = vec![0f32; l.cols];
        if i + off < l.rows {
            l.row(i + off, &mut row);
        }
        row
    }
}

fn bias(e: &Engine, li: usize, k: usize, get: Get, off: usize, n: usize) -> Option<Row> {
    let b = get(&e.model, li, k)?.bias.as_ref()?;
    b.get(off..off + n).map(|b| Arc::new(b.to_vec()))
}

pub fn act_name(a: Activation) -> &'static str {
    match a {
        Activation::Silu => "\\operatorname{SiLU}",
        Activation::Gelu | Activation::GeluTanh => "\\operatorname{GELU}",
        Activation::QuickGelu => "\\operatorname{QuickGELU}",
        Activation::Relu => "\\operatorname{ReLU}",
        Activation::Relu2 => "\\operatorname{ReLU}^{2}",
        Activation::Tanh => "\\tanh",
    }
}

/// The activation as a function of one number (for the curve and the calculation).
pub fn act_fn(a: Activation) -> (fn(f64) -> f64, fn(&[f64]) -> f64) {
    match a {
        Activation::Silu => (|x| Activation::Silu.apply(x as f32) as f64, |x| Activation::Silu.apply(x[0] as f32) as f64),
        Activation::Gelu => (|x| Activation::Gelu.apply(x as f32) as f64, |x| Activation::Gelu.apply(x[0] as f32) as f64),
        Activation::GeluTanh => (|x| Activation::GeluTanh.apply(x as f32) as f64, |x| Activation::GeluTanh.apply(x[0] as f32) as f64),
        Activation::QuickGelu => (|x| Activation::QuickGelu.apply(x as f32) as f64, |x| Activation::QuickGelu.apply(x[0] as f32) as f64),
        Activation::Relu => (|x| x.max(0.0), |x| x[0].max(0.0)),
        Activation::Relu2 => (|x| x.max(0.0).powi(2), |x| x[0].max(0.0).powi(2)),
        Activation::Tanh => (f64::tanh, |x| x[0].tanh()),
    }
}

/// A norm as a card: the same for every place a model has one.
pub fn norm_stage(id: &str, group: &str, n: &Norm, h: Vals, th: &str, x: Vals) -> Stage {
    let layer = n.kind == NormKind::Layer;
    let (ha, xa) = (h.data.clone(), x.data.clone());
    let (mean, power, _, _) = norm_parts(n, &ha, 0);
    let formula = match (layer, n.weight.is_some()) {
        (true, true) => format!("{}_i = \\gamma_i\\, \\frac{{{th}_i - \\mu}}{{\\sqrt{{\\sigma^2 + \\epsilon}}}} + \\beta_i", x.tex),
        (true, false) => format!("{}_i = \\frac{{{th}_i - \\mu}}{{\\sqrt{{\\sigma^2 + \\epsilon}}}}", x.tex),
        (false, true) => format!("{}_i = \\gamma_i\\, \\frac{{{th}_i}}{{\\sqrt{{\\frac{{1}}{{d}} \\sum_j {th}_j^2 + \\epsilon}}}}", x.tex),
        (false, false) => format!("{}_i = \\frac{{{th}_i}}{{\\sqrt{{\\frac{{1}}{{d}} \\sum_j {th}_j^2 + \\epsilon}}}}", x.tex),
    };
    let plain = if layer { tr("Take the average off, then divide by the typical size, so the next step always gets numbers of the same scale.") } else { tr("Divide every value by the typical size of the whole list, so the next step always gets numbers of the same scale.") };
    let focus = largest(&xa);
    let (n2, th2) = (n.clone(), th.to_string());
    let size = Vals::one(if layer { "\\sigma^2" } else { "m" }, if layer { tr("average squared distance from the mean, over all values") } else { tr("average of the squares of all values") }, power as f32);
    Stage::new(id, group, tr("Bring the numbers to one scale"), plain, &formula, "normalisation")
        .motion(Motion::Bars { before: ha.clone(), after: xa, names: Vec::new(), hot: None })
        .input(h)
        .input(size)
        .output(x)
        .focus(focus)
        .calc(move |i, _| {
            let (mean_, power, gain, shift) = norm_parts(&n2, &ha, i);
            let v = at(format!("{th2}_{{{i}}}"), *ha.get(i)?, 0, i);
            let top = if n2.kind == NormKind::Layer { ex::sub(v, var("\\mu", mean_)) } else { v };
            let below = ex::sqrt(ex::add(vec![at(if n2.kind == NormKind::Layer { "\\sigma^2" } else { "m" }, power, 1, 0), var("\\epsilon", n2.eps)]));
            let mut e = ex::div(top, below);
            if n2.weight.is_some() {
                e = ex::mul(vec![var(format!("\\gamma_{{{i}}}"), gain), e]);
            }
            if n2.bias.is_some() {
                e = ex::add(vec![e, var(format!("\\beta_{{{i}}}"), shift)]);
            }
            let _ = mean;
            Some(e)
        })
}

/// c = a + b (+ what else the layer added).
pub fn add_stage(id: &str, group: &str, title: String, plain: String, a: Vals, b: Vals, c: Vals, idea: &'static str) -> Stage {
    let (xa, xb, xc) = (a.data.clone(), b.data.clone(), c.data.clone());
    let extra: Vec<f32> = xc.iter().enumerate().map(|(i, v)| v - xa.get(i).copied().unwrap_or(0.0) - xb.get(i).copied().unwrap_or(0.0)).collect();
    let scale = xc.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let more = extra.iter().any(|v| v.abs() > 1e-3 * scale);
    let (ta, tb) = (a.tex.clone(), b.tex.clone());
    let formula = format!("{}_i = {ta}_i + {tb}_i{}", c.tex, if more { " + e_i" } else { "" });
    let focus = largest(&xb);
    Stage::new(id, group, title, plain, &formula, idea)
        .motion(Motion::Merge(xa.clone(), xb.clone()))
        .input(a)
        .input(b)
        .output(c)
        .focus(focus)
        .note(more.then(|| tr("e is what this layer changes besides: its own scaling, an extra input, or an intervention you switched on. It is measured, not worked out here.")))
        .calc(move |i, _| {
            let mut v = vec![at(format!("{ta}_{{{i}}}"), *xa.get(i)?, 0, i), at(format!("{tb}_{{{i}}}"), *xb.get(i)?, 1, i)];
            if more {
                v.push(var(format!("e_{{{i}}}"), extra[i]));
            }
            Some(ex::add(v))
        })
}

/// p = softmax(s), one card. `extra` is a score that takes part without being shown.
pub fn softmax_stage(id: &str, group: &str, title: String, plain: String, s: Vals, p: Vals, extra: Option<f32>, idea: &'static str) -> Stage {
    let (sa, pa) = (s.data.clone(), p.data.clone());
    let (ts, tp) = (s.tex.clone(), p.tex.clone());
    let names = p.names.clone();
    let focus = top(&pa);
    Stage::new(id, group, title, plain, &format!("{tp}_i = \\frac{{e^{{{ts}_i}}}}{{\\sum_j e^{{{ts}_j}}}} = \\frac{{e^{{{ts}_i - m}}}}{{\\sum_j e^{{{ts}_j - m}}}}, \\quad m = \\max_j {ts}_j"), idea)
        .motion(Motion::Bars { before: sa.clone(), after: pa, names, hot: None })
        .input(s)
        .output(p)
        .focus(focus)
        .calc(move |i, k| (i < sa.len()).then(|| softmax_ex(&ts, &sa, i, k, extra)))
}

/// Everything from the token read to the token drawn.
pub fn stages(e: &Arc<Engine>, f: &Follow, det: &Detail, now: &Now) -> Vec<Stage> {
    let m = &e.model;
    let (li, head, pos) = (det.layer, det.head, det.pos);
    let b = &m.blocks[li];
    let a = &b.attention;
    let mut out: Vec<Stage> = Vec::new();
    let id = f.ids[pos] as usize;
    let read = now.texts.get(pos).cloned().unwrap_or_default();
    let start = trf("Token {}: “{}”", &[&pos, &read]);
    let g_layer = trf("Layer {} of {}", &[&li, &m.blocks.len()]);
    let g_head = trf("Layer {} · head {}", &[&li, &head]);
    let g_end = tr("Choosing the next token");
    let h = |t: &str, label: String, v: &[f32]| Vals::new(t, label, v.to_vec());
    let stream = tr("the token's running list of numbers");

    // 1. The token's row of the table.
    let h0 = &f.trace.states[0];
    let mut raw = vec![0f32; m.embed.cols];
    m.embed.row(id, &mut raw);
    let place: Option<Vec<f32>> = m.positions.as_ref().filter(|p| p.0.rows > 0).map(|(table, off)| {
        let mut r = vec![0f32; table.cols];
        table.row((pos + off).min(table.rows - 1), &mut r);
        r
    });
    let scale = m.embed_scale;
    let mut s = Stage::new("embed", &start, tr("Look the token up"), tr("Every token has its own row in a big table. That row is what the model knows about the token before it reads anything else."), &format!("h_i = {}E_{{{id},i}}{}", if scale != 1.0 { "c\\, " } else { "" }, if place.is_some() { format!(" + P_{{{pos},i}}") } else { String::new() }), "vectors")
        .motion(Motion::Lookup { rows: m.embed.rows, row: id })
        .input(h("E", trf("row {} of the token table", &[&id]), &raw).whole(vec![m.embed.rows, m.embed.cols]));
    if let Some(p) = &place {
        s = s.input(h("P", trf("row {} of the position table", &[&pos]), p));
    }
    let changed = m.embed_norm.is_some() || !f.controls.inputs.is_empty() || f.controls.projections.iter().any(|p| p.embed);
    s = s.output(h("h", stream.clone(), h0)).focus(largest(h0));
    out.push(if changed {
        s.note(Some(tr("This model changes the row once more before the first layer (a norm, or an outside input), so the result is shown as the run holds it.")))
    } else {
        let (raw, place) = (raw.clone(), place.clone());
        s.calc(move |i, _| {
            let mut t = at(format!("E_{{{i}}}"), *raw.get(i)?, 0, i);
            if scale != 1.0 {
                t = ex::mul(vec![var("c", scale), t]);
            }
            Some(match &place {
                Some(p) => ex::add(vec![t, at(format!("P_{{{i}}}"), p[i], 1, i)]),
                None => t,
            })
        })
    });

    // 2. What the layers before this one wrote.
    let gather = |id: &str, from: usize, to: usize, title: String, plain: String, group: &str, tin: &str, src: &str, tout: &str| -> Option<Stage> {
        if to <= from || f.trace.attention_out.len() < to || f.trace.feed_forward_out.len() < to {
            return None;
        }
        let (x0, x1) = (Arc::new(f.trace.states[from].clone()), &f.trace.states[to]);
        let parts: Vec<(String, Row)> = (from..to).flat_map(|l| [(format!("a^{{({l})}}"), Arc::new(f.trace.attention_out[l].clone())), (format!("y^{{({l})}}"), Arc::new(f.trace.feed_forward_out[l].clone()))]).collect();
        let focus = largest(x1);
        let sum: f32 = x0[focus] + parts.iter().map(|p| p.1.get(focus).copied().unwrap_or(0.0)).sum::<f32>();
        let exact = (sum - x1[focus]).abs() < 1e-3 * x1[focus].abs().max(1.0) && (from..to).all(|l| m.blocks[l].layer_scalar == 1.0 && m.blocks[l].per_layer.is_none()) && f.controls.steering.is_empty() && f.controls.steer.is_none() && f.controls.patches.is_empty();
        let rows: Vec<f32> = parts.iter().flat_map(|p| p.1.iter().copied()).collect();
        let names = parts.iter().enumerate().map(|(k, _)| format!("{} {}", if k % 2 == 0 { "a" } else { "y" }, from + k / 2)).collect();
        let d = m.hidden;
        let s = Stage::new(id, group, title, plain, &format!("{tout} = {tin} + \\sum_{{l={from}}}^{{{}}} (a^{{(l)}} + y^{{(l)}})", to - 1), "vectors")
            .input(h(tin, stream.clone(), &x0).from(src, 0))
            .input(Vals::grid("a,\\, y", tr("what each layer's attention (a) and feed-forward (y) added"), parts.len(), rows).names(names))
            .output(h(tout, stream.clone(), x1))
            .focus(focus);
        Some(if exact {
            s.calc(move |i, k| {
                let mut t: Vec<(usize, f64)> = vec![(0, *x0.get(i)? as f64)];
                t.extend(parts.iter().enumerate().map(|(j, p)| (j + 1, p.1[i] as f64)));
                Some(ex::sum_top(t, k, |j| if j == 0 { at("h", x0[i], 0, i) } else { at(parts[j - 1].0.clone(), parts[j - 1].1[i], 1, (j - 1) * d + i) }))
            })
        } else {
            s.note(Some(tr("These layers also rescale or change the stream, so it is not a plain sum here.")))
        })
    };
    let mut before = "embed".to_string();
    if let Some(s) = gather("before", 0, li, trf("Layers 0 to {} have added their part", &[&li.saturating_sub(1)]), tr("Each layer reads the list and adds something to it. Nothing is thrown away: the list is a running sum."), &g_layer, "h", "embed", "h^{(\\ell)}") {
        out.push(s);
        before = "before".into();
    }

    // 3. The mixer's norm.
    let x_label = tr("the list, on one scale");
    let mut x_from = before.clone();
    if let Some(n) = &b.attn_norm {
        out.push(norm_stage("norm1", &g_layer, n, h("h", stream.clone(), &det.h_in).from(&before, 0), "h", h("x", x_label.clone(), &det.x)).off_by(Some(0.0)));
        // The engine applies the same norm; compare with its own result.
        let mut mine = det.h_in.clone();
        n.apply(&mut mine, m.hidden);
        let e = mine.iter().zip(&det.x).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        out.last_mut().unwrap().off_by = Some(e);
        x_from = "norm1".into();
    }
    let x_vals = || h("x", x_label.clone(), &det.x).from(&x_from, 0);

    if let Some(t) = &det.att {
        let hd = a.head_dim;
        let toks: Vec<String> = now.texts.iter().take(pos + 1).cloned().collect();
        // 4. The query.
        let mut q_from = "q";
        let q_label = trf("the question of head {}", &[&head]);
        let s = Stage::new("q", &g_head, tr("Ask a question"), tr("The head turns the token into a question: what should I look for in the text so far? Each number of the question is a weighted sum of the token's numbers."), "q_i = \\sum_j W^Q_{i,j}\\, x_j", "dot-product");
        let wq: Get = |m, l, _| m.blocks.get(l).map(|b| &b.attention).and_then(|a| if a.latent.is_none() { Some(&a.q) } else { a.latent.as_ref().and_then(|l| l.q.as_ref()) });
        out.push(if wq(m, li, 0).is_some() {
            s.product("W^Q", tr("a row of the query matrix"), x_vals(), "x", h("q", q_label.clone(), &t.q_raw), weight(e, li, 0, wq, head * hd), bias(e, li, 0, wq, head * hd, hd)).focus(largest(&t.q_raw))
        } else {
            s.input(x_vals()).output(h("q", q_label.clone(), &t.q_raw)).focus(largest(&t.q_raw)).note(Some(tr("This model makes the question through a small bottleneck (two matrices with a norm between), so one sum does not show it.")))
        });
        let mut q_now = t.q_raw.clone();
        if let (Some(n), Some(v)) = (&a.q_norm, &t.q_normed) {
            if a.qk_norm_per_head {
                out.push(norm_stage("qnorm", &g_head, n, h("q", q_label.clone(), &t.q_raw).from("q", 0), "q", h("\\hat{q}", q_label.clone(), v)));
                q_from = "qnorm";
            }
            q_now = v.clone();
        }
        // 5. Rotation: position goes in as an angle.
        if let (Some(rope), false) = (&a.rope, t.turns.is_empty()) {
            let from = a.latent.as_ref().map_or(0, |l| l.nope);
            let half = rope.dims / 2;
            let pair = {
                let style = rope.style;
                move |i: usize| -> Option<(usize, usize, usize)> {
                    let c = i.checked_sub(from)?;
                    if c >= 2 * half {
                        return None;
                    }
                    let k = if style == RopeStyle::Half { c % half } else { c / 2 };
                    let (ia, ib) = if style == RopeStyle::Half { (k, k + half) } else { (2 * k, 2 * k + 1) };
                    Some((k, from + ia, from + ib))
                }
            };
            let turns = t.turns.clone();
            let scaling = rope.scaling;
            let q0 = Arc::new(q_now.clone());
            // A pair that turns visibly.
            let k = (0..turns.len()).min_by(|&x, &y| (turns[x].angle % std::f64::consts::TAU - 1.0).abs().total_cmp(&(turns[y].angle % std::f64::consts::TAU - 1.0).abs())).unwrap_or(0);
            let first = if rope.style == RopeStyle::Half { from + k } else { from + 2 * k };
            let turn = turns[k];
            out.push(
                Stage::new("rope", &g_head, tr("Turn it by its position"), tr("Pairs of numbers turn like clock hands, further for later tokens. That is how the head can tell near from far."), "q'_a = q_a \\cos m\\theta - q_b \\sin m\\theta, \\quad q'_b = q_b \\cos m\\theta + q_a \\sin m\\theta", "fourier-waves")
                    .motion(Motion::Turn { from: turn.before, angle: turn.angle })
                    .input(h("q", q_label.clone(), &q_now).from(q_from, 0))
                    .input(Vals::new("m\\theta", trf("angle of each pair at position {}", &[&pos]), turns.iter().map(|t| t.angle as f32).collect::<Vec<_>>()))
                    .output(h("q'", trf("the question, marked with position {}", &[&pos]), &t.q))
                    .focus(first)
                    .calc(move |i, _| {
                        let Some((k, ia, ib)) = pair(i) else { return Some(at(format!("q_{{{i}}}"), *q0.get(i)?, 0, i)) };
                        let ang = turns[k].angle;
                        let (c, s) = (ex::fun("\\cos", |x| x[0].cos(), vec![at("m\\theta", ang, 1, k)]), ex::fun("\\sin", |x| x[0].sin(), vec![at("m\\theta", ang, 1, k)]));
                        let (qa, qb) = (at(format!("q_{{{ia}}}"), q0[ia], 0, ia), at(format!("q_{{{ib}}}"), q0[ib], 0, ib));
                        let e = if i == ia { ex::sub(ex::mul(vec![qa, c]), ex::mul(vec![qb, s])) } else { ex::add(vec![ex::mul(vec![qb, c]), ex::mul(vec![qa, s])]) };
                        Some(if scaling != 1.0 { ex::mul(vec![var("s", scaling), e]) } else { e })
                    }),
            );
            q_from = "rope";
        }
        // 6. Scores against every key.
        let tq = if q_from == "rope" { "q'" } else { "q" };
        let (qv, kv) = (Arc::new(t.q.clone()), Arc::new(t.k.clone()));
        let (sc, cap, slope) = (a.scale, a.softcap, a.alibi.as_ref().map(|s| s[head]));
        let tail = format!("{}{}", if cap.is_some() { " \\text{ (capped)}" } else { "" }, if slope.is_some() { " - m (n - j)" } else { "" });
        let kk = kv.clone();
        let (q2, k2) = (qv.clone(), kv.clone());
        let mut label = tr("the key of one earlier token, kept from when it was read");
        if a.share_from.is_some() {
            label = tr("the key of one earlier token, borrowed from an earlier layer");
        }
        let n_out = t.scores.iter().filter(|s| !s.is_finite()).count();
        out.push(
            Stage::new("score", &g_head, tr("Compare with every earlier token"), tr("Each earlier token holds a key. Multiply question and key number by number and add up: a big score means a good match."), &format!("s_j = \\frac{{1}}{{\\sqrt{{d}}}} \\sum_i {tq}_i\\, k_{{j,i}}{tail}"), "attention")
                .input(h(tq, q_label.clone(), &t.q).from(q_from, 0))
                .input(Vals::picked("k_j", label, hd, move |j| kk[(j * hd).min(kk.len())..((j + 1) * hd).min(kk.len())].to_vec()).whole(vec![pos + 1, hd]))
                .output(Vals::new("s", tr("score of each token"), t.scores.clone()).names(toks.clone()))
                .focus(top(&t.scores))
                .note((n_out > 0).then(|| trf("{} older tokens are outside this layer's window: their score is −∞, they get no share.", &[&n_out])))
                .calc(move |j, k| {
                    if j * hd >= k2.len() {
                        return None;
                    }
                    let key = &k2[j * hd..(j + 1) * hd];
                    let mut e = ex::mul(vec![dot(tq, &format!("k_{{{j}}}"), &q2, key, k), var("\\frac{1}{\\sqrt{d}}", sc)]);
                    if let Some(c) = cap {
                        e = ex::mul(vec![var("c", c), ex::fun("\\tanh", |x| x[0].tanh(), vec![ex::div(e, var("c", c))])]);
                    }
                    if let Some(sl) = slope {
                        e = ex::sub(e, ex::mul(vec![var("m", sl), var("n - j", (pos - j) as f64)]));
                    }
                    Some(e)
                }),
        );
        // 7. Softmax.
        let mut s = softmax_stage("softmax", &g_head, tr("Turn scores into shares"), tr("Softmax turns the scores into percentages that add up to 100%. The best match gets the largest share of attention."), Vals::new("s", tr("score of each token"), t.scores.clone()).names(toks.clone()).from("score", 0), Vals::new("p", tr("share of attention"), t.probs.clone()).names(toks.clone()), t.sink, "softmax").off_by(det.err("softmax"));
        if t.sink.is_some() {
            s = s.note(Some(tr("This model has one extra learned score that takes a share and carries nothing, so the shares shown add up to less than 100%.")));
        }
        out.push(s);
        // 8. Mix the values.
        let vd = a.v_dim;
        let vals = Arc::new(t.v.clone());
        let (v2, p2) = (vals.clone(), Arc::new(t.probs.clone()));
        let n = pos + 1;
        let column = move |c: usize| -> Vec<f32> { (0..n).map(|j| vals.get(j * vd + c).copied().unwrap_or(0.0)).collect() };
        out.push(
            Stage::new("mix", &g_head, tr("Collect what they offer"), tr("Each token also holds values, what it has to say. The head takes a little from every token, in proportion to its share."), "o_c = \\sum_j p_j\\, v_{j,c}", "attention")
                .input(Vals::new("p", tr("share of attention"), t.probs.clone()).names(toks.clone()).from("softmax", 0))
                .input(Vals::picked("v_{c}", tr("one number of every token's value"), n, column).names(toks).whole(vec![n, vd]))
                .output(h("o", trf("what head {} found", &[&head]), &t.out))
                .focus(largest(&t.out))
                .off_by(det.err("mix"))
                .note(t.changed.then(|| tr("An intervention changes what this head writes. The cards from here on use the changed values.")))
                .calc(move |c, k| {
                    let col: Vec<f32> = (0..n).map(|j| v2.get(j * vd + c).copied().unwrap_or(0.0)).collect();
                    Some(ex::sum_top((0..n).map(|j| (j, p2[j] as f64 * col[j] as f64)).collect(), k, |j| ex::mul(vec![at(format!("p_{{{j}}}"), p2[j], 0, j), at(format!("v_{{{j}}}"), col[j], 1, j)])))
                }),
        );
        // 9. All heads together.
        let wo: Get = |m, l, _| m.blocks.get(l).map(|b| &b.attention.o);
        let gated = a.output_gate.is_some();
        let mut mixed = h("o", tr("all heads' findings side by side"), &det.mixed);
        if !gated && !t.changed {
            // Only this head's part has a card of its own.
            mixed.label = trf("all {} heads' findings side by side", &[&a.heads]);
        }
        out.push(
            Stage::new("join", &g_layer, tr("Put the heads together"), tr("All heads' findings are laid side by side and mixed by one matrix into the list the layer adds."), "a_i = \\sum_j W^O_{i,j}\\, o_j", "matrix-multiply")
                .product("W^O", tr("a row of the output matrix"), mixed, "o", h("a", tr("what attention adds"), &det.written), weight(e, li, 0, wo, 0), bias(e, li, 0, wo, 0, m.hidden))
                .focus(largest(&det.written))
                .off_by(det.err("write"))
                .note(gated.then(|| tr("This model first scales every finding by a gate between 0 and 1; the findings shown are after it."))),
        );
    } else if let (Some(s), Some(mb)) = (&det.ssm, &b.mamba) {
        // A state-space layer: a memory that fades and is written to.
        let (n, ch) = (s.state, largest(&s.y));
        let cell = (0..n).max_by(|&x, &y| (s.after[ch * n + x] * s.c[x]).abs().total_cmp(&(s.after[ch * n + y] * s.c[y]).abs())).unwrap_or(0);
        let a_log = Arc::new(mb.a.clone());
        let (before_, after) = (Arc::new(s.before.clone()), Arc::new(s.after.clone()));
        let (u, delta, bb, cc, z, dd) = (Arc::new(s.u.clone()), Arc::new(s.delta.clone()), Arc::new(s.b.clone()), Arc::new(s.c.clone()), Arc::new(s.z.clone()), Arc::new(mb.d.clone()));
        let xz = tr("the input of each channel, after a short window over the last tokens");
        out.push({
            let (a_log, b0, u, delta, bb) = (a_log.clone(), before_.clone(), u.clone(), delta.clone(), bb.clone());
            Stage::new("state", &g_layer, tr("Let the memory fade, then write to it"), tr("This layer keeps a small memory instead of looking back. Each cell keeps a part of its old value and adds a part of the new input."), "s_{c,n} = e^{\\Delta_c A_{c,n}}\\, s^{old}_{c,n} + \\Delta_c B_n u_c", "recurrence")
                .input(Vals::grid("s^{old}", tr("the memory before this token"), s.inner, s.before.clone()))
                .input(Vals::new("u", xz, s.u.clone()))
                .input(Vals::new("\\Delta", tr("step size: how strongly this token counts"), s.delta.clone()))
                .input(Vals::new("B", tr("how the input is written to each cell"), s.b.clone()))
                .output(Vals::grid("s", tr("the memory after this token"), s.inner, s.after.clone()))
                .focus(ch * n + cell)
                .off_by(det.err("state"))
                .calc(move |i, _| {
                    let (c, k) = (i / n, i % n);
                    Some(ex::add(vec![
                        ex::mul(vec![ex::exp(ex::mul(vec![at("\\Delta", *delta.get(c)?, 2, c), var("A", a_log[i])])), at("s^{old}", b0[i], 0, i)]),
                        ex::mul(vec![at("\\Delta", delta[c], 2, c), at("B", bb[k], 3, k), at("u", u[c], 1, c)]),
                    ]))
                })
        });
        out.push({
            let (after, cc, u, z, dd) = (after.clone(), cc.clone(), u.clone(), z.clone(), dd.clone());
            let af = after.clone();
            Stage::new("read", &g_layer, tr("Read the memory"), tr("The output of a channel is a weighted sum of its memory cells, let through by a gate that depends on the token."), "y_c = \\left(\\sum_n s_{c,n} C_n + D_c u_c\\right) \\operatorname{SiLU}(z_c)", "recurrence")
                .input(Vals::picked("s_c", tr("the memory cells of one channel"), n, move |c| af.get(c * n..(c + 1) * n).map(|v| v.to_vec()).unwrap_or_default()))
                .input(Vals::new("C", tr("how each cell is read"), s.c.clone()))
                .input(Vals::new("z", tr("the gate's input"), s.z.clone()))
                .output(h("y", tr("what each channel gives"), &s.y))
                .focus(ch)
                .calc(move |c, k| {
                    let row = after.get(c * n..(c + 1) * n)?;
                    let mut sum = dot("s", "C", row, &cc, k);
                    if let Ex::Add(v) = &mut sum {
                        v.push(ex::mul(vec![var("D", dd[c]), var("u", u[c])]));
                    }
                    Some(ex::mul(vec![sum, ex::fun("\\operatorname{SiLU}", |x| x[0] / (1.0 + (-x[0]).exp()), vec![at("z", z[c], 2, c)])]))
                })
        });
        let wo: Get = |m, l, _| m.blocks.get(l).and_then(|b| b.mamba.as_ref()).map(|m| &m.out_proj);
        out.push(
            Stage::new("join", &g_layer, tr("Back to the running list"), tr("One matrix mixes the channels into the list the layer adds."), "a_i = \\sum_j W^{out}_{i,j}\\, y_j", "matrix-multiply")
                .product("W^{out}", tr("a row of the output matrix"), h("y", tr("what each channel gives"), &det.mixed).from("read", 0), "y", h("a", tr("what the layer's memory adds"), &det.written), weight(e, li, 0, wo, 0), bias(e, li, 0, wo, 0, m.hidden))
                .focus(largest(&det.written))
                .off_by(det.err("write")),
        );
    } else {
        // Another recurrent mixer: what it is and what it wrote; its inside is not worked out here.
        out.push(
            Stage::new("mixer", &g_layer, tr("Mix with the memory of earlier tokens"), tr("This layer keeps a memory that is updated with every token, instead of looking back."), "s_t = f(s_{t-1}, x_t), \\quad a = g(s_t, x_t)", "recurrence")
                .input(x_vals())
                .output(h("a", tr("what the layer's memory adds"), &det.attn))
                .motion(Motion::Merge(Arc::new(det.x.clone()), Arc::new(det.attn.clone())))
                .focus(largest(&det.attn))
                .note(Some(tr("The run keeps what this kind of layer reads and writes, not each number of its memory update. Math, Step through, shows the update."))),
        );
    }

    // 10. The write joins the stream.
    let mut a_from = if out.iter().any(|s| s.id == "join") { "join" } else { "mixer" };
    if let (Some(n), true) = (&b.post_attn_norm, !det.written.is_empty()) {
        if m.residual_scale == 1.0 {
            out.push(norm_stage("post1", &g_layer, n, h("a", tr("what attention adds"), &det.written).from("join", 0), "a", h("\\hat{a}", tr("what attention adds"), &det.attn)));
            a_from = "post1";
        }
    }
    let scaled = m.residual_scale != 1.0;
    let mut add_a = h("a", if scaled { trf("what attention adds, times {}", &[&m.residual_scale]) } else { tr("what attention adds") }, &det.attn);
    if !scaled {
        add_a = add_a.from(a_from, 0);
    }
    if !b.parallel {
        out.push(add_stage("add1", &g_layer, tr("Add it to the list"), tr("The layer does not replace the list, it adds to it. What was there before is still there."), h("h", stream.clone(), &det.h_in).from(&before, 0), add_a.clone(), h("h'", tr("the list after attention"), &det.h_mid), "vectors"));
    }

    // 11. The feed-forward block.
    let mid = if b.parallel { before.clone() } else { "add1".to_string() };
    let mut y_from = if b.parallel && b.ff_norm.is_none() { x_from.clone() } else { mid.clone() };
    if let (Some(n), false) = (&b.ff_norm, matches!(det.ff, Ff::Nothing)) {
        out.push(norm_stage("norm2", &g_layer, n, h("h'", stream.clone(), &det.h_mid).from(&mid, 0), "h'", h("x", x_label.clone(), &det.y_in)));
        y_from = "norm2".into();
    }
    let y_in = || h("x", x_label.clone(), &det.y_in).from(&y_from, 0);
    let mut f_from = "";
    match &det.ff {
        Ff::Dense { gate, up, inner, y } => {
            let wu: Get = |m, l, _| m.blocks.get(l).and_then(|b| if let FeedForward::Dense(e) = &b.feed_forward { Some(&e.up) } else { None });
            let wg: Get = |m, l, _| m.blocks.get(l).and_then(|b| if let FeedForward::Dense(e) = &b.feed_forward { e.gate.as_ref() } else { None });
            let wd: Get = |m, l, _| m.blocks.get(l).and_then(|b| if let FeedForward::Dense(e) = &b.feed_forward { Some(&e.down) } else { None });
            let hot = largest(inner);
            let wide = up.len();
            let unit = trf("{} units", &[&wide]);
            out.push(
                Stage::new("up", &g_layer, tr("Look for patterns"), trf("The feed-forward block has {} small detectors. Each one adds up the token's numbers with its own weights.", &[&wide]), "u_i = \\sum_j W^U_{i,j}\\, x_j", "dot-product")
                    .product("W^U", tr("one detector's weights"), y_in(), "x", h("u", unit.clone(), up), weight(e, li, 0, wu, 0), bias(e, li, 0, wu, 0, wide))
                    .focus(hot),
            );
            let act = m.activation;
            let (curve, f1) = act_fn(act);
            let name = act_name(act);
            let added = f.controls.neuron_add.iter().any(|x| x.0 == li);
            let note = added.then(|| tr("An intervention adds to one unit of this layer; the result holds it."));
            if let Some(g) = gate {
                out.push(
                    Stage::new("gate", &g_layer, tr("Work out each detector's gate"), tr("A second set of weights decides how far each detector may speak for this token."), "g_i = \\sum_j W^G_{i,j}\\, x_j", "dot-product")
                        .product("W^G", tr("one gate's weights"), y_in(), "x", h("g", unit.clone(), g), weight(e, li, 0, wg, 0), bias(e, li, 0, wg, 0, wide))
                        .focus(hot),
                );
                let (ga, ua) = (Arc::new(g.clone()), Arc::new(up.clone()));
                out.push(
                    Stage::new("act", &g_layer, tr("Open or close the gates"), tr("A bent curve keeps large values and flattens negative ones; then it scales the detector. Without this bend, many layers would be no better than one."), &format!("z_i = {name}(g_i) \\cdot u_i"), "activation")
                        .motion(Motion::Curve(curve, name.trim_start_matches("\\operatorname").trim_start_matches('\\').replace(['{', '}'], "")))
                        .input(h("g", unit.clone(), g).from("gate", 0))
                        .input(h("u", unit.clone(), up).from("up", 0))
                        .output(h("z", tr("what each detector says"), inner))
                        .focus(hot)
                        .note(note)
                        .calc(move |i, _| Some(ex::mul(vec![ex::fun(name, f1, vec![at(format!("g_{{{i}}}"), *ga.get(i)?, 0, i)]), at(format!("u_{{{i}}}"), ua[i], 1, i)]))),
                );
            } else {
                let ua = Arc::new(up.clone());
                out.push(
                    Stage::new("act", &g_layer, tr("Keep what fired"), tr("A bent curve keeps large values and flattens negative ones. Without this bend, many layers would be no better than one."), &format!("z_i = {name}(u_i)"), "activation")
                        .motion(Motion::Curve(curve, name.trim_start_matches("\\operatorname").trim_start_matches('\\').replace(['{', '}'], "")))
                        .input(h("u", unit.clone(), up).from("up", 0))
                        .output(h("z", tr("what each detector says"), inner))
                        .focus(hot)
                        .note(note)
                        .calc(move |i, _| Some(ex::fun(name, f1, vec![at(format!("u_{{{i}}}"), *ua.get(i)?, 0, i)]))),
                );
            }
            out.push(
                Stage::new("down", &g_layer, tr("Write down what was found"), tr("Every detector that fired adds its own pattern to the list."), "y_i = \\sum_j W^D_{i,j}\\, z_j", "matrix-multiply")
                    .product("W^D", tr("a row of the down matrix"), h("z", tr("what each detector says"), inner).from("act", 0), "z", h("y", tr("what the feed-forward adds"), y), weight(e, li, 0, wd, 0), bias(e, li, 0, wd, 0, m.hidden))
                    .focus(largest(y))
                    .off_by(det.err("ff")),
            );
            f_from = "down";
        }
        Ff::Moe { logits, probs, chosen, weights, outs, shared, y } => {
            let FeedForward::Moe(moe) = &b.feed_forward else { return out };
            let wr: Get = |m, l, _| m.blocks.get(l).and_then(|b| if let FeedForward::Moe(e) = &b.feed_forward { Some(&e.router) } else { None });
            let names: Vec<String> = (0..logits.len()).map(|i| trf("expert {}", &[&i])).collect();
            out.push(
                Stage::new("router", &g_layer, tr("Which experts suit this token?"), trf("This layer has {} expert networks. A small router scores how well each one suits the token.", &[&logits.len()]), "r_e = \\sum_j W^R_{e,j}\\, x_j", "dot-product")
                    .product("W^R", tr("one expert's row of the router"), y_in(), "x", h("r", tr("score of each expert"), logits).names(names.clone()), weight(e, li, 0, wr, 0), bias(e, li, 0, wr, 0, logits.len()))
                    .focus(top(logits)),
            );
            let r_vals = || h("r", tr("score of each expert"), logits).names(names.clone()).from("router", 0);
            if matches!(moe.routing, Routing::Sigmoid { .. }) {
                let l = Arc::new(logits.clone());
                out.push(
                    Stage::new("route", &g_layer, tr("Turn scores into weights"), tr("Each score is squeezed between 0 and 1 on its own."), "p_e = \\frac{1}{1 + e^{-r_e}}", "activation")
                        .motion(Motion::Curve(|x| 1.0 / (1.0 + (-x).exp()), "σ".into()))
                        .input(r_vals())
                        .output(h("p", tr("weight of each expert"), probs).names(names.clone()))
                        .focus(chosen.first().copied().unwrap_or(0))
                        .calc(move |i, _| Some(ex::div(ex::n(1.0), ex::add(vec![ex::n(1.0), ex::exp(ex::mul(vec![ex::n(-1.0), at(format!("r_{{{i}}}"), *l.get(i)?, 0, i)]))])))),
                );
            } else {
                out.push(softmax_stage("route", &g_layer, tr("Turn scores into weights"), tr("Softmax turns the router's scores into percentages."), r_vals(), h("p", tr("weight of each expert"), probs).names(names.clone()), None, "softmax"));
            }
            // The chosen experts' answers, weighted.
            let k = chosen.len();
            let picks: Vec<String> = chosen.iter().map(|i| names[*i].clone()).collect();
            let (wts, os, sh) = (Arc::new(weights.clone()), Arc::new(outs.clone()), shared.clone().map(Arc::new));
            let (os2, tex) = (os.clone(), format!("y_i = \\sum_{{e \\in \\operatorname{{top}} {k}}} w_e\\, E_e(x)_i{}", if shared.is_some() { " + S(x)_i" } else { "" }));
            let same = weights.iter().zip(chosen).all(|(w, c)| (w - probs[*c]).abs() < 1e-6);
            out.push(
                Stage::new("experts", &g_layer, trf("Ask the best {}", &[&k]), tr("Only the chosen experts run. Their answers are added, each by its weight."), &tex, "sampling")
                    .input(h("w", if same { tr("weight of each chosen expert") } else { tr("weight of each chosen expert, rescaled among them") }, weights).names(picks.clone()))
                    .input(Vals::picked("E_e(x)_i", tr("the same number of each expert's answer"), k, move |i| os2.iter().map(|o| o.get(i).copied().unwrap_or(0.0)).collect()).names(picks).whole(vec![k, m.hidden]))
                    .output(h("y", tr("what the experts add"), y))
                    .focus(largest(y))
                    .off_by(det.err("ff"))
                    .calc(move |i, kk| {
                        let col: Vec<f32> = os.iter().map(|o| o.get(i).copied().unwrap_or(0.0)).collect();
                        let e = dot("w", "E", &wts, &col, kk);
                        Some(match (&sh, e) {
                            (Some(s), Ex::Add(mut v)) => {
                                v.push(var("S(x)", *s.get(i)?));
                                Ex::Add(v)
                            }
                            (_, e) => e,
                        })
                    }),
            );
            f_from = "experts";
        }
        Ff::Other(y) => {
            out.push(
                Stage::new("ff", &g_layer, tr("The feed-forward block"), tr("A second block looks for patterns in the token's own list and adds what it finds."), "y = f(x)", "activation")
                    .input(y_in())
                    .output(h("y", tr("what the feed-forward adds"), y))
                    .motion(Motion::Merge(Arc::new(det.y_in.clone()), Arc::new(y.clone())))
                    .focus(largest(y))
                    .note(Some(tr("The run keeps what this kind of block reads and writes, not its inner steps. Math, Step through, shows them."))),
            );
            f_from = "ff";
        }
        Ff::Nothing => {}
    }
    if f_from.is_empty() {
        // Layers without a feed-forward block end with the first addition.
    } else {
        if let (Some(n), Ff::Dense { y, .. } | Ff::Moe { y, .. }) = (&b.post_ff_norm, &det.ff) {
            if !scaled {
                out.push(norm_stage("post2", &g_layer, n, h("y", tr("what the feed-forward adds"), y).from(f_from, 0), "y", h("\\hat{y}", tr("what the feed-forward adds"), &det.ff_add)));
                f_from = "post2";
            }
        }
        let mut add_y = h("y", if scaled { trf("what the feed-forward adds, times {}", &[&m.residual_scale]) } else { tr("what the feed-forward adds") }, &det.ff_add);
        if !scaled {
            add_y = add_y.from(f_from, 0);
        }
        let first = if b.parallel {
            // Both writes join at once.
            let both: Vec<f32> = det.h_in.iter().zip(&det.attn).map(|(a, b)| a + b).collect();
            out.push(add_stage("add1", &g_layer, tr("Add attention to the list"), tr("In this model attention and feed-forward read the same list; first attention's part is added."), h("h", stream.clone(), &det.h_in).from(&before, 0), add_a, h("h'", tr("the list after attention"), &both), "vectors"));
            both
        } else {
            det.h_mid.clone()
        };
        out.push(add_stage("add2", &g_layer, tr("Add this too"), trf("The list leaves layer {} with both additions in it.", &[&li]), h("h'", tr("the list after attention"), &first).from("add1", 0), add_y, h("h^{(\\ell+1)}", tr("the list after this layer"), &det.out), "vectors"));
    }

    // 12. The layers after it.
    let last_id = out.last().map(|s| s.id.clone()).unwrap_or_default();
    let layers = m.blocks.len();
    let mut from = last_id;
    if let Some(s) = gather("after", li + 1, layers, trf("Layers {} to {} do the same", &[&(li + 1), &(layers - 1)]), tr("The same steps repeat in every later layer, each with its own weights. Pick another layer above to see its numbers."), &tr("The other layers"), "h^{(\\ell+1)}", &from, "h^{(L)}") {
        out.push(s);
        from = "after".into();
    }

    // 13. The end: scores for every token of the vocabulary.
    let h_last = &f.trace.states[layers];
    let x_last = m.final_norm(h_last);
    if let Some(n) = &m.final_norm {
        out.push(norm_stage("normf", &g_end, n, h("h^{(L)}", tr("the finished list"), h_last).from(&from, 0), "h", h("x", x_label.clone(), &x_last)));
        from = "normf".into();
    }
    let word = |i: u32| crate::util::visible(&e.tokenizer.decode(&[i], false));
    let s = now.sampling;
    let logits = &f.logits;
    let k_top = if s.top_k == 0 { 40 } else { s.top_k }.min(logits.len()).max(1);
    let mut order: Vec<usize> = (0..logits.len()).filter(|&i| logits[i].is_finite()).collect();
    let show = k_top.max(12).min(order.len());
    if show == 0 {
        return out;
    }
    order.select_nth_unstable_by(show - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(show);
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let names: Vec<String> = order.iter().map(|&i| word(i as u32)).collect();
    let best: Vec<f32> = order.iter().map(|&i| logits[i]).collect();
    let (order, wh) = (Arc::new(order), |m: &Model| if m.head.is_some() { "W^{out}" } else { "E" });
    let chosen = now.next.and_then(|(id, _)| order.iter().position(|&i| i == id as usize));
    let whead: Get = |m, _, _| Some(m.head.as_ref().unwrap_or(&m.embed));
    let (rd, od) = (weight(e, 0, 0, whead, 0), order.clone());
    let row = move |i: usize| od.get(i).map(|&t| rd(t)).unwrap_or_default();
    let (row2, xl, od, ls, cap) = (row.clone(), Arc::new(x_last.clone()), order.clone(), m.logit_scale, m.final_softcap.filter(|c| c.is_finite() && *c > 0.0));
    let hb = whead(m, 0, 0).and_then(|l| l.bias.clone()).map(Arc::new);
    let tw = wh(m);
    out.push(
        Stage::new("logits", &g_end, tr("Score every possible next token"), trf("Compare the finished list with the pattern of each of the {} tokens. The better the match, the higher its score.", &[&m.vocab]), &format!("z_t = {}\\sum_j {tw}_{{t,j}}\\, x_j", if ls != 1.0 { "c\\, " } else { "" }), "dot-product")
            .input(Vals::picked(&format!("{tw}_t"), tr("one token's pattern"), m.hidden, row).whole(vec![m.vocab, m.hidden]))
            .input(h("x", x_label.clone(), &x_last).from(&from, 0))
            .output(Vals::new("z", tr("the highest scores (logits)"), best.clone()).names(names.clone()).whole(vec![m.vocab]))
            .focus(chosen.unwrap_or(0))
            .calc(move |i, k| {
                let r = row2(i);
                let mut e = with_bias(dot(&sub_tex(tw, *od.get(i)?), "x", &r, &xl, k), hb.as_ref().and_then(|b| b.get(od[i]).copied()));
                if ls != 1.0 {
                    e = ex::mul(vec![var("c", ls), e]);
                }
                if let Some(c) = cap {
                    e = ex::mul(vec![var("c", c), ex::fun("\\tanh", |x| x[0].tanh(), vec![ex::div(e, var("c", c))])]);
                }
                Some(e)
            }),
    );
    let z_vals = |n: usize| Vals::new("z", tr("the highest scores (logits)"), best[..n].to_vec()).names(names[..n].to_vec()).from("logits", 0);
    let given = now.next.is_some_and(|(_, wrote)| !wrote);
    if s.temperature <= 0.0 || s.top_k == 1 {
        // Greedy: the largest score wins.
        let b0 = Arc::new(best.clone());
        out.push(
            Stage::new("pick", &g_end, tr("Take the best one"), if given { tr("At temperature 0 the token with the highest score is taken. Here the next token was given by the prompt, so the model's choice is not used.") } else { tr("At temperature 0 there is no chance in it: the token with the highest score is taken.") }, "t^* = \\arg\\max_t z_t", "sampling")
                .motion(Motion::Bars { before: b0.clone(), after: b0.clone(), names: names.clone(), hot: Some(0) })
                .input(z_vals(best.len()))
                .output(Vals::new("z_{t^*}", trf("the score of “{}”", &[&names[0]]), vec![best[0]]))
                .calc(move |_, k| Some(ex::max(b0.iter().take(k.max(2)).enumerate().map(|(j, v)| at(format!("z_{{{j}}}"), *v, 0, j)).collect()))),
        );
        return out;
    }
    // Temperature.
    let temp = s.temperature;
    let warm: Vec<f32> = best[..k_top].iter().map(|z| z / temp).collect();
    let nk = names[..k_top].to_vec();
    let b0 = Arc::new(best[..k_top].to_vec());
    out.push(
        Stage::new("temp", &g_end, tr("Set how daring it is"), trf("Divide the best {} scores by the temperature. Below 1 the differences grow and the model plays safe; above 1 they shrink and it dares more.", &[&k_top]), "s_t = \\frac{z_t}{T}", "softmax")
            .motion(Motion::Bars { before: b0.clone(), after: Arc::new(warm.clone()), names: nk.clone(), hot: None })
            .input(z_vals(k_top))
            .input(Vals::one("T", tr("temperature"), temp))
            .output(Vals::new("s", tr("scores after temperature"), warm.clone()).names(nk.clone()))
            .calc(move |i, _| Some(ex::div(at(format!("z_{{{i}}}"), *b0.get(i)?, 0, i), at("T", temp, 1, 0)))),
    );
    let p = super::build::softmax(&warm);
    out.push(softmax_stage("odds", &g_end, tr("Turn scores into odds"), tr("Softmax makes the scores into chances that add up to 100%."), Vals::new("s", tr("scores after temperature"), warm).names(nk.clone()).from("temp", 0), Vals::new("p", tr("chance of each token"), p.clone()).names(nk.clone()), None, "softmax"));
    // min-p and top-p, as the sampler applies them.
    let floor = p[0] * s.min_p;
    let mut keep = p.iter().take_while(|&&v| v >= floor).count().max(1);
    let mut acc = 0.0;
    for (i, v) in p.iter().enumerate().take(keep) {
        acc += v;
        if acc >= s.top_p {
            keep = i + 1;
            break;
        }
    }
    let total: f32 = p[..keep].iter().sum();
    let kept: Vec<f32> = p.iter().enumerate().map(|(i, v)| if i < keep { v / total } else { 0.0 }).collect();
    let pa = Arc::new(p.clone());
    out.push(
        Stage::new("cut", &g_end, tr("Drop the long shots"), trf("Tokens far less likely than the best (min-p {}) and the tail after {}% (top-p) are dropped. {} stay, and share 100% again.", &[&s.min_p, &(s.top_p * 100.0), &keep]), "p'_t = \\frac{p_t}{\\sum_{k \\in \\text{kept}} p_k}", "conditional-bayes")
            .motion(Motion::Bars { before: pa.clone(), after: Arc::new(kept.clone()), names: nk.clone(), hot: None })
            .input(Vals::new("p", tr("chance of each token"), p.clone()).names(nk.clone()).from("odds", 0))
            .output(Vals::new("p'", tr("chance among the kept ones"), kept.clone()).names(nk.clone()))
            .calc(move |i, k| {
                if i >= keep {
                    return Some(ex::n(0.0));
                }
                let sum = ex::sum_top((0..keep).map(|j| (j, pa[j] as f64)).collect(), k.min(4), |j| at(format!("p_{{{j}}}"), pa[j], 0, j));
                Some(ex::div(at(format!("p_{{{i}}}"), pa[i], 0, i), sum))
            }),
    );
    // The draw, with the generator's own number.
    let kept: Vec<f32> = kept[..keep].to_vec();
    let mut rng = Rng::new(s.seed);
    let r = (0..=now.drawn).map(|_| rng.next_f32()).last().unwrap_or(0.0);
    let mut left = r * total;
    let mut hit = keep - 1;
    for (i, v) in p.iter().enumerate().take(keep) {
        left -= v;
        if left <= 0.0 {
            hit = i;
            break;
        }
    }
    let draw = Stage::new("draw", &g_end, tr("Draw the next token"), tr("Lay the chances end to end on a line from 0 to 1 and let a random number point at one. Likely tokens are long pieces, so they are hit more often."), "t^* = \\min \\{ t : \\sum_{k \\le t} p'_k \\ge r \\}", "sampling")
        .input(Vals::new("p'", tr("chance among the kept ones"), kept.clone()).names(nk[..keep].to_vec()).from("cut", 0));
    let wrote = now.next.filter(|n| n.1);
    out.push(match wrote {
        Some((id, _)) if order.get(hit) == Some(&(id as usize)) => {
            let ka = Arc::new(kept.clone());
            let up_to: f32 = kept[..=hit].iter().sum();
            draw.input(Vals::one("r", tr("the random number drawn"), r))
                .motion(Motion::Draw { p: Arc::new(kept), at: r, names: nk[..keep].to_vec(), chosen: hit })
                .output(Vals::new("\\sum p'", trf("the line reaches past r at “{}”: this is the next token", &[&names[hit]]), vec![up_to]))
                .calc(move |_, k| Some(ex::sum_top((0..=hit).map(|j| (j, ka[j] as f64)).collect(), k, |j| at(format!("p'_{{{j}}}"), ka[j], 0, j))))
        }
        Some((id, _)) => draw.output(Vals::new("p'", trf("“{}” was drawn", &[&word(id)]), vec![chosen.and_then(|c| kept.get(c).copied()).unwrap_or(0.0)])).motion(Motion::Bars { before: Arc::new(kept.clone()), after: Arc::new(kept), names: nk[..keep].to_vec(), hot: chosen }).note(Some(tr("The random number of this draw is not known, so only the chances are shown."))),
        None => draw
            .output(Vals::new("p'_{0}", trf("“{}” is the likeliest", &[&names[0]]), vec![kept[0]]))
            .motion(Motion::Bars { before: Arc::new(kept.clone()), after: Arc::new(kept), names: nk[..keep].to_vec(), hot: Some(0) })
            .note(Some(if given { tr("No draw happened here: the next token was given by the prompt. These are the chances the model gave.") } else { tr("Nothing has been drawn yet for this position.") })),
    });
    out
}

