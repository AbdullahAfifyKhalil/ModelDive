//! More families: recommenders, picture and text towers, forecasters, picture and sound
//! generators. See `families`.

use std::sync::Arc;

use modeldive_engine::rec::{self, Body, Query, Rec};
use modeldive_engine::rec_data::RecData;

use super::build::{dot, softmax};
use super::ex::{self, at, var};
use super::families::{curve, meet, settle, stack, Fc};
use super::{lm, Motion, Stage, Vals};
use crate::lang::{tr, trf};

const RELU: (&str, super::families::Fns) = ("\\operatorname{ReLU}", (|x| x.max(0.0), |x| x[0].max(0.0)));

fn fcs(m: &rec::Mlp) -> Vec<Fc<'_>> {
    let n = m.layers.len();
    m.layers.iter().enumerate().map(|(k, l)| Fc { w: &l.w, b: &l.b, curve: (k + 1 < n || m.relu_last).then_some(RELU) }).collect()
}

/// x / |x|.
fn unit(out: &mut Vec<Stage>, id: &str, g: &str, x: Vals) -> Vals {
    let n = x.data.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    let y: Vec<f32> = x.data.iter().map(|v| v / n).collect();
    let (d, t) = (x.data.clone(), x.tex.clone());
    out.push(
        Stage::new(id, g, tr("Keep the direction, drop the length"), tr("Divide by the length of the vector. After this only the direction matters, and it can be compared fairly."), &format!("n_i = \\frac{{{t}_i}}{{\\sqrt{{\\sum_j {t}_j^2}}}}"), "dot-product")
            .motion(Motion::Merge(x.data.clone(), Arc::new(y.clone())))
            .input(x)
            .output(Vals::new("n", tr("the same direction, length 1"), y.clone()))
            .calc(move |i, k| Some(ex::div(at(format!("{t}_{{{i}}}"), *d.get(i)?, 0, i), ex::sqrt(dot(&t, &t, &d, &d, k))))),
    );
    Vals::new("n", tr("the same direction, length 1"), y).from(id, 0)
}

fn sum(id: &str, g: &str, title: String, plain: String, formula: &str, parts: Vec<(Vals, f64)>, y: Vals) -> Stage {
    let mut s = Stage::new(id, g, title, plain, formula, "vectors").motion(Motion::Terms);
    let terms: Vec<(String, f64)> = parts.iter().map(|(v, x)| (v.tex.clone(), *x)).collect();
    for (v, _) in parts {
        s = s.input(v);
    }
    s.output(y).calc(move |_, _| Some(ex::add(terms.iter().enumerate().map(|(k, (t, v))| at(t.clone(), *v, k, 0)).collect())))
}

/// Why one item gets its score: from the person (or the history) to the number.
pub fn recommend(m: &Rec, q: &Query, item: usize, data: Option<&RecData>, title: &str) -> Vec<Stage> {
    let mut out = Vec::new();
    let g_end = tr("The score");
    let you = || tr("what the model learned about this person");
    let it_ = || trf("what the model learned about {}", &[&title]);
    let one = |tex: &str, label: String, v: f32| (Vals::one(tex, label, v), v as f64);
    match (&m.body, q.user) {
        (Body::Mf { user, item: it, ub, ib, g }, Some(u)) if u < user.rows => {
            let (a, b) = (user.row(u).to_vec(), it.row(item).to_vec());
            let (bu, bi) = (ub.get(u).copied().unwrap_or(0.0), ib.get(item).copied().unwrap_or(0.0));
            let s: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            out.push(meet("taste", &tr("Taste meets item"), tr("Compare taste and item"), tr("Each hidden trait of the person is multiplied by the same trait of the item. Traits that agree push the score up."), Vals::new("u", you(), a), Vals::new("v", it_(), b), vec![], Vals::one("s", tr("how well they match"), s), "dot-product"));
            out.push(sum("score", &g_end, tr("Add the habits"), tr("Some people rate high, some items are liked by all. These fixed numbers are added at the end."), "r = s + b_u + b_v + \\mu", vec![(Vals::one("s", tr("how well they match"), s).from("taste", 0), s as f64), one("b_u", tr("this person's habit"), bu), one("b_v", tr("this item's popularity"), bi), one("\\mu", tr("the usual rating"), *g)], Vals::one("r", tr("the score"), s + bu + bi + g)));
        }
        (Body::TwoTower { user, item: it, genre, ut, it: im, temp }, Some(u)) if u < user.rows => {
            let a = stack(&mut out, "u", &|k| trf("Person tower · layer {}", &[&(k + 1)]), &fcs(ut), Vals::new("x", you(), user.row(u).to_vec()));
            let a = unit(&mut out, "un", &tr("Person tower"), a);
            let mut x = it.row(item).to_vec();
            if let (Some(g), Some(d)) = (genre, data) {
                x.extend(g.bag(&d.field("genre", 0, item).unwrap_or_default(), true));
            }
            let b = stack(&mut out, "v", &|k| trf("Item tower · layer {}", &[&(k + 1)]), &fcs(im), Vals::new("x", it_(), x));
            let b = unit(&mut out, "vn", &tr("Item tower"), b);
            let s: f32 = a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).sum();
            let (mut a, mut b) = (a, b);
            a.tex = "u".into();
            b.tex = "v".into();
            out.push(meet("cos", &g_end, tr("Do they point the same way?"), tr("The two towers end in the same space. Multiply pairwise and add up: 1 means the same direction, 0 means nothing in common."), a, b, vec![], Vals::one("c", tr("the similarity"), s), "dot-product"));
            let t = *temp;
            out.push(Stage::new("score", &g_end, tr("Sharpen the difference"), tr("Dividing by a small number, the temperature, spreads the scores apart."), "r = \\frac{c}{T}", "softmax").input(Vals::one("c", tr("the similarity"), s).from("cos", 0)).input(Vals::one("T", tr("temperature"), t)).motion(Motion::Terms).output(Vals::one("r", tr("the score"), s / t)).calc(move |_, _| Some(ex::div(at("c", s, 0, 0), at("T", t, 1, 0)))));
        }
        (Body::NeuMf { gu, gi, mu, mi, mlp, predict }, Some(u)) if u < gu.rows => {
            let (a, b) = (gu.row(u).to_vec(), gi.row(item).to_vec());
            let p: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            let (a2, b2) = (a.clone(), b.clone());
            out.push(
                Stage::new("pair", &tr("The simple path"), tr("Compare taste and item"), tr("Each hidden trait of the person is multiplied by the same trait of the item."), "g_i = u_i\\, v_i", "dot-product")
                    .motion(Motion::Merge(Arc::new(a.clone()), Arc::new(b.clone())))
                    .input(Vals::new("u", you(), a))
                    .input(Vals::new("v", it_(), b))
                    .output(Vals::new("g", tr("trait by trait"), p.clone()))
                    .calc(move |i, _| Some(ex::mul(vec![at("u", *a2.get(i)?, 0, i), at("v", *b2.get(i)?, 1, i)]))),
            );
            let mut x = mu.row(u).to_vec();
            x.extend_from_slice(mi.row(item));
            let h = stack(&mut out, "m", &|k| trf("The deep path · layer {}", &[&(k + 1)]), &fcs(mlp), Vals::new("x", tr("person and item side by side"), x));
            let mut both = p.clone();
            both.extend(h.data.iter());
            let v = Vals::new("c", tr("both paths side by side"), both);
            stack(&mut out, "score", &|_| tr("The score"), &[Fc { w: &predict.w, b: &predict.b, curve: None }], v);
        }
        (Body::WideDeep { emb, wide: first, bias, mlp } | Body::DeepFm { emb, lin: first, bias, mlp }, Some(u)) => {
            let Ok(vals) = m.field_values(data, u, item) else { return out };
            let names: Vec<String> = m.fields.iter().map(|f| f.name.clone()).collect();
            let w = m.sum_first_order(first, &vals);
            let lin: f32 = w.iter().sum::<f32>() + bias;
            let (w2, b0) = (w.clone(), *bias);
            out.push(
                Stage::new("wide", &tr("The simple path"), tr("One number per fact"), tr("Every fact, such as the person, the item or the genre, has a learned number. They are added up."), "l = \\sum_f w_f + b", "vectors")
                    .motion(Motion::Terms)
                    .input(Vals::new("w", tr("one number per fact"), w).names(names))
                    .output(Vals::one("l", tr("the simple part"), lin))
                    .calc(move |_, _| {
                        let mut t: Vec<ex::Ex> = w2.iter().enumerate().map(|(i, v)| at(format!("w_{{{i}}}"), *v, 0, i)).collect();
                        t.push(var("b", b0));
                        Some(ex::add(t))
                    }),
            );
            let mut parts = vec![(Vals::one("l", tr("the simple part"), lin).from("wide", 0), lin as f64)];
            let v = m.field_embs(emb, &vals);
            if matches!(m.body, Body::DeepFm { .. }) {
                let pairs = rec::fm_pairs(&v);
                let fm: f32 = pairs.iter().map(|p| p.2).sum();
                let ps: Vec<f32> = pairs.iter().map(|p| p.2).collect();
                let names = pairs.iter().map(|p| format!("{} × {}", m.fields[p.0].name, m.fields[p.1].name)).collect();
                let p2 = ps.clone();
                out.push(
                    Stage::new("pairs", &tr("The pairs"), tr("Which facts go well together"), tr("Every pair of facts is compared by a dot product of their vectors. The pairs are added up."), "f = \\sum_{a<b} v_a \\cdot v_b", "dot-product")
                        .motion(Motion::Terms)
                        .input(Vals::new("p", tr("one match per pair of facts"), ps).names(names))
                        .output(Vals::one("f", tr("the pairs together"), fm))
                        .calc(move |_, _| Some(ex::add(p2.iter().enumerate().map(|(i, v)| at(format!("p_{{{i}}}"), *v, 0, i)).collect()))),
                );
                parts.push((Vals::one("f", tr("the pairs together"), fm).from("pairs", 0), fm as f64));
            }
            let d = stack(&mut out, "d", &|k| trf("The deep path · layer {}", &[&(k + 1)]), &fcs(mlp), Vals::new("x", tr("the vectors of all facts, side by side"), v.concat()));
            let deep = d.data[0];
            let mut dv = Vals::one("d", tr("the deep part"), deep);
            dv.from = d.from;
            parts.push((dv, deep as f64));
            let total = parts.iter().map(|p| p.1).sum::<f64>() as f32;
            let f = if parts.len() == 3 { "r = l + f + d" } else { "r = l + d" };
            out.push(sum("score", &g_end, tr("Add the paths"), tr("Each path had its say. The score is their sum."), f, parts, Vals::one("r", tr("the score"), total)));
        }
        (Body::Dcn { emb, cross, mlp, out: last }, Some(u)) => {
            let Ok(vals) = m.field_values(data, u, item) else { return out };
            let x0 = m.field_embs(emb, &vals).concat();
            let mut x = Vals::new("x", tr("the vectors of all facts, side by side"), x0.clone());
            for (k, c) in cross.iter().enumerate() {
                let g = trf("Cross layer {}", &[&(k + 1)]);
                let w = c.forward(&x.data);
                let y: Vec<f32> = x0.iter().zip(&w).zip(x.data.iter()).map(|((a, b), c)| a * b + c).collect();
                let me = format!("c{k}");
                out.push(super::families::dense(&format!("{me}.w"), &g, &c.w, Some(&c.b), x.clone(), w.clone()));
                let (a, b, p) = (x0.clone(), w.clone(), x.data.clone());
                x.tex = "x".into();
                out.push(
                    Stage::new(&me, &g, tr("Cross the facts with each other"), tr("The first values are multiplied by what was just worked out. This makes combinations, such as this person and this genre."), "y_i = x^0_i\\, u_i + x_i", "dot-product")
                        .motion(Motion::Merge(Arc::new(x0.clone()), Arc::new(w.clone())))
                        .input(Vals::new("x^0", tr("the first values"), x0.clone()))
                        .input(Vals::new("u", tr("one sum per output"), w).from(&format!("{me}.w"), 0))
                        .input(x)
                        .output(Vals::new("y", tr("the crossed values"), y.clone()))
                        .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![at("x^0", *a.get(i)?, 0, i), at("u", b[i], 1, i)]), at("x", p[i], 2, i)]))),
                );
                x = Vals::new("x", tr("the crossed values"), y).from(&me, 0);
            }
            let h = stack(&mut out, "d", &|k| trf("The deep path · layer {}", &[&(k + 1)]), &fcs(mlp), x);
            stack(&mut out, "score", &|_| tr("The score"), &[Fc { w: &last.w, b: &last.b, curve: None }], h);
        }
        (Body::SasRec { item: it, .. } | Body::Bert4Rec { item: it, .. }, _) => {
            let mut attn = Vec::new();
            let Ok((h, used)) = m.seq_last(&q.history, Some(&mut attn)) else { return out };
            let l = m.max_len.max(1);
            if let Some(p) = attn.last().filter(|p| p.len() >= l * l) {
                let heads = p.len() / (l * l);
                let row: Vec<f32> = (0..l).map(|j| (0..heads).map(|h| p[h * l * l + (l - 1) * l + j]).sum::<f32>() / heads as f32).collect();
                let shown = row[l - used.min(l)..].to_vec();
                out.push(Stage::new("look", &tr("Reading the history"), tr("Look back at what was watched"), tr("The model looks back over the history and gives every earlier item a share of its attention. These are the shares of its last layer."), "\\alpha = \\operatorname{softmax}(q \\cdot k)", "attention").motion(Motion::Bars { before: Arc::new(shown.clone()), after: Arc::new(shown.clone()), names: Vec::new(), hot: None }).output(Vals::new("\\alpha", tr("the attention on each past item"), shown)));
            }
            let b = it.row(item).to_vec();
            let extra = match &m.body {
                Body::Bert4Rec { out_bias, .. } => vec![("b", out_bias.get(item).copied().unwrap_or(0.0))],
                _ => vec![],
            };
            let s = h.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>() + extra.iter().map(|e| e.1).sum::<f32>();
            out.push(meet("score", &g_end, tr("Compare the history with the item"), tr("The history became one vector. Multiply it pairwise by the item's vector and add up."), Vals::new("h", tr("the history as one vector"), h), Vals::new("v", it_(), b), extra, Vals::one("r", tr("the score"), s), "dot-product"));
        }
        _ => {}
    }
    settle(out)
}

/// A picture and some texts, compared by their towers.
pub fn towers(image: &[f32], texts: &[(String, Vec<f32>)], scale: f32, bias: f32, siglip: bool, pick: usize) -> Vec<Stage> {
    let mut out = Vec::new();
    let Some((name, t)) = texts.get(pick) else { return out };
    let g = tr("Comparing");
    let a = unit(&mut out, "img", &tr("The picture"), Vals::new("x", tr("the picture as a vector"), image.to_vec()));
    let b = unit(&mut out, "txt", &tr("The text"), Vals::new("t", trf("\"{}\" as a vector", &[&name]), t.clone()));
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let cos: Vec<f32> = texts.iter().map(|(_, t)| t.iter().zip(image).map(|(a, b)| a * b).sum::<f32>() / (norm(t) * norm(image))).collect();
    let (mut a, mut b) = (a, b);
    a.tex = "a".into();
    b.tex = "b".into();
    out.push(meet("cos", &g, tr("Do they point the same way?"), tr("The picture and the text end in the same space. Multiply pairwise and add up: the more they agree, the larger the number."), a, b, vec![], Vals::one("c", trf("the similarity with \"{}\"", &[&name]), cos[pick]), "dot-product"));
    let names: Vec<String> = texts.iter().map(|t| t.0.clone()).collect();
    let s: Vec<f32> = cos.iter().map(|c| c * scale + bias).collect();
    let c2 = cos.clone();
    out.push(
        Stage::new("scale", &g, tr("Spread the scores apart"), tr("Similarities are close to each other. A learned factor stretches the differences."), if bias != 0.0 { "s_i = e^{\\tau} c_i + b" } else { "s_i = e^{\\tau} c_i" }, "softmax")
            .motion(Motion::Merge(Arc::new(cos.clone()), Arc::new(s.clone())))
            .input(Vals::new("c", tr("the similarity with every text"), cos).names(names.clone()).linked("cos", |_, _| 0))
            .output(Vals::new("s", tr("the scores"), s.clone()).names(names.clone()))
            .focus(pick)
            .calc(move |i, _| {
                let p = ex::mul(vec![var("e^{\\tau}", scale), at("c", *c2.get(i)?, 0, i)]);
                Some(if bias != 0.0 { ex::add(vec![p, var("b", bias)]) } else { p })
            }),
    );
    let z = Vals::new("s", tr("the scores"), s.clone()).names(names.clone()).from("scale", 0);
    if siglip {
        let p: Vec<f32> = s.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        out.push(curve("p", &g, ("\\sigma", (|x| 1.0 / (1.0 + (-x).exp()), |x| 1.0 / (1.0 + (-x[0]).exp()))), z, p).focus(pick));
    } else if texts.len() > 1 {
        let p = softmax(&s);
        out.push(lm::softmax_stage("p", &g, tr("Turn scores into percentages"), tr("Softmax makes every score positive and makes them add up to 100%. The largest score gets the largest share."), z, Vals::new("p", tr("how well each text fits the picture"), p).names(names), None, "softmax").focus(pick));
    }
    settle(out)
}
