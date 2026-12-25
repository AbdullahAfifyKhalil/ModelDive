//! Generators and forecasters: GANs, flows, diffusion steps, Chronos and its relatives.

use std::sync::Arc;

use modeldive_engine::gan::{Act, Layer};
use modeldive_engine::gen::{Gen, Model};
use modeldive_engine::gen_nn::{Chw, Conv};
use modeldive_engine::ts::{DistKind, Forecast};

use super::build::{dot, largest, with_bias};
use super::ex::{self, at, var};
use super::families::{curve, settle, Fns};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

/// The input places and weights one output of a convolution reads: (input index, weight index).
fn reads(c: &Conv, x: (usize, usize, usize), y: (usize, usize, usize), i: usize) -> Vec<(usize, usize)> {
    let (_, h, w) = x;
    let (oc, oy, ox) = (i / (y.1 * y.2), i / y.2 % y.1, i % y.2);
    let k = c.k;
    let mut v = Vec::new();
    for ci in 0..c.cin {
        for ky in 0..k {
            for kx in 0..k {
                if c.transposed {
                    // The input place whose stamp covers this output at (ky, kx).
                    let (a, b) = ((oy + c.pad) as isize - ky as isize, (ox + c.pad) as isize - kx as isize);
                    let s = c.stride as isize;
                    if a < 0 || b < 0 || a % s != 0 || b % s != 0 || a / s >= h as isize || b / s >= w as isize {
                        continue;
                    }
                    v.push(((ci * h + (a / s) as usize) * w + (b / s) as usize, ((ci * c.cout + oc) * k + ky) * k + kx));
                } else {
                    let (a, b) = ((oy * c.stride + ky) as isize - c.pad as isize, (ox * c.stride + kx) as isize - c.pad as isize);
                    if a < 0 || b < 0 || a >= h as isize || b >= w as isize {
                        continue;
                    }
                    v.push(((ci * h + a as usize) * w + b as usize, ((oc * c.cin + ci) * k + ky) * k + kx));
                }
            }
        }
    }
    v
}

fn dims(m: &Chw) -> Vec<usize> {
    vec![m.c, m.h, m.w]
}

fn heat(m: &Chw, i: usize) -> Motion {
    let hw = m.h * m.w;
    let ch = i / hw.max(1);
    Motion::Heat { rows: m.h, cols: m.w, data: Arc::new(m.plane(ch).to_vec()), boxed: Some((i % hw / m.w, i % m.w, 1, 1)) }
}

fn conv(id: &str, g: &str, c: &Conv, x: &Chw, y: &Chw, from: Option<&str>) -> Stage {
    let (sx, sy) = ((x.c, x.h, x.w), (y.c, y.h, y.w));
    let c = Arc::new(c.clone());
    let (c1, c2, c3) = (c.clone(), c.clone(), c.clone());
    let data: Arc<Vec<f32>> = Arc::new(x.data.clone());
    let (d2, d3) = (data.clone(), data);
    let focus = largest(&y.data);
    let n = reads(&c, sx, sy, focus).len();
    let (title, plain, formula) = if c.transposed {
        (tr("Paint a larger map"), tr("Every input value stamps the filter's pattern onto a larger map; where stamps overlap, they add up."), "y_{c,p} = \\sum_{c',q} W_{c',c,\\,p - s q}\\, x_{c',q} + b_c")
    } else {
        (tr("Slide a small filter"), tr("A small grid of weights moves over the input. At each place it multiplies number by number and adds up: a high result means the pattern is there."), "y_{c,p} = \\sum_{c',k} W_{c,c',k}\\, x_{c',\\,s p + k} + b_c")
    };
    let mut xs = Vals::picked("x", tr("the part of the input under the filter"), n, move |i| reads(&c2, sx, sy, i).iter().map(|p| d2[p.0]).collect()).whole(dims(x));
    if let Some(f) = from {
        let c4 = c.clone();
        xs = xs.linked(f, move |i, j| reads(&c4, sx, sy, i).get(j).map_or(0, |p| p.0));
    }
    let planes = y.h * y.w;
    Stage::new(id, g, title, plain, formula, "convolution")
        .motion(heat(y, focus))
        .input(Vals::picked("W", tr("the filter of this result"), n, move |i| reads(&c1, sx, sy, i).iter().map(|p| c1.w[p.1]).collect()).whole(vec![c.w.len() / (c.k * c.k).max(1), c.k, c.k]))
        .input(xs)
        .output(Vals::new("y", trf("{} maps of {} × {}", &[&y.c, &y.h, &y.w]), y.data.clone()).whole(dims(y)))
        .focus(focus)
        .calc(move |i, k| {
            let v = reads(&c3, sx, sy, i);
            let a: Vec<f32> = v.iter().map(|p| c3.w[p.1]).collect();
            let b: Vec<f32> = v.iter().map(|p| d3[p.0]).collect();
            Some(with_bias(dot("W", "x", &a, &b, k), c3.b.as_ref().map(|b| b[i / planes])))
        })
}

/// A generator, from its latent to the picture (or a discriminator's way to its verdict).
pub fn generator(g: &Gen, z: &[f32], psi: f32) -> Vec<Stage> {
    let mut out = Vec::new();
    match &g.model {
        Model::Dcgan(d) if d.generator => {
            let (_, st) = d.generate(z, true);
            let mut x = Chw::new(z.len(), 1, 1, z.to_vec());
            let mut last: Option<String> = None;
            let blocks = d.layers.iter().filter(|(_, l)| matches!(l, Layer::Conv(_))).count();
            let mut b = 0;
            for (k, ((_, l), s)) in d.layers.iter().zip(&st).enumerate() {
                let y = &s.map;
                let id = format!("l{k}");
                if matches!(l, Layer::Conv(_)) {
                    b += 1;
                }
                let group = trf("Block {} of {}", &[&b.max(1), &blocks]);
                match l {
                    Layer::Conv(c) => {
                        let mut s = conv(&id, &group, c, &x, y, last.as_deref());
                        if k == 0 {
                            s.plain = tr("The picture starts as a few random numbers, the latent. Each one stamps a pattern onto a small map; the stamps add up.");
                        }
                        out.push(s);
                    }
                    Layer::Norm { a, b } => {
                        let (a2, b2, d2, hw) = (a.clone(), b.clone(), x.data.clone(), x.h * x.w);
                        let f = largest(&y.data);
                        let mut i = Vals::new("x", tr("from the layer before"), x.data.clone()).whole(dims(&x));
                        if let Some(l) = &last {
                            i = i.from(l, 0);
                        }
                        out.push(
                            Stage::new(&id, &group, tr("Bring the numbers to one scale"), tr("Each map is stretched and shifted by two numbers learned in training, so the next layer sees values of a familiar size."), "y_{c,p} = a_c\\, x_{c,p} + b_c", "normalisation")
                                .motion(heat(y, f))
                                .input(i)
                                .input(Vals::new("a", tr("one stretch per map"), a.clone()))
                                .input(Vals::new("b", tr("one shift per map"), b.clone()))
                                .output(Vals::new("y", tr("the same maps, on one scale"), y.data.clone()).whole(dims(y)))
                                .focus(f)
                                .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![at("a", *a2.get(i / hw)?, 1, i / hw), at("x", *d2.get(i)?, 0, i)]), at("b", *b2.get(i / hw)?, 2, i / hw)]))),
                        );
                    }
                    Layer::Act(a) => {
                        let f: (&'static str, Fns) = match a {
                            Act::Relu => ("\\operatorname{ReLU}", (|x| x.max(0.0), |x| x[0].max(0.0))),
                            Act::Tanh => ("\\tanh", (|x| x.tanh(), |x| x[0].tanh())),
                            Act::Sigmoid => ("\\sigma", (|x| 1.0 / (1.0 + (-x).exp()), |x| 1.0 / (1.0 + (-x[0]).exp()))),
                            Act::Leaky(_) => ("\\operatorname{LeakyReLU}", (|x| if x > 0.0 { x } else { 0.2 * x }, |x| if x[0] > 0.0 { x[0] } else { 0.2 * x[0] })),
                        };
                        let mut i = Vals::new("x", tr("from the layer before"), x.data.clone()).whole(dims(&x));
                        if let Some(l) = &last {
                            i = i.from(l, 0);
                        }
                        out.push(curve(&id, &group, f, i, y.data.clone()));
                    }
                }
                last = Some(id);
                x = y.clone();
            }
            if let Some(s) = out.last_mut() {
                s.output.label = tr("the picture's pixels, from −1 (dark) to 1 (light)");
            }
        }
        Model::StyleGan2(m) => {
            let gr = tr("Mapping network");
            let ms = (z.iter().map(|v| v * v).sum::<f32>() / z.len().max(1) as f32 + 1e-8).sqrt();
            let n: Vec<f32> = z.iter().map(|v| v / ms).collect();
            let (z2, len) = (z.to_vec(), z.len());
            out.push(
                Stage::new("norm", &gr, tr("Start from random numbers"), tr("The picture starts as random numbers. They are divided by their usual size, so every start is equally strong."), "n_i = \\frac{z_i}{\\sqrt{\\frac{1}{N}\\sum_j z_j^2}}", "normalisation")
                    .motion(Motion::Merge(Arc::new(z.to_vec()), Arc::new(n.clone())))
                    .input(Vals::new("z", tr("the random start"), z.to_vec()))
                    .output(Vals::new("n", tr("the same, at one size"), n.clone()))
                    .calc(move |i, k| Some(ex::div(at("z", *z2.get(i)?, 0, i), ex::sqrt(ex::div(dot("z", "z", &z2, &z2, k), ex::n(len as f64)))))),
            );
            let w = m.map(z);
            let avg = m.w_avg.clone();
            let t = m.truncate(&w, psi);
            out.push(Stage::new("map", &gr, tr("From chance to style"), tr("A small network turns the random start into a style: numbers that steer hair, pose or light one by one."), "w = f(n)", "functions-graphs").input(Vals::new("n", tr("the same, at one size"), n).from("norm", 0)).output(Vals::new("w", tr("the style"), w.clone())));
            let (w2, a2) = (w.clone(), avg.clone());
            out.push(
                Stage::new("trunc", &gr, tr("How far from the average"), tr("The style is pulled toward the average style. Closer gives safer pictures, further gives more varied ones."), "w'_i = \\bar{w}_i + \\psi\\, (w_i - \\bar{w}_i)", "mean-variance")
                    .motion(Motion::Merge(Arc::new(avg.clone()), Arc::new(w.clone())))
                    .input(Vals::new("w", tr("the style"), w).from("map", 0))
                    .input(Vals::new("\\bar{w}", tr("the average style"), avg))
                    .output(Vals::new("w'", tr("the style that is used"), t.clone()))
                    .calc(move |i, _| Some(ex::add(vec![at("\\bar{w}", *a2.get(i)?, 1, i), ex::mul(vec![var("\\psi", psi), ex::sub(at("w", *w2.get(i)?, 0, i), at("\\bar{w}", a2[i], 1, i))])]))),
            );
            let ws = vec![t.clone(); m.n_latent()];
            let (_, trace) = m.synthesize(&ws, None, true);
            let mut before: Option<&Chw> = None;
            for (k, (s, rgb)) in trace.rgb.iter().zip(trace.rgb.iter().skip(1).map(Some).chain([None])).enumerate() {
                let _ = rgb;
                let f = largest(&s.map.data);
                let mut st = Stage::new(&format!("rgb{k}"), &tr("Painting"), trf("The picture at {} × {}", &[&s.map.w, &s.map.h]), tr("The style steers every filter of this size. The colours found here are added to the picture so far, made twice as large."), "P_k = \\operatorname{up}(P_{k-1}) + \\operatorname{rgb}(h_k, w')", "convolution")
                    .motion(heat(&s.map, f))
                    .input(Vals::new("w'", tr("the style that is used"), t.clone()).from("trunc", 0));
                if let Some(b) = before {
                    st = st.input(Vals::new("P", tr("the picture so far"), b.data.clone()).whole(dims(b)).from(&format!("rgb{}", k - 1), 0));
                }
                out.push(st.output(Vals::new("P", tr("the picture's colours"), s.map.data.clone()).whole(dims(&s.map))).focus(f));
                before = Some(&s.map);
            }
        }
        Model::RealNvp(m) => {
            let mut x = z.to_vec();
            for k in 0..m.layers() {
                let Some(c) = m.coupling(k, &x) else { break };
                coupling(&mut out, k, m.layers(), &x, &c, k.checked_sub(1).map(|k| format!("c{k}")));
                x = c.y;
            }
        }
        Model::Glow(m) => {
            let zs = g.split_glow(m, z);
            let mut st = Vec::new();
            let x = m.decode(&zs, false, 1.0, Some(&mut st));
            // The steps nearest the picture: their exact inverse is the step the model was trained on.
            let n = st.len();
            for (k, s) in st.iter().enumerate().skip(n.saturating_sub(4)) {
                let Some(d) = m.undo(k, &s.map) else { break };
                glow_step(&mut out, k, n, &s.map, d);
            }
            let _ = x;
        }
        _ => {}
    }
    settle(out)
}

/// One coupling: half the numbers pass, and decide how the other half is stretched and moved.
fn coupling(out: &mut Vec<Stage>, k: usize, n: usize, x: &[f32], c: &modeldive_engine::flow::Coupling, from: Option<String>) {
    let g = trf("Coupling {} of {}", &[&(k + 1), &n]);
    let (x2, c2) = (x.to_vec(), c.clone());
    let moved = c.mask.iter().position(|m| *m == 0.0).unwrap_or(0);
    let mut i = Vals::new("x", tr("the point so far"), x.to_vec());
    if let Some(f) = from {
        i = i.from(&f, 0);
    }
    out.push(
        Stage::new(&format!("c{k}"), &g, tr("Stretch and move one part"), tr("Some coordinates stay as they are. A small network looks at them and says how much to stretch and move the others. This can be undone exactly."), "y_i = x_i\\, e^{s_i} + t_i", "functions-graphs")
            .motion(Motion::Merge(Arc::new(x.to_vec()), Arc::new(c.y.clone())))
            .input(i)
            .input(Vals::new("s", tr("how much to stretch"), c.s.clone()))
            .input(Vals::new("t", tr("how far to move"), c.t.clone()))
            .output(Vals::new("y", tr("the point after this step"), c.y.clone()))
            .focus(moved)
            .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![at("x", *x2.get(i)?, 0, i), ex::exp(at("s", c2.s[i], 1, i))]), at("t", c2.t[i], 2, i)]))),
    );
}

/// One step of Glow, read in the direction it was trained: from picture to noise.
fn glow_step(out: &mut Vec<Stage>, k: usize, n: usize, x: &Chw, d: modeldive_engine::flow::StepParts) {
    let g = trf("Flow step {} of {}, undone", &[&(k + 1), &n]);
    let hw = x.h * x.w;
    let f = largest(&d.normed.data);
    let (x2, loc, sc) = (x.data.clone(), d.loc.clone(), d.scale.clone());
    let a = format!("g{k}.norm");
    out.push(
        Stage::new(&a, &g, tr("Bring the numbers to one scale"), tr("Every map is moved and stretched by two learned numbers."), "y_{c,p} = s_c\\, (x_{c,p} + m_c)", "normalisation")
            .motion(heat(&d.normed, f))
            .input(Vals::new("x", tr("the maps this step made"), x.data.clone()).whole(dims(x)))
            .input(Vals::new("m", tr("one shift per map"), d.loc.clone()))
            .input(Vals::new("s", tr("one stretch per map"), d.scale.clone()))
            .output(Vals::new("y", tr("the same maps, on one scale"), d.normed.data.clone()).whole(dims(x)))
            .focus(f)
            .calc(move |i, _| Some(ex::mul(vec![at("s", *sc.get(i / hw)?, 2, i / hw), ex::add(vec![at("x", *x2.get(i)?, 0, i), at("m", loc[i / hw], 1, i / hw)])]))),
    );
    let (y2, w, c) = (Arc::new(d.normed.data.clone()), Arc::new(d.w.clone()), x.c);
    let (y3, w3) = (y2.clone(), w.clone());
    let w4 = w.clone();
    let b = format!("g{k}.mix");
    let f = largest(&d.mixed.data);
    out.push(
        Stage::new(&b, &g, tr("Mix the maps"), tr("At every place the maps are mixed by one square matrix. It can be undone, so nothing is lost."), "u_{c,p} = \\sum_{c'} W_{c,c'}\\, y_{c',p}", "matrix-multiply")
            .motion(heat(&d.mixed, f))
            .input(Vals::picked("W", tr("the weights of this output"), c, move |i| w4[i / hw * c..(i / hw + 1) * c].to_vec()).whole(vec![c, c]))
            .input(Vals::picked("y", tr("all maps at this place"), c, move |i| (0..c).map(|q| y3[q * hw + i % hw]).collect()).linked(&a, move |i, j| j * hw + i % hw))
            .output(Vals::new("u", tr("the mixed maps"), d.mixed.data.clone()).whole(dims(x)))
            .focus(f)
            .calc(move |i, k| {
                let a: Vec<f32> = w3[i / hw * c..(i / hw + 1) * c].to_vec();
                let b: Vec<f32> = (0..c).map(|q| y2[q * hw + i % hw]).collect();
                Some(dot("W", "y", &a, &b, k))
            }),
    );
    let half = d.mixed.data.len() / 2;
    let f = largest(&d.s);
    let (u2, s2, t2) = (d.mixed.data.clone(), d.s.clone(), d.t.clone());
    let yb: Vec<f32> = d.out[half..].to_vec();
    out.push(
        Stage::new(&format!("g{k}.pair"), &g, tr("One half moves the other"), tr("Half of the maps stay as they are. A small network looks at them and says how much to stretch and move the other half."), "v_i = (u_i + t_i)\\, s_i", "functions-graphs")
            .motion(Motion::Merge(Arc::new(d.mixed.data[half..].to_vec()), Arc::new(yb.clone())))
            .input(Vals::new("u", tr("the half that is moved"), d.mixed.data[half..].to_vec()).from(&b, half))
            .input(Vals::new("t", tr("how far to move"), d.t))
            .input(Vals::new("s", tr("how much to stretch"), d.s))
            .output(Vals::new("v", tr("one step closer to plain noise"), yb))
            .focus(f)
            .calc(move |i, _| Some(ex::mul(vec![ex::add(vec![at("u", *u2.get(half + i)?, 0, i), at("t", t2[i], 1, i)]), at("s", s2[i], 2, i)]))),
    );
}
