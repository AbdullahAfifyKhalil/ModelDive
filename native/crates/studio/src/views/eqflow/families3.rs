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

/// What one diffusion step held, channel 0 of the latent.
#[derive(Clone)]
pub struct Diffused {
    pub index: usize,
    pub total: usize,
    pub sigma: f32,
    pub guidance: f32,
    /// Rows and columns of the latent.
    pub size: (usize, usize),
    pub before: Vec<f32>,
    /// The network's output after guidance, the clean estimate, the sample after the step.
    pub output: Vec<f32>,
    pub clean: Vec<f32>,
    pub after: Vec<f32>,
    /// With the prompt, and without it.
    pub pair: Option<(Vec<f32>, Vec<f32>)>,
    pub rule: Option<modeldive_engine::sd_sched::Rule>,
    pub flow: bool,
}

/// One step from noise towards the picture.
pub fn diffusion(d: &Diffused) -> Vec<Stage> {
    let g = trf("Step {} of {}", &[&(d.index + 1), &d.total]);
    let (h, w) = d.size;
    let map = |tex: &str, label: String, v: &[f32]| Vals::new(tex, label, v.to_vec()).whole(vec![h, w]);
    let look = |v: &[f32], i: usize| Motion::Heat { rows: h, cols: w, data: Arc::new(v.to_vec()), boxed: Some((i / w.max(1), i % w.max(1), 1, 1)) };
    let f = largest(&d.output);
    let mut out = Vec::new();
    let what = if d.flow { tr("the direction the network says to move") } else { tr("the noise the network sees") };
    if let Some((c, u)) = &d.pair {
        let (c2, u2, s) = (c.clone(), u.clone(), d.guidance);
        out.push(
            Stage::new("guide", &g, tr("Listen to the prompt"), tr("The network answers twice: once with your prompt and once without. The difference is what the prompt asks for, and it is made larger."), "e_i = u_i + g\\, (c_i - u_i)", "vectors")
                .motion(look(&d.output, f))
                .input(map("c", tr("the answer with the prompt"), c))
                .input(map("u", tr("the answer without it"), u))
                .output(map("e", what.clone(), &d.output))
                .focus(f)
                .calc(move |i, _| Some(ex::add(vec![at("u", *u2.get(i)?, 1, i), ex::mul(vec![var("g", s), ex::sub(at("c", c2[i], 0, i), at("u", u2[i], 1, i))])]))),
        );
    }
    let e = || {
        let v = map("e", what.clone(), &d.output);
        if d.pair.is_some() { v.from("guide", 0) } else { v }
    };
    let clean = map("p", tr("the picture it expects behind the noise"), &d.clean);
    let mut s = Stage::new("clean", &g, tr("Guess the clean picture"), tr("If this much of the sample is noise, taking it away leaves the picture. Early guesses are blurry and get sharper."), "p_i = a\\, x_i + b\\, e_i", "vectors").motion(look(&d.clean, f)).input(map("x", tr("the noisy sample"), &d.before)).input(e()).output(clean.clone()).focus(f);
    if let Some(r) = d.rule {
        let (x, e) = (d.before.clone(), d.output.clone());
        s = s.calc(move |i, _| Some(ex::add(vec![ex::mul(vec![var("a", r.clean[0]), at("x", *x.get(i)?, 0, i)]), ex::mul(vec![var("b", r.clean[1]), at("e", e[i], 1, i)])])));
    } else {
        s = s.note(Some(tr("This sampler also uses earlier steps, so the numbers here are not one simple sum.")));
    }
    out.push(s);
    let mut s = Stage::new("move", &g, tr("Take one small step"), tr("The sample is moved part of the way to the clean guess. Then the network looks again."), "x'_i = c\\, x_i + d\\, p_i", "sampling").motion(look(&d.after, f)).input(map("x", tr("the noisy sample"), &d.before)).input(clean.from("clean", 0)).output(map("x'", tr("the sample for the next step"), &d.after)).focus(f);
    match d.rule {
        Some(r) if r.next.is_some() && r.noise == 0.0 => {
            let (n, x, p) = (r.next.unwrap(), d.before.clone(), d.clean.clone());
            s = s.calc(move |i, _| Some(ex::add(vec![ex::mul(vec![var("c", n[0]), at("x", *x.get(i)?, 0, i)]), ex::mul(vec![var("d", n[1]), at("p", p[i], 1, i)])])));
        }
        Some(r) if r.noise > 0.0 => s = s.note(Some(trf("This sampler also adds a little fresh noise, of strength {}. The result has it in; the noise itself was not kept.", &[&ex::num(r.noise as f64)]))),
        _ => s = s.note(Some(tr("This sampler also uses earlier steps, so the numbers here are not one simple sum."))),
    }
    out.push(s);
    settle(out)
}

/// One step of a forecast: `hist` is the series, `step` the future step on screen.
pub fn forecast(f: &Forecast, hist: &[f32], step: usize) -> Vec<Stage> {
    let mut out = Vec::new();
    let step = step.min(f.horizon.saturating_sub(1));
    let ctx: Vec<f32> = hist.get(f.context_start..).unwrap_or(&[]).to_vec();
    let g1 = tr("Reading the past");
    let g2 = trf("Future step {} of {}", &[&(step + 1), &f.horizon]);
    let chronos = !f.context_tokens.is_empty();
    let past = || Vals::new("x", tr("the past values the model reads"), ctx.clone());
    if chronos && !ctx.is_empty() && ctx.iter().all(|v| v.is_finite()) {
        let (c, n) = (ctx.clone(), ctx.len());
        out.push(
            Stage::new("scale", &g1, tr("How large are the values usually?"), tr("The average size of the past values. Dividing by it lets one model read sales, degrees or watts."), "s = \\frac{1}{N} \\sum_t |x_t|", "mean-variance")
                .motion(Motion::Terms)
                .input(past())
                .output(Vals::one("s", tr("the usual size"), f.scale))
                .calc(move |_, k| Some(ex::div(ex::sum_top(c.iter().map(|v| v.abs() as f64).enumerate().collect(), k, |j| ex::abs(at(format!("x_{{{j}}}"), c[j], 0, j))), ex::n(n as f64)))),
        );
        let scaled: Vec<f32> = ctx.iter().map(|v| v / f.scale).collect();
        let (c, s) = (ctx.clone(), f.scale);
        out.push(
            Stage::new("small", &g1, tr("Divide by the usual size"), tr("Now a value near 1 means an ordinary day. Each one is then rounded to one of a few thousand steps, the model's words."), "z_t = \\frac{x_t}{s}", "normalisation")
                .motion(Motion::Merge(Arc::new(ctx.clone()), Arc::new(scaled.clone())))
                .input(past())
                .input(Vals::one("s", tr("the usual size"), f.scale).from("scale", 0))
                .output(Vals::new("z", tr("the past on one scale"), scaled))
                .focus(ctx.len() - 1)
                .calc(move |i, _| Some(ex::div(at("x", *c.get(i)?, 0, i), at("s", s, 1, 0)))),
        );
    }
    if let Some(w) = f.step_attention.get(step).filter(|w| !w.is_empty()) {
        out.push(
            Stage::new("look", &g2, tr("Where in the past it looks"), tr("The model gives every piece of the past a share of its attention. Repeating patterns often show up as peaks."), "\\alpha = \\operatorname{softmax}(q \\cdot k)", "attention")
                .motion(Motion::Bars { before: Arc::new(w.clone()), after: Arc::new(w.clone()), names: Vec::new(), hot: Some(largest(w)) })
                .output(Vals::new("\\alpha", tr("the share of each piece of the past"), w.clone()))
                .note(Some(f.attention_note.clone())),
        );
    }
    if let Some(t) = f.token_probs.get(step).filter(|t| !t.is_empty()) {
        let p: Vec<f32> = t.iter().map(|x| x.1).collect();
        let v: Vec<f32> = t.iter().map(|x| x.2).collect();
        let names: Vec<String> = v.iter().map(|v| ex::num(*v as f64)).collect();
        out.push(
            Stage::new("words", &g2, tr("Odds of the next value"), tr("Like a language model picks a word, this one picks a value. These are its eight likeliest, for one possible future."), "p_i = \\operatorname{softmax}(z)_i", "softmax")
                .motion(Motion::Bars { before: Arc::new(p.clone()), after: Arc::new(p.clone()), names: names.clone(), hot: Some(0) })
                .output(Vals::new("p", tr("the chance of each value"), p).names(names)),
        );
    }
    if let Some(d) = f.dists.get(step) {
        let (kind, p, loc, scale) = (d.kind, d.p, d.loc, d.scale);
        let title = trf("The middle of a {} curve", &[&kind.title()]);
        let plain = tr("The model does not say one number. It says a curve of what may happen: this is its middle, brought back to the units of your data.");
        if kind == DistKind::NegativeBinomial {
            out.push(Stage::new("centre", &g2, title, plain, "m = r\\, e^{l}", "distributions").input(Vals::one("r", tr("the count of the curve"), p[0])).input(Vals::one("l", tr("its log odds"), p[1])).motion(Motion::Terms).output(Vals::one("m", tr("the middle of the curve"), d.mean())).calc(move |_, _| Some(ex::mul(vec![at("r", p[0], 0, 0), ex::exp(at("l", p[1], 1, 0))]))));
        } else {
            let mu = if kind == DistKind::Normal { p[0] } else { p[1] };
            out.push(Stage::new("centre", &g2, title, plain, "m = \\mu\\, s + l", "distributions").input(Vals::one("\\mu", tr("the middle the network says"), mu)).input(Vals::one("s", tr("the usual size"), scale)).input(Vals::one("l", tr("the usual level"), loc)).motion(Motion::Terms).output(Vals::one("m", tr("the middle of the curve"), mu * scale + loc)).calc(move |_, _| Some(ex::add(vec![ex::mul(vec![at("\\mu", mu, 0, 0), at("s", scale, 1, 0)]), at("l", loc, 2, 0)]))));
        }
    }
    if !f.direct_quantiles.is_empty() {
        let v: Vec<f32> = f.direct_quantiles.iter().map(|q| q.1.get(step).copied().unwrap_or(0.0)).collect();
        let names: Vec<String> = f.direct_quantiles.iter().map(|q| format!("{:.0}%", q.0 * 100.0)).collect();
        let (s, l) = (f.scale, f.loc);
        let raw: Vec<f32> = v.iter().map(|v| (v - l) / s).collect();
        let r2 = raw.clone();
        let mid = f.direct_quantiles.iter().position(|q| (q.0 - 0.5).abs() < 1e-6).unwrap_or(0);
        out.push(
            Stage::new("levels", &g2, tr("Back to the units of your data"), tr("The model says several levels at once: the 10% level is a value it expects to be exceeded nine times in ten."), "y_q = r_q\\, s + l", "distributions")
                .motion(Motion::Merge(Arc::new(raw.clone()), Arc::new(v.clone())))
                .input(Vals::new("r", tr("the levels on the model's scale"), raw).names(names.clone()))
                .input(Vals::one("s", tr("the usual size"), s))
                .input(Vals::one("l", tr("the usual level"), l))
                .output(Vals::new("y", tr("the levels in your units"), v).names(names))
                .focus(mid)
                .calc(move |i, _| Some(ex::add(vec![ex::mul(vec![at("r", *r2.get(i)?, 0, i), at("s", s, 1, 0)]), at("l", l, 2, 0)]))),
        );
    } else if f.samples.len() > 1 {
        let mut v = f.step_values(step);
        v.sort_by(f32::total_cmp);
        if !v.is_empty() {
            let pos = 0.5 * (v.len() - 1) as f32;
            let (lo, hi) = (pos.floor() as usize, (pos.floor() as usize + 1).min(v.len() - 1));
            let fr = pos - lo as f32;
            let m = v[lo] + (v[hi] - v[lo]) * fr;
            let v2 = v.clone();
            out.push(
                Stage::new("middle", &g2, trf("The middle of {} possible futures", &[&v.len()]), tr("The model drew many futures. They are put in order and the middle one is the forecast: half are above it, half below."), "\\hat{y} = \\operatorname{median}(y_1, \\ldots, y_S)", "distributions")
                    .motion(Motion::Bars { before: Arc::new(f.step_values(step)), after: Arc::new(v.clone()), names: Vec::new(), hot: Some(lo) })
                    .input(Vals::new("y", tr("this step in every future, in order"), v))
                    .output(Vals::one("\\hat{y}", tr("the forecast"), m))
                    .calc(move |_, _| Some(ex::add(vec![at(format!("y_{{{lo}}}"), v2[lo], 0, lo), ex::mul(vec![ex::sub(at(format!("y_{{{hi}}}"), v2[hi], 0, hi), at(format!("y_{{{lo}}}"), v2[lo], 0, lo)), ex::n(fr as f64)])]))),
            );
        }
    }
    settle(out)
}
