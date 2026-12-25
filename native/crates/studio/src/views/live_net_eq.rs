//! Live network in the Equations style: the recorded layers as cards (`eqflow::nets`), and trees
//! and linear models as the sums they are.

use super::ml::{Kind, MlView};
use super::*;
use crate::views::eqflow::{build::largest, build::top, ex, nets, Knob, Motion, Opts, Stage, Vals};
use modeldive_engine::graph::ml::{Mode, Tree};

impl LiveNet {
    pub(super) fn equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, net: &Arc<Network>, r: Rect) {
        let nodes = self.recs.len();
        let shown = nets::count(net, |i| self.rec(i).is_some_and(|r| r.full.is_some()));
        let parts = shown.div_ceil(nets::PART).max(1);
        let part = ctx.eq.picks[0].min(parts - 1);
        // Recurrent layers follow the tape's step.
        let steps = self.recs.iter().filter_map(|r| r.trace.as_ref()).map(|t| t.steps).max().unwrap_or(0);
        let step = (steps > 0).then(|| if LiveNet::style(net) == Family::Recurrent && self.cursor < steps as f32 { self.cursor as usize } else { steps - 1 });
        let mut knobs = Vec::new();
        if parts > 1 {
            knobs.push(Knob { name: tr("part"), options: (0..parts).map(|p| format!("{} … {}", p * nets::PART + 1, ((p + 1) * nets::PART).min(shown))).collect(), value: part });
        }
        let status = if self.outputs.is_empty() { tr("● running") } else { trf("{} operations", &[&shown]) };
        let key = format!("{}:{}:{part}:{step:?}:{}", Arc::as_ptr(net) as usize, self.run_no, if self.outputs.is_empty() { nodes / 8 } else { usize::MAX });
        let o = Opts { view: "Live network", knobs, status, live: self.stream.is_some(), action: "equations" };
        let (recs, feeds) = (&self.recs, &self.feeds);
        let ev = ctx.eq.show(ui, r, "net", key, &o, || {
            let mut values: HashMap<String, Arc<Tensor>> = feeds.iter().cloned().collect();
            let mut traces = HashMap::new();
            for rec in recs {
                if let (Some(t), Some(out)) = (&rec.full, net.nodes[rec.index].outputs.first()) {
                    values.insert(out.clone(), t.clone());
                }
                if let Some(t) = &rec.trace {
                    traces.insert(rec.index, t.clone());
                }
            }
            let run = nets::Run { net: net.clone(), values, traces, step, part };
            Box::new(move || Ok(nets::stages(&run).0))
        });
        for e in ev {
            let crate::views::eqflow::Event::Knob(_, v) = e;
            ctx.eq.picks[0] = v;
        }
    }

    /// Trees, linear models and support vector machines, for the row on screen.
    pub(super) fn classical_equations(&mut self, ui: &mut Ui, ctx: &mut Ctx, net: &Arc<Network>, r: Rect) {
        let (classes, row, bits) = self.ml.now();
        if self.ml.many_steps() {
            // Several parts one after another: a card for each, from a run on this row.
            let Some((input, x)) = self.ml.feed(net) else { return };
            let (parts, part) = (self.ml.items().div_ceil(nets::PART).max(1), ctx.eq.picks[0]);
            let mut knobs = Vec::new();
            if parts > 1 {
                knobs.push(Knob { name: tr("part"), options: (0..parts).map(|p| (p + 1).to_string()).collect(), value: part.min(parts - 1) });
            }
            let o = Opts { view: "Live network", knobs, status: trf("row {}", &[&(row + 1)]), live: false, action: "equations" };
            let ev = ctx.eq.show(ui, r, "classic", format!("{:p}:{part}:{bits:x}", net), &o, || {
                let net = net.clone();
                Box::new(move || {
                    let mut values: HashMap<String, Arc<Tensor>> = HashMap::from([(input.clone(), Arc::new(x.clone()))]);
                    net.run(vec![(input, x)], &mut |s| {
                        if let Some(o) = s.node.outputs.first() {
                            values.insert(o.clone(), Arc::new(s.output.clone()));
                        }
                        modeldive_engine::graph::Flow::Continue
                    })
                    .map_err(|e| e.0)?;
                    Ok(nets::stages(&nets::Run { net, values, traces: HashMap::new(), step: None, part }).0)
                })
            });
            for e in ev {
                let crate::views::eqflow::Event::Knob(_, k) = e;
                ctx.eq.picks[0] = k;
            }
            return;
        }
        let class = ctx.eq.picks[1].min(classes.saturating_sub(1));
        let mut knobs = Vec::new();
        if classes > 1 {
            knobs.push(Knob { name: tr("class"), options: (0..classes).map(|k| LiveNet::label(net, k)).collect(), value: class });
        }
        let o = Opts { view: "Live network", knobs, status: trf("row {}", &[&(row + 1)]), live: false, action: "equations" };
        let key = format!("{}:{class}:{bits:x}", Arc::as_ptr(net) as usize);
        let ml = &self.ml;
        let ev = ctx.eq.show(ui, r, "classic", key, &o, || {
            let v = ml.view(net);
            Box::new(move || Ok(classic(&v, class)))
        });
        for e in ev {
            let crate::views::eqflow::Event::Knob(_, k) = e;
            ctx.eq.picks[1] = k;
        }
    }
}

fn asks(t: &Tree, node: usize, names: &[String]) -> String {
    let sign = match t.mode[node] {
        Mode::Leq => "≤",
        Mode::Lt => "<",
        Mode::Gte => "≥",
        Mode::Gt => ">",
        Mode::Eq => "=",
        Mode::Neq => "≠",
        Mode::Leaf => return String::new(),
    };
    format!("{} {sign} {}", names.get(t.feature[node]).cloned().unwrap_or_default(), ex::num(t.value[node] as f64))
}

/// The cards of one row through a classical model.
pub(super) fn classic(v: &MlView, class: usize) -> Vec<Stage> {
    let mut out = Vec::new();
    let g = tr("This row");
    let row = || Vals::new("x", tr("the row's values, as the model reads them"), v.fed.clone()).names(v.names.clone());
    let result = v.outputs.last().cloned().unwrap_or_default();
    match &v.kind {
        Kind::Trees { trees, .. } => {
            let part: Vec<f32> = v.contrib.iter().map(|c| c.get(class).copied().unwrap_or(0.0)).collect();
            // The trees that say most about this class are walked; the sum has them all.
            let mut order: Vec<usize> = (0..trees.len()).collect();
            order.sort_by(|&a, &b| part[b].abs().total_cmp(&part[a].abs()));
            order.truncate(4);
            order.sort_unstable();
            for &k in &order {
                let (t, path) = (&trees[k], &v.paths[k]);
                let steps: Vec<(String, bool)> = path.windows(2).map(|w| (asks(t, w[0], &v.names), t.yes[w[0]] == w[1])).collect();
                let leaf = part[k];
                out.push(
                    Stage::new(&format!("tree{k}"), &g, trf("Ask tree {}", &[&(k + 1)]), tr("The tree asks one yes or no question after another about the row. The leaf it ends in holds a number: this tree's say."), "f_k(x) = w_{leaf_k(x)}", "conditional-bayes")
                        .motion(Motion::Path(Arc::new(steps)))
                        .input(row())
                        .output(Vals::one(&format!("w_{{{k}}}"), tr("what this tree says"), leaf))
                        .calc(move |_, _| Some(ex::var("w_{leaf}", leaf))),
                );
            }
            let total: f32 = part.iter().sum();
            let p2 = Arc::new(part.clone());
            out.push(
                Stage::new("sum", &g, trf("Add up all {} trees", &[&trees.len()]), tr("Every tree has a small say. Their numbers are added into one score."), "s = \\sum_k f_k(x)", "vectors")
                    .input(Vals::new("f", tr("each tree's number"), part).names((0..trees.len()).map(|k| trf("tree {}", &[&(k + 1)])).collect()))
                    .output(Vals::one("s", tr("the sum of the trees"), total))
                    .calc(move |_, k| Some(ex::sum_top(p2.iter().enumerate().map(|(i, x)| (i, *x as f64)).collect(), k, |j| ex::at(format!("f_{{{j}}}"), p2[j], 0, j)))),
            );
        }
        Kind::Linear { coef, intercept, classes } => {
            let n = v.fed.len();
            let scores: Vec<f32> = (0..*classes).map(|c| (0..n).map(|j| coef.get(c * n + j).copied().unwrap_or(0.0) * v.fed[j]).sum::<f32>() + intercept.get(c).copied().unwrap_or(0.0)).collect();
            let (w, b, x) = (Arc::new(coef.clone()), Arc::new(intercept.clone()), Arc::new(v.fed.clone()));
            let w2 = w.clone();
            out.push(
                Stage::new("score", &g, tr("Weigh each value and add up"), tr("Every feature has a weight. Multiply each value by its weight, add them all, and add a fixed number."), "s_c = \\sum_j w_{c,j}\\, x_j + b_c", "dot-product")
                    .input(Vals::picked("w_c", tr("the weights of this class"), n, move |c| w2.get(c * n..(c + 1) * n).map(<[f32]>::to_vec).unwrap_or_default()).names(v.names.clone()))
                    .input(row())
                    .focus(class.min(scores.len().saturating_sub(1)))
                    .output(Vals::new("s", tr("score of each class"), scores))
                    .calc(move |c, k| Some(crate::views::eqflow::build::with_bias(crate::views::eqflow::build::dot("w", "x", w.get(c * n..(c + 1) * n)?, &x, k), b.get(c).copied()))),
            );
        }
        Kind::Svm | Kind::Steps => {
            out.push(
                Stage::new("svm", &g, tr("Compare with the examples it kept"), tr("The model compares the row with a few training rows it remembers, its support vectors, and adds up their weighted votes."), "s = \\sum_i \\alpha_i\\, K(x_i, x) + b", "distance-similarity")
                    .input(row())
                    .output(Vals::new("s", tr("the scores"), result.1.clone()))
                    .motion(Motion::Merge(Arc::new(v.fed.clone()), Arc::new(result.1.clone())))
                    .focus(largest(&result.1))
                    .note(Some(tr("Both sides are the run's own values. The steps inside this kind of operation are not worked out here."))),
            );
        }
    }
    // From the raw score to the model's answer, when a known link gives exactly that.
    let raw: Vec<f32> = match &v.kind {
        Kind::Trees { classes, .. } => (0..*classes).map(|c| v.contrib.iter().map(|t| t.get(c).copied().unwrap_or(0.0)).sum()).collect(),
        Kind::Linear { .. } => out.last().map(|s| s.output.data.as_ref().clone()).unwrap_or_default(),
        Kind::Svm | Kind::Steps => return out,
    };
    if result.1.len() < 2 {
        let ans = result.1.first().copied().unwrap_or(f32::NAN);
        let base = ans - raw.first().copied().unwrap_or(0.0);
        if ans.is_finite() && base.abs() > 1e-6 && raw.len() == 1 {
            let s = raw[0];
            out.push(
                Stage::new("answer", &g, tr("Start from the base value"), tr("The model adds its starting value, the answer it would give knowing nothing."), "y = s + s_0", "vectors")
                    .input(Vals::one("s", tr("the sum"), s))
                    .output(Vals::one("y", tr("the model's answer"), ans))
                    .note(Some(tr("The starting value is the measured difference between the answer and the sum.")))
                    .calc(move |_, _| Some(ex::add(vec![ex::at("s", s, 0, 0), ex::var("s_0", base)]))),
            );
        }
        return out;
    }
    let p = result.1;
    let near = |a: &[f32]| a.len() == p.len() && a.iter().zip(&p).all(|(a, b)| (a - b).abs() < 2e-3);
    let mean: Vec<f32> = raw.iter().map(|s| s / raw.iter().sum::<f32>().max(1e-12)).collect();
    let soft = crate::views::eqflow::build::softmax(&raw);
    let s = Vals::new("s", tr("score of each class"), raw.clone()).names(v.class_names.clone()).from(if matches!(v.kind, Kind::Linear { .. }) { "score" } else { "none" }, 0);
    let y = Vals::new("p", tr("the model's answer, one share per class"), p.clone()).names(v.class_names.clone());
    if near(&soft) {
        out.push(crate::views::eqflow::lm::softmax_stage("answer", &g, tr("Turn scores into percentages"), tr("Softmax makes every score positive and makes them add up to 100%. The largest score gets the largest share."), s, y, None, "softmax"));
    } else if near(&mean) {
        let r = Arc::new(raw.clone());
        out.push(Stage::new("answer", &g, tr("Turn the scores into shares"), tr("Each class's score is divided by the total, so they add up to 100%."), "p_c = \\frac{s_c}{\\sum_k s_k}", "probability").motion(Motion::Bars { before: r.clone(), after: Arc::new(p.clone()), names: v.class_names.clone(), hot: None }).input(s).focus(top(&p)).output(y).calc(move |i, k| {
            let below = ex::sum_top(r.iter().enumerate().map(|(j, x)| (j, *x as f64)).collect(), k, |j| ex::at(format!("s_{{{j}}}"), r[j], 0, j));
            Some(ex::div(ex::at(format!("s_{{{i}}}"), *r.get(i)?, 0, i), below))
        }));
    } else {
        // One score for two classes: the logistic curve, with the start value the file gives.
        let t = p[1].clamp(1e-7, 1.0 - 1e-7);
        let logit = (t / (1.0 - t)).ln();
        let z = raw.last().copied().unwrap_or(0.0);
        if p.len() == 2 && (logit - z).abs() < 2e-3 * logit.abs().max(1.0) {
            out.push(Stage::new("answer", &g, tr("Squeeze between 0 and 1"), tr("The logistic curve turns the score into the chance of the second class."), "p_1 = \\frac{1}{1 + e^{-s}}", "activation").motion(Motion::Curve(|x| 1.0 / (1.0 + (-x).exp()), "σ".into())).input(Vals::one("s", tr("the score"), z)).output(Vals::one("p_1", tr("chance of the second class"), p[1])).calc(move |_, _| Some(ex::div(ex::n(1.0), ex::add(vec![ex::n(1.0), ex::exp(ex::mul(vec![ex::n(-1.0), ex::at("s", z, 0, 0)]))])))));
        } else {
            out.push(Stage::new("answer", &g, tr("The model's answer"), tr("The file turns the scores into its final numbers with a rule of its own."), "p = g(s)", "functions-graphs").motion(Motion::Bars { before: Arc::new(raw), after: Arc::new(p.clone()), names: v.class_names.clone(), hot: None }).input(s).focus(top(&p)).output(y).note(Some(tr("Both sides are the run's own values. The steps inside this kind of operation are not worked out here."))));
        }
    }
    out
}
