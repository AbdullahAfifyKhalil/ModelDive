//! More cards for `nets`: trees, linear models, scalers, distances, and the small operations
//! (comparing, choosing, picking out) that classic models are built from.

use std::sync::Arc;

use modeldive_engine::graph::ml::{self, Tree};
use modeldive_engine::graph::Tensor;

use super::build::{dot, with_bias};
use super::ex::{self, at, n, var, Ex};
use super::nets::{cast, place, strides, Card, Run};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

fn yes(b: bool) -> f64 {
    b as u8 as f64
}

/// A classifier's second result, its scores, is not among the values a run hands over: work it
/// out again with the engine's own function, so that later cards can read it.
pub(super) fn complete(run: &Run) -> Option<Run> {
    let mut more = Vec::new();
    for node in run.net.nodes.iter().filter(|x| matches!(x.op.as_str(), "TreeEnsembleClassifier" | "LinearClassifier" | "SVMClassifier")) {
        let Some(o) = node.outputs.get(1).filter(|o| !o.is_empty() && !run.values.contains_key(*o)) else { continue };
        let Some(x) = node.inputs.first().and_then(|i| run.values.get(i)) else { continue };
        if let Ok(Some(v)) = ml::eval(node, &[Some(x)]) {
            more.extend(v.into_iter().nth(1).map(|t| (o.clone(), Arc::new(t))));
        }
    }
    (!more.is_empty()).then(|| {
        let mut values = run.values.clone();
        values.extend(more);
        Run { net: run.net.clone(), values, traces: run.traces.clone(), step: run.step, part: run.part }
    })
}

/// How a raw score becomes the answer: the choices the file format knows.
fn finish(how: &str, two: bool, z: Ex, i: usize, all: &[f64]) -> Ex {
    let logistic = |z: Ex| ex::div(n(1.0), ex::add(vec![n(1.0), ex::exp(ex::sub(n(0.0), z))]));
    match (how, two) {
        ("LOGISTIC", true) if i == 0 => ex::sub(n(1.0), logistic(z)),
        ("LOGISTIC", _) => logistic(z),
        ("NONE" | "", true) if i == 0 => ex::sub(n(1.0), z),
        ("SOFTMAX", false) => ex::div(ex::exp(z), ex::add(all.iter().enumerate().map(|(k, v)| ex::exp(var(&format!("s_{{{k}}}"), *v))).collect())),
        _ => z,
    }
}

impl Card<'_> {
    pub(super) fn more(&self) -> Option<Stage> {
        match self.n.op.as_str() {
            "TreeEnsembleRegressor" | "TreeEnsembleClassifier" => self.trees(),
            "LinearRegressor" | "LinearClassifier" => self.linear(),
            "Scaler" => self.scaler(),
            "Normalizer" => self.length(),
            "CDist" => self.distance(),
            "Gather" => self.pick(),
            "Where" => self.choose(),
            "ArgMax" | "ArgMin" => self.place_of(),
            "ReduceSumSquare" => self.squares(),
            "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual" | "Equal" | "Min" | "Max" | "Pow" => self.pairs(),
            _ => None,
        }
    }

    /// The scores of a classifier or the answer of a regressor, with the class names.
    fn scores(&self) -> (Arc<Tensor>, Vec<String>) {
        let t = self.n.outputs.get(1).and_then(|o| self.run.values.get(o)).cloned().unwrap_or_else(|| self.y.clone());
        let names = self.n.strs("classlabels_strings").filter(|s| !s.is_empty()).or_else(|| self.n.ints("classlabels_int64s").map(|v| v.iter().map(i64::to_string).collect())).unwrap_or_default();
        let names = if names.len() == t.data.len() { names } else { (0..t.data.len()).map(|i| i.to_string()).collect() };
        (t, names)
    }

    fn answer(&self, title: String, plain: String, f: &str, idea: &'static str) -> Stage {
        let (t, names) = self.scores();
        let best = super::build::largest(&t.data);
        Stage::new(&self.id, &self.group, title, plain, f, idea).output(Vals::new("y", tr("the model's answer"), t.data.clone()).whole(t.shape.clone()).names(names)).focus(best)
    }

    fn trees(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let regress = self.n.op == "TreeEnsembleRegressor";
        let trees: Vec<Tree> = ml::trees(self.n, if regress { "target" } else { "class" }).ok()?;
        let (t, _) = self.scores();
        // One row at a time: the working is of the first.
        let width = t.data.len() / t.shape.first().copied().unwrap_or(1).max(1);
        let f = x.data.len() / x.shape.first().copied().unwrap_or(1).max(1);
        let row = x.data.get(..f)?;
        let ids = self.n.ints("class_ids").unwrap_or_default();
        let two = !regress && width == 2 && ids.iter().all(|i| Some(i) == ids.first());
        let say: Vec<Vec<f64>> = (0..width).map(|c| trees.iter().map(|t| t.path(row).last().map_or(0.0, |l| t.leaf[*l].iter().filter(|e| two || e.0 == c).map(|e| e.1 as f64).sum())).collect()).collect();
        let base = self.n.floats("base_values").unwrap_or_default();
        let mean = self.n.str("aggregate_function") == Some("AVERAGE");
        let (count, how) = (trees.len() as f64, self.n.str("post_transform").unwrap_or("NONE").to_string());
        let start = move |c: usize| base.get(if two { 0 } else { c }).copied().unwrap_or(0.0) as f64;
        let raw: Vec<f64> = (0..width).map(|c| say[c].iter().sum::<f64>() / if mean { count } else { 1.0 } + start(c)).collect();
        let votes = say.clone();
        let names = (0..trees.len()).map(|k| trf("tree {}", &[&(k + 1)])).collect();
        Some(
            self.answer(trf("Ask {} trees and add up what they say", &[&trees.len()]), tr("Every tree asks its questions about the row and ends in a leaf. The leaf holds a number: this tree's say. The numbers are added, and for chances a curve turns the sum into a share."), "y = g\\left(\\sum_k f_k(x) + b\\right)", "conditional-bayes")
                .motion(Motion::Terms)
                .input(self.whole(0, &x, "x"))
                .input(Vals::picked("f", tr("each tree's say"), trees.len(), move |i| votes.get(i % width.max(1)).map(|v| v.iter().map(|x| *x as f32).collect()).unwrap_or_default()).names(names))
                .calc(move |i, k| {
                    let v = say.get(i)?;
                    let mut z = ex::sum_top(v.iter().copied().enumerate().collect(), k, |j| at(format!("f_{{{j}}}"), v[j], 1, j));
                    if mean {
                        z = ex::div(z, n(count));
                    }
                    if start(i) != 0.0 {
                        z = ex::add(vec![z, var("b", start(i))]);
                    }
                    Some(finish(&how, two, z, i, &raw))
                }),
        )
    }

    fn linear(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let f = x.data.len() / x.shape.first().copied().unwrap_or(1).max(1);
        let w = Arc::new(self.n.floats("coefficients")?);
        let b = self.n.floats("intercepts").unwrap_or_default();
        let rows = w.len() / f.max(1);
        let (t, _) = self.scores();
        let width = t.data.len() / t.shape.first().copied().unwrap_or(1).max(1);
        let two = rows == 1 && width == 2;
        let r = move |i: usize| if two { 0 } else { i % rows.max(1) };
        let how = self.n.str("post_transform").unwrap_or("NONE").to_string();
        let row = Arc::new(x.data.get(..f)?.to_vec());
        let raw: Vec<f64> = (0..rows).map(|c| (0..f).map(|j| w[c * f + j] as f64 * row[j] as f64).sum::<f64>() + b.get(c).copied().unwrap_or(0.0) as f64).collect();
        let w2 = w.clone();
        Some(
            self.answer(tr("Weigh each value and add up"), tr("Every value of the row has a weight. Multiply, add them all, and add a fixed number. For chances, a curve then turns the sum into a share."), "y_c = g\\left(\\sum_j w_{c,j}\\, x_j + b_c\\right)", "dot-product")
                .motion(Motion::Terms)
                .input(Vals::picked("w", tr("the learned weights"), f, move |i| w2.get(r(i) * f..(r(i) + 1) * f).map(<[f32]>::to_vec).unwrap_or_default()).whole(vec![rows, f]))
                .input(self.whole(0, &x, "x"))
                .calc(move |i, k| Some(finish(&how, two, with_bias(dot("w", "x", w.get(r(i) * f..(r(i) + 1) * f)?, &row, k), b.get(r(i)).copied()), i, &raw))),
        )
    }

    fn scaler(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let f = x.shape.last().copied().unwrap_or(1).max(1);
        let (off, sc) = (self.n.floats("offset").unwrap_or_default(), self.n.floats("scale").unwrap_or_default());
        let of = move |v: &[f32], j: usize, d: f32| if v.len() == 1 { v[0] } else { v.get(j).copied().unwrap_or(d) };
        let (o2, s2, x2) = (off.clone(), sc.clone(), x.clone());
        let line = |v: Vec<f32>, d: f32| (0..f).map(|j| of(&v, j, d)).collect::<Vec<_>>();
        Some(
            self.stage(tr("Put every value on the same scale"), tr("From each value its column's average is taken, and the rest is measured in the column's own spread. Now metres and grams can be compared."), "y_j = (x_j - o_j)\\, k_j", "normalisation", tr("the scaled values"))
                .motion(Motion::Merge(Arc::new(x.data.clone()), self.ys.clone()))
                .input(self.whole(0, &x, "x"))
                .input(Vals::new("o", tr("what is taken away in each column"), line(off, 0.0)))
                .input(Vals::new("k", tr("what each column is multiplied by"), line(sc, 1.0)))
                .calc(move |i, _| Some(ex::mul(vec![ex::sub(at(format!("x_{{{i}}}"), *x2.data.get(i)?, 0, i), at(format!("o_{{{}}}", i % f), of(&o2, i % f, 0.0), 1, i % f)), at(format!("k_{{{}}}", i % f), of(&s2, i % f, 1.0), 2, i % f)]))),
        )
    }

    fn length(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let f = x.shape.last().copied().unwrap_or(1).max(1);
        let kind = self.n.str("norm").unwrap_or("MAX").to_string();
        let x2 = x.clone();
        Some(self.stage(tr("Make the row's length one"), tr("Every value is divided by the size of the whole row, so only the proportions count."), "y_j = \\frac{x_j}{\\|x\\|}", "distance-similarity", tr("the row at length one")).input(self.whole(0, &x, "x")).calc(move |i, k| {
            let r = i / f * f;
            let row = x2.data.get(r..r + f)?;
            let v = |j: usize| at(format!("x_{{{j}}}"), row[j], 0, r + j);
            let below = match kind.as_str() {
                "L1" => ex::sum_top(row.iter().enumerate().map(|(j, x)| (j, x.abs() as f64)).collect(), k, |j| ex::abs(v(j))),
                "L2" => ex::sqrt(ex::sum_top(row.iter().enumerate().map(|(j, x)| (j, (*x as f64).powi(2))).collect(), k, |j| ex::sq(v(j)))),
                _ => ex::abs(v((0..f).max_by(|a, b| row[*a].abs().total_cmp(&row[*b].abs()))?)),
            };
            if below.eval() == 0.0 { Some(v(i - r)) } else { Some(ex::div(v(i - r), below)) }
        }))
    }

    fn distance(&self) -> Option<Stage> {
        let (a, b) = (self.get(0)?, self.get(1)?);
        let metric = self.n.str("metric").unwrap_or("euclidean").to_string();
        if !matches!(metric.as_str(), "euclidean" | "sqeuclidean" | "manhattan") {
            return None;
        }
        let (f, m) = (*b.shape.last()?, b.shape.first().copied()?);
        let (a2, b2) = (a.clone(), b.clone());
        let nearest = (0..self.ys.len()).min_by(|x, y| self.ys[*x].total_cmp(&self.ys[*y])).unwrap_or(0);
        let formula = match metric.as_str() {
            "euclidean" => "d_e = \\sqrt{\\sum_j (x_j - c_{e,j})^2}",
            "sqeuclidean" => "d_e = \\sum_j (x_j - c_{e,j})^2",
            _ => "d_e = \\sum_j |x_j - c_{e,j}|",
        };
        Some(
            self.stage(trf("How far is the row from {} stored examples?", &[&m]), tr("Take the difference in every column and add up its squares, or its sizes. A small distance means that the two rows are alike."), formula, "distance-similarity", tr("the distance to each example"))
                .motion(Motion::Terms)
                .focus(nearest)
                .input(self.parts(0, &a, "x", tr("the row"), move |i| (i / m * f..(i / m + 1) * f).collect()))
                .input(self.parts(1, &b, "c", tr("the stored example"), move |i| (i % m * f..(i % m + 1) * f).collect()))
                .calc(move |i, k| {
                    let (u, v) = (a2.data.get(i / m * f..(i / m + 1) * f)?, b2.data.get(i % m * f..(i % m + 1) * f)?);
                    let d = |j: usize| ex::sub(at(format!("x_{{{j}}}"), u[j], 0, j), at(format!("c_{{{j}}}"), v[j], 1, j));
                    let gap = |j: usize| u[j] as f64 - v[j] as f64;
                    Some(match metric.as_str() {
                        "manhattan" => ex::sum_top((0..f).map(|j| (j, gap(j).abs())).collect(), k, |j| ex::abs(d(j))),
                        m => {
                            let s = ex::sum_top((0..f).map(|j| (j, gap(j).powi(2))).collect(), k, |j| ex::sq(d(j)));
                            if m == "euclidean" { ex::sqrt(s) } else { s }
                        }
                    })
                }),
        )
    }

    /// Take some places out of a list: the last step of a recurrent layer, one column of a table.
    fn pick(&self) -> Option<Stage> {
        let (x, ix) = (self.get(0)?, self.get(1)?);
        let r = x.shape.len();
        let a = self.n.int("axis", 0);
        let a = if a < 0 { a + r as i64 } else { a } as usize;
        if a >= r || ix.data.is_empty() {
            return None;
        }
        let (inner, len) = (x.shape[a + 1..].iter().product::<usize>().max(1), x.shape[a]);
        let (many, i2, x2) = (ix.data.len(), ix.clone(), x.clone());
        let read = move |i: usize| -> usize {
            let j = i2.data[i / inner % many];
            let j = if j < 0.0 { j + len as f32 } else { j } as usize;
            (i / inner / many * len + j) * inner + i % inner
        };
        let r2 = read.clone();
        let shape = x.shape.clone();
        Some(self.stage(tr("Pick out the places that are needed"), tr("Nothing is worked out here. Some values are taken over, the rest is left behind."), "y_i = x_{p(i)}", "vectors", tr("the values taken over")).motion(Motion::Merge(Arc::new(x.data.clone()), self.ys.clone())).input(self.whole(0, &x, "x")).calc(move |i, _| {
            let p = r2(i);
            Some(at(format!("x_{{{}}}", place(&shape, p)), *x2.data.get(p)?, 0, p))
        }))
    }

    /// The value of input `k` that result `i` reads, spread over a larger shape where needed.
    fn spread(&self, k: usize, tex: &'static str) -> Option<(Vals, impl Fn(usize) -> Option<(Ex, f64)> + Send + Sync + 'static)> {
        let t = self.get(k)?;
        let (s, o) = (t.shape.clone(), self.y.shape.clone());
        let full = t.data.len() == self.ys.len();
        let (s2, o2) = (s.clone(), o.clone());
        let v = if full { self.whole(k, &t, tex) } else { self.parts(k, &t, tex, tr("the value used here"), move |i| vec![cast(&s2, &o2, i)]) };
        Some((v, move |i: usize| {
            let v = *t.data.get(cast(&s, &o, i))? as f64;
            Some((at(format!("{tex}_{{{i}}}"), v, k, if full { i } else { 0 }), v))
        }))
    }

    fn choose(&self) -> Option<Stage> {
        let ((vc, c), (va, a), (vb, b)) = (self.spread(0, "c")?, self.spread(1, "a")?, self.spread(2, "b")?);
        Some(self.stage(tr("Choose between two values"), tr("Where the condition is 1 the first value is taken, where it is 0 the second."), "y_i = \\begin{cases} a_i & c_i = 1 \\\\ b_i & c_i = 0 \\end{cases}", "functions-graphs", tr("the chosen values")).input(vc).input(va).input(vb).calc(move |i, _| Some(if c(i)?.1 != 0.0 { a(i)?.0 } else { b(i)?.0 })))
    }

    fn pairs(&self) -> Option<Stage> {
        if self.n.inputs.len() != 2 {
            return None;
        }
        let ((va, a), (vb, b)) = (self.spread(0, "a")?, self.spread(1, "b")?);
        type Rule = (&'static str, &'static str, fn(&[f64]) -> f64);
        let (tex, f, rule): Rule = match self.n.op.as_str() {
            "Greater" => ("\\operatorname{more}", "y_i = [\\, a_i > b_i \\,]", |v| yes(v[0] > v[1])),
            "Less" => ("\\operatorname{less}", "y_i = [\\, a_i < b_i \\,]", |v| yes(v[0] < v[1])),
            "GreaterOrEqual" => ("\\operatorname{atleast}", "y_i = [\\, a_i \\geq b_i \\,]", |v| yes(v[0] >= v[1])),
            "LessOrEqual" => ("\\operatorname{atmost}", "y_i = [\\, a_i \\leq b_i \\,]", |v| yes(v[0] <= v[1])),
            "Equal" => ("\\operatorname{same}", "y_i = [\\, a_i = b_i \\,]", |v| yes(v[0] == v[1])),
            "Min" => ("\\min", "y_i = \\min(a_i, b_i)", |v| v[0].min(v[1])),
            "Max" => ("\\max", "y_i = \\max(a_i, b_i)", |v| v[0].max(v[1])),
            _ => ("\\operatorname{pow}", "y_i = a_i^{b_i}", |v| v[0].powf(v[1])),
        };
        let (title, plain) = match self.n.op.as_str() {
            "Min" | "Max" => (tr("Keep one of the two"), tr("The two values are compared and one of them is kept.")),
            "Pow" => (tr("Raise to a power"), tr("The first value is multiplied by itself as often as the second one says.")),
            _ => (tr("Compare the two"), tr("The answer is 1 for yes and 0 for no.")),
        };
        Some(self.stage(title, plain, f, "functions-graphs", tr("what comes out")).input(va).input(vb).calc(move |i, _| Some(ex::fun(tex, rule, vec![a(i)?.0, b(i)?.0]))))
    }

    /// The elements of input 0 along one axis, for result `i`.
    fn line(&self, axis: i64) -> Option<(Arc<Tensor>, impl Fn(usize) -> Vec<usize> + Send + Sync + Clone + 'static)> {
        let x = self.get(0)?;
        let r = x.shape.len() as i64;
        let a = (if axis < 0 { axis + r } else { axis }) as usize;
        let (len, inner) = (*x.shape.get(a)?, strides(&x.shape)[a]);
        (len > 0 && len <= 1 << 14).then_some((x, move |i: usize| (0..len).map(|j| (i / inner * len + j) * inner + i % inner).collect()))
    }

    fn place_of(&self) -> Option<Stage> {
        let most = self.n.op == "ArgMax";
        let (x, read) = self.line(self.n.int("axis", 0))?;
        let (x2, r2) = (x.clone(), read.clone());
        let f = if most { "y = \\arg\\max_j x_j" } else { "y = \\arg\\min_j x_j" };
        Some(self.stage(if most { tr("Where is the largest?") } else { tr("Where is the smallest?") }, tr("The answer is not the value but its place in the list, counted from 0."), f, "probability", tr("the winning place")).input(self.parts(0, &x, "x", tr("the line of values"), read)).calc(move |i, k| {
            let v: Vec<f64> = r2(i).iter().filter_map(|&p| x2.data.get(p)).map(|v| if most { *v as f64 } else { -*v as f64 }).collect();
            let best = (0..v.len()).fold(0, |b, j| if v[j] > v[b] { j } else { b });
            // The winner and the runners-up; the place is the winner's.
            let mut o: Vec<usize> = (0..v.len()).filter(|j| *j != best).collect();
            o.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
            o.truncate(k.clamp(1, 4));
            let args = std::iter::once(best).chain(o).map(|j| at(format!("x_{{{j}}}"), if most { v[j] } else { -v[j] }, 0, j)).chain([var("j", best as f64)]).collect();
            Some(ex::fun("\\operatorname{place}", |v| v[v.len() - 1], args))
        }))
    }

    fn squares(&self) -> Option<Stage> {
        let axes = self.n.ints("axes").or_else(|| self.get(1).map(|t| t.ints()))?;
        let &[axis] = axes.as_slice() else { return None };
        let (x, read) = self.line(axis)?;
        let (x2, r2) = (x.clone(), read.clone());
        Some(self.stage(tr("Add up the squares"), tr("Every value is multiplied by itself, then all are added. Large values count far more than small ones."), "y = \\sum_j x_j^2", "distance-similarity", tr("one value per line")).motion(Motion::Terms).input(self.parts(0, &x, "x", tr("the line of values"), read)).calc(move |i, k| {
            let v: Vec<f64> = r2(i).iter().filter_map(|&p| x2.data.get(p)).map(|v| *v as f64).collect();
            Some(ex::sum_top(v.iter().map(|v| v * v).enumerate().collect(), k, |j| ex::sq(at(format!("x_{{{j}}}"), v[j], 0, j))))
        }))
    }
}
