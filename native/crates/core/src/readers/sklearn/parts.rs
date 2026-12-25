//! Small graph steps shared by the classic models in `more.rs`.

use super::*;

pub(super) type Name = String;

impl G {
    /// One standard operator with one output.
    pub(super) fn op(&mut self, op: &str, inputs: &[&str], hint: &str, attrs: Json) -> Name {
        let out = self.temp(hint);
        self.node(op, inputs, &[&out], attrs, false);
        out
    }
    pub(super) fn f(&mut self, op: &str, inputs: &[&str], hint: &str) -> Name {
        self.op(op, inputs, hint, Json::object())
    }
    pub(super) fn num(&mut self, v: f64) -> Name {
        self.constant("number", vec![1], vec![v as f32])
    }
    /// `x op v` with one number.
    pub(super) fn with(&mut self, op: &str, x: &str, v: f64, hint: &str) -> Name {
        let c = self.num(v);
        self.f(op, &[x, &c], hint)
    }
    pub(super) fn matrix(&mut self, hint: &str, rows: usize, cols: usize, v: &[f64]) -> Name {
        self.constant(hint, vec![rows as u64, cols as u64], f32s(v))
    }
    pub(super) fn float(&mut self, x: &str, hint: &str) -> Name {
        self.op("Cast", &[x], hint, obj! { "to" => 1 })
    }
    /// Columns of `x` by position.
    pub(super) fn cols(&mut self, x: &str, idx: &[usize], hint: &str) -> Name {
        let c = self.constant("columns", vec![idx.len() as u64], idx.iter().map(|&i| i as f32).collect());
        self.op("Gather", &[x, &c], hint, obj! { "axis" => 1 })
    }
    pub(super) fn concat(&mut self, parts: &[Name], hint: &str) -> Name {
        if let [one] = parts {
            return one.clone();
        }
        let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
        self.op("Concat", &refs, hint, obj! { "axis" => 1 })
    }
    pub(super) fn reshape(&mut self, x: &str, shape: &[i64], hint: &str) -> Name {
        let s = self.constant("shape", vec![shape.len() as u64], shape.iter().map(|&d| d as f32).collect());
        self.f("Reshape", &[x, &s], hint)
    }
    pub(super) fn reduce(&mut self, op: &str, x: &str, axis: i64, keep: bool, hint: &str) -> Name {
        let a = self.constant("axes", vec![1], vec![axis as f32]);
        // Before opset 18 only ReduceSum takes its axes as an input.
        let k = i64::from(keep);
        if op == "ReduceSum" {
            self.op(op, &[x, &a], hint, obj! { "keepdims" => k })
        } else {
            self.op(op, &[x], hint, obj! { "axes" => vec![axis], "keepdims" => k })
        }
    }
    pub(super) fn softmax(&mut self, x: &str, hint: &str) -> Name {
        self.op("Softmax", &[x], hint, obj! { "axis" => 1 })
    }
    pub(super) fn argmax(&mut self, x: &str, hint: &str) -> Name {
        self.op("ArgMax", &[x], hint, obj! { "axis" => 1, "keepdims" => 0 })
    }
    /// x [n, F] times coef [T, F] transposed, plus one intercept per target.
    pub(super) fn linear(&mut self, x: &str, coef: &[f64], icp: &[f64], targets: usize, hint: &str) -> Name {
        let out = self.temp(hint);
        self.node("LinearRegressor", &[x], &[&out], obj! { "coefficients" => f32s(coef), "intercepts" => f32s(icp), "targets" => targets }, true);
        out
    }
    /// Each row divided by its sum.
    pub(super) fn normalized(&mut self, x: &str, hint: &str) -> Name {
        let sum = self.reduce("ReduceSum", x, 1, true, "sum");
        self.f("Div", &[x, &sum], hint)
    }
    /// The same numbers for every row of `x`.
    pub(super) fn repeated(&mut self, x: &str, features: usize, v: &[f64], hint: &str) -> Name {
        self.linear(x, &vec![0.0; features * v.len()], v, v.len(), hint)
    }
    /// p -> [1 - p, p] for a column of probabilities.
    pub(super) fn two(&mut self, p: &str, hint: &str) -> Name {
        let one = self.num(1.0);
        let q = self.f("Sub", &[&one, p], "other");
        self.concat(&[q, p.to_string()], hint)
    }
    /// Row by example distances.
    pub(super) fn distances(&mut self, x: &str, examples: &str, metric: &str, p: f64) -> Name {
        let out = self.temp("distances");
        self.node("CDist", &[x, examples], &[&out], obj! { "metric" => metric, "p" => p }, false);
        if let Some(n) = self.nodes.last_mut() {
            n.insert("domain", "com.microsoft");
        }
        out
    }
    pub(super) fn kernel_sum(&mut self, x: &str, attrs: Json, hint: &str) -> Name {
        let out = self.temp(hint);
        self.node("KernelMachine", &[x], &[&out], attrs, false);
        if let Some(n) = self.nodes.last_mut() {
            n.insert("domain", "modeldive");
        }
        out
    }
    /// Class positions [n] to the estimator's own labels (numbers or text).
    pub(super) fn label_of(&mut self, est: &Value, index: &str, hint: &str) -> Name {
        let Some(c) = arr(est, "classes_").filter(|_| !self.plain) else { return index.to_string() };
        if !c.objects.is_empty() {
            let mut attrs = Json::object();
            let n = class_attrs(est, &mut attrs, false);
            let text = attrs.get("classlabels_strings").cloned().unwrap_or(Json::Null);
            let out = self.temp(hint);
            self.node("LabelEncoder", &[index], &[&out], obj! { "keys_int64s" => (0..n as i64).collect::<Vec<_>>(), "values_strings" => text }, true);
            return out;
        }
        let v = self.constant("classes", vec![c.values.len() as u64], f32s(&c.values));
        self.op("Gather", &[&v, index], hint, obj! { "axis" => 0 })
    }
    /// The usual pair of a classifier: the best class's label, and the scores.
    pub(super) fn classified(&mut self, est: &Value, scores: Name, width: usize, prefix: &str) -> Out {
        let i = self.argmax(&scores, &format!("{prefix}best"));
        let label = self.label_of(est, &i, &format!("{prefix}label"));
        Out { names: vec![label, scores], width }
    }
    /// 1 where the score passes `threshold`, else -1 (outlier detectors).
    pub(super) fn inlier(&mut self, score: Name, prefix: &str) -> Out {
        let zero = self.num(0.0);
        let flat = self.reshape(&score, &[-1], "score");
        let ok = self.f("GreaterOrEqual", &[&flat, &zero], "inlier");
        let (a, b) = (self.num(1.0), self.num(-1.0));
        let label = self.f("Where", &[&ok, &a, &b], &format!("{prefix}label"));
        Out { names: vec![label, score], width: 1 }
    }
}

/// Row-major [r, c] to [c, r].
pub(super) fn transposed(v: &[f64], r: usize, c: usize) -> Vec<f64> {
    (0..c).flat_map(|j| (0..r).map(move |i| v[i * c + j])).collect()
}

/// The digamma function (Bayesian mixtures).
pub(super) fn digamma(mut x: f64) -> f64 {
    let mut out = 0.0;
    while x < 10.0 {
        out -= 1.0 / x;
        x += 1.0;
    }
    let i = 1.0 / (x * x);
    out + x.ln() - 0.5 / x - i * (1.0 / 12.0 - i * (1.0 / 120.0 - i * (1.0 / 252.0 - i * (1.0 / 240.0 - i / 132.0))))
}

pub(super) fn attr(v: &Value, key: &str) -> Option<Value> {
    lookup(v, key).filter(|v| !matches!(v, Value::None))
}

pub(super) fn members(est: &Value) -> Result<Vec<Value>> {
    attr(est, "estimators_").and_then(|e| e.items()).filter(|m| !m.is_empty()).ok_or_else(|| Error::new(format!("{} without fitted estimators_", short(est))))
}

/// A list of numbers kept as an array, a list or one number.
pub(super) fn nums(v: &Value, key: &str) -> Vec<f64> {
    let Some(x) = attr(v, key) else { return Vec::new() };
    if let Some(a) = npickle::array(&x).filter(|a| !a.values.is_empty()) {
        return a.values;
    }
    x.items().map(|i| i.iter().filter_map(npickle::number).collect()).or_else(|| npickle::number(&x).map(|n| vec![n])).unwrap_or_default()
}

pub(super) fn classes(est: &Value) -> usize {
    arr(est, "classes_").map(|c| c.values.len().max(c.objects.len())).unwrap_or(0)
}

/// An array that must hold exactly `n` numbers.
pub(super) fn exact(est: &Value, key: &str, n: usize) -> Result<Vec<f64>> {
    let v = nums(est, key);
    if v.len() != n || n == 0 {
        bail!("{}: {key} holds {} numbers, expected {n}", short(est), v.len());
    }
    Ok(v)
}

/// A 2-D fitted array with `cols` columns: (rows, values).
pub(super) fn table(est: &Value, key: &str, cols: usize) -> Result<(usize, Vec<f64>)> {
    let v = nums(est, key);
    if v.is_empty() || cols == 0 || !v.len().is_multiple_of(cols) {
        bail!("{}: {key} is missing, sparse, or does not have {cols} columns", short(est));
    }
    Ok((v.len() / cols, v))
}
