//! The rest of scikit-learn's estimators: ensembles of any member, one-vs-rest and its relatives,
//! naive Bayes, neighbours, networks, Gaussian processes, mixtures, outlier detectors, clusterers.
//! Each follows scikit-learn's own `predict` / `predict_proba` / `decision_function`.

use super::parts::*;
use super::*;

const LINEAR: &[&str] = &["LogisticRegression", "LogisticRegressionCV", "LinearSVC", "SGDClassifier", "RidgeClassifier", "RidgeClassifierCV", "Perceptron", "PassiveAggressiveClassifier", "LinearDiscriminantAnalysis"];

/// A step reached by looking through pipelines, searches and pass-through wrappers.
struct At {
    est: Value,
    x: Name,
    features: usize,
    prefix: String,
}

/// The estimator a wrapper stands for.
fn inner(est: &Value) -> Option<Value> {
    match short(est).as_str() {
        "GridSearchCV" | "RandomizedSearchCV" | "HalvingGridSearchCV" | "HalvingRandomSearchCV" => attr(est, "best_estimator_"),
        "SelfTrainingClassifier" => attr(est, "estimator_").or_else(|| attr(est, "base_estimator_")),
        "RANSACRegressor" => attr(est, "estimator_"),
        "FrozenEstimator" => attr(est, "estimator"),
        _ => None,
    }
}

fn peel(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<At> {
    let mut at = At { est: est.clone(), x: x.to_string(), features, prefix: prefix.to_string() };
    for _ in 0..12 {
        if let Some(e) = inner(&at.est) {
            at.est = e;
            continue;
        }
        let Some(steps) = pipeline_steps(&at.est) else { return Ok(at) };
        let Some(((last_name, last), head)) = steps.split_last() else { bail!("an empty pipeline") };
        for (name, step) in head {
            if matches!(step, Value::None) || step.as_str() == Some("passthrough") {
                continue;
            }
            let o = lower(g, step, &at.x, at.features, &format!("{}{name}/", at.prefix))?;
            if o.names.len() != 1 {
                bail!("pipeline step {name} is not a transformer");
            }
            at.x = o.names.into_iter().next().unwrap_or_default();
            at.features = o.width;
        }
        at.prefix = format!("{}{last_name}/", at.prefix);
        at.est = last.clone();
    }
    bail!("estimators nested too deeply")
}

fn last(est: &Value, depth: usize) -> Value {
    if depth > 12 {
        return est.clone();
    }
    match inner(est).or_else(|| pipeline_steps(est)?.pop().map(|(_, e)| e)) {
        Some(e) => last(&e, depth + 1),
        None => est.clone(),
    }
}

fn is_classifier(est: &Value) -> bool {
    arr(&last(est, 0), "classes_").is_some()
}

/// Whether scikit-learn gives this estimator `predict_proba`.
fn has_proba(est: &Value, depth: usize) -> bool {
    let e = last(est, 0);
    if depth > 12 {
        return false;
    }
    let all = |e: &Value| members(e).is_ok_and(|m| m.iter().all(|m| short(m) == "_ConstantPredictor" || has_proba(m, depth + 1)));
    match short(&e).as_str() {
        "LinearSVC" | "RidgeClassifier" | "RidgeClassifierCV" | "Perceptron" | "PassiveAggressiveClassifier" | "OneVsOneClassifier" | "OutputCodeClassifier" => false,
        "SGDClassifier" => matches!(text(&e, "loss").as_deref(), Some("log_loss" | "log" | "modified_huber")),
        "SVC" | "NuSVC" => !nums(&e, "_probA").is_empty() || !nums(&e, "probA_").is_empty(),
        "OneVsRestClassifier" => all(&e),
        "VotingClassifier" => text(&e, "voting").as_deref() == Some("soft"),
        "StackingClassifier" => attr(&e, "final_estimator_").is_some_and(|f| has_proba(&f, depth + 1)),
        _ => arr(&e, "classes_").is_some(),
    }
}

/// Lower a member whose labels become class positions 0, 1, 2, …
fn member(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<Out> {
    let was = std::mem::replace(&mut g.plain, true);
    let out = lower(g, est, x, features, prefix);
    g.plain = was;
    out
}

/// `predict_proba` of a member: [n, its classes].
fn proba(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<Name> {
    if !has_proba(est, 0) {
        bail!("{} gives no probabilities", short(&last(est, 0)));
    }
    let at = peel(g, est, x, features, prefix)?;
    if short(&at.est) == "SGDClassifier" {
        let Some((d, k)) = decision(g, &at)? else { bail!("SGDClassifier without a decision") };
        let huber = text(&at.est, "loss").as_deref() == Some("modified_huber");
        return Ok(sgd_proba(g, &d, k, huber));
    }
    if short(&at.est) == "NearestCentroid" {
        let s = centroid_scores(g, &at.est, &at.x, at.features, &at.prefix)?;
        return Ok(g.softmax(&s, "probabilities"));
    }
    let o = member(g, &at.est, &at.x, at.features, &at.prefix)?;
    o.names.get(1).cloned().ok_or_else(|| Error::new(format!("{} gives no probabilities", short(&at.est))))
}

/// SGDClassifier's `predict_proba` from its decisions [n, k] (one column for two classes): a
/// sigmoid each (log loss) or (clip(d, -1, 1) + 1) / 2 (modified Huber), one-vs-rest made to sum to
/// one. Where no class has any probability, all have the same.
pub(super) fn sgd_proba(g: &mut G, d: &str, k: usize, huber: bool) -> Name {
    let p = if huber {
        let c = {
            let (lo, hi) = (g.num(-1.0), g.num(1.0));
            g.f("Clip", &[d, &lo, &hi], "clipped")
        };
        let c = g.with("Add", &c, 1.0, "clipped");
        g.with("Div", &c, 2.0, "share")
    } else {
        g.f("Sigmoid", &[d], "sigmoid")
    };
    if k == 1 {
        return g.two(&p, "probabilities");
    }
    if !huber {
        return g.normalized(&p, "probabilities");
    }
    let sum = g.reduce("ReduceSum", &p, 1, true, "sum");
    let zero = g.num(0.0);
    let none = g.f("Equal", &[&sum, &zero], "none");
    let none = g.float(&none, "none");
    let p = g.f("Add", &[&p, &none], "share");
    g.normalized(&p, "probabilities")
}

/// `decision_function`: [n, 1] for two classes, else [n, classes]. None when it has none.
fn decision(g: &mut G, at: &At) -> Result<Option<(Name, usize)>> {
    let (e, x, f, prefix) = (&at.est, at.x.as_str(), at.features, at.prefix.as_str());
    let name = short(e);
    let k = classes(e);
    let one = if k == 2 { 1 } else { k };
    if LINEAR.contains(&name.as_str()) {
        let (rows, coef) = table(e, "coef_", f)?;
        let icp = Some(nums(e, "intercept_")).filter(|v| v.len() == rows).unwrap_or_else(|| vec![0.0; rows]);
        return Ok(Some((g.linear(x, &coef, &icp, rows, "decision"), rows)));
    }
    match name.as_str() {
        "SVC" | "NuSVC" | "GradientBoostingClassifier" | "HistGradientBoostingClassifier" => {
            let was = std::mem::replace(&mut g.raw, true);
            let o = member(g, e, x, f, prefix);
            g.raw = was;
            let d = o?.names.pop().unwrap_or_default();
            if name.ends_with("SVC") && k > 2 {
                return Ok(Some((pair_scores(g, &d, k), k)));
            }
            Ok(Some((d, one)))
        }
        "AdaBoostClassifier" => adaboost(g, e, x, f, prefix).map(|d| Some((d, one))),
        "QuadraticDiscriminantAnalysis" => {
            let s = qda(g, e, x, f, prefix)?;
            Ok(Some((second_minus_first(g, s, k), one)))
        }
        "NearestCentroid" => {
            let s = centroid_scores(g, e, x, f, prefix)?;
            Ok(Some((second_minus_first(g, s, k), one)))
        }
        "OneVsOneClassifier" => {
            let s = one_vs_one(g, e, x, f, prefix)?;
            Ok(Some((if k == 2 { g.cols(&s, &[1], "decision") } else { s }, one)))
        }
        "BaggingClassifier" | "OneVsRestClassifier" => {
            let list = members(e)?;
            let mut parts = Vec::new();
            for (i, m) in list.iter().enumerate() {
                let xi = if name.starts_with('B') { subset(g, e, x, f, i) } else { (x.to_string(), f) };
                if short(m) == "_ConstantPredictor" {
                    return Ok(None);
                }
                let a = peel(g, m, &xi.0, xi.1, &format!("{prefix}{i}/"))?;
                let Some((d, _)) = decision(g, &a)? else { return Ok(None) };
                parts.push(d);
            }
            if name.starts_with('O') {
                return Ok(Some((g.concat(&parts, "decision"), if parts.len() == 1 { 1 } else { k })));
            }
            let w = vec![1.0 / parts.len() as f64; parts.len()];
            Ok(Some((weighted(g, &parts, &w, "decision"), one)))
        }
        "StackingClassifier" => {
            let (meta, width) = stacked(g, e, x, f, prefix)?;
            let Some(fin) = attr(e, "final_estimator_") else { return Ok(None) };
            let a = peel(g, &fin, &meta, width, &format!("{prefix}final/"))?;
            decision(g, &a)
        }
        _ => Ok(None),
    }
}

fn second_minus_first(g: &mut G, s: Name, k: usize) -> Name {
    if k != 2 {
        return s;
    }
    let (a, b) = (g.cols(&s, &[0], "first"), g.cols(&s, &[1], "second"));
    g.f("Sub", &[&b, &a], "decision")
}

/// One number per row for the second class, and where "yes" begins (scikit-learn's _predict_binary).
fn yes(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<(Name, f64)> {
    if short(est) == "_ConstantPredictor" {
        let y = nums(est, "y_").first().copied().unwrap_or(0.0);
        return Ok((g.repeated(x, features, &[y], "constant"), 0.0));
    }
    if !is_classifier(est) {
        let o = lower(g, est, x, features, prefix)?;
        return Ok((o.names.into_iter().next().unwrap_or_default(), 0.5));
    }
    let at = peel(g, est, x, features, prefix)?;
    if let Some((d, _)) = decision(g, &at)? {
        return Ok((d, 0.0));
    }
    let p = proba(g, &at.est, &at.x, at.features, &at.prefix)?;
    Ok((g.cols(&p, &[1], "second"), 0.5))
}

/// sum of weight * part, for parts of one shape.
fn weighted(g: &mut G, parts: &[Name], w: &[f64], hint: &str) -> Name {
    let scaled: Vec<Name> = parts.iter().zip(w).map(|(p, &w)| if w == 1.0 { p.clone() } else { g.with("Mul", p, w, "share") }).collect();
    let refs: Vec<&str> = scaled.iter().map(String::as_str).collect();
    g.f("Sum", &refs, hint)
}

/// The columns one member of a bagging ensemble looks at.
fn subset(g: &mut G, est: &Value, x: &str, features: usize, i: usize) -> (Name, usize) {
    let idx = attr(est, "estimators_features_").and_then(|f| f.items()).and_then(|f| f.get(i).and_then(npickle::array)).map(|a| a.values).unwrap_or_default();
    let idx: Vec<usize> = idx.iter().map(|&v| v.max(0.0) as usize).filter(|&v| v < features).collect();
    if idx.is_empty() || idx.iter().copied().eq(0..features) {
        return (x.to_string(), features);
    }
    let n = idx.len();
    (g.cols(x, &idx, "chosen"), n)
}

/// A member that saw only some classes: its columns put back among all `k`.
fn spread(g: &mut G, p: Name, m: &Value, k: usize) -> Name {
    let own = nums(&last(m, 0), "classes_");
    if own.len() == k || own.is_empty() || own.iter().any(|&c| c < 0.0 || c as usize >= k) {
        return p;
    }
    let mut t = vec![0.0; own.len() * k];
    own.iter().enumerate().for_each(|(i, &c)| t[i * k + c as usize] = 1.0);
    let t = g.matrix("places", own.len(), k, &t);
    g.f("MatMul", &[&p, &t], "spread")
}

/// Class positions [n] to [n, k] with a one in each row.
fn hot(g: &mut G, index: &str, k: usize) -> Name {
    let i = g.reshape(index, &[-1, 1], "index");
    let all: Vec<f64> = (0..k).map(|c| c as f64).collect();
    let all = g.matrix("positions", 1, k, &all);
    let eq = g.f("Equal", &[&i, &all], "chosen");
    g.float(&eq, "chosen")
}

/// Votes and confidences of every pair of classes to one score per class.
fn ovr(g: &mut G, won: &str, conf: &str, k: usize) -> Name {
    let pairs: Vec<(usize, usize)> = (0..k).flat_map(|i| (i + 1..k).map(move |j| (i, j))).collect();
    let (mut sign, mut base) = (vec![0.0; pairs.len() * k], vec![0.0; k]);
    for (p, &(i, j)) in pairs.iter().enumerate() {
        sign[p * k + i] = -1.0;
        sign[p * k + j] = 1.0;
        base[i] += 1.0;
    }
    let sign = g.matrix("pairs", pairs.len(), k, &sign);
    let votes = g.f("MatMul", &[won, &sign], "votes");
    let base = g.matrix("votes", 1, k, &base);
    let votes = g.f("Add", &[&votes, &base], "votes");
    let sum = g.f("MatMul", &[conf, &sign], "confidence");
    let size = g.f("Abs", &[&sum], "size");
    let size = g.with("Add", &size, 1.0, "size");
    let size = g.with("Mul", &size, 3.0, "size");
    let part = g.f("Div", &[&sum, &size], "tie");
    g.f("Add", &[&votes, &part], "scores")
}

/// `ovr` where a pair is won by the sign of its decision (SVC).
pub(super) fn pair_scores(g: &mut G, d: &str, k: usize) -> Name {
    let zero = g.num(0.0);
    let won = g.f("Greater", &[d, &zero], "won");
    let won = g.float(&won, "won");
    ovr(g, &won, d, k)
}

/// [-d, d] for two classes, the scores themselves for more.
pub(super) fn both(g: &mut G, d: Name, k: usize) -> Name {
    if k != 2 {
        return d;
    }
    let other = g.f("Neg", &[&d], "other");
    g.concat(&[other, d], "scores")
}

fn one_vs_one(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Name> {
    if attr(est, "pairwise_indices_").is_some() {
        bail!("OneVsOneClassifier over a precomputed kernel needs the training rows");
    }
    let k = classes(est);
    let list = members(est)?;
    if k < 2 || list.len() != k * (k - 1) / 2 {
        bail!("OneVsOneClassifier: {} members for {k} classes", list.len());
    }
    let (mut won, mut conf) = (Vec::new(), Vec::new());
    for (i, m) in list.iter().enumerate() {
        let (s, t) = yes(g, m, x, f, &format!("{prefix}{i}/"))?;
        let t = g.num(t);
        let w = g.f("Greater", &[&s, &t], "won");
        won.push(g.float(&w, "won"));
        conf.push(s);
    }
    let (won, conf) = (g.concat(&won, "won"), g.concat(&conf, "confidence"));
    Ok(ovr(g, &won, &conf, k))
}

fn adaboost(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Name> {
    if text(est, "algorithm").as_deref() == Some("SAMME.R") {
        bail!("AdaBoost saved with the old SAMME.R rule is not supported; fit it again with a current scikit-learn");
    }
    let (list, k) = (members(est)?, classes(est));
    let w = nums(est, "estimator_weights_");
    let total: f64 = w.iter().sum();
    if w.len() < list.len() || k < 2 || total == 0.0 {
        bail!("AdaBoost: weights do not match its {} members", list.len());
    }
    // Every member votes +w for its class and -w / (k - 1) for the others.
    let all = nums(est, "classes_");
    let mut parts = Vec::new();
    for (i, m) in list.iter().enumerate() {
        let o = member(g, m, x, f, &format!("{prefix}{i}/"))?;
        let h = hot(g, &o.names[0], classes(&last(m, 0)).max(1));
        // Members keep the original labels: find each among this ensemble's.
        let own = nums(&last(m, 0), "classes_");
        parts.push(if own.len() == k || own.is_empty() {
            h
        } else {
            let mut t = vec![0.0; own.len() * k];
            for (r, c) in own.iter().enumerate() {
                if let Some(p) = all.iter().position(|a| a == c) {
                    t[r * k + p] = 1.0;
                }
            }
            let t = g.matrix("places", own.len(), k, &t);
            g.f("MatMul", &[&h, &t], "spread")
        });
    }
    let w: Vec<f64> = w[..list.len()].iter().map(|w| w / total).collect();
    let rest = -w.iter().sum::<f64>() / (k - 1) as f64;
    let sum = weighted(g, &parts, &w, "votes");
    let sum = g.with("Mul", &sum, 1.0 + 1.0 / (k - 1) as f64, "votes");
    let d = g.with("Add", &sum, rest, "decision");
    if k > 2 {
        return Ok(d);
    }
    let (a, b) = (g.cols(&d, &[0], "first"), g.cols(&d, &[1], "second"));
    Ok(g.f("Sub", &[&b, &a], "decision"))
}

fn qda(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Name> {
    let k = classes(est);
    let (means, priors) = (exact(est, "means_", k * f)?, exact(est, "priors_", k)?);
    let list = |key: &str| attr(est, key).and_then(|v| v.items()).map(|v| v.iter().filter_map(npickle::array).collect::<Vec<_>>()).unwrap_or_default();
    let (rot, scale) = (list("rotations_"), list("scalings_"));
    if rot.len() != k || scale.len() != k {
        bail!("QuadraticDiscriminantAnalysis without its rotations");
    }
    let mut parts = Vec::new();
    for c in 0..k {
        let (r, s) = (&rot[c].values, &scale[c].values);
        if s.is_empty() || r.len() != f * s.len() {
            bail!("QuadraticDiscriminantAnalysis: class {c} has a rotation of the wrong size");
        }
        let turned: Vec<f64> = r.iter().enumerate().map(|(i, v)| v / s[i % s.len()].sqrt()).collect();
        let d = g.binary("Sub", x, &format!("{prefix}centred"), &means[c * f..(c + 1) * f]);
        let m = g.matrix("rotation", f, s.len(), &turned);
        let z = g.f("MatMul", &[&d, &m], "turned");
        let z = g.reduce("ReduceSumSquare", &z, 1, true, "distance");
        let z = g.with("Mul", &z, -0.5, "distance");
        parts.push(g.with("Add", &z, priors[c].ln() - 0.5 * s.iter().map(|v| v.ln()).sum::<f64>(), "score"));
    }
    Ok(g.concat(&parts, &format!("{prefix}scores")))
}

fn centroid_scores(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Name> {
    let k = classes(est);
    let centres = exact(est, "centroids_", k * f)?;
    let way = text(est, "metric").unwrap_or_else(|| "euclidean".into());
    let (prior, std) = (nums(est, "class_prior_"), nums(est, "within_class_std_dev_"));
    if prior.len() != k || std.len() != f {
        // Saved by an older scikit-learn: only the distances.
        let c = g.matrix(&format!("{prefix}centroids"), k, f, &centres);
        let d = g.distances(x, &c, &way, 2.0);
        return Ok(g.f("Neg", &[&d], "closeness"));
    }
    let s: Vec<f64> = std.iter().map(|&v| if v == 0.0 { 1.0 } else { v }).collect();
    let scaled: Vec<f64> = centres.iter().enumerate().map(|(i, v)| v / s[i % f]).collect();
    let xs = g.binary("Div", x, "scaled", &s);
    let c = g.matrix(&format!("{prefix}centroids"), k, f, &scaled);
    let d = g.distances(&xs, &c, &way, 2.0);
    let d = g.f("Mul", &[&d, &d], "squared");
    let d = g.f("Neg", &[&d], "closeness");
    let p: Vec<f64> = prior.iter().map(|p| 2.0 * p.ln()).collect();
    Ok(g.binary("Add", &d, "scores", &p))
}

/// Equal classes: the closest centre wins. Otherwise the scores decide.
fn centroid(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let k = classes(est);
    let s = centroid_scores(g, est, x, f, prefix)?;
    let prior = nums(est, "class_prior_");
    // An older file has distances only; otherwise the scores become probabilities.
    let scores = if prior.is_empty() { s } else { g.softmax(&s, &format!("{prefix}probabilities")) };
    let even = prior.iter().all(|p| (p - 1.0 / k as f64).abs() <= 1e-8 + 1e-5 / k as f64);
    if !even {
        return Ok(g.classified(est, scores, k, prefix));
    }
    let way = text(est, "metric").unwrap_or_else(|| "euclidean".into());
    let c = g.matrix("centroids", k, f, &exact(est, "centroids_", k * f)?);
    let near = g.distances(x, &c, &way, 2.0);
    let i = g.op("ArgMin", &[&near], "closest", obj! { "axis" => 1, "keepdims" => 0 });
    let label = g.label_of(est, &i, &format!("{prefix}label"));
    Ok(Out { names: vec![label, scores], width: k })
}

/// What the first layer of a stack hands to the last estimator.
fn stacked(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<(Name, usize)> {
    let list = members(est)?;
    let how: Vec<String> = attr(est, "stack_method_").and_then(|v| v.items()).map(|v| v.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let k = classes(est);
    let (mut parts, mut width) = (Vec::new(), 0);
    for (i, m) in list.iter().enumerate() {
        let pre = format!("{prefix}{i}/");
        match how.get(i).map(String::as_str) {
            Some("predict_proba") => {
                let p = proba(g, m, x, f, &pre)?;
                parts.push(if k == 2 { g.cols(&p, &[1], "second") } else { p });
                width += if k == 2 { 1 } else { k };
            }
            Some("decision_function") => {
                let at = peel(g, m, x, f, &pre)?;
                let Some((d, w)) = decision(g, &at)? else { bail!("{} gives no decision", short(&at.est)) };
                parts.push(d);
                width += w;
            }
            _ => {
                let o = lower(g, m, x, f, &pre)?;
                parts.push(g.reshape(&o.names[0], &[-1, 1], "prediction"));
                width += 1;
            }
        }
    }
    if lookup(est, "passthrough").is_some_and(|v| matches!(v, Value::Bool(true))) {
        parts.push(x.to_string());
        width += f;
    }
    Ok((g.concat(&parts, "stacked"), width))
}

/// The distance a neighbour model was fitted with.
fn metric(est: &Value) -> Result<(String, f64)> {
    let m = text(est, "effective_metric_").or_else(|| text(est, "metric")).unwrap_or_else(|| "minkowski".into());
    let p = attr(est, "effective_metric_params_").and_then(|d| num(&d, "p")).or_else(|| num(est, "p")).unwrap_or(2.0);
    let m = match m.as_str() {
        "l1" | "cityblock" | "manhattan" => "manhattan",
        "l2" | "euclidean" => "euclidean",
        "infinity" | "chebyshev" => "chebyshev",
        "minkowski" if p == 2.0 => "euclidean",
        "minkowski" if p == 1.0 => "manhattan",
        "minkowski" if p.is_infinite() => "chebyshev",
        "minkowski" | "cosine" | "sqeuclidean" => m.as_str(),
        other => bail!("{}: distance {other} is not supported", short(est)),
    };
    Ok((m.to_string(), p))
}

/// Closest stored rows: (distances, positions), both [n, count].
fn nearest(g: &mut G, x: &str, rows: &str, m: &(String, f64), count: usize) -> (Name, Name) {
    let d = g.distances(x, rows, &m.0, m.1);
    let k = g.num(count as f64);
    let (v, i) = (g.temp("near"), g.temp("neighbours"));
    g.node("TopK", &[&d, &k], &[&v, &i], obj! { "axis" => 1, "largest" => 0, "sorted" => 1 }, false);
    (v, i)
}

/// 1 / distance, or only the exact matches when a row has any.
fn closeness(g: &mut G, d: &str) -> Name {
    let zero = g.num(0.0);
    let same = g.f("Equal", &[d, &zero], "same");
    let same = g.float(&same, "same");
    let any = g.reduce("ReduceMax", &same, 1, true, "any");
    let inv = g.f("Reciprocal", &[d], "closeness");
    g.f("Where", &[&any, &same, &inv], "weights")
}

fn neighbours(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let name = short(est);
    let (m, rows) = table(est, "_fit_X", f)?;
    let way = metric(est)?;
    let by_distance = match attr(est, "weights") {
        None => false,
        Some(w) => match w.as_str() {
            Some("uniform") => false,
            Some("distance") => true,
            _ => bail!("{name}: weights from a Python function are not supported (code is never run)"),
        },
    };
    let k = classes(est);
    let classifier = name.ends_with("Classifier");
    let y = nums(est, "_y");
    let width = if classifier { k } else { y.len() / m.max(1) };
    if y.is_empty() || !y.len().is_multiple_of(m) || width == 0 || classifier && y.len() != m {
        bail!("{name}: more than one label per row is not supported");
    }
    // One row of targets per example: a one-hot class, or the values to average.
    let target: Vec<f64> = if classifier { y.iter().flat_map(|&c| (0..k).map(move |j| f64::from(j as f64 == c))).collect() } else { y };
    if let Some(a) = arr(est, "_fit_X") {
        g.publish(prefix, "examples", &a);
    }
    let stored = g.matrix(&format!("{prefix}examples"), m, f, &rows);
    let target = g.matrix(&format!("{prefix}answers"), m, width, &target);
    let scores = if name.starts_with("Radius") {
        let d = g.distances(x, &stored, &way.0, way.1);
        let r = g.num(num(est, "radius").unwrap_or(1.0));
        let near = g.f("LessOrEqual", &[&d, &r], "near");
        let near = g.float(&near, "near");
        let w = if by_distance {
            // Exact matches count alone; every other stored row in reach by its closeness.
            let c = closeness(g, &d);
            g.f("Mul", &[&c, &near], "weights")
        } else {
            near
        };
        let sum = g.f("MatMul", &[&w, &target], "sum");
        let total = g.reduce("ReduceSum", &w, 1, true, "total");
        g.f("Div", &[&sum, &total], &format!("{prefix}scores"))
    } else {
        let count = (num(est, "n_neighbors").unwrap_or(5.0).max(1.0) as usize).min(m);
        let (d, i) = nearest(g, x, &stored, &way, count);
        let picked = g.op("Gather", &[&target, &i], "answers", obj! { "axis" => 0 });
        if by_distance {
            let w = closeness(g, &d);
            let w = g.normalized(&w, "weights");
            let w = g.reshape(&w, &[-1, count as i64, 1], "weights");
            let part = g.f("Mul", &[&picked, &w], "part");
            g.reduce("ReduceSum", &part, 1, false, &format!("{prefix}scores"))
        } else {
            g.reduce("ReduceMean", &picked, 1, false, &format!("{prefix}scores"))
        }
    };
    if !classifier {
        return Ok(Out { names: vec![scores], width });
    }
    if !name.starts_with("Radius") {
        return Ok(g.classified(est, scores, k, prefix));
    }
    // No stored row in reach: the outlier label, or no answer at all (NaN).
    let o = g.classified(est, scores.clone(), k, prefix);
    if arr(est, "classes_").is_some_and(|c| !c.objects.is_empty()) {
        return Ok(o);
    }
    let first = g.cols(&scores, &[0], "first");
    let first = g.reshape(&first, &[-1], "first");
    let empty = g.f("IsNaN", &[&first], "alone");
    let outlier = g.num(nums(est, "outlier_label_").first().copied().unwrap_or(f64::NAN));
    let label = g.f("Where", &[&empty, &outlier, &o.names[0]], &format!("{prefix}label"));
    Ok(Out { names: vec![label, scores], width: k })
}

/// The closest of some centres: [n] positions and [n, k] distances.
fn closest(g: &mut G, est: &Value, key: &str, x: &str, f: usize, prefix: &str) -> Result<(Name, Name, usize)> {
    let (k, c) = table(est, key, f)?;
    if let Some(a) = arr(est, key) {
        g.publish(prefix, key, &a);
    }
    let c = g.matrix(&format!("{prefix}centres"), k, f, &c);
    let d = g.distances(x, &c, "euclidean", 2.0);
    let i = g.op("ArgMin", &[&d], "label", obj! { "axis" => 1, "keepdims" => 0 });
    Ok((i, d, k))
}

/// The tree of splits BisectingKMeans made, followed from its root.
fn bisecting(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let root = attr(est, "_bisecting_tree").ok_or_else(|| Error::new("BisectingKMeans without its tree"))?;
    let mean = Some(nums(est, "_X_mean")).filter(|m| m.len() == f).unwrap_or_else(|| vec![0.0; f]);
    // Leaves with the turns that lead to them; inner nodes with their two centres.
    let (mut leaves, mut inner, mut centres) = (Vec::new(), 0usize, Vec::new());
    let mut open = vec![(root, Vec::<(usize, bool)>::new())];
    while let Some((node, turns)) = open.pop() {
        if inner + leaves.len() > 20_000 || turns.len() > 2_000 {
            bail!("BisectingKMeans: the tree is too large");
        }
        let (Some(l), Some(r)) = (attr(&node, "left"), attr(&node, "right")) else {
            leaves.push((num(&node, "label").unwrap_or(0.0), turns));
            continue;
        };
        for side in [&l, &r] {
            centres.extend(exact(side, "center", f)?.iter().zip(&mean).map(|(c, m)| c + m));
        }
        let go = |left| turns.iter().copied().chain([(inner, left)]).collect();
        open.push((l, go(true)));
        open.push((r, go(false)));
        inner += 1;
    }
    let (_, dist, k) = closest(g, est, "cluster_centers_", x, f, prefix)?;
    if inner == 0 {
        let zero = g.repeated(x, f, &[0.0], "label");
        return Ok(Out { names: vec![g.reshape(&zero, &[-1], "label"), dist], width: k });
    }
    let c = g.matrix("split centres", 2 * inner, f, &centres);
    let d = g.distances(x, &c, "sqeuclidean", 2.0);
    let (l, r) = (g.cols(&d, &(0..inner).map(|i| 2 * i).collect::<Vec<_>>(), "left"), g.cols(&d, &(0..inner).map(|i| 2 * i + 1).collect::<Vec<_>>(), "right"));
    let left = g.f("LessOrEqual", &[&l, &r], "go left");
    let left = g.float(&left, "go left");
    // A leaf is reached when all its turns agree: turns taken minus turns needed is zero.
    leaves.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut sign, mut base) = (vec![0.0; inner * leaves.len()], vec![0.0; leaves.len()]);
    for (j, (_, turns)) in leaves.iter().enumerate() {
        for &(i, to_left) in turns {
            sign[i * leaves.len() + j] = if to_left { 1.0 } else { -1.0 };
            base[j] -= f64::from(to_left);
        }
    }
    let sign = g.matrix("turns", inner, leaves.len(), &sign);
    let sum = g.f("MatMul", &[&left, &sign], "turns");
    let sum = g.binary("Add", &sum, "turns", &base);
    let at = g.argmax(&sum, "leaf");
    let ids = g.constant("labels", vec![leaves.len() as u64], leaves.iter().map(|l| l.0 as f32).collect());
    let label = g.op("Gather", &[&ids, &at], &format!("{prefix}label"), obj! { "axis" => 0 });
    Ok(Out { names: vec![label, dist], width: k })
}

/// A Gaussian-process kernel object as a small tree.
fn gp_kernel(k: &Value, depth: usize) -> Result<Json> {
    if depth > 20 {
        bail!("kernels nested too deeply");
    }
    let sub = |key: &str| attr(k, key).ok_or_else(|| Error::new(format!("a kernel without {key}"))).and_then(|v| gp_kernel(&v, depth + 1));
    let n = |key: &str| num(k, key).unwrap_or(1.0);
    let kind = short(k);
    Ok(match kind.as_str() {
        "Sum" => obj! { "kind" => "sum", "a" => sub("k1")?, "b" => sub("k2")? },
        "Product" => obj! { "kind" => "product", "a" => sub("k1")?, "b" => sub("k2")? },
        "Exponentiation" => obj! { "kind" => "power", "a" => sub("kernel")?, "exponent" => n("exponent") },
        "ConstantKernel" => obj! { "kind" => "constant", "value" => n("constant_value") },
        "WhiteKernel" => obj! { "kind" => "white", "value" => n("noise_level") },
        "RBF" => obj! { "kind" => "gp_rbf", "length" => nums(k, "length_scale") },
        "Matern" => match num(k, "nu") {
            Some(v) if v.is_infinite() => obj! { "kind" => "gp_rbf", "length" => nums(k, "length_scale") },
            Some(v) if [0.5, 1.5, 2.5].contains(&v) => obj! { "kind" => "matern", "nu" => v, "length" => nums(k, "length_scale") },
            v => bail!("a Matern kernel with nu {} is not supported", v.unwrap_or(f64::NAN)),
        },
        "RationalQuadratic" => obj! { "kind" => "rational", "alpha" => n("alpha"), "value" => n("length_scale") },
        "ExpSineSquared" => obj! { "kind" => "periodic", "period" => n("periodicity"), "value" => n("length_scale") },
        "DotProduct" => obj! { "kind" => "dot", "value" => n("sigma_0") },
        other => bail!("Gaussian-process kernel {other} is not supported"),
    })
}

/// The probability of the second class from one binary Gaussian process (Laplace).
fn gp_binary(g: &mut G, e: &Value, x: &str, f: usize, prefix: &str) -> Result<Name> {
    let (m, rows) = table(e, "X_train_", f)?;
    let (y, pi) = (exact(e, "y_train_", m)?, exact(e, "pi_", m)?);
    let w: Vec<f64> = y.iter().zip(&pi).map(|(y, p)| y - p).collect();
    let kernel = attr(e, "kernel_").ok_or_else(|| Error::new("a Gaussian process without kernel_"))?;
    let attrs = obj! { "kernel" => gp_kernel(&kernel, 0)?, "examples" => rows, "weights" => w, "targets" => 1, "root" => exact(e, "W_sr_", m)?, "cholesky" => exact(e, "L_", m * m)? };
    Ok(g.kernel_sum(x, attrs, &format!("{prefix}probability")))
}

/// log p(x | component) + log weight: [n, components].
fn mixture(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<(Name, usize)> {
    let (k, means) = table(est, "means_", f)?;
    let kind = text(est, "covariance_type").unwrap_or_else(|| "full".into());
    let chol = exact(est, "precisions_cholesky_", match kind.as_str() { "full" => k * f * f, "tied" => f * f, "diag" => k * f, _ => k })?;
    let bayes = short(est).starts_with("Bayesian");
    let log_weight: Vec<f64> = if !bayes {
        exact(est, "weights_", k)?.iter().map(|w| w.ln()).collect()
    } else if text(est, "weight_concentration_prior_type").as_deref() == Some("dirichlet_distribution") {
        let w = exact(est, "weight_concentration_", k)?;
        let all = digamma(w.iter().sum());
        w.iter().map(|&w| digamma(w) - all).collect()
    } else {
        let w = attr(est, "weight_concentration_").and_then(|v| v.items()).unwrap_or_default();
        let part = |i: usize| w.get(i).and_then(npickle::array).map(|a| a.values).filter(|v| v.len() == k).ok_or_else(|| Error::new("BayesianGaussianMixture without weight_concentration_"));
        let (a, b) = (part(0)?, part(1)?);
        let mut before = 0.0;
        a.iter().zip(&b).map(|(&a, &b)| {
            let all = digamma(a + b);
            let v = digamma(a) - all + before;
            before += digamma(b) - all;
            v
        }).collect()
    };
    let mut parts = Vec::new();
    for c in 0..k {
        let centred = g.binary("Sub", x, &format!("{prefix}centred"), &means[c * f..(c + 1) * f]);
        let (z, log_det) = match kind.as_str() {
            "full" | "tied" => {
                let p = if kind == "tied" { &chol[..] } else { &chol[c * f * f..(c + 1) * f * f] };
                let m = g.matrix("precision", f, f, p);
                (g.f("MatMul", &[&centred, &m], "standard"), (0..f).map(|i| p[i * f + i].ln()).sum::<f64>())
            }
            "diag" => {
                let p = &chol[c * f..(c + 1) * f];
                (g.binary("Mul", &centred, "standard", p), p.iter().map(|v| v.ln()).sum())
            }
            _ => (g.with("Mul", &centred, chol[c], "standard"), f as f64 * chol[c].ln()),
        };
        let mut at = log_det - 0.5 * f as f64 * (2.0 * std::f64::consts::PI).ln() + log_weight[c];
        if bayes {
            // One number for all components when they share a covariance.
            let own = |key: &str| nums(est, key).get(if nums(est, key).len() == 1 { 0 } else { c }).copied().ok_or_else(|| Error::new(format!("BayesianGaussianMixture without {key}")));
            let (nu, mp) = (own("degrees_of_freedom_")?, own("mean_precision_")?);
            let lambda = f as f64 * 2f64.ln() + (0..f).map(|i| digamma(0.5 * (nu - i as f64))).sum::<f64>();
            at += 0.5 * (lambda - f as f64 / mp) - 0.5 * f as f64 * nu.ln();
        }
        let sq = g.reduce("ReduceSumSquare", &z, 1, true, "distance");
        let sq = g.with("Mul", &sq, -0.5, "distance");
        parts.push(g.with("Add", &sq, at, "log probability"));
    }
    Ok((g.concat(&parts, "log probability"), k))
}

/// How many steps an average search takes among `n` rows (isolation forests).
fn average_path(n: f64) -> f64 {
    if n <= 1.0 {
        0.0
    } else if n <= 2.0 {
        1.0
    } else {
        2.0 * ((n - 1.0).ln() + std::f64::consts::EULER_GAMMA) - 2.0 * (n - 1.0) / n
    }
}

fn isolation(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let list = members(est)?;
    let chosen = attr(est, "estimators_features_").and_then(|v| v.items()).unwrap_or_default();
    let mut t = Trees::default();
    for (k, m) in list.iter().enumerate() {
        let tree = lookup(m, "tree_").ok_or_else(|| Error::new("a tree without tree_"))?;
        let nodes = arr(&tree, "nodes").filter(|a| !a.fields.is_empty()).ok_or_else(|| Error::new("tree_.nodes is not a record array"))?;
        let get = |f: &str| nodes.field(f).ok_or_else(|| Error::new(format!("tree_.nodes has no field {f}")));
        let (left, right, feature, thr, size) = (get("left_child")?, get("right_child")?, get("feature")?, get("threshold")?, get("n_node_samples")?);
        let n = left.len();
        if n == 0 || t.nodes() + n > MAX_TREE_NODES || [&right, &feature, &thr, &size].iter().any(|v| v.len() != n) {
            bail!("an isolation tree's node fields disagree");
        }
        let own = chosen.get(k).and_then(npickle::array).map(|a| a.values).unwrap_or_default();
        // Depth first from the root: each node is met once in a real tree.
        let mut depth = vec![usize::MAX; n];
        let mut open = vec![(0usize, 0usize)];
        while let Some((i, d)) = open.pop() {
            if depth[i] != usize::MAX {
                bail!("an isolation tree that loops");
            }
            depth[i] = d;
            if left[i] < 0.0 || right[i] < 0.0 {
                t.leaf(k, i, &[(0, d as f64 + average_path(size[i]))]);
                continue;
            }
            let (l, r) = (left[i] as usize, right[i] as usize);
            if l >= n || r >= n {
                bail!("a tree node points outside the tree");
            }
            let c = feature[i].max(0.0) as usize;
            let c = own.get(c).map_or(c, |&v| v.max(0.0) as usize);
            if c >= f {
                bail!("an isolation tree reads column {c} of {f}");
            }
            t.branch(k, i, c, thr[i], "BRANCH_LEQ", l, r, false, 0.0);
            open.push((l, d + 1));
            open.push((r, d + 1));
        }
    }
    let scale = list.len() as f64 * average_path(num(est, "_max_samples").or_else(|| num(est, "max_samples_")).unwrap_or(256.0));
    let offset = num(est, "offset_").unwrap_or(-0.5);
    let depths = finish_trees(g, est, x, t, false, 1, "NONE", vec![], prefix)?.names.remove(0);
    // decision = -2^(-depths / scale) - offset
    let e = g.with("Mul", &depths, if scale > 0.0 { -2f64.ln() / scale } else { 0.0 }, "exponent");
    let s = g.f("Exp", &[&e], "anomaly");
    let s = g.f("Neg", &[&s], "anomaly");
    let s = g.with("Sub", &s, offset, &format!("{prefix}decision"));
    Ok(g.inlier(s, prefix))
}

/// A line through sorted points: y at x [n, 1]. Outside the points: the end value, or NaN.
fn interpolate(g: &mut G, x: &str, xs: &[f64], ys: &[f64], clip: bool, hint: &str) -> Result<Name> {
    let m = xs.len();
    if m == 0 || ys.len() != m {
        bail!("IsotonicRegression without its points");
    }
    if m == 1 {
        return Ok(g.repeated(x, 1, ys, hint));
    }
    let v = |v: Vec<f64>| -> Vec<f32> { f32s(&v) };
    let points = g.matrix("points", 1, m, xs);
    let above = g.f("Greater", &[x, &points], "above");
    let above = g.float(&above, "above");
    let count = g.reduce("ReduceSum", &above, 1, true, "count");
    let (lo, hi) = (g.num(1.0), g.num((m - 1) as f64));
    let at = g.f("Clip", &[&count, &lo, &hi], "segment");
    let slope = (1..m).map(|i| if xs[i] > xs[i - 1] { (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]) } else { 0.0 });
    let slope = g.constant("slopes", vec![m as u64], v(std::iter::once(0.0).chain(slope).collect()));
    let x0 = g.constant("starts", vec![m as u64], v(std::iter::once(0.0).chain(xs[..m - 1].iter().copied()).collect()));
    let y0 = g.constant("starts", vec![m as u64], v(std::iter::once(0.0).chain(ys[..m - 1].iter().copied()).collect()));
    let mut pick = |c: &str| g.op("Gather", &[c, &at], "segment", obj! { "axis" => 0 });
    let (s, x0, y0) = (pick(&slope), pick(&x0), pick(&y0));
    let (first, end) = (g.num(xs[0]), g.num(xs[m - 1]));
    let inside = g.f("Clip", &[x, &first, &end], "inside");
    let dx = g.f("Sub", &[&inside, &x0], "step");
    let dy = g.f("Mul", &[&dx, &s], "rise");
    let y = g.f("Add", &[&y0, &dy], hint);
    if clip {
        return Ok(y);
    }
    let ok = g.f("Equal", &[&inside, x], "inside");
    let nan = g.num(f64::NAN);
    Ok(g.f("Where", &[&ok, &y, &nan], hint))
}

/// One column of scores through a fitted calibrator.
fn calibrate(g: &mut G, c: &Value, p: &str) -> Result<Name> {
    match short(c).as_str() {
        "_SigmoidCalibration" => {
            let (a, b) = (num(c, "a_").unwrap_or(0.0), num(c, "b_").unwrap_or(0.0));
            let z = g.with("Mul", p, -a, "calibrated");
            let z = g.with("Add", &z, -b, "calibrated");
            Ok(g.f("Sigmoid", &[&z], "calibrated"))
        }
        "IsotonicRegression" => interpolate(g, p, &nums(c, "X_thresholds_"), &nums(c, "y_thresholds_"), text(c, "out_of_bounds").as_deref() == Some("clip"), "calibrated"),
        other => bail!("calibration by {other} is not supported"),
    }
}

fn calibrated(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let k = classes(est);
    let list = attr(est, "calibrated_classifiers_").and_then(|v| v.items()).filter(|v| !v.is_empty()).ok_or_else(|| Error::new("CalibratedClassifierCV without calibrated_classifiers_"))?;
    let mut parts = Vec::new();
    for (i, c) in list.iter().enumerate() {
        let m = attr(c, "estimator").or_else(|| attr(c, "base_estimator")).ok_or_else(|| Error::new("a calibrated classifier without its estimator"))?;
        let at = peel(g, &m, x, f, &format!("{prefix}{i}/"))?;
        let (raw, scores, width) = match decision(g, &at)? {
            Some((d, w)) => (true, d, w),
            None => {
                let p = proba(g, &at.est, &at.x, at.features, &at.prefix)?;
                (false, if k == 2 { g.cols(&p, &[1], "second") } else { p }, if k == 2 { 1 } else { k })
            }
        };
        let fits = attr(c, "calibrators").and_then(|v| v.items()).unwrap_or_default();
        if fits.first().is_some_and(|c| short(c) == "_TemperatureScaling") {
            let beta = num(&fits[0], "beta_").unwrap_or(1.0);
            // Probabilities become log-odds-like scores first; one column d stands for [-d, d].
            let logits = if raw && width == 1 {
                let other = g.f("Neg", &[&scores], "other");
                g.concat(&[other, scores], "scores")
            } else if raw {
                scores
            } else {
                let p = if width == 1 { g.two(&scores, "probabilities") } else { scores };
                let p = g.with("Add", &p, 1e-12, "probabilities");
                g.f("Log", &[&p], "scores")
            };
            let z = g.with("Mul", &logits, beta, "scores");
            parts.push(g.softmax(&z, "probabilities"));
            continue;
        }
        if fits.len() != width || width != if k == 2 { 1 } else { k } {
            bail!("CalibratedClassifierCV: {} calibrators for {k} classes", fits.len());
        }
        let mut cols = Vec::new();
        for (j, fit) in fits.iter().enumerate() {
            let one = if width == 1 { scores.clone() } else { g.cols(&scores, &[j], "score") };
            cols.push(calibrate(g, fit, &one)?);
        }
        parts.push(if width == 1 {
            g.two(&cols[0], "probabilities")
        } else {
            let p = g.concat(&cols, "calibrated");
            g.normalized(&p, "probabilities")
        });
    }
    let w = vec![1.0 / parts.len() as f64; parts.len()];
    let p = weighted(g, &parts, &w, &format!("{prefix}probabilities"));
    Ok(g.classified(est, p, k, prefix))
}

fn network(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let list = |key: &str| attr(est, key).and_then(|v| v.items()).map(|v| v.iter().filter_map(npickle::array).collect::<Vec<_>>()).unwrap_or_default();
    let (w, b) = (list("coefs_"), list("intercepts_"));
    if w.is_empty() || w.len() != b.len() {
        bail!("{} without fitted layers", short(est));
    }
    let act = |name: &str| -> Result<Option<&'static str>> {
        Ok(match name {
            "identity" => None,
            "relu" => Some("Relu"),
            "tanh" => Some("Tanh"),
            "logistic" => Some("Sigmoid"),
            other => bail!("activation {other} is not supported"),
        })
    };
    let hidden = act(&text(est, "activation").unwrap_or_else(|| "relu".into()))?;
    let (mut cur, mut width) = (x.to_string(), f);
    let layers = w.len();
    for (i, (w, b)) in w.iter().zip(&b).enumerate() {
        let out = b.values.len();
        if out == 0 || w.values.len() != width * out {
            bail!("{}: layer {i} does not fit the one before it", short(est));
        }
        g.publish(prefix, &format!("coefs_.{i}"), w);
        g.publish(prefix, &format!("intercepts_.{i}"), b);
        let m = g.matrix(&format!("{prefix}weights"), width, out, &w.values);
        cur = g.f("MatMul", &[&cur, &m], &format!("{prefix}layer"));
        cur = g.binary("Add", &cur, &format!("{prefix}layer"), &b.values);
        width = out;
        if i + 1 < layers {
            if let Some(a) = hidden {
                cur = g.f(a, &[&cur], &format!("{prefix}activation"));
            }
        }
    }
    if short(est) == "MLPRegressor" {
        if let Some(a) = act(&text(est, "out_activation_").unwrap_or_else(|| "identity".into()))? {
            cur = g.f(a, &[&cur], "output");
        }
        return Ok(Out { names: vec![cur], width });
    }
    let k = classes(est);
    let p = match text(est, "out_activation_").as_deref() {
        Some("softmax") => g.softmax(&cur, &format!("{prefix}probabilities")),
        Some("logistic") if width == 1 && k == 2 => {
            let p = g.f("Sigmoid", &[&cur], "probability");
            g.two(&p, &format!("{prefix}probabilities"))
        }
        _ => bail!("MLPClassifier with several labels per row is not supported"),
    };
    Ok(g.classified(est, p, k, prefix))
}

fn naive_bayes(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let name = short(est);
    let k = classes(est);
    if name == "GaussianNB" {
        let mean = exact(est, "theta_", k * f)?;
        let var = nums(est, "var_");
        let var = if var.len() == k * f { var } else { exact(est, "sigma_", k * f)? };
        let prior = exact(est, "class_prior_", k)?;
        let mut parts = Vec::new();
        for c in 0..k {
            let v = &var[c * f..(c + 1) * f];
            let d = g.binary("Sub", x, &format!("{prefix}centred"), &mean[c * f..(c + 1) * f]);
            let d = g.binary("Div", &d, "standard", &v.iter().map(|v| v.sqrt()).collect::<Vec<_>>());
            let d = g.reduce("ReduceSumSquare", &d, 1, true, "distance");
            let d = g.with("Mul", &d, -0.5, "distance");
            parts.push(g.with("Add", &d, prior[c].ln() - 0.5 * v.iter().map(|v| (2.0 * std::f64::consts::PI * v).ln()).sum::<f64>(), "score"));
        }
        let s = g.concat(&parts, "scores");
        let p = g.softmax(&s, &format!("{prefix}probabilities"));
        return Ok(g.classified(est, p, k, prefix));
    }
    let mut prior = exact(est, "class_log_prior_", k)?;
    let s = if name == "CategoricalNB" {
        let list = attr(est, "feature_log_prob_").and_then(|v| v.items()).unwrap_or_default();
        if list.len() != f {
            bail!("CategoricalNB: {} tables for {f} columns", list.len());
        }
        let mut parts = Vec::new();
        for (j, t) in list.iter().enumerate() {
            let t = need(npickle::array(t), "feature_log_prob_")?.values;
            let n = t.len() / k;
            let m = g.matrix("log chances", n, k, &transposed(&t, k, n));
            let c = g.cols(x, &[j], "column");
            let c = g.reshape(&c, &[-1], "column");
            // scikit-learn reads the column as whole numbers.
            let c = g.op("Cast", &[&c], "category", obj! { "to" => 7 });
            parts.push(g.op("Gather", &[&m, &c], "score", obj! { "axis" => 0 }));
        }
        let s = weighted(g, &parts, &vec![1.0; f], "scores");
        g.binary("Add", &s, "scores", &prior)
    } else {
        let mut w = exact(est, "feature_log_prob_", k * f)?;
        if let Some(a) = arr(est, "feature_log_prob_") {
            g.publish(prefix, "feature_log_prob_", &a);
        }
        let mut x = x.to_string();
        if name == "BernoulliNB" {
            if let Some(t) = num(est, "binarize") {
                let t = g.num(t);
                let b = g.f("Greater", &[&x, &t], "present");
                x = g.float(&b, "present");
            }
            for c in 0..k {
                for v in &mut w[c * f..(c + 1) * f] {
                    let absent = (-v.exp()).ln_1p();
                    prior[c] += absent;
                    *v -= absent;
                }
            }
        } else if name == "ComplementNB" && k > 1 {
            prior = vec![0.0; k];
        }
        g.linear(&x, &w, &prior, k, "scores")
    };
    let p = g.softmax(&s, &format!("{prefix}probabilities"));
    Ok(g.classified(est, p, k, prefix))
}

/// The weights of the estimators a VotingClassifier / VotingRegressor kept.
fn vote_weights(est: &Value, n: usize) -> Result<Vec<f64>> {
    let w = nums(est, "weights");
    if w.is_empty() {
        return Ok(vec![1.0; n]);
    }
    let dropped: Vec<bool> = attr(est, "estimators").and_then(|v| v.items()).unwrap_or_default().iter().map(|e| e.items().and_then(|e| e.get(1).cloned()).is_some_and(|e| e.as_str() == Some("drop"))).collect();
    let w: Vec<f64> = w.iter().enumerate().filter(|(i, _)| !dropped.get(*i).copied().unwrap_or(false)).map(|(_, &w)| w).collect();
    if w.len() != n {
        bail!("{}: {} weights for {n} members", short(est), w.len());
    }
    Ok(w)
}

/// Undo a target transformation (TransformedTargetRegressor).
fn undo(g: &mut G, t: &Value, y: Name, width: usize) -> Result<Name> {
    match short(t).as_str() {
        "FunctionTransformer" => {
            let Some(f) = attr(t, "inverse_func") else { return Ok(y) };
            let s = format!("{f:?}");
            let named = |n: &str| s.contains(&format!("\"{n}\""));
            Ok(if named("expm1") {
                let e = g.f("Exp", &[&y], "undone");
                g.with("Sub", &e, 1.0, "undone")
            } else if named("exp") {
                g.f("Exp", &[&y], "undone")
            } else if named("square") {
                g.f("Mul", &[&y, &y], "undone")
            } else if named("sqrt") {
                g.f("Sqrt", &[&y], "undone")
            } else if named("log") {
                g.f("Log", &[&y], "undone")
            } else {
                bail!("TransformedTargetRegressor with a Python function of its own is not supported (code is never run)")
            })
        }
        "StandardScaler" => {
            let (s, m) = (nums(t, "scale_"), nums(t, "mean_"));
            let y = if s.len() == width { g.binary("Mul", &y, "undone", &s) } else { y };
            Ok(if m.len() == width { g.binary("Add", &y, "undone", &m) } else { y })
        }
        "MinMaxScaler" => {
            let y = g.binary("Sub", &y, "undone", &exact(t, "min_", width)?);
            Ok(g.binary("Div", &y, "undone", &exact(t, "scale_", width)?))
        }
        other => bail!("TransformedTargetRegressor with {other} is not supported"),
    }
}

pub(super) fn lower_more(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<Out> {
    let name = short(est);
    let f = features;
    let k = classes(est);
    if let Some(e) = inner(est) {
        return lower(g, &e, x, f, prefix);
    }
    let single = |n: Name, width: usize| Ok(Out { names: vec![n], width });
    match name.as_str() {
        "GridSearchCV" | "RandomizedSearchCV" | "HalvingGridSearchCV" | "HalvingRandomSearchCV" => bail!("{name} saved without its best model (refit=False)"),
        "PLSRegression" | "PLSCanonical" | "CCA" => {
            let (t, coef) = table(est, "coef_", f)?;
            let (icp, mean) = (exact(est, "intercept_", t)?, exact(est, "_x_mean", f)?);
            let icp: Vec<f64> = (0..t).map(|i| icp[i] - (0..f).map(|j| coef[i * f + j] * mean[j]).sum::<f64>()).collect();
            single(g.linear(x, &coef, &icp, t, &format!("{prefix}variable")), t)
        }
        "PoissonRegressor" | "GammaRegressor" | "TweedieRegressor" => {
            let coef = exact(est, "coef_", f)?;
            let y = g.linear(x, &coef, &[num(est, "intercept_").unwrap_or(0.0)], 1, "linear");
            let loss = attr(est, "_base_loss").map(|l| short(&l)).unwrap_or_default();
            let same = match text(est, "link").as_deref() {
                Some("identity") => true,
                Some("log") => false,
                _ => loss.contains("Identity") || loss.contains("Squared") || loss.is_empty() && name.starts_with('T') && num(est, "power").unwrap_or(0.0) <= 0.0,
            };
            single(if same { y } else { g.f("Exp", &[&y], &format!("{prefix}variable")) }, 1)
        }
        "DummyRegressor" => {
            let c = nums(est, "constant_");
            if c.is_empty() {
                bail!("DummyRegressor without its constant");
            }
            single(g.repeated(x, f, &c, &format!("{prefix}variable")), c.len())
        }
        "DummyClassifier" => {
            let prior = exact(est, "class_prior_", k)?;
            let top = |i: usize| (0..k).map(|c| f64::from(c == i)).collect::<Vec<_>>();
            let first = (0..k).fold(0, |b, c| if prior[c] > prior[b] { c } else { b });
            let p = match text(est, "strategy").as_deref() {
                Some("prior") => prior,
                Some("most_frequent") => top(first),
                Some("constant") => {
                    let c = nums(est, "constant").first().copied();
                    top(nums(est, "classes_").iter().position(|v| Some(*v) == c).ok_or_else(|| Error::new("DummyClassifier: its constant is not one of its number classes"))?)
                }
                other => bail!("DummyClassifier with strategy {} answers at random", other.unwrap_or("?")),
            };
            let p = g.repeated(x, f, &p, &format!("{prefix}probabilities"));
            Ok(g.classified(est, p, k, prefix))
        }
        "GaussianNB" | "MultinomialNB" | "BernoulliNB" | "ComplementNB" | "CategoricalNB" => naive_bayes(g, est, x, f, prefix),
        "KNeighborsClassifier" | "KNeighborsRegressor" | "RadiusNeighborsClassifier" | "RadiusNeighborsRegressor" => neighbours(g, est, x, f, prefix),
        "NearestCentroid" => centroid(g, est, x, f, prefix),
        "MLPClassifier" | "MLPRegressor" => network(g, est, x, f, prefix),
        "QuadraticDiscriminantAnalysis" => {
            let s = qda(g, est, x, f, prefix)?;
            let p = g.softmax(&s, &format!("{prefix}probabilities"));
            Ok(g.classified(est, p, k, prefix))
        }
        "AdaBoostClassifier" => {
            let d = adaboost(g, est, x, f, prefix)?;
            let z = if k == 2 {
                let half = g.with("Mul", &d, 0.5, "half");
                let other = g.f("Neg", &[&half], "half");
                g.concat(&[other, half], "scores")
            } else {
                g.with("Mul", &d, 1.0 / (k - 1) as f64, "scores")
            };
            let p = g.softmax(&z, &format!("{prefix}probabilities"));
            Ok(g.classified(est, p, k, prefix))
        }
        "AdaBoostRegressor" => {
            // The weighted median of the members' answers.
            let list = members(est)?;
            let w = nums(est, "estimator_weights_");
            if w.len() < list.len() {
                bail!("AdaBoost: {} weights for {} members", w.len(), list.len());
            }
            let mut parts = Vec::new();
            for (i, m) in list.iter().enumerate() {
                let o = lower(g, m, x, f, &format!("{prefix}{i}/"))?;
                parts.push(o.names.into_iter().next().unwrap_or_default());
            }
            let all = g.concat(&parts, "answers");
            let n = g.num(list.len() as f64);
            let (v, i) = (g.temp("sorted"), g.temp("order"));
            g.node("TopK", &[&all, &n], &[&v, &i], obj! { "axis" => 1, "largest" => 0, "sorted" => 1 }, false);
            let total: f64 = w[..list.len()].iter().sum();
            let shares: Vec<f64> = w[..list.len()].iter().map(|w| w / total).collect();
            let c = g.constant("shares", vec![shares.len() as u64], f32s(&shares));
            let s = g.op("Gather", &[&c, &i], "shares", obj! { "axis" => 0 });
            let axis = g.num(1.0);
            let sum = g.f("CumSum", &[&s, &axis], "running total");
            let half = g.num(0.5 - 1e-7);
            let past = g.f("GreaterOrEqual", &[&sum, &half], "past the middle");
            let past = g.float(&past, "past the middle");
            let at = g.argmax(&past, "middle");
            let at = g.reshape(&at, &[-1, 1], "middle");
            single(g.op("GatherElements", &[&v, &at], &format!("{prefix}variable"), obj! { "axis" => 1 }), 1)
        }
        "BaggingClassifier" | "BaggingRegressor" => {
            let list = members(est)?;
            let mut parts = Vec::new();
            let mut width = 1;
            for (i, m) in list.iter().enumerate() {
                let (xi, fi) = subset(g, est, x, f, i);
                let pre = format!("{prefix}{i}/");
                parts.push(if name.ends_with("Regressor") {
                    let o = lower(g, m, &xi, fi, &pre)?;
                    width = o.width;
                    o.names.into_iter().next().unwrap_or_default()
                } else if has_proba(m, 0) {
                    let p = proba(g, m, &xi, fi, &pre)?;
                    spread(g, p, m, k)
                } else {
                    let o = member(g, m, &xi, fi, &pre)?;
                    let own = classes(&last(m, 0));
                    let h = hot(g, &o.names[0], own);
                    spread(g, h, m, k)
                });
            }
            let w = vec![1.0 / parts.len() as f64; parts.len()];
            if name.ends_with("Regressor") {
                return single(weighted(g, &parts, &w, &format!("{prefix}variable")), width);
            }
            let p = weighted(g, &parts, &w, &format!("{prefix}probabilities"));
            Ok(g.classified(est, p, k, prefix))
        }
        "VotingClassifier" | "VotingRegressor" => {
            let list = members(est)?;
            let w = vote_weights(est, list.len())?;
            let total: f64 = w.iter().sum();
            let w: Vec<f64> = w.iter().map(|w| w / total).collect();
            let soft = text(est, "voting").as_deref() == Some("soft");
            let mut parts = Vec::new();
            for (i, m) in list.iter().enumerate() {
                let pre = format!("{prefix}{i}/");
                parts.push(if name.ends_with("Regressor") {
                    let o = lower(g, m, x, f, &pre)?;
                    g.reshape(&o.names[0], &[-1, 1], "answer")
                } else if soft {
                    proba(g, m, x, f, &pre)?
                } else {
                    let o = member(g, m, x, f, &pre)?;
                    hot(g, &o.names[0], k)
                });
            }
            if name.ends_with("Regressor") {
                return single(weighted(g, &parts, &w, &format!("{prefix}variable")), 1);
            }
            let p = weighted(g, &parts, &w, &format!("{prefix}votes"));
            Ok(g.classified(est, p, k, prefix))
        }
        "StackingClassifier" | "StackingRegressor" => {
            let (meta, width) = stacked(g, est, x, f, prefix)?;
            let fin = attr(est, "final_estimator_").ok_or_else(|| Error::new("a stack without final_estimator_"))?;
            let pre = format!("{prefix}final/");
            if name.ends_with("Regressor") {
                return lower(g, &fin, &meta, width, &pre);
            }
            let mut o = member(g, &fin, &meta, width, &pre)?;
            o.names[0] = g.label_of(est, &o.names[0].clone(), &format!("{prefix}label"));
            Ok(o)
        }
        "OneVsRestClassifier" => {
            let list = members(est)?;
            if list.len() != k && !(list.len() == 1 && k == 2) {
                bail!("OneVsRestClassifier with several labels per row is not supported");
            }
            let (mut parts, mut start) = (Vec::new(), 0.0);
            for (i, m) in list.iter().enumerate() {
                let pre = format!("{prefix}{i}/");
                if short(m) != "_ConstantPredictor" && has_proba(est, 0) {
                    let p = proba(g, m, x, f, &pre)?;
                    parts.push(g.cols(&p, &[1], "second"));
                    start = 0.5;
                } else {
                    let (s, t) = yes(g, m, x, f, &pre)?;
                    parts.push(s);
                    start = t;
                }
            }
            if parts.len() == 1 {
                let s = if start == 0.5 {
                    g.two(&parts[0], "scores")
                } else {
                    let other = g.f("Neg", &[&parts[0]], "other");
                    g.concat(&[other, parts[0].clone()], "scores")
                };
                return Ok(g.classified(est, s, k, prefix));
            }
            let s = g.concat(&parts, "scores");
            let s = if start == 0.5 { g.normalized(&s, &format!("{prefix}probabilities")) } else { s };
            Ok(g.classified(est, s, k, prefix))
        }
        "OneVsOneClassifier" => {
            let s = one_vs_one(g, est, x, f, prefix)?;
            if k > 2 {
                return Ok(g.classified(est, s, k, prefix));
            }
            // Two classes: the second one's score against the single member's own threshold.
            let m = members(est)?;
            let start = if is_classifier(&m[0]) && !has_proba(&m[0], 0) { 0.0 } else { 0.0f64.max(threshold(&m[0])) };
            let second = g.cols(&s, &[1], "second");
            let t = g.num(start);
            let won = g.f("Greater", &[&second, &t], "won");
            let won = g.float(&won, "won");
            let i = g.reshape(&won, &[-1], "won");
            let label = g.label_of(est, &i, &format!("{prefix}label"));
            let s = both(g, second, 2);
            Ok(Out { names: vec![label, s], width: 2 })
        }
        "OutputCodeClassifier" => {
            let list = members(est)?;
            let book = exact(est, "code_book_", k * list.len())?;
            let mut parts = Vec::new();
            for (i, m) in list.iter().enumerate() {
                parts.push(yes(g, m, x, f, &format!("{prefix}{i}/"))?.0);
            }
            let y = g.concat(&parts, "code");
            let b = g.matrix("code book", k, list.len(), &book);
            let d = g.distances(&y, &b, "euclidean", 2.0);
            let s = g.f("Neg", &[&d], &format!("{prefix}scores"));
            Ok(g.classified(est, s, k, prefix))
        }
        "CalibratedClassifierCV" => calibrated(g, est, x, f, prefix),
        "FixedThresholdClassifier" | "TunedThresholdClassifierCV" => {
            let m = attr(est, "estimator_").or_else(|| attr(est, "estimator")).ok_or_else(|| Error::new(format!("{name} without its estimator")))?;
            let how = text(est, "response_method").unwrap_or_else(|| "auto".into());
            let (s, auto) = if how != "decision_function" && has_proba(&m, 0) {
                let p = proba(g, &m, x, f, prefix)?;
                (g.cols(&p, &[1], "second"), 0.5)
            } else {
                let at = peel(g, &m, x, f, prefix)?;
                (decision(g, &at)?.ok_or_else(|| Error::new(format!("{name}: its model gives no scores")))?.0, 0.0)
            };
            if attr(est, "pos_label").is_some() && num(est, "pos_label") != nums(&last(&m, 0), "classes_").last().copied() {
                bail!("{name} with another positive class is not supported");
            }
            let t = g.num(num(est, "best_threshold_").or_else(|| num(est, "threshold")).unwrap_or(auto));
            let won = g.f("GreaterOrEqual", &[&s, &t], "won");
            let won = g.float(&won, "won");
            let i = g.reshape(&won, &[-1], "won");
            let label = g.label_of(&last(&m, 0), &i, &format!("{prefix}label"));
            let s = if auto > 0.0 { g.two(&s, "probabilities") } else { both(g, s, 2) };
            Ok(Out { names: vec![label, s], width: 2 })
        }
        "MultiOutputRegressor" | "MultiOutputClassifier" => {
            let mut parts = Vec::new();
            for (i, m) in members(est)?.iter().enumerate() {
                let o = lower(g, m, x, f, &format!("{prefix}{i}/"))?;
                parts.push(g.reshape(&o.names[0], &[-1, 1], "answer"));
            }
            single(g.concat(&parts, &format!("{prefix}variable")), parts.len())
        }
        "RegressorChain" | "ClassifierChain" => {
            // Each member also reads the answers of the ones before it.
            let list = members(est)?;
            let order = exact(est, "order_", list.len())?;
            let (mut seen, mut parts) = (vec![x.to_string()], Vec::new());
            for (i, m) in list.iter().enumerate() {
                let input = g.concat(&seen, "chain");
                let pre = format!("{prefix}{i}/");
                let o = lower(g, m, &input, f + i, &pre)?;
                let y = g.reshape(&o.names[0], &[-1, 1], "answer");
                parts.push(y.clone());
                seen.push(match text(est, "chain_method_").or_else(|| text(est, "chain_method")).as_deref() {
                    None | Some("predict") => y,
                    Some("predict_proba") => {
                        let p = proba(g, m, &input, f + i, &pre)?;
                        g.cols(&p, &[1], "second")
                    }
                    _ => {
                        let at = peel(g, m, &input, f + i, &pre)?;
                        decision(g, &at)?.ok_or_else(|| Error::new("ClassifierChain: a member gives no decision"))?.0
                    }
                });
            }
            let all = g.concat(&parts, "answers");
            let back: Vec<usize> = (0..list.len()).filter_map(|t| order.iter().position(|&o| o as usize == t)).collect();
            single(g.cols(&all, &back, &format!("{prefix}variable")), list.len())
        }
        "TransformedTargetRegressor" => {
            let r = attr(est, "regressor_").ok_or_else(|| Error::new("TransformedTargetRegressor without regressor_"))?;
            let o = lower(g, &r, x, f, prefix)?;
            let y = o.names.into_iter().next().unwrap_or_default();
            match attr(est, "transformer_") {
                Some(t) => single(undo(g, &t, y, o.width)?, o.width),
                None => single(y, o.width),
            }
        }
        "KernelRidge" => {
            let (m, rows) = table(est, "X_fit_", f)?;
            let dual = nums(est, "dual_coef_");
            let kind = text(est, "kernel").ok_or_else(|| Error::new("KernelRidge with a Python kernel is not supported (code is never run)"))?;
            if dual.is_empty() || !dual.len().is_multiple_of(m) {
                bail!("KernelRidge: dual_coef_ does not match its {m} examples");
            }
            let t = dual.len() / m;
            let kernel = obj! { "kind" => if kind == "polynomial" { "poly" } else { kind.as_str() }, "gamma" => num(est, "gamma").unwrap_or(1.0 / f as f64), "coef0" => num(est, "coef0").unwrap_or(1.0), "degree" => num(est, "degree").unwrap_or(3.0) };
            single(g.kernel_sum(x, obj! { "kernel" => kernel, "examples" => rows, "weights" => dual, "targets" => t }, &format!("{prefix}variable")), t)
        }
        "GaussianProcessRegressor" => {
            let (m, rows) = table(est, "X_train_", f)?;
            let alpha = nums(est, "alpha_");
            if alpha.is_empty() || !alpha.len().is_multiple_of(m) {
                bail!("GaussianProcessRegressor: alpha_ does not match its {m} examples");
            }
            let t = alpha.len() / m;
            let wide = |v: Vec<f64>, d: f64| if v.len() == t { v } else { vec![v.first().copied().unwrap_or(d); t] };
            let kernel = attr(est, "kernel_").ok_or_else(|| Error::new("a Gaussian process without kernel_"))?;
            let attrs = obj! { "kernel" => gp_kernel(&kernel, 0)?, "examples" => rows, "weights" => alpha, "targets" => t, "bias" => wide(nums(est, "_y_train_mean"), 0.0), "scale" => wide(nums(est, "_y_train_std"), 1.0) };
            single(g.kernel_sum(x, attrs, &format!("{prefix}variable")), t)
        }
        "GaussianProcessClassifier" => {
            let base = attr(est, "base_estimator_").ok_or_else(|| Error::new("a Gaussian process without base_estimator_"))?;
            if short(&base) == "OneVsOneClassifier" {
                bail!("GaussianProcessClassifier one against one is not supported yet");
            }
            let p = if short(&base) == "OneVsRestClassifier" {
                let mut parts = Vec::new();
                for (i, m) in members(&base)?.iter().enumerate() {
                    parts.push(gp_binary(g, m, x, f, &format!("{prefix}{i}/"))?);
                }
                let s = g.concat(&parts, "scores");
                g.normalized(&s, &format!("{prefix}probabilities"))
            } else {
                let p = gp_binary(g, &base, x, f, prefix)?;
                g.two(&p, &format!("{prefix}probabilities"))
            };
            Ok(g.classified(est, p, k, prefix))
        }
        "IsotonicRegression" => single(interpolate(g, x, &nums(est, "X_thresholds_"), &nums(est, "y_thresholds_"), text(est, "out_of_bounds").as_deref() == Some("clip"), &format!("{prefix}variable"))?, 1),
        "LabelPropagation" | "LabelSpreading" => {
            let (m, rows) = table(est, "X_", f)?;
            let spread = exact(est, "label_distributions_", m * k)?;
            let p = match text(est, "kernel").as_deref() {
                Some("rbf") => {
                    let kernel = obj! { "kind" => "rbf", "gamma" => num(est, "gamma").unwrap_or(20.0) };
                    g.kernel_sum(x, obj! { "kernel" => kernel, "examples" => rows, "weights" => spread, "targets" => k, "normalize" => 1 }, &format!("{prefix}probabilities"))
                }
                Some("knn") => {
                    let stored = g.matrix("examples", m, f, &rows);
                    let count = (num(est, "n_neighbors").unwrap_or(7.0).max(1.0) as usize).min(m);
                    let (_, i) = nearest(g, x, &stored, &("euclidean".into(), 2.0), count);
                    let t = g.matrix("answers", m, k, &spread);
                    let picked = g.op("Gather", &[&t, &i], "answers", obj! { "axis" => 0 });
                    let sum = g.reduce("ReduceSum", &picked, 1, false, "sum");
                    g.normalized(&sum, &format!("{prefix}probabilities"))
                }
                _ => bail!("{name} with a Python kernel is not supported (code is never run)"),
            };
            Ok(g.classified(est, p, k, prefix))
        }
        "GaussianMixture" | "BayesianGaussianMixture" => {
            let (s, k) = mixture(g, est, x, f, prefix)?;
            let label = g.argmax(&s, &format!("{prefix}label"));
            let p = g.softmax(&s, &format!("{prefix}probabilities"));
            Ok(Out { names: vec![label, p], width: k })
        }
        "IsolationForest" => isolation(g, est, x, f, prefix),
        "OneClassSVM" => {
            let kernel = text(est, "kernel").filter(|k| matches!(k.as_str(), "linear" | "poly" | "rbf" | "sigmoid")).ok_or_else(|| Error::new("OneClassSVM with this kernel is not supported"))?;
            let (n, sv) = table(est, "support_vectors_", f)?;
            let params = [num(est, "_gamma").unwrap_or(1.0), num(est, "coef0").unwrap_or(0.0), num(est, "degree").unwrap_or(3.0)];
            let attrs = obj! { "kernel_type" => kernel.to_uppercase(), "kernel_params" => f32s(&params), "support_vectors" => f32s(&sv), "coefficients" => f32s(&exact(est, "dual_coef_", n)?), "rho" => f32s(&exact(est, "intercept_", 1)?), "post_transform" => "NONE", "n_supports" => n };
            let s = g.temp(&format!("{prefix}decision"));
            g.node("SVMRegressor", &[x], &[&s], attrs, true);
            Ok(g.inlier(s, prefix))
        }
        "SGDOneClassSVM" => {
            let s = g.linear(x, &exact(est, "coef_", f)?, &[-num(est, "offset_").unwrap_or(0.0)], 1, &format!("{prefix}decision"));
            Ok(g.inlier(s, prefix))
        }
        "EllipticEnvelope" => {
            let d = g.binary("Sub", x, "centred", &exact(est, "location_", f)?);
            let m = g.matrix("precision", f, f, &exact(est, "precision_", f * f)?);
            let t = g.f("MatMul", &[&d, &m], "turned");
            let t = g.f("Mul", &[&t, &d], "part");
            let s = g.reduce("ReduceSum", &t, 1, true, "distance");
            let s = g.f("Neg", &[&s], "closeness");
            let s = g.with("Sub", &s, num(est, "offset_").unwrap_or(0.0), &format!("{prefix}decision"));
            Ok(g.inlier(s, prefix))
        }
        "LocalOutlierFactor" => {
            if !lookup(est, "novelty").is_some_and(|v| matches!(v, Value::Bool(true))) {
                bail!("LocalOutlierFactor scores only the rows it was fitted on, unless fitted with novelty=True");
            }
            let (m, rows) = table(est, "_fit_X", f)?;
            let count = (num(est, "n_neighbors_").unwrap_or(20.0).max(1.0) as usize).min(m);
            let (width, far) = (nums(est, "_distances_fit_X_").len() / m, nums(est, "_distances_fit_X_"));
            if width < count {
                bail!("LocalOutlierFactor without its neighbour distances");
            }
            let reach: Vec<f64> = (0..m).map(|i| far[i * width + count - 1]).collect();
            let way = metric(est)?;
            let stored = g.matrix("examples", m, f, &rows);
            let (d, i) = nearest(g, x, &stored, &way, count);
            let table = |g: &mut G, v: &[f64]| {
                let c = g.constant("stored", vec![m as u64], f32s(v));
                g.op("Gather", &[&c, &i], "stored", obj! { "axis" => 0 })
            };
            let r = table(g, &reach);
            let r = g.f("Max", &[&d, &r], "reach");
            let r = g.reduce("ReduceMean", &r, 1, true, "reach");
            let r = g.with("Add", &r, 1e-10, "reach");
            let l = table(g, &exact(est, "_lrd", m)?);
            let l = g.reduce("ReduceMean", &l, 1, true, "density");
            let s = g.f("Mul", &[&l, &r], "ratio");
            let s = g.f("Neg", &[&s], "ratio");
            let s = g.with("Sub", &s, num(est, "offset_").unwrap_or(-1.5), &format!("{prefix}decision"));
            Ok(g.inlier(s, prefix))
        }
        "MeanShift" | "AffinityPropagation" => {
            let (i, d, k) = closest(g, est, "cluster_centers_", x, f, prefix)?;
            Ok(Out { names: vec![i, d], width: k })
        }
        "Birch" => {
            let (i, d, k) = closest(g, est, "subcluster_centers_", x, f, prefix)?;
            let labels = g.constant("labels", vec![k as u64], f32s(&exact(est, "subcluster_labels_", k)?));
            let label = g.op("Gather", &[&labels, &i], &format!("{prefix}label"), obj! { "axis" => 0 });
            Ok(Out { names: vec![label, d], width: k })
        }
        "BisectingKMeans" => bisecting(g, est, x, f, prefix),
        _ => transform(g, est, x, f, prefix),
    }
}

/// The threshold scikit-learn uses for a member that answers with probabilities only.
fn threshold(est: &Value) -> f64 {
    let e = last(est, 0);
    let decides = LINEAR.contains(&short(&e).as_str()) || ["SVC", "NuSVC", "GradientBoostingClassifier", "HistGradientBoostingClassifier", "AdaBoostClassifier", "QuadraticDiscriminantAnalysis", "NearestCentroid"].contains(&short(&e).as_str());
    if is_classifier(est) && decides { 0.0 } else { 0.5 }
}

/// Preparation steps inside pipelines.
fn transform(g: &mut G, est: &Value, x: &str, f: usize, prefix: &str) -> Result<Out> {
    let name = short(est);
    let keep = |g: &mut G, idx: Vec<usize>| -> Result<Out> {
        if idx.is_empty() {
            bail!("{name} keeps no column");
        }
        Ok(Out { names: vec![g.cols(x, &idx, &format!("{prefix}kept"))], width: idx.len() })
    };
    match name.as_str() {
        "SimpleImputer" => {
            let fill = exact(est, "statistics_", f)?;
            if fill.iter().any(|v| v.is_nan()) || attr(est, "indicator_").is_some() {
                bail!("SimpleImputer that drops or adds columns is not supported");
            }
            let missing = num(est, "missing_values").unwrap_or(f64::NAN);
            let gone = if missing.is_nan() {
                g.f("IsNaN", &[x], "missing")
            } else {
                let m = g.num(missing);
                g.f("Equal", &[x, &m], "missing")
            };
            let fill = g.matrix(&format!("{prefix}fill"), 1, f, &fill);
            Ok(Out { names: vec![g.f("Where", &[&gone, &fill, x], &format!("{prefix}filled"))], width: f })
        }
        "Binarizer" => {
            let t = g.num(num(est, "threshold").unwrap_or(0.0));
            let b = g.f("Greater", &[x, &t], "present");
            Ok(Out { names: vec![g.float(&b, &format!("{prefix}present"))], width: f })
        }
        "PolynomialFeatures" => {
            let (lo, hi) = (num(est, "_min_degree").unwrap_or(0.0) as usize, num(est, "_max_degree").or_else(|| num(est, "degree")).unwrap_or(2.0) as usize);
            let flag = |key: &str| lookup(est, key).is_some_and(|v| matches!(v, Value::Bool(true)));
            let (once, bias) = (flag("interaction_only"), flag("include_bias"));
            let (mut parts, mut width) = (Vec::new(), 0);
            if bias {
                parts.push(g.repeated(x, f, &[1.0], "one"));
                width += 1;
            }
            // Every product of d columns, in scikit-learn's order.
            let mut sets: Vec<Vec<usize>> = vec![vec![]];
            for d in 1..=hi {
                sets = sets.iter().flat_map(|s| {
                    let from = s.last().map_or(0, |&l| if once { l + 1 } else { l });
                    (from..f).map(move |j| s.iter().copied().chain([j]).collect())
                }).collect();
                if width + sets.len() > 200_000 {
                    bail!("PolynomialFeatures makes too many columns");
                }
                if d < lo.max(1) || sets.is_empty() {
                    continue;
                }
                let mut p = g.cols(x, &sets.iter().map(|s| s[0]).collect::<Vec<_>>(), "factor");
                for at in 1..d {
                    let q = g.cols(x, &sets.iter().map(|s| s[at]).collect::<Vec<_>>(), "factor");
                    p = g.f("Mul", &[&p, &q], "product");
                }
                parts.push(p);
                width += sets.len();
            }
            Ok(Out { names: vec![g.concat(&parts, &format!("{prefix}products"))], width })
        }
        "VarianceThreshold" => {
            let t = num(est, "threshold").unwrap_or(0.0);
            let v = exact(est, "variances_", f)?;
            keep(g, (0..f).filter(|&j| v[j] > t).collect())
        }
        "SelectKBest" => {
            let mut s = exact(est, "scores_", f)?;
            s.iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = f64::MIN);
            let k = num(est, "k").map_or(f, |k| (k as usize).min(f));
            let mut order: Vec<usize> = (0..f).collect();
            order.sort_by(|&a, &b| s[a].total_cmp(&s[b]));
            let mut idx = order.split_off(f - k);
            idx.sort_unstable();
            keep(g, idx)
        }
        "RFE" | "RFECV" | "SequentialFeatureSelector" => {
            let s = exact(est, "support_", f)?;
            let chosen: Vec<usize> = (0..f).filter(|&j| s[j] != 0.0).collect();
            // RFE also predicts, when it is the last step.
            keep(g, chosen)
        }
        "FeatureUnion" => {
            let list = attr(est, "transformer_list").and_then(|v| v.items()).unwrap_or_default();
            let weights = attr(est, "transformer_weights");
            let (mut parts, mut width) = (Vec::new(), 0);
            for item in list.iter().filter_map(|i| i.items()) {
                let (Some(n), Some(t)) = (item.first().and_then(Value::as_str), item.get(1)) else { continue };
                if t.as_str() == Some("drop") {
                    continue;
                }
                let o = if t.as_str() == Some("passthrough") { Out { names: vec![x.to_string()], width: f } } else { lower(g, t, x, f, &format!("{prefix}{n}/"))? };
                let w = weights.as_ref().and_then(|w| num(w, n)).unwrap_or(1.0);
                let part = o.names.into_iter().next().unwrap_or_default();
                parts.push(if w == 1.0 { part } else { g.with("Mul", &part, w, "share") });
                width += o.width;
            }
            if parts.is_empty() {
                bail!("a FeatureUnion with no steps");
            }
            Ok(Out { names: vec![g.concat(&parts, &format!("{prefix}joined"))], width })
        }
        other => bail!("{other} is not lowered yet"),
    }
}
