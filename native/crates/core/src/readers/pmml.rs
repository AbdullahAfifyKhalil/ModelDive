//! PMML (`.pmml`, XML): the basic model types, lowered to ONNX-ML operators.
//! - TreeModel: each node's children are tried in order; True, False, SimplePredicate (including
//!   isMissing / isNotMissing), SimpleSetPredicate (isIn / isNotIn), and CompoundPredicate (and,
//!   or, xor, surrogate with PMML three-valued missing-value logic) compile into ONNX-ML branches.
//!   Leaves score a value (regression) or a ScoreDistribution (classification probabilities).
//! - RegressionModel: one RegressionTable per target / category with NumericPredictors (exponent 1)
//!   -> LinearRegressor / LinearClassifier with softmax or logit normalisation.
//! - MiningModel with a Segmentation of TreeModels combined by sum / average -> one ensemble.
//!
//! Input columns follow the MiningSchema's active fields in order.

use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::tabular::{graph, Trees};
use crate::codec::xml::{self, Element};
use crate::{bail, obj, Error, Json, Result};

pub fn sniff(head: &[u8]) -> bool {
    let t = String::from_utf8_lossy(&head[..head.len().min(2048)]);
    t.contains("<PMML")
}

fn fnum(e: &Element, k: &str) -> Option<f64> {
    e.attr(k).and_then(|v| v.trim().parse().ok())
}

struct Ctx {
    fields: Vec<String>,
    classes: Vec<String>,
}

impl Ctx {
    fn column(&self, name: &str) -> Result<usize> {
        self.fields.iter().position(|f| f == name).ok_or_else(|| Error::new(format!("PMML field {name} is not an active input")))
    }
    fn class(&self, label: &str) -> usize {
        self.classes.iter().position(|c| c == label).unwrap_or(0)
    }
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let root = xml::parse(&String::from_utf8_lossy(&bytes))?;
    if root.local() != "PMML" {
        bail!("not a PMML document");
    }
    let model = root
        .children
        .iter()
        .find(|c| matches!(c.local(), "TreeModel" | "RegressionModel" | "MiningModel"))
        .ok_or_else(|| Error::new(format!("no supported PMML model (found {})", root.children.iter().map(|c| c.local()).filter(|n| n.ends_with("Model")).collect::<Vec<_>>().join(", "))))?;
    let schema = model.child("MiningSchema").ok_or_else(|| Error::new("PMML model without a MiningSchema"))?;
    let fields: Vec<String> = schema.all("MiningField").filter(|f| !matches!(f.attr("usageType"), Some("target" | "predicted" | "supplementary"))).filter_map(|f| f.attr("name").map(str::to_string)).collect();
    let target = schema.all("MiningField").find(|f| matches!(f.attr("usageType"), Some("target" | "predicted"))).and_then(|f| f.attr("name")).unwrap_or("");
    // Classes of a categorical target, in DataDictionary order.
    let classes: Vec<String> = root
        .child("DataDictionary")
        .and_then(|d| d.all("DataField").find(|f| f.attr("name") == Some(target)))
        .map(|f| f.all("Value").filter_map(|v| v.attr("value").map(str::to_string)).collect())
        .unwrap_or_default();
    let classifier = model.attr("functionName") == Some("classification");
    if classifier && classes.is_empty() {
        bail!("a PMML classifier whose target has no listed categories");
    }
    let cx = Ctx { fields, classes };
    let names = (cx.fields.clone(), cx.classes.clone());
    let features = cx.fields.len();
    let mut source = MemorySource::new(path, "pmml");
    source.metadata = obj! {
        "model" => model.local(),
        "function" => model.attr("functionName").unwrap_or(""),
        "application" => root.at_header(),
        "inputs" => cx.fields.clone(),
        "target" => target,
        "classes" => cx.classes.clone(),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };
    let mut labels = Json::object();
    if classifier {
        match cx.classes.iter().map(|c| c.parse::<i64>()).collect::<std::result::Result<Vec<_>, _>>() {
            Ok(ints) => labels.insert("classlabels_int64s", ints),
            Err(_) => labels.insert("classlabels_strings", cx.classes.clone()),
        }
    }
    let lowered = match model.local() {
        "TreeModel" | "MiningModel" => {
            let mut trees = Trees::default();
            let (members, method) = if model.local() == "TreeModel" {
                (vec![model], "sum".to_string())
            } else {
                let seg = model.child("Segmentation").ok_or_else(|| Error::new("MiningModel without a Segmentation"))?;
                let method = seg.attr("multipleModelMethod").unwrap_or("sum").to_string();
                if !matches!(method.as_str(), "sum" | "average") {
                    bail!("MiningModel combining by {method} is not lowered yet (sum and average are)");
                }
                let m: Vec<&Element> = seg.all("Segment").filter_map(|s| s.child("TreeModel")).collect();
                if m.is_empty() {
                    bail!("the MiningModel's segments are not TreeModels");
                }
                (m, method)
            };
            let scale = if method == "average" { 1.0 / members.len() as f64 } else { 1.0 };
            for (k, tm) in members.iter().enumerate() {
                let root_node = tm.child("Node").ok_or_else(|| Error::new("TreeModel without a Node"))?;
                let mut next = 0usize;
                let mut entries = Vec::new();
                let root_id = tree_node(&mut entries, k, root_node, &cx, classifier, scale, &mut next, 0)?;
                // The runner takes a tree's first node as its root: place `root_id` first, then the rest by id.
                entries.sort_by_key(|e| (e.id != root_id, e.id));
                for e in entries {
                    match e.branch {
                        Some((col, value, mode, yes, no, missing)) => trees.branch(k, e.id, col, value, mode, yes, no, missing, 0.0),
                        None => trees.leaf(k, e.id, &e.leaf),
                    }
                }
            }
            let mut attrs = trees.attrs(if classifier { "class" } else { "target" });
            if let Json::Object(l) = &labels {
                for (k, v) in l {
                    attrs.insert(k.clone(), v.clone());
                }
            }
            if !classifier {
                attrs.insert("n_targets", 1);
            }
            trees.publish(&mut source, features);
            graph(if classifier { "TreeEnsembleClassifier" } else { "TreeEnsembleRegressor" }, attrs, features, classifier)
        }
        _ => regression(model, &cx, classifier, labels, &mut source)?,
    };
    source.graph = Some(lowered);
    super::tabular::set_names(&mut source, names.0, names.1);
    Ok(source)
}

trait Header {
    fn at_header(&self) -> String;
}

impl Header for Element {
    fn at_header(&self) -> String {
        self.child("Header").and_then(|h| h.child("Application")).map(|a| format!("{} {}", a.attr("name").unwrap_or(""), a.attr("version").unwrap_or(""))).unwrap_or_default()
    }
}

/// One tree node before emission: a branch or a leaf.
struct Entry {
    id: usize,
    branch: Option<(usize, f64, &'static str, usize, usize, bool)>,
    leaf: Vec<(usize, f64)>,
}

trait Push {
    fn branch(&mut self, k: usize, id: usize, col: usize, value: f64, mode: &'static str, yes: usize, no: usize, missing: bool, gain: f64);
    fn leaf(&mut self, k: usize, id: usize, w: &[(usize, f64)]);
}

impl Push for Vec<Entry> {
    fn branch(&mut self, _k: usize, id: usize, col: usize, value: f64, mode: &'static str, yes: usize, no: usize, missing: bool, _gain: f64) {
        self.push(Entry { id, branch: Some((col, value, mode, yes, no, missing)), leaf: Vec::new() });
    }
    fn leaf(&mut self, _k: usize, id: usize, w: &[(usize, f64)]) {
        self.push(Entry { id, branch: None, leaf: w.to_vec() });
    }
}

const MAX_TREE_NODES: usize = 1 << 18;

#[derive(Clone, Copy)]
enum CompoundOp {
    And,
    Or,
    Xor,
    Surrogate,
}

#[derive(Clone)]
enum Pred {
    True,
    False,
    Simple { col: usize, value: f64, mode: &'static str },
    IsMissing { col: usize, negate: bool },
    Set { col: usize, values: Vec<f64>, is_in: bool },
    Compound { op: CompoundOp, children: Vec<Pred> },
}

fn is_pred_tag(tag: &str) -> bool {
    matches!(tag, "True" | "False" | "SimplePredicate" | "SimpleSetPredicate" | "CompoundPredicate")
}

/// Parse PMML `<Array>` values (whitespace-separated, optional double quotes) as numbers.
fn parse_array_numbers(text: &str) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        let tok = if c == '"' {
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == '\\' {
                    if let Some(esc) = chars.next() {
                        s.push(esc);
                    }
                } else if ch == '"' {
                    break;
                } else {
                    s.push(ch);
                }
            }
            s
        } else {
            let mut s = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() {
                    break;
                }
                s.push(ch);
                chars.next();
            }
            s
        };
        let v: f64 = tok.parse().map_err(|_| Error::new(format!("SimpleSetPredicate value {tok:?} is not numeric")))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_pred_elem(p: &Element, cx: &Ctx, depth: usize) -> Result<Pred> {
    if depth > 64 {
        bail!("PMML predicate nested too deeply");
    }
    match p.local() {
        "True" => Ok(Pred::True),
        "False" => Ok(Pred::False),
        "SimplePredicate" => {
            let col = cx.column(p.attr("field").unwrap_or(""))?;
            match p.attr("operator").unwrap_or("") {
                "isMissing" => Ok(Pred::IsMissing { col, negate: false }),
                "isNotMissing" => Ok(Pred::IsMissing { col, negate: true }),
                op => {
                    let value = fnum(p, "value").ok_or_else(|| Error::new("a SimplePredicate without a numeric value"))?;
                    let mode = match op {
                        "lessOrEqual" => "BRANCH_LEQ",
                        "lessThan" => "BRANCH_LT",
                        "greaterOrEqual" => "BRANCH_GTE",
                        "greaterThan" => "BRANCH_GT",
                        "equal" => "BRANCH_EQ",
                        "notEqual" => "BRANCH_NEQ",
                        other => bail!("PMML operator {other} is not lowered yet"),
                    };
                    Ok(Pred::Simple { col, value, mode })
                }
            }
        }
        "SimpleSetPredicate" => {
            let col = cx.column(p.attr("field").unwrap_or(""))?;
            let is_in = match p.attr("booleanOperator").unwrap_or("") {
                "isIn" => true,
                "isNotIn" => false,
                other => bail!("PMML SimpleSetPredicate operator {other} is not supported"),
            };
            let arr = p.child("Array").ok_or_else(|| Error::new("SimpleSetPredicate without an Array"))?;
            let values = parse_array_numbers(&arr.text)?;
            Ok(Pred::Set { col, values, is_in })
        }
        "CompoundPredicate" => {
            let op = match p.attr("booleanOperator").unwrap_or("") {
                "and" => CompoundOp::And,
                "or" => CompoundOp::Or,
                "xor" => CompoundOp::Xor,
                "surrogate" => CompoundOp::Surrogate,
                other => bail!("PMML CompoundPredicate operator {other} is not supported"),
            };
            let mut children = Vec::new();
            for c in &p.children {
                if is_pred_tag(c.local()) {
                    children.push(parse_pred_elem(c, cx, depth + 1)?);
                }
            }
            if children.is_empty() {
                bail!("PMML CompoundPredicate without child predicates");
            }
            Ok(Pred::Compound { op, children })
        }
        other => bail!("PMML predicate {other} is not lowered yet"),
    }
}

/// The predicate of a `<Node>`.
fn predicate(n: &Element, cx: &Ctx) -> Result<Pred> {
    let Some(p) = n.children.iter().find(|c| is_pred_tag(c.local())) else {
        let other = n.children.iter().map(|c| c.local()).find(|l| l.ends_with("Predicate")).unwrap_or("none");
        bail!("PMML predicate {other} is not lowered yet");
    };
    parse_pred_elem(p, cx, 0)
}

fn alloc_branch(t: &mut Vec<Entry>, k: usize, next: &mut usize, col: usize, value: f64, mode: &'static str, yes: usize, no: usize, missing: bool) -> Result<usize> {
    if *next >= MAX_TREE_NODES {
        bail!("PMML tree too large");
    }
    let id = *next;
    *next += 1;
    t.branch(k, id, col, value, mode, yes, no, missing, 0.0);
    Ok(id)
}

/// Compile `pred` into decision-DAG branch nodes returning the entry node id:
/// True -> `t_dst`, False -> `f_dst`, Unknown (missing/NaN) -> `u_dst`.
#[allow(clippy::too_many_arguments)]
fn compile_pred(t: &mut Vec<Entry>, k: usize, next: &mut usize, pred: &Pred, t_dst: usize, f_dst: usize, u_dst: usize) -> Result<usize> {
    match pred {
        Pred::True => Ok(t_dst),
        Pred::False => Ok(f_dst),
        Pred::IsMissing { col, negate } => {
            // `x == NaN` is false for every non-NaN float; `missing_yes = true` routes NaN to `yes`.
            let (yes, no) = if *negate { (f_dst, t_dst) } else { (t_dst, f_dst) };
            alloc_branch(t, k, next, *col, f64::NAN, "BRANCH_EQ", yes, no, true)
        }
        Pred::Simple { col, value, mode } => {
            let cmp = alloc_branch(t, k, next, *col, *value, mode, t_dst, f_dst, false)?;
            if f_dst == u_dst {
                Ok(cmp)
            } else {
                alloc_branch(t, k, next, *col, f64::NAN, "BRANCH_EQ", u_dst, cmp, true)
            }
        }
        Pred::Set { col, values, is_in } => {
            let (hit, miss) = if *is_in { (t_dst, f_dst) } else { (f_dst, t_dst) };
            let mut cur = miss;
            for &v in values.iter().rev() {
                cur = alloc_branch(t, k, next, *col, v, "BRANCH_EQ", hit, cur, false)?;
            }
            if miss == u_dst && *is_in {
                Ok(cur)
            } else if miss == u_dst && !*is_in && values.is_empty() {
                Ok(u_dst)
            } else {
                alloc_branch(t, k, next, *col, f64::NAN, "BRANCH_EQ", u_dst, cur, true)
            }
        }
        Pred::Compound { op, children } => compile_compound(t, k, next, *op, children, t_dst, f_dst, u_dst),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_compound(t: &mut Vec<Entry>, k: usize, next: &mut usize, op: CompoundOp, preds: &[Pred], t_dst: usize, f_dst: usize, u_dst: usize) -> Result<usize> {
    match preds {
        [] => Ok(match op {
            CompoundOp::And => t_dst,
            CompoundOp::Or | CompoundOp::Xor => f_dst,
            CompoundOp::Surrogate => u_dst,
        }),
        [only] => compile_pred(t, k, next, only, t_dst, f_dst, u_dst),
        [first, rest @ ..] => match op {
            CompoundOp::And => {
                let after_true = compile_compound(t, k, next, op, rest, t_dst, f_dst, u_dst)?;
                let after_unk = if f_dst == u_dst { f_dst } else { compile_compound(t, k, next, op, rest, u_dst, f_dst, u_dst)? };
                compile_pred(t, k, next, first, after_true, f_dst, after_unk)
            }
            CompoundOp::Or => {
                let after_false = compile_compound(t, k, next, op, rest, t_dst, f_dst, u_dst)?;
                let after_unk = if f_dst == u_dst { after_false } else { compile_compound(t, k, next, op, rest, t_dst, u_dst, u_dst)? };
                compile_pred(t, k, next, first, t_dst, after_false, after_unk)
            }
            CompoundOp::Xor => {
                let after_false = compile_compound(t, k, next, op, rest, t_dst, f_dst, u_dst)?;
                let after_true = compile_compound(t, k, next, op, rest, f_dst, t_dst, u_dst)?;
                compile_pred(t, k, next, first, after_true, after_false, u_dst)
            }
            CompoundOp::Surrogate => {
                let fallback = compile_compound(t, k, next, op, rest, t_dst, f_dst, u_dst)?;
                compile_pred(t, k, next, first, t_dst, f_dst, fallback)
            }
        },
    }
}

fn leaf_weights(n: &Element, cx: &Ctx, classifier: bool, scale: f64, require_score: bool) -> Result<Vec<(usize, f64)>> {
    if classifier {
        let dist: Vec<(usize, f64)> = n.all("ScoreDistribution").map(|d| (cx.class(d.attr("value").unwrap_or("")), fnum(d, "probability").or_else(|| fnum(d, "recordCount")).unwrap_or(0.0))).collect();
        let sum: f64 = dist.iter().map(|d| d.1).sum();
        if dist.is_empty() || sum <= 0.0 {
            Ok(vec![(cx.class(n.attr("score").unwrap_or("")), scale)])
        } else {
            Ok(dist.into_iter().map(|(c, v)| (c, v / sum * scale)).collect())
        }
    } else if require_score {
        Ok(vec![(0, fnum(n, "score").ok_or_else(|| Error::new("a PMML leaf without a numeric score"))? * scale)])
    } else {
        Ok(vec![(0, fnum(n, "score").unwrap_or(0.0) * scale)])
    }
}

/// Emit `n` (whose own predicate was already tested) and return its entry node id.
#[allow(clippy::too_many_arguments)]
fn tree_node(t: &mut Vec<Entry>, k: usize, n: &Element, cx: &Ctx, classifier: bool, scale: f64, next: &mut usize, depth: usize) -> Result<usize> {
    if depth > 512 || *next >= MAX_TREE_NODES {
        bail!("PMML tree too deep or too large");
    }
    let kids: Vec<&Element> = n.all("Node").collect();
    if kids.is_empty() {
        let id = *next;
        *next += 1;
        let weights = leaf_weights(n, cx, classifier, scale, true)?;
        t.leaf(k, id, &weights);
        return Ok(id);
    }
    let mut child_preds = Vec::with_capacity(kids.len());
    let mut child_ids = Vec::with_capacity(kids.len());
    for kid in &kids {
        child_preds.push(predicate(kid, cx)?);
        child_ids.push(tree_node(t, k, kid, cx, classifier, scale, next, depth + 1)?);
    }
    // Fallback if no child matches: the node's own score (PMML "lastPrediction" fallback).
    let needs_fallback = !child_preds.iter().any(|p| matches!(p, Pred::True));
    let mut cur = if needs_fallback {
        let leaf = *next;
        *next += 1;
        let own = leaf_weights(n, cx, classifier, scale, false)?;
        t.leaf(k, leaf, &own);
        leaf
    } else {
        child_ids[0]
    };
    // Chain children in reverse: evaluate child i; True -> child_ids[i], False/Unknown -> next child.
    for (pred, child_id) in child_preds.iter().zip(&child_ids).rev() {
        cur = compile_pred(t, k, next, pred, *child_id, cur, cur)?;
    }
    Ok(cur)
}

fn regression(model: &Element, cx: &Ctx, classifier: bool, labels: Json, source: &mut MemorySource) -> Result<Json> {
    let f = cx.fields.len();
    let tables: Vec<&Element> = model.all("RegressionTable").collect();
    if tables.is_empty() {
        bail!("RegressionModel without a RegressionTable");
    }
    const MAX_COEF: usize = 1 << 24;
    let coef_len = tables.len().checked_mul(f).filter(|&n| n <= MAX_COEF).ok_or_else(|| crate::Error::new("RegressionModel coefficient matrix too large"))?;
    let mut coef = vec![0f64; coef_len];
    let mut icp = Vec::new();
    let mut order = Vec::new();
    for (r, table) in tables.iter().enumerate() {
        icp.push(fnum(table, "intercept").unwrap_or(0.0));
        order.push(table.attr("targetCategory").map(|c| cx.class(c)).unwrap_or(r));
        for p in table.all("NumericPredictor") {
            if fnum(p, "exponent").is_some_and(|e| e != 1.0) {
                bail!("NumericPredictor exponents other than 1 are not lowered yet");
            }
            let col = cx.column(p.attr("name").unwrap_or(""))?;
            coef[r * f + col] = fnum(p, "coefficient").unwrap_or(0.0);
        }
        if table.child("CategoricalPredictor").is_some() || table.child("PredictorTerm").is_some() {
            bail!("CategoricalPredictor / PredictorTerm are not lowered yet");
        }
    }
    let norm = model.attr("normalizationMethod").unwrap_or("none");
    let f32s = |v: &[f64]| v.iter().map(|&x| Json::Float(x)).collect::<Vec<_>>();
    source.push("coefficients", vec![tables.len() as u64, f as u64], "float64", (coef.len() * 8) as u64, coef.iter().map(|&v| v as f32).collect());
    if !classifier {
        return Ok(graph("LinearRegressor", obj! { "coefficients" => f32s(&coef), "intercepts" => f32s(&icp), "targets" => tables.len() }, f, false));
    }
    // Reorder the tables to class order.
    let classes = cx.classes.len();
    let c2_len = classes.checked_mul(f).filter(|&n| n <= MAX_COEF).ok_or_else(|| crate::Error::new("RegressionModel class coefficient matrix too large"))?;
    let mut c2 = vec![0f64; c2_len];
    let mut i2 = vec![0f64; classes];
    for (r, &c) in order.iter().enumerate() {
        if c < classes {
            c2[c * f..(c + 1) * f].copy_from_slice(&coef[r * f..(r + 1) * f]);
            i2[c] = icp[r];
        }
    }
    let how = match norm {
        "softmax" => "SOFTMAX",
        "logit" if classes == 2 => "LOGISTIC",
        "none" => "NONE",
        other => bail!("normalizationMethod {other} is not lowered yet"),
    };
    // Binary logit: PMML scores the first category's table; the second has intercept 0 only.
    let mut attrs = if how == "LOGISTIC" {
        let first = order.first().copied().unwrap_or(0);
        let (w, b): (Vec<f64>, f64) = if first == 1 { (c2[f..2 * f].to_vec(), i2[1]) } else { (c2[..f].iter().map(|v| -v).collect(), -i2[0]) };
        obj! { "coefficients" => f32s(&w), "intercepts" => vec![Json::Float(b)], "post_transform" => how }
    } else {
        obj! { "coefficients" => f32s(&c2), "intercepts" => f32s(&i2), "post_transform" => how }
    };
    if let Json::Object(l) = labels {
        for (k, v) in l {
            attrs.insert(k, v);
        }
    }
    Ok(graph("LinearClassifier", attrs, f, true))
}
