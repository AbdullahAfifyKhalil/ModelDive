//! Shared pieces of the classical-ML readers: trees in ONNX-ML form, the one-node graphs that run
//! them, and the tensors shown for a tree ensemble.

use super::memory::MemorySource;
use crate::{obj, Json};

/// Trees being collected in the flat attribute layout of ONNX-ML `TreeEnsemble*`.
#[derive(Default)]
pub struct Trees {
    tree: Vec<i64>,
    node: Vec<i64>,
    feature: Vec<i64>,
    value: Vec<f64>,
    mode: Vec<&'static str>,
    yes: Vec<i64>,
    no: Vec<i64>,
    missing: Vec<i64>,
    t_tree: Vec<i64>,
    t_node: Vec<i64>,
    t_id: Vec<i64>,
    t_weight: Vec<f64>,
    /// Splits per feature and summed gain per feature (when the format records gain).
    pub splits: Vec<f64>,
    pub gain: Vec<f64>,
    pub count: usize,
}

impl Trees {
    #[allow(clippy::too_many_arguments)]
    pub fn branch(&mut self, tree: usize, node: usize, feature: usize, threshold: f64, mode: &'static str, yes: usize, no: usize, missing_yes: bool, gain: f64) {
        self.tree.push(tree as i64);
        self.node.push(node as i64);
        self.feature.push(feature as i64);
        self.value.push(threshold);
        self.mode.push(mode);
        self.yes.push(yes as i64);
        self.no.push(no as i64);
        self.missing.push(i64::from(missing_yes));
        // Feature indices come from the file: count only sane ones (the runner rejects the rest).
        if feature < 1 << 16 {
            if self.splits.len() <= feature {
                self.splits.resize(feature + 1, 0.0);
                self.gain.resize(feature + 1, 0.0);
            }
            self.splits[feature] += 1.0;
            self.gain[feature] += gain;
        }
        self.count = self.count.max(tree + 1);
    }

    pub fn leaf(&mut self, tree: usize, node: usize, weights: &[(usize, f64)]) {
        self.tree.push(tree as i64);
        self.node.push(node as i64);
        self.feature.push(0);
        self.value.push(0.0);
        self.mode.push("LEAF");
        self.yes.push(0);
        self.no.push(0);
        self.missing.push(0);
        for &(id, w) in weights {
            self.t_tree.push(tree as i64);
            self.t_node.push(node as i64);
            self.t_id.push(id as i64);
            self.t_weight.push(w);
        }
        self.count = self.count.max(tree + 1);
    }

    pub fn nodes(&self) -> usize {
        self.tree.len()
    }

    /// The node attributes, with leaf weights under `prefix` ("target" or "class").
    pub fn attrs(&self, prefix: &str) -> Json {
        let mut a = obj! {
            "nodes_treeids" => self.tree.clone(),
            "nodes_nodeids" => self.node.clone(),
            "nodes_featureids" => self.feature.clone(),
            "nodes_values" => self.value.iter().map(|&v| Json::Float(v)).collect::<Vec<_>>(),
            "nodes_modes" => self.mode.iter().map(|m| Json::Str((*m).into())).collect::<Vec<_>>(),
            "nodes_truenodeids" => self.yes.clone(),
            "nodes_falsenodeids" => self.no.clone(),
            "nodes_missing_value_tracks_true" => self.missing.clone(),
        };
        a.insert(format!("{prefix}_treeids"), self.t_tree.clone());
        a.insert(format!("{prefix}_nodeids"), self.t_node.clone());
        a.insert(format!("{prefix}_ids"), self.t_id.clone());
        a.insert(format!("{prefix}_weights"), self.t_weight.iter().map(|&v| Json::Float(v)).collect::<Vec<_>>());
        a
    }

    /// Show the ensemble as tensors (one value per node) so the Tensors and Health views have
    /// something to read, and record its summary in `extras`.
    pub fn publish(&self, source: &mut MemorySource, features: usize) {
        let n = self.tree.len() as u64;
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let i32s = |v: &[i64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        source.push("trees/feature", vec![n], "int32", n * 4, i32s(&self.feature));
        source.push("trees/threshold", vec![n], "float32", n * 4, f32s(&self.value));
        let leaves = self.t_weight.len() as u64;
        source.push("trees/leaf_value", vec![leaves], "float32", leaves * 4, f32s(&self.t_weight));
        let mut splits = self.splits.clone();
        // `features` comes from the file: never trust it for an allocation.
        splits.resize(features.min(1 << 16).max(splits.len()), 0.0);
        let mut gain = self.gain.clone();
        gain.resize(splits.len(), 0.0);
        source.extras.insert("trees", self.count);
        source.extras.insert("tree_nodes", self.tree.len());
        source.extras.insert("feature_splits", splits.iter().map(|&v| Json::Float(v)).collect::<Vec<_>>());
        if gain.iter().any(|&g| g > 0.0) {
            source.extras.insert("feature_gain", gain.iter().map(|&v| Json::Float(v)).collect::<Vec<_>>());
        }
    }
}

/// Record the file's own feature names and class labels in `extras` (`feature_names`,
/// `class_labels`), when it stores them. Class labels come from the graph's classifier node when
/// the reader gives none. Bounded: names are untrusted text.
pub fn set_names(source: &mut MemorySource, features: Vec<String>, classes: Vec<String>) {
    let clean = |v: Vec<String>| -> Vec<Json> { v.into_iter().take(1 << 16).map(|s| Json::Str(s.chars().take(200).collect())).collect() };
    let mut classes = classes;
    if classes.is_empty() {
        if let Some(g) = &source.graph {
            for n in g.get("nodes").and_then(Json::as_array).unwrap_or(&[]).iter().rev() {
                let Some(a) = n.get("attrs") else { continue };
                if let Some(v) = a.get("classlabels_strings").and_then(Json::as_array) {
                    classes = v.iter().filter_map(Json::as_str).map(str::to_string).collect();
                } else if let Some(v) = a.get("classlabels_int64s").and_then(Json::as_array) {
                    classes = v.iter().filter_map(Json::as_i64).map(|i| i.to_string()).collect();
                }
                if !classes.is_empty() {
                    break;
                }
            }
        }
    }
    if features.iter().any(|f| !f.is_empty()) {
        source.extras.insert("feature_names", clean(features));
    }
    if !classes.is_empty() {
        source.extras.insert("class_labels", clean(classes));
    }
}

/// A one-node graph: X [1, features] -> the model's outputs.
pub fn graph(op: &str, attrs: Json, features: usize, classifier: bool) -> Json {
    let outputs: Vec<&str> = if classifier { vec!["label", "probabilities"] } else { vec!["variable"] };
    graph_chain(vec![(op.to_string(), attrs)], features, &outputs)
}

/// A chain of single-input ML nodes (a pipeline): X -> step 1 -> ... -> the last step's outputs.
pub fn graph_chain(steps: Vec<(String, Json)>, features: usize, last_outputs: &[&str]) -> Json {
    let mut nodes = Vec::new();
    let mut x = "X".to_string();
    let count = steps.len();
    for (i, (op, attrs)) in steps.into_iter().enumerate() {
        let outs: Vec<String> = if i + 1 == count { last_outputs.iter().map(|s| s.to_string()).collect() } else { vec![format!("step{i}")] };
        nodes.push(obj! { "name" => format!("{op}_{i}"), "op" => op.as_str(), "domain" => "ai.onnx.ml", "inputs" => vec![x.clone()], "outputs" => outs.clone(), "attrs" => attrs });
        x = outs.first().cloned().unwrap_or_default();
    }
    let outputs: Vec<Json> = last_outputs.iter().map(|o| obj! { "name" => *o, "shape" => Json::Array(vec![]) }).collect();
    obj! {
        "nodes" => nodes,
        "inputs" => vec![obj! { "name" => "X", "shape" => vec![Json::Int(1), Json::Int(features as i64)] }],
        "outputs" => outputs,
        "tabular" => true,
    }
}

pub fn sigmoid_inverse(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    (p / (1.0 - p)).ln()
}
