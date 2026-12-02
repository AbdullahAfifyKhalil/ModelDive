//! LightGBM text models (`model.txt`, `save_model`): a key=value header, then one block per tree.

use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::tabular::{graph, Trees};
use crate::{bail, obj, Json, Result};

pub fn sniff(head: &[u8]) -> bool {
    head.starts_with(b"tree\n") || head.starts_with(b"tree\r\n")
}

fn values<T: std::str::FromStr>(block: &[(String, String)], key: &str) -> Vec<T> {
    block.iter().find(|(k, _)| k == key).map(|(_, v)| v.split_whitespace().filter_map(|x| x.parse().ok()).collect()).unwrap_or_default()
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let text = String::from_utf8_lossy(&bytes);
    if !sniff(text.as_bytes()) {
        bail!("not a LightGBM text model");
    }
    let mut header: Vec<(String, String)> = Vec::new();
    let mut blocks: Vec<Vec<(String, String)>> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line == "end of trees" {
            break;
        }
        if line.starts_with("Tree=") {
            blocks.push(Vec::new());
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            match blocks.last_mut() {
                Some(b) => b.push((k.to_string(), v.to_string())),
                None => header.push((k.to_string(), v.to_string())),
            }
        }
    }
    let get = |k: &str| header.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone()).unwrap_or_default();
    let num_class: usize = get("num_class").parse().unwrap_or(1).max(1);
    let per_iter: usize = get("num_tree_per_iteration").parse().unwrap_or(num_class).max(1);
    let features: usize = get("max_feature_idx").parse::<usize>().map(|m| m + 1).unwrap_or(0);
    let objective = get("objective");
    let kind = objective.split_whitespace().next().unwrap_or("regression").to_string();
    let sigmoid: f64 = objective.split_whitespace().find_map(|p| p.strip_prefix("sigmoid:")).and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let binary = kind == "binary" || kind == "cross_entropy";
    // A binary model's score is sigmoid(k · sum): scale the leaves by k.
    let scale = if binary { sigmoid } else { 1.0 };
    let mut trees = Trees::default();
    for (t, b) in blocks.iter().enumerate() {
        let leaves: Vec<f64> = values(b, "leaf_value");
        let class = t % per_iter;
        let feat: Vec<usize> = values(b, "split_feature");
        let thr: Vec<f64> = values(b, "threshold");
        let dt: Vec<u32> = values(b, "decision_type");
        let left: Vec<i64> = values(b, "left_child");
        let right: Vec<i64> = values(b, "right_child");
        let gain: Vec<f64> = values(b, "split_gain");
        let n = feat.len();
        if leaves.is_empty() || thr.len() != n || left.len() != n || right.len() != n || dt.len() != n {
            bail!("LightGBM tree {t} is incomplete");
        }
        // Internal nodes are 0..n, leaves n..n+leaves (child -1-k is leaf k).
        let child = |c: i64| -> Option<usize> {
            if c >= 0 {
                (c as usize) < n
            } else {
                ((-1 - c) as usize) < leaves.len()
            }
            .then(|| if c >= 0 { c as usize } else { n + (-1 - c) as usize })
        };
        if n == 0 {
            trees.leaf(t, 0, &[(class, leaves[0] * scale)]);
            continue;
        }
        let bounds: Vec<usize> = values(b, "cat_boundaries");
        let words: Vec<u64> = values(b, "cat_threshold");
        // Extra node ids for the equality chains of categorical splits.
        let mut extra = n + leaves.len();
        for i in 0..n {
            if dt[i] & 1 != 0 {
                // Categorical: the categories whose bits are set go left; anything else (other
                // categories, negatives, NaN) goes right. Lowered as x == c1 ? left : x == c2 ? ...
                let (Some(l), Some(r)) = (child(left[i]), child(right[i])) else { bail!("LightGBM tree {t} has a child outside the tree") };
                let idx = thr[i].max(0.0) as usize;
                let (Some(&from), Some(&to)) = (bounds.get(idx), bounds.get(idx + 1)) else { bail!("LightGBM tree {t}: a categorical split points outside cat_boundaries") };
                let mut cats = Vec::new();
                for (w, word) in words.get(from..to.min(words.len()).max(from)).unwrap_or(&[]).iter().enumerate() {
                    for bit in 0..32 {
                        if word >> bit & 1 == 1 {
                            cats.push((w * 32 + bit) as f64);
                        }
                    }
                }
                if cats.len() > 4096 {
                    bail!("LightGBM tree {t}: a categorical split with {} categories", cats.len());
                }
                if cats.is_empty() {
                    cats.push(-0.5); // never equal to a category: always right
                }
                // LightGBM casts the input to int (toward zero) before the lookup, so category c
                // takes [c, c + 1) (and (-1, 1) for 0); NaN counts as 0 unless the missing type
                // is NaN, which sends it right.
                let g = gain.get(i).copied().unwrap_or(0.0);
                let nan_is_zero = (dt[i] >> 2) & 3 != 2;
                let mut ids: Vec<usize> = vec![i];
                for _ in 1..2 * cats.len() {
                    ids.push(extra);
                    extra += 1;
                }
                for (k, &c) in cats.iter().enumerate() {
                    let (lo_id, hi_id) = (ids[2 * k], ids[2 * k + 1]);
                    let next = ids.get(2 * k + 2).copied().unwrap_or(r);
                    let zero = c == 0.0;
                    let lo_mode = if zero { "BRANCH_GT" } else { "BRANCH_GTE" };
                    trees.branch(t, lo_id, feat[i], if zero { -1.0 } else { c }, lo_mode, hi_id, next, zero && nan_is_zero, if k == 0 { g } else { 0.0 });
                    trees.branch(t, hi_id, feat[i], c + 1.0, "BRANCH_LT", l, next, zero && nan_is_zero, 0.0);
                }
                continue;
            }
            let default_left = dt[i] & 2 != 0;
            let missing = (dt[i] >> 2) & 3;
            // Missing type None: NaN is treated as 0; NaN and Zero: NaN takes the default side.
            let missing_left = if missing == 0 { 0.0 <= thr[i] } else { default_left };
            let (Some(l), Some(r)) = (child(left[i]), child(right[i])) else { bail!("LightGBM tree {t} has a child outside the tree") };
            trees.branch(t, i, feat[i], thr[i], "BRANCH_LEQ", l, r, missing_left, gain.get(i).copied().unwrap_or(0.0));
        }
        for (k, &v) in leaves.iter().enumerate() {
            trees.leaf(t, n + k, &[(class, v * scale)]);
        }
    }
    let mut source = MemorySource::new(path, "lightgbm");
    source.metadata = obj! {
        "objective" => objective.as_str(),
        "version" => get("version"),
        "num_class" => num_class,
        "num_feature" => features,
        "feature_names" => get("feature_names").split_whitespace().map(|s| Json::Str(s.into())).collect::<Vec<_>>(),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };
    trees.publish(&mut source, features);
    let feature_names: Vec<String> = get("feature_names").split_whitespace().map(str::to_string).collect();
    let g = if binary {
        let mut a = trees.attrs("class");
        a.insert("classlabels_int64s", vec![0i64, 1]);
        a.insert("post_transform", "LOGISTIC");
        graph("TreeEnsembleClassifier", a, features, true)
    } else if kind.starts_with("multiclass") {
        let mut a = trees.attrs("class");
        a.insert("classlabels_int64s", (0..num_class as i64).collect::<Vec<_>>());
        a.insert("post_transform", if kind == "multiclassova" { "LOGISTIC" } else { "SOFTMAX" });
        graph("TreeEnsembleClassifier", a, features, true)
    } else {
        let mut a = trees.attrs("target");
        a.insert("n_targets", 1);
        if matches!(kind.as_str(), "poisson" | "gamma" | "tweedie") {
            source.metadata.insert("note", "the prediction is exp() of the output");
        }
        graph("TreeEnsembleRegressor", a, features, false)
    };
    source.graph = Some(g);
    super::tabular::set_names(&mut source, feature_names, Vec::new());
    Ok(source)
}
