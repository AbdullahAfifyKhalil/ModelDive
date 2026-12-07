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
    let mut average_output = false;
    for line in text.lines() {
        let line = line.trim();
        if line == "end of trees" {
            break;
        }
        if line.starts_with("Tree=") {
            blocks.push(Vec::new());
            continue;
        }
        if blocks.is_empty() && line == "average_output" {
            average_output = true;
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
    if matches!(get("average_output").as_str(), "1" | "true" | "True" | "TRUE") {
        average_output = true;
    }
    let num_class: usize = get("num_class").parse().unwrap_or(1).max(1);
    if num_class > 1 << 16 {
        bail!("LightGBM model claims {num_class} classes");
    }
    let per_iter: usize = get("num_tree_per_iteration").parse().unwrap_or(num_class).max(1);
    let features: usize = get("max_feature_idx").parse::<usize>().map(|m| m.saturating_add(1)).unwrap_or(0);
    let objective = get("objective");
    let kind = objective.split_whitespace().next().unwrap_or("regression").to_string();
    let sigmoid: f64 = objective.split_whitespace().find_map(|p| p.strip_prefix("sigmoid:")).and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let binary = kind == "binary" || kind == "cross_entropy";
    // A binary model's score is sigmoid(k · sum): scale the leaves by k.
    let base_scale = if binary { sigmoid } else { 1.0 };
    let mut has_linear = matches!(get("linear_tree").as_str(), "1" | "true" | "True");
    let mut linear_consts: Vec<f32> = Vec::new();
    let mut linear_coeffs: Vec<f32> = Vec::new();
    let mut trees = Trees::default();
    for (t, b) in blocks.iter().enumerate() {
        let leaves: Vec<f64> = values(b, "leaf_value");
        let class = t % per_iter;
        let trees_for_class = if blocks.len() > class { (blocks.len() - 1 - class) / per_iter + 1 } else { 1 };
        let scale = if average_output { base_scale / trees_for_class as f64 } else { base_scale };
        if b.iter().any(|(k, v)| (k == "is_linear" && v.trim() == "1") || k == "leaf_coeff") {
            has_linear = true;
            linear_consts.extend(values::<f64>(b, "leaf_const").into_iter().map(|v| v as f32));
            for (k, v) in b {
                if k == "leaf_coeff" {
                    linear_coeffs.extend(v.split_whitespace().filter_map(|x| x.parse::<f32>().ok()));
                }
            }
        }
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
                let u = usize::try_from(c).ok()?;
                (u < n).then_some(u)
            } else {
                let k = (-1i64).checked_sub(c).and_then(|v| usize::try_from(v).ok())?;
                (k < leaves.len()).then(|| n + k)
            }
        };
        if n == 0 {
            trees.leaf(t, 0, &[(class, leaves[0] * scale)]);
            continue;
        }
        let bounds: Vec<usize> = values(b, "cat_boundaries");
        let words: Vec<u64> = values(b, "cat_threshold");
        // Extra node ids for equality chains (categorical splits and zero-as-missing guards).
        let mut extra = n + leaves.len();
        for i in 0..n {
            if dt[i] & 1 != 0 {
                // Categorical: the categories whose bits are set go left; anything else (other
                // categories, negatives, NaN) goes right. Lowered as x == c1 ? left : x == c2 ? ...
                let (Some(l), Some(r)) = (child(left[i]), child(right[i])) else { bail!("LightGBM tree {t} has a child outside the tree") };
                if !thr[i].is_finite() || thr[i] < 0.0 {
                    bail!("LightGBM tree {t}: invalid categorical threshold index");
                }
                let idx = thr[i] as usize;
                let (Some(&from), Some(&to)) = (bounds.get(idx), bounds.get(idx + 1)) else { bail!("LightGBM tree {t}: a categorical split points outside cat_boundaries") };
                if from > to || to > words.len() {
                    bail!("LightGBM tree {t}: invalid cat_boundaries range {from}..{to}");
                }
                let mut cats = Vec::new();
                for (w, word) in words[from..to].iter().enumerate() {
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
            if thr[i].is_nan() {
                bail!("LightGBM tree {t} has a NaN split threshold");
            }
            let threshold = if thr[i].is_infinite() {
                if thr[i].is_sign_positive() { f64::MAX } else { f64::MIN }
            } else {
                thr[i]
            };
            let default_left = dt[i] & 2 != 0;
            let missing = (dt[i] >> 2) & 3;
            let (Some(l), Some(r)) = (child(left[i]), child(right[i])) else { bail!("LightGBM tree {t} has a child outside the tree") };
            let g = gain.get(i).copied().unwrap_or(0.0);
            if missing == 1 && (0.0 <= threshold) != default_left {
                // MissingType::Zero (`zero_as_missing`): both 0.0 and NaN route to `default_left`.
                let check_id = extra;
                extra += 1;
                let zero_target = if default_left { l } else { r };
                trees.branch(t, i, feat[i], 0.0, "BRANCH_EQ", zero_target, check_id, true, g);
                trees.branch(t, check_id, feat[i], threshold, "BRANCH_LEQ", l, r, default_left, 0.0);
            } else {
                // MissingType::None treats NaN as 0; MissingType::NaN / Zero route NaN to `default_left`.
                let missing_left = if missing == 0 { 0.0 <= threshold } else { default_left };
                trees.branch(t, i, feat[i], threshold, "BRANCH_LEQ", l, r, missing_left, g);
            }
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
        "average_output" => average_output,
        "linear_tree" => has_linear,
        "feature_names" => get("feature_names").split_whitespace().map(|s| Json::Str(s.into())).collect::<Vec<_>>(),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };
    trees.publish(&mut source, features);
    if !linear_consts.is_empty() {
        let len = linear_consts.len() as u64;
        source.push("trees/leaf_const", vec![len], "float32", len * 4, linear_consts);
    }
    if !linear_coeffs.is_empty() {
        let len = linear_coeffs.len() as u64;
        source.push("trees/leaf_coeff", vec![len], "float32", len * 4, linear_coeffs);
    }
    let feature_names: Vec<String> = get("feature_names").split_whitespace().map(str::to_string).collect();
    if has_linear {
        source.metadata.insert(
            "graph_note",
            "LightGBM linear trees (is_linear=1 / leaf_coeff) cannot be lowered to constant-leaf ONNX TreeEnsemble without losing per-leaf slopes",
        );
    } else {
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
    }
    super::tabular::set_names(&mut source, feature_names, Vec::new());
    Ok(source)
}
