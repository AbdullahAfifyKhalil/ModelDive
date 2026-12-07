//! XGBoost models saved with `save_model` as JSON (`.json`) or UBJSON (`.ubj`), and the legacy
//! binary format of XGBoost before 1.0 (`.model` / `.bin`, optionally behind a "binf" tag), which is
//! converted to the JSON layout: LearnerModelParam (136 bytes), objective and booster names,
//! GBTreeModelParam (160 bytes), per tree TreeParam (148 bytes), 20-byte nodes, 16-byte node
//! stats, then tree_info.

use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::tabular::{graph, sigmoid_inverse, Trees};
use crate::{bail, obj, Json, Result};

/// Does this JSON look like an XGBoost model?
pub fn is_model(j: &Json) -> bool {
    j.at(&["learner", "gradient_booster"]).is_some()
}

/// Strip an optional UTF-8 BOM and leading ASCII whitespace for JSON detection.
fn strip_bom_ws(b: &[u8]) -> &[u8] {
    let s = b.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(b);
    let i = s.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(s.len());
    &s[i..]
}

/// A JSON text or UBJSON document with a "learner" key, by its first bytes.
pub fn sniff(head: &[u8]) -> bool {
    if legacy_start(head).is_some() {
        return true;
    }
    let trimmed = strip_bom_ws(head);
    let text = String::from_utf8_lossy(&trimmed[..trimmed.len().min(256)]).to_string();
    (trimmed.first() == Some(&b'{') && text.contains("\"learner\""))
        || (head.first() == Some(&b'{') && head.windows(7).take(64).any(|w| w == b"learner"))
}

/// Parse a number that XGBoost may store as "5E-1" or "[5E-1,...]".
fn numbers(v: Option<&Json>) -> Vec<f64> {
    match v {
        Some(Json::Str(s)) => s.trim_matches(['[', ']']).split(',').filter_map(|p| p.trim().parse().ok()).collect(),
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_f64).collect(),
        Some(j) => j.as_f64().into_iter().collect(),
        None => Vec::new(),
    }
}

fn ints(v: Option<&Json>) -> Vec<i64> {
    v.and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)).unwrap_or(0)).collect()).unwrap_or_default()
}

/// Where a legacy binary model's LearnerModelParam starts, if `b` is one: the objective name
/// after the 136-byte parameters must read like an XGBoost objective.
fn legacy_start(b: &[u8]) -> Option<usize> {
    let start = if b.starts_with(b"binf") { 4 } else { 0 };
    let len = u64::from_le_bytes(b.get(start + 136..start + 144)?.try_into().ok()?) as usize;
    let name = b.get(start + 144..start + 144 + len.min(64))?;
    let known = ["binary:", "reg:", "multi:", "rank:", "count:", "survival:"].iter().any(|p| name.starts_with(p.as_bytes()));
    (len > 0 && len < 64 && known).then_some(start)
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| crate::Error::new("the legacy XGBoost model ends early"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap_or([0; 4])))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap_or([0; 4])))
    }
    fn string(&mut self) -> Result<String> {
        let n = u64::from_le_bytes(self.take(8)?.try_into().unwrap_or([0; 8]));
        if n > 1 << 16 {
            bail!("the legacy XGBoost model has an unreasonable string");
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
}

/// The legacy binary model as the JSON document `save_model("x.json")` would write.
fn legacy_to_json(b: &[u8], start: usize) -> Result<Json> {
    let mut r = Reader { b, at: start };
    let base_score = r.f32()?;
    let num_feature = r.i32()?.max(0);
    let num_class = r.i32()?.max(0);
    r.take(136 - 12)?;
    let objective = r.string()?;
    let booster = r.string()?;
    if booster != "gbtree" {
        bail!("legacy XGBoost booster {booster} is not supported (gbtree is)");
    }
    let num_trees = r.i32()?;
    r.take(160 - 4)?;
    if !(0..=1_000_000).contains(&num_trees) {
        bail!("the legacy XGBoost model claims {num_trees} trees");
    }
    let mut trees = Vec::with_capacity(num_trees as usize);
    for _ in 0..num_trees {
        let _roots = r.i32()?;
        let nodes = r.i32()?;
        r.take(148 - 8)?;
        if !(1..=1 << 24).contains(&nodes) {
            bail!("a legacy XGBoost tree claims {nodes} nodes");
        }
        let n = nodes as usize;
        if n.saturating_mul(36) > b.len().saturating_sub(r.at) {
            bail!("a legacy XGBoost tree claims more nodes than the file holds");
        }
        let (mut left, mut right, mut index, mut cond, mut dleft) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            let _parent = r.i32()?;
            left.push(Json::Int(r.i32()? as i64));
            right.push(Json::Int(r.i32()? as i64));
            let sindex = r.i32()? as u32;
            index.push(Json::Int((sindex & 0x7fff_ffff) as i64));
            dleft.push(Json::Int((sindex >> 31) as i64));
            cond.push(Json::Float(r.f32()? as f64));
        }
        let mut gain = Vec::with_capacity(n);
        for _ in 0..n {
            gain.push(Json::Float(r.f32()? as f64));
            r.take(12)?;
        }
        trees.push(obj! { "left_children" => left, "right_children" => right, "split_indices" => index, "split_conditions" => cond, "default_left" => dleft, "loss_changes" => gain });
    }
    let mut info = Vec::with_capacity(num_trees as usize);
    for _ in 0..num_trees {
        info.push(Json::Int(r.i32().unwrap_or(0) as i64));
    }
    Ok(obj! {
        "learner" => obj! {
            "learner_model_param" => obj! { "base_score" => base_score as f64, "num_feature" => num_feature as i64, "num_class" => num_class as i64 },
            "objective" => obj! { "name" => objective },
            "gradient_booster" => obj! { "name" => "gbtree", "model" => obj! { "trees" => trees, "tree_info" => info } },
        },
        "version" => "legacy binary (before 1.0)",
    })
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let trimmed = strip_bom_ws(&bytes);
    let j = if let Some(start) = legacy_start(&bytes) {
        legacy_to_json(&bytes, start)?
    } else if trimmed.first() == Some(&b'{') && trimmed.get(1).is_some_and(|b| b.is_ascii_whitespace() || *b == b'"' || *b == b'}') {
        Json::parse(&String::from_utf8_lossy(trimmed))?
    } else {
        crate::codec::ubjson::parse(&bytes)?
    };
    from_json(path, &j)
}

pub fn from_json(path: &Path, j: &Json) -> Result<MemorySource> {
    let learner = j.get("learner").ok_or_else(|| crate::Error::new("not an XGBoost model (no learner)"))?;
    let booster = learner.get("gradient_booster").ok_or_else(|| crate::Error::new("XGBoost model without a booster"))?;
    let kind = booster.get("name").and_then(Json::as_str).unwrap_or("gbtree");
    let model = match kind {
        "gbtree" => booster.get("model"),
        "dart" => booster.at(&["gbtree", "model"]),
        other => bail!("XGBoost booster {other} is not read (gbtree and dart are)"),
    }
    .ok_or_else(|| crate::Error::new("XGBoost model without trees"))?;
    let params = learner.get("learner_model_param");
    let num_feature = params.and_then(|p| numbers(p.get("num_feature")).first().copied()).unwrap_or(0.0).max(0.0) as usize;
    let num_class = params.and_then(|p| numbers(p.get("num_class")).first().copied()).unwrap_or(0.0).max(0.0) as usize;
    if num_class > 1 << 16 {
        bail!("XGBoost model claims {num_class} classes");
    }
    let base = params.map(|p| numbers(p.get("base_score"))).unwrap_or_default();
    let objective = learner.at(&["objective", "name"]).and_then(Json::as_str).unwrap_or("reg:squarederror").to_string();
    let tree_info = ints(model.get("tree_info"));
    let weights = if kind == "dart" { numbers(booster.get("weight_drop")) } else { Vec::new() };
    let mut trees = Trees::default();
    let mut features = num_feature;
    for (t, tree) in model.get("trees").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
        let left = ints(tree.get("left_children"));
        let right = ints(tree.get("right_children"));
        let split = ints(tree.get("split_indices"));
        let cond = numbers(tree.get("split_conditions"));
        let default_left = ints(tree.get("default_left"));
        let gain = numbers(tree.get("loss_changes"));
        let split_type = ints(tree.get("split_type"));
        let cat_nodes = ints(tree.get("categories_nodes"));
        let cat_segs = ints(tree.get("categories_segments"));
        let cat_sizes = ints(tree.get("categories_sizes"));
        let cat_pool = ints(tree.get("categories"));
        let n = left.len();
        if right.len() != n || split.len() != n || cond.len() != n {
            bail!("XGBoost tree {t} has arrays of different lengths");
        }
        let mut node_cats: std::collections::HashMap<usize, Vec<i64>> = std::collections::HashMap::new();
        for ((&nid, &seg), &sz) in cat_nodes.iter().zip(&cat_segs).zip(&cat_sizes) {
            if nid < 0 || seg < 0 || sz < 0 {
                continue;
            }
            let beg = seg as usize;
            let len = sz as usize;
            if len > 4096 {
                bail!("XGBoost tree {t} node {nid} has {len} categorical split entries");
            }
            let end = beg.saturating_add(len).min(cat_pool.len());
            if beg <= end {
                node_cats.insert(nid as usize, cat_pool[beg..end].to_vec());
            }
        }
        let class = tree_info.get(t).copied().unwrap_or(0).max(0) as usize;
        let scale = weights.get(t).copied().unwrap_or(1.0);
        let mut extra = n;
        for i in 0..n {
            if left[i] < 0 {
                trees.leaf(t, i, &[(class, cond[i] * scale)]);
            } else {
                if right[i] < 0 {
                    bail!("XGBoost tree {t} has a negative right child on internal node {i}");
                }
                let (l, r) = (left[i] as usize, right[i] as usize);
                if l >= n || r >= n {
                    bail!("XGBoost tree {t} has a child outside the tree");
                }
                let f = split[i].max(0) as usize;
                features = features.max(f + 1);
                let dleft = default_left.get(i).copied().unwrap_or(0) != 0;
                let g = gain.get(i).copied().unwrap_or(0.0);
                if split_type.get(i).copied().unwrap_or(0) == 1 {
                    // XGBoost partition-based categorical split: categories in `cats` go RIGHT;
                    // everything else goes LEFT; NaN follows `default_left`.
                    let cats = node_cats.get(&i).map(Vec::as_slice).unwrap_or(&[]);
                    if cats.is_empty() {
                        trees.branch(t, i, f, -0.5, "BRANCH_EQ", r, l, !dleft, g);
                    } else {
                        let mut ids = Vec::with_capacity(cats.len());
                        ids.push(i);
                        for _ in 1..cats.len() {
                            ids.push(extra);
                            extra += 1;
                        }
                        for (k, &cat) in cats.iter().enumerate() {
                            let next = ids.get(k + 1).copied().unwrap_or(l);
                            trees.branch(t, ids[k], f, cat as f64, "BRANCH_EQ", r, next, !dleft, if k == 0 { g } else { 0.0 });
                        }
                    }
                } else {
                    trees.branch(t, i, f, cond[i], "BRANCH_LT", l, r, dleft, g);
                }
            }
        }
    }
    let mut source = MemorySource::new(path, "xgboost");
    let names: Vec<Json> = learner.get("feature_names").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
    source.metadata = obj! {
        "objective" => objective.as_str(),
        "booster" => kind,
        "num_feature" => features,
        "num_class" => num_class,
        "base_score" => base.iter().map(|&b| Json::Float(b)).collect::<Vec<_>>(),
        "version" => j.get("version").cloned().unwrap_or(Json::Null),
        "feature_names" => names.clone(),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };
    trees.publish(&mut source, features);
    let feature_names: Vec<String> = names.iter().filter_map(Json::as_str).map(str::to_string).collect();
    let b0 = base.first().copied().unwrap_or(0.5);
    let g = match objective.as_str() {
        "binary:logistic" | "binary:hinge" | "binary:logitraw" => {
            let mut a = trees.attrs("class");
            a.insert("classlabels_int64s", vec![0i64, 1]);
            let logistic = objective == "binary:logistic";
            a.insert("base_values", vec![Json::Float(if logistic { sigmoid_inverse(b0) } else { b0 })]);
            a.insert("post_transform", if logistic { "LOGISTIC" } else { "NONE" });
            graph("TreeEnsembleClassifier", a, features, true)
        }
        "multi:softprob" | "multi:softmax" => {
            let classes = num_class.max(trees.count.min(2));
            let mut a = trees.attrs("class");
            a.insert("classlabels_int64s", (0..classes as i64).collect::<Vec<_>>());
            let bases: Vec<Json> = (0..classes).map(|k| Json::Float(base.get(k).or(base.first()).copied().unwrap_or(0.5))).collect();
            a.insert("base_values", bases);
            a.insert("post_transform", "SOFTMAX");
            graph("TreeEnsembleClassifier", a, features, true)
        }
        other => {
            let mut a = trees.attrs("target");
            a.insert("n_targets", 1);
            let logistic = other == "reg:logistic";
            let exp = matches!(other, "count:poisson" | "reg:gamma" | "reg:tweedie");
            let b = if logistic { sigmoid_inverse(b0) } else if exp { b0.max(1e-12).ln() } else { b0 };
            a.insert("base_values", vec![Json::Float(b)]);
            a.insert("post_transform", if logistic { "LOGISTIC" } else { "NONE" });
            if exp {
                source.metadata.insert("note", "the prediction is exp() of the output");
            }
            graph("TreeEnsembleRegressor", a, features, false)
        }
    };
    source.graph = Some(g);
    super::tabular::set_names(&mut source, feature_names, Vec::new());
    Ok(source)
}
