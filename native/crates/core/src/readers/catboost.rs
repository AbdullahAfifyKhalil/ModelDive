//! CatBoost models: `.cbm` (the "CBM1" header, a FlatBuffer `TModelCore`, and optional
//! `static_provider_v1`, `text_process_v2`, and `embed_process_1` trailer sections from
//! CatBoost's model.fbs / features.fbs / ctr_data.fbs / text_processing_collection.fbs /
//! embedding_processing_collection.fbs) and the JSON export (`save_model(format="json")`).
//!
//! Symmetric (oblivious) trees and non-symmetric trees (Depthwise / Lossguide growth) from both
//! `.cbm` and JSON exports are lowered into ONNX-ML `TreeEnsemble*` graphs. Models with
//! categorical, text, or embedding features prepend a `CatBoostPreprocess` node that computes
//! CatBoost's CityHash64 v1.0.3 hashes, one-hot indicators, online CTR lookups, text estimated
//! features (BoW, NaiveBayes, BM25 with MurmurHash64A dictionaries), and embedding estimated
//! features (LDA projections and L2 KNN) into the virtual feature vector consumed by the tree
//! ensemble.

use std::collections::HashMap;
use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::tabular::{graph, Trees};
use crate::codec::flatbuf;
use crate::{bail, obj, Json, Result};

pub fn sniff(head: &[u8]) -> bool {
    head.starts_with(b"CBM1")
        || head.first() == Some(&b'{')
            && (head.windows(15).any(|w| w == b"oblivious_trees")
                || head.windows(15).any(|w| w == b"\"features_info\"")
                || head.windows(10).any(|w| w == b"\"ctr_data\""))
}

/// CatBoost `ECtrType` enum values (from `ctr_data.fbs`).
const CTR_BORDERS: u8 = 0;
const CTR_BUCKETS: u8 = 1;
const CTR_BINARIZED_TARGET_MEAN: u8 = 2;
const CTR_FLOAT_TARGET_MEAN: u8 = 3;
const CTR_COUNTER: u8 = 4;
const CTR_FEATURE_FREQ: u8 = 5;

fn ctr_type_from_str(s: &str) -> u8 {
    match s {
        "Borders" => CTR_BORDERS,
        "Buckets" => CTR_BUCKETS,
        "BinarizedTargetMeanValue" => CTR_BINARIZED_TARGET_MEAN,
        "FloatTargetMeanValue" => CTR_FLOAT_TARGET_MEAN,
        "Counter" => CTR_COUNTER,
        "FeatureFreq" => CTR_FEATURE_FREQ,
        _ => CTR_BORDERS,
    }
}

/// One CatBoost tree split in canonical form.
#[derive(Clone, Copy, Debug)]
enum SplitRef {
    /// Float feature `feat` (index into `Model::floats`), threshold `border`.
    Float { feat: usize, border: f64 },
    /// One-hot indicator `slot` (index into `Model::onehot_splits`).
    OneHot { slot: usize },
    /// Online CTR feature `ctr_idx` (index into `Model::ctrs`), threshold `border`.
    Ctr { ctr_idx: usize, border: f64 },
    /// Text or embedding estimated feature `est_idx` (index into `Model::estimated`), threshold `border`.
    Estimated { est_idx: usize, border: f64 },
}

/// Canonical hash key matching a `TCtrFeature`'s `TModelCtrBase` to its `TCtrValueTable`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CtrBaseKey {
    cats: Vec<i32>,
    floats: Vec<(i32, u32)>,
    one_hots: Vec<(i32, i32)>,
    ctr_type: u8,
    target_border_classifier_idx: i32,
}

#[derive(Clone, Debug)]
struct CtrSpec {
    table_idx: usize,
    ctr_type: u8,
    target_border_idx: i32,
    prior_num: f64,
    prior_denom: f64,
    shift: f64,
    scale: f64,
    cats: Vec<i32>,
    float_splits: Vec<(i32, f64)>,
    oh_splits: Vec<(i32, i32)>,
    borders: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct CtrTable {
    ctr_type: u8,
    counter_denominator: i32,
    target_classes_count: i32,
    keys: Vec<u64>,
    /// Flat counts: `keys.len() * stride` (`stride = target_classes_count` for Borders/Buckets,
    /// `1` for Counter/FeatureFreq/TargetMean).
    values: Vec<i64>,
    /// For BinarizedTargetMeanValue / FloatTargetMeanValue: `keys.len()` float sums.
    mean_sums: Vec<f64>,
}

/// CatBoost `TokenizerV1` options from `text_process_v2`.
#[derive(Clone, Debug)]
struct TextTokenizer {
    lowercasing: bool,
    separator_type: u32,
    delimiter: String,
    split_by_set: bool,
    skip_empty: bool,
    number_process_policy: u32,
    number_token: String,
}

/// CatBoost `MMapDictionary` (MurmurHash64A unigram and optional n-gram tables).
#[derive(Clone, Debug)]
struct TextDictionary {
    gram_order: u32,
    skip_step: u32,
    /// Unigram MurmurHash64A(utf8) -> token id (stored as flat `(hash, id)` pairs).
    unigrams: Vec<(u64, u32)>,
    /// N-gram MurmurHash64A(le_u32_slice) -> token id (when `gram_order > 1`).
    ngrams: Vec<(u64, u32)>,
}

#[derive(Clone, Debug)]
enum TextCalcerKind {
    Bow,
    NaiveBayes {
        num_classes: u32,
        class_prior: f64,
        token_prior: f64,
        num_seen_tokens: u32,
        class_docs: Vec<u32>,
        class_total_tokens: Vec<u64>,
        freqs: Vec<Vec<(u32, u32)>>,
    },
    Bm25 {
        num_classes: u32,
        k: f64,
        b: f64,
        prior: f64,
        total_tokens: u64,
        class_total_tokens: Vec<u64>,
        freqs: Vec<Vec<(u32, u32)>>,
    },
}

#[derive(Clone, Debug)]
struct TextCalcer {
    tok_idx: usize,
    dict_idx: usize,
    active: Vec<u32>,
    kind: TextCalcerKind,
}

#[derive(Clone, Debug)]
enum EmbedCalcerKind {
    Lda {
        dim: usize,
        proj_dim: usize,
        proj: Vec<f32>,
    },
    Knn {
        dim: usize,
        k: usize,
        is_classification: bool,
        targets_cls: Vec<u32>,
        targets_reg: Vec<f32>,
        vecs: Vec<f32>,
    },
}

#[derive(Clone, Debug)]
struct EmbedCalcer {
    active: Vec<u32>,
    kind: EmbedCalcerKind,
}

/// One CatBoost `TEstimatedFeature` (derived from a text or embedding feature via a calcer).
#[derive(Clone, Debug)]
struct EstimatedSpec {
    /// `0` = Text, `1` = Embedding.
    source_type: u8,
    /// Index into `Model::texts` (when text) or `Model::embeddings` (when embedding).
    source_idx: usize,
    /// Index into `Model::text_calcers` (when text) or `Model::embed_calcers` (when embedding).
    calcer_idx: usize,
    /// Local feature index within the calcer.
    local_idx: usize,
    borders: Vec<f64>,
}

struct Model {
    dim: usize,
    /// Per float feature: (flat_feature_index, borders, nan_as_true).
    floats: Vec<(usize, Vec<f64>, bool)>,
    /// Per categorical feature: flat_feature_index.
    cats: Vec<usize>,
    /// Per text feature: flat_feature_index.
    texts: Vec<usize>,
    /// Per embedding feature: (flat_feature_index, dimension).
    embeddings: Vec<(usize, usize)>,
    /// Flattened one-hot splits: (cat_feature_index, expected i32 hash).
    onehot_splits: Vec<(usize, i32)>,
    /// Online CTR feature definitions.
    ctrs: Vec<CtrSpec>,
    /// CTR value hash tables referenced by `CtrSpec::table_idx`.
    ctr_tables: Vec<CtrTable>,
    /// Text tokenizers referenced by `TextCalcer::tok_idx`.
    text_tokenizers: Vec<TextTokenizer>,
    /// Text dictionaries referenced by `TextCalcer::dict_idx`.
    text_dicts: Vec<TextDictionary>,
    /// Text feature calcers (BoW, NaiveBayes, BM25).
    text_calcers: Vec<TextCalcer>,
    /// Embedding feature calcers (LDA, KNN).
    embed_calcers: Vec<EmbedCalcer>,
    /// Estimated features from text and embedding calcers.
    estimated: Vec<EstimatedSpec>,
    /// Per symmetric tree: splits and leaf values (2^depth × dim).
    trees: Vec<(Vec<SplitRef>, Vec<f64>)>,
    scale: f64,
    bias: Vec<f64>,
    loss: String,
    info: Json,
    /// Feature names by flat input column (FeatureId), when the file keeps them.
    names: Vec<(usize, String)>,
    /// Non-symmetric trees (Depthwise / Lossguide), each as its nodes in pre-order.
    general: Vec<Vec<GNode>>,
}

/// A node of a non-symmetric tree: a split (split_ref, left, right) or a leaf.
enum GNode {
    Split(SplitRef, usize, usize),
    Leaf(Vec<f64>),
}

/// Google CityHash64 v1.0.3 (matching CatBoost / Yandex `util/digest/city.cpp`) for hashing
/// fallback `TOneHotFeature.StringValues` when `Values` is absent.
fn cityhash64_v103(s: &[u8]) -> u64 {
    const K0: u64 = 0xc3a5c85c97cb3127;
    const K1: u64 = 0xb492b66fbe98f273;
    const K2: u64 = 0x9ae16a3b2f90404f;
    const K3: u64 = 0xc949d7c7509e6557;
    let fetch64 = |off: usize| u64::from_le_bytes(s[off..off + 8].try_into().unwrap());
    let fetch32 = |off: usize| u32::from_le_bytes(s[off..off + 4].try_into().unwrap()) as u64;
    let shift_mix = |v: u64| v ^ (v >> 47);
    let hash16 = |u: u64, v: u64| -> u64 {
        const KMUL: u64 = 0x9ddfea08eb382d69;
        let mut a = (u ^ v).wrapping_mul(KMUL);
        a ^= a >> 47;
        let mut b = (v ^ a).wrapping_mul(KMUL);
        b ^= b >> 47;
        b.wrapping_mul(KMUL)
    };
    let weak32 = |off: usize, mut a: u64, mut b: u64| -> (u64, u64) {
        let (w, x, y, z) = (fetch64(off), fetch64(off + 8), fetch64(off + 16), fetch64(off + 24));
        a = a.wrapping_add(w);
        b = b.wrapping_add(a).wrapping_add(z).rotate_right(21);
        let c = a;
        a = a.wrapping_add(x).wrapping_add(y);
        b = b.wrapping_add(a.rotate_right(44));
        (a.wrapping_add(z), b.wrapping_add(c))
    };
    let n = s.len();
    if n <= 16 {
        if n > 8 {
            let a = fetch64(0);
            let b = fetch64(n - 8);
            return hash16(a, b.wrapping_add(n as u64).rotate_right(n as u32)) ^ b;
        }
        if n >= 4 {
            let a = fetch32(0);
            return hash16((n as u64).wrapping_add(a << 3), fetch32(n - 4));
        }
        if n > 0 {
            let y = (s[0] as u64) + ((s[n >> 1] as u64) << 8);
            let z = (n as u64) + ((s[n - 1] as u64) << 2);
            return shift_mix(y.wrapping_mul(K2) ^ z.wrapping_mul(K3)).wrapping_mul(K2);
        }
        return K2;
    }
    if n <= 32 {
        let a = fetch64(0).wrapping_mul(K1);
        let b = fetch64(8);
        let c = fetch64(n - 8).wrapping_mul(K2);
        let d = fetch64(n - 16).wrapping_mul(K0);
        return hash16(
            a.wrapping_sub(b).rotate_right(43).wrapping_add(c.rotate_right(30)).wrapping_add(d),
            a.wrapping_add((b ^ K3).rotate_right(20)).wrapping_sub(c).wrapping_add(n as u64),
        );
    }
    if n <= 64 {
        let mut z = fetch64(24);
        let mut a = fetch64(0).wrapping_add((n as u64).wrapping_add(fetch64(n - 16)).wrapping_mul(K0));
        let mut b = a.wrapping_add(z).rotate_right(52);
        let mut c = a.rotate_right(37);
        a = a.wrapping_add(fetch64(8));
        c = c.wrapping_add(a.rotate_right(7));
        a = a.wrapping_add(fetch64(16));
        let vf = a.wrapping_add(z);
        let vs = b.wrapping_add(a.rotate_right(31)).wrapping_add(c);
        a = fetch64(16).wrapping_add(fetch64(n - 32));
        z = fetch64(n - 8);
        b = a.wrapping_add(z).rotate_right(52);
        c = a.rotate_right(37);
        a = a.wrapping_add(fetch64(n - 24));
        c = c.wrapping_add(a.rotate_right(7));
        a = a.wrapping_add(fetch64(n - 16));
        let wf = a.wrapping_add(z);
        let ws = b.wrapping_add(a.rotate_right(31)).wrapping_add(c);
        let r = shift_mix(vf.wrapping_add(ws).wrapping_mul(K2).wrapping_add(wf.wrapping_add(vs).wrapping_mul(K0)));
        return shift_mix(r.wrapping_mul(K0).wrapping_add(vs)).wrapping_mul(K2);
    }
    let mut x = fetch64(0);
    let mut y = fetch64(n - 16) ^ K1;
    let mut z = fetch64(n - 56) ^ K0;
    let mut v = weak32(n - 64, n as u64, y);
    let mut w = weak32(n - 32, (n as u64).wrapping_mul(K1), K0);
    z = z.wrapping_add(shift_mix(v.1).wrapping_mul(K1));
    x = z.wrapping_add(x).rotate_right(39).wrapping_mul(K1);
    y = y.rotate_right(33).wrapping_mul(K1);
    let mut off = 0usize;
    let mut rem = (n - 1) & !63;
    loop {
        x = x.wrapping_add(y).wrapping_add(v.0).wrapping_add(fetch64(off + 16)).rotate_right(37).wrapping_mul(K1);
        y = y.wrapping_add(v.1).wrapping_add(fetch64(off + 48)).rotate_right(42).wrapping_mul(K1);
        x ^= w.1;
        y ^= v.0;
        z = (z ^ w.0).rotate_right(33);
        v = weak32(off, v.1.wrapping_mul(K1), x.wrapping_add(w.0));
        w = weak32(off + 32, z.wrapping_add(w.1), y);
        std::mem::swap(&mut z, &mut x);
        off += 64;
        rem -= 64;
        if rem == 0 {
            break;
        }
    }
    hash16(
        hash16(v.0, w.0).wrapping_add(shift_mix(y).wrapping_mul(K1)).wrapping_add(z),
        hash16(v.1, w.1).wrapping_add(x),
    )
}

fn parse_json_split(s: &Json, flat: &[SplitRef], onehot_splits: &[(usize, i32)]) -> Result<SplitRef> {
    if let Some(si) = s.get("split_index").and_then(Json::as_i64) {
        if let Some(&sr) = usize::try_from(si).ok().and_then(|i| flat.get(i)) {
            return Ok(sr);
        }
    }
    match s.get("split_type").and_then(Json::as_str).unwrap_or("FloatFeature") {
        "FloatFeature" => {
            let f = s.get("float_feature_index").and_then(Json::as_f64).unwrap_or(-1.0).max(0.0) as usize;
            let b = s.get("border").and_then(Json::as_f64).unwrap_or(0.0);
            Ok(SplitRef::Float { feat: f, border: b })
        }
        "OneHotFeature" => {
            let ci = s.get("cat_feature_index").and_then(Json::as_f64).unwrap_or(0.0).max(0.0) as usize;
            let val = s.get("value").and_then(Json::as_i64).unwrap_or(0) as i32;
            let Some(slot) = onehot_splits.iter().position(|&e| e == (ci, val)) else {
                bail!("a CatBoost OneHotFeature split ({ci}, {val}) is missing from features_info");
            };
            Ok(SplitRef::OneHot { slot })
        }
        other => bail!("a CatBoost split of type '{other}' is missing split_index"),
    }
}

fn gtree(j: &Json, flat: &[SplitRef], onehot_splits: &[(usize, i32)], out: &mut Vec<GNode>, depth: usize) -> Result<usize> {
    if depth > 64 || out.len() > 1 << 20 {
        bail!("a CatBoost tree is too deep");
    }
    let at = out.len();
    if let Some(s) = j.get("split") {
        let sr = parse_json_split(s, flat, onehot_splits)?;
        out.push(GNode::Split(sr, 0, 0));
        let (Some(l), Some(r)) = (j.get("left"), j.get("right")) else { bail!("a CatBoost split without both branches") };
        let li = gtree(l, flat, onehot_splits, out, depth + 1)?;
        let ri = gtree(r, flat, onehot_splits, out, depth + 1)?;
        out[at] = GNode::Split(sr, li, ri);
    } else {
        let v = match j.get("value") {
            Some(Json::Array(a)) => a.iter().filter_map(Json::as_f64).collect(),
            Some(v) => v.as_f64().into_iter().collect(),
            None => bail!("a CatBoost leaf without a value"),
        };
        out.push(GNode::Leaf(v));
    }
    Ok(at)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let m = if bytes.starts_with(b"CBM1") { from_cbm(&bytes)? } else { from_json(&Json::parse(&String::from_utf8_lossy(&bytes))?)? };
    let mut source = MemorySource::new(path, "catboost");
    let has_preprocess = !m.cats.is_empty()
        || !m.onehot_splits.is_empty()
        || !m.ctrs.is_empty()
        || !m.texts.is_empty()
        || !m.embeddings.is_empty()
        || !m.estimated.is_empty();
    let n_floats = m.floats.len();
    let n_oh = m.onehot_splits.len();
    let n_ctrs = m.ctrs.len();
    let n_est = m.estimated.len();
    let total_flat_cols = m
        .floats
        .iter()
        .map(|f| f.0 + 1)
        .chain(m.cats.iter().map(|&c| c + 1))
        .chain(m.texts.iter().map(|&t| t + 1))
        .chain(m.embeddings.iter().map(|&(e, _)| e + 1))
        .max()
        .unwrap_or(0);
    let tree_features = if has_preprocess { n_floats + n_oh + n_ctrs + n_est } else { total_flat_cols };
    let classifier = matches!(m.loss.as_str(), "Logloss" | "CrossEntropy" | "MultiClass" | "MultiClassOneVsAll");

    let resolve_split = |sr: SplitRef, k: usize| -> Result<(usize, f64, bool)> {
        match sr {
            SplitRef::Float { feat, border } => {
                let Some((col, _, nan_above)) = m.floats.get(feat) else {
                    bail!("tree {k} splits on an unknown float feature {feat}");
                };
                let vcol = if has_preprocess { feat } else { *col };
                Ok((vcol, border, !nan_above))
            }
            SplitRef::OneHot { slot } => {
                if slot >= n_oh {
                    bail!("tree {k} splits on an unknown one-hot feature {slot}");
                }
                Ok((n_floats + slot, 0.5, true))
            }
            SplitRef::Ctr { ctr_idx, border } => {
                if ctr_idx >= n_ctrs {
                    bail!("tree {k} splits on an unknown CTR feature {ctr_idx}");
                }
                Ok((n_floats + n_oh + ctr_idx, border, true))
            }
            SplitRef::Estimated { est_idx, border } => {
                if est_idx >= n_est {
                    bail!("tree {k} splits on an unknown estimated feature {est_idx}");
                }
                Ok((n_floats + n_oh + n_ctrs + est_idx, border, true))
            }
        }
    };

    let mut t = Trees::default();
    for (k, (splits, leaves)) in m.trees.iter().enumerate() {
        let depth = splits.len();
        if depth > 16 || (1usize << depth).checked_mul(m.dim) != Some(leaves.len()) {
            bail!("tree {k}: {} leaf values for depth {depth} and {} dimensions", leaves.len(), m.dim);
        }
        let branches = (1usize << depth) - 1;
        for node in 0..branches {
            let level = (usize::BITS - (node + 1).leading_zeros() - 1) as usize;
            let (col, border, missing_yes) = resolve_split(splits[level], k)?;
            t.branch(k, node, col, border, "BRANCH_LEQ", 2 * node + 1, 2 * node + 2, missing_yes, 0.0);
        }
        for leaf_pos in 0..(1usize << depth) {
            let mut index = 0;
            for level in 0..depth {
                if leaf_pos >> (depth - 1 - level) & 1 == 1 {
                    index |= 1 << level;
                }
            }
            let w: Vec<(usize, f64)> = (0..m.dim).map(|d| (if m.loss == "Logloss" || m.loss == "CrossEntropy" { 0 } else { d }, leaves[index * m.dim + d] * m.scale)).collect();
            t.leaf(k, branches + leaf_pos, &w);
        }
    }
    let binary = m.loss == "Logloss" || m.loss == "CrossEntropy";
    for (k, nodes) in m.general.iter().enumerate() {
        let k = m.trees.len() + k;
        for (id, n) in nodes.iter().enumerate() {
            match n {
                GNode::Split(sr, l, r) => {
                    let (col, border, missing_yes) = resolve_split(*sr, k)?;
                    t.branch(k, id, col, border, "BRANCH_LEQ", *l, *r, missing_yes, 0.0);
                }
                GNode::Leaf(v) => {
                    if v.len() != m.dim {
                        bail!("tree {k}: a leaf has {} values for {} dimensions", v.len(), m.dim);
                    }
                    let w: Vec<(usize, f64)> = v.iter().enumerate().map(|(d, x)| (if binary { 0 } else { d }, x * m.scale)).collect();
                    t.leaf(k, id, &w);
                }
            }
        }
    }
    let how = match m.loss.as_str() {
        "Logloss" | "CrossEntropy" => "LOGISTIC",
        "MultiClass" => "SOFTMAX",
        "MultiClassOneVsAll" => "LOGISTIC",
        _ => "NONE",
    };
    let mut attrs = t.attrs(if classifier { "class" } else { "target" });
    attrs.insert("post_transform", how);
    attrs.insert("base_values", m.bias.iter().map(|&b| Json::Float(b)).collect::<Vec<_>>());
    if classifier {
        let classes = if m.dim == 1 { 2 } else { m.dim };
        attrs.insert("classlabels_int64s", (0..classes as i64).collect::<Vec<_>>());
    } else {
        attrs.insert("n_targets", m.dim);
    }
    source.metadata = obj! {
        "loss_function" => m.loss.clone(),
        "trees" => m.trees.len() + m.general.len(),
        "tree_kind" => if m.general.is_empty() { "symmetric (oblivious)" } else { "non-symmetric (Depthwise / Lossguide)" },
        "approx_dimension" => m.dim,
        "float_features" => n_floats,
        "cat_features" => m.cats.len(),
        "text_features" => m.texts.len(),
        "embedding_features" => m.embeddings.len(),
        "one_hot_features" => n_oh,
        "ctr_features" => n_ctrs,
        "ctr_tables" => m.ctr_tables.len(),
        "estimated_features" => n_est,
        "text_calcers" => m.text_calcers.len(),
        "embed_calcers" => m.embed_calcers.len(),
        "scale" => m.scale,
        "info" => m.info.clone(),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };

    let tree_op = if classifier { "TreeEnsembleClassifier" } else { "TreeEnsembleRegressor" };
    source.graph = if !has_preprocess {
        Some(graph(tree_op, attrs, tree_features, classifier))
    } else {
        Some(build_preprocess_graph(&m, tree_op, attrs, total_flat_cols, classifier))
    };

    t.publish(&mut source, tree_features);
    let mut names = vec![String::new(); total_flat_cols.min(1 << 16)];
    for (col, n) in &m.names {
        if let Some(slot) = names.get_mut(*col) {
            slot.clone_from(n);
        }
    }
    super::tabular::set_names(&mut source, names, Vec::new());
    Ok(source)
}

fn build_preprocess_graph(m: &Model, tree_op: &str, tree_attrs: Json, total_flat_cols: usize, classifier: bool) -> Json {
    let ctr_specs_json: Vec<Json> = m
        .ctrs
        .iter()
        .map(|c| {
            obj! {
                "table_idx" => c.table_idx as i64,
                "ctr_type" => c.ctr_type as i64,
                "target_border_idx" => c.target_border_idx as i64,
                "prior_num" => Json::Float(c.prior_num),
                "prior_denom" => Json::Float(c.prior_denom),
                "shift" => Json::Float(c.shift),
                "scale" => Json::Float(c.scale),
                "cats" => c.cats.iter().map(|&v| Json::Int(v as i64)).collect::<Vec<_>>(),
                "float_indices" => c.float_splits.iter().map(|&(i, _)| Json::Int(i as i64)).collect::<Vec<_>>(),
                "float_borders" => c.float_splits.iter().map(|&(_, b)| Json::Float(b)).collect::<Vec<_>>(),
                "oh_cat_indices" => c.oh_splits.iter().map(|&(i, _)| Json::Int(i as i64)).collect::<Vec<_>>(),
                "oh_values" => c.oh_splits.iter().map(|&(_, v)| Json::Int(v as i64)).collect::<Vec<_>>(),
            }
        })
        .collect();
    let ctr_tables_json: Vec<Json> = m
        .ctr_tables
        .iter()
        .map(|tb| {
            obj! {
                "ctr_type" => tb.ctr_type as i64,
                "counter_denominator" => tb.counter_denominator as i64,
                "target_classes_count" => tb.target_classes_count as i64,
                "keys" => tb.keys.iter().map(|&k| Json::Int(k as i64)).collect::<Vec<_>>(),
                "values" => tb.values.iter().map(|&v| Json::Int(v)).collect::<Vec<_>>(),
                "mean_sums" => tb.mean_sums.iter().map(|&v| Json::Float(v)).collect::<Vec<_>>(),
            }
        })
        .collect();

    let mut graph_inputs = Vec::new();
    let mut prep_inputs = Vec::new();
    let mut input_kinds = Vec::new();
    if !m.floats.is_empty() {
        graph_inputs.push(obj! { "name" => "X", "shape" => vec![Json::Int(1), Json::Int(m.floats.len() as i64)], "dtype" => "float32" });
        prep_inputs.push("X".to_string());
        input_kinds.push(Json::Str("float".into()));
    }
    if !m.cats.is_empty() || !m.onehot_splits.is_empty() || !m.ctrs.is_empty() {
        graph_inputs.push(obj! { "name" => "cat_features", "shape" => vec![Json::Int(1), Json::Int(m.cats.len() as i64)], "dtype" => "string" });
        prep_inputs.push("cat_features".to_string());
        input_kinds.push(Json::Str("cat".into()));
    }
    if !m.texts.is_empty() {
        graph_inputs.push(obj! { "name" => "text_features", "shape" => vec![Json::Int(1), Json::Int(m.texts.len() as i64)], "dtype" => "string" });
        prep_inputs.push("text_features".to_string());
        input_kinds.push(Json::Str("text".into()));
    }
    if !m.embeddings.is_empty() {
        let total_emb_dim: usize = m.embeddings.iter().map(|&(_, d)| d).sum();
        graph_inputs.push(obj! { "name" => "embedding_features", "shape" => vec![Json::Int(1), Json::Int(total_emb_dim as i64)], "dtype" => "float32" });
        prep_inputs.push("embedding_features".to_string());
        input_kinds.push(Json::Str("embedding".into()));
    }

    let mut prep_attrs = obj! {
        "float_flat_indices" => m.floats.iter().map(|f| Json::Int(f.0 as i64)).collect::<Vec<_>>(),
        "float_nan_as_true" => m.floats.iter().map(|f| Json::Int(i64::from(f.2))).collect::<Vec<_>>(),
        "cat_flat_indices" => m.cats.iter().map(|&c| Json::Int(c as i64)).collect::<Vec<_>>(),
        "total_flat_cols" => total_flat_cols as i64,
        "onehot_cat_indices" => m.onehot_splits.iter().map(|&(c, _)| Json::Int(c as i64)).collect::<Vec<_>>(),
        "onehot_values" => m.onehot_splits.iter().map(|&(_, v)| Json::Int(v as i64)).collect::<Vec<_>>(),
        "ctr_specs" => ctr_specs_json,
        "ctr_tables" => ctr_tables_json,
        "input_kinds" => input_kinds,
    };

    if !m.texts.is_empty() || !m.embeddings.is_empty() || !m.estimated.is_empty() {
        prep_attrs.insert("text_flat_indices", m.texts.iter().map(|&t| Json::Int(t as i64)).collect::<Vec<_>>());
        prep_attrs.insert("embedding_flat_indices", m.embeddings.iter().map(|&(e, _)| Json::Int(e as i64)).collect::<Vec<_>>());
        prep_attrs.insert("embedding_dims", m.embeddings.iter().map(|&(_, d)| Json::Int(d as i64)).collect::<Vec<_>>());
        let toks_json: Vec<Json> = m
            .text_tokenizers
            .iter()
            .map(|tk| {
                obj! {
                    "lowercasing" => i64::from(tk.lowercasing),
                    "separator_type" => tk.separator_type as i64,
                    "delimiter" => tk.delimiter.clone(),
                    "split_by_set" => i64::from(tk.split_by_set),
                    "skip_empty" => i64::from(tk.skip_empty),
                    "number_process_policy" => tk.number_process_policy as i64,
                    "number_token" => tk.number_token.clone(),
                }
            })
            .collect();
        let dicts_json: Vec<Json> = m
            .text_dicts
            .iter()
            .map(|d| {
                obj! {
                    "gram_order" => d.gram_order as i64,
                    "skip_step" => d.skip_step as i64,
                    "uni_keys" => d.unigrams.iter().map(|&(k, _)| Json::Int(k as i64)).collect::<Vec<_>>(),
                    "uni_vals" => d.unigrams.iter().map(|&(_, v)| Json::Int(v as i64)).collect::<Vec<_>>(),
                    "ng_keys" => d.ngrams.iter().map(|&(k, _)| Json::Int(k as i64)).collect::<Vec<_>>(),
                    "ng_vals" => d.ngrams.iter().map(|&(_, v)| Json::Int(v as i64)).collect::<Vec<_>>(),
                }
            })
            .collect();
        let tcalc_json: Vec<Json> = m
            .text_calcers
            .iter()
            .map(|c| {
                let active: Vec<Json> = c.active.iter().map(|&v| Json::Int(v as i64)).collect();
                match &c.kind {
                    TextCalcerKind::Bow => obj! {
                        "kind" => "bow",
                        "tok_idx" => c.tok_idx as i64,
                        "dict_idx" => c.dict_idx as i64,
                        "active" => active,
                    },
                    TextCalcerKind::NaiveBayes {
                        num_classes,
                        class_prior,
                        token_prior,
                        num_seen_tokens,
                        class_docs,
                        class_total_tokens,
                        freqs,
                    } => {
                        let fk: Vec<Json> = freqs.iter().map(|m| Json::Array(m.iter().map(|&(k, _)| Json::Int(k as i64)).collect())).collect();
                        let fv: Vec<Json> = freqs.iter().map(|m| Json::Array(m.iter().map(|&(_, v)| Json::Int(v as i64)).collect())).collect();
                        obj! {
                            "kind" => "nb",
                            "tok_idx" => c.tok_idx as i64,
                            "dict_idx" => c.dict_idx as i64,
                            "active" => active,
                            "num_classes" => *num_classes as i64,
                            "class_prior" => Json::Float(*class_prior),
                            "token_prior" => Json::Float(*token_prior),
                            "num_seen_tokens" => *num_seen_tokens as i64,
                            "class_docs" => class_docs.iter().map(|&v| Json::Int(v as i64)).collect::<Vec<_>>(),
                            "class_total_tokens" => class_total_tokens.iter().map(|&v| Json::Int(v as i64)).collect::<Vec<_>>(),
                            "freq_keys" => fk,
                            "freq_vals" => fv,
                        }
                    }
                    TextCalcerKind::Bm25 { num_classes, k, b, prior, total_tokens, class_total_tokens, freqs } => {
                        let fk: Vec<Json> = freqs.iter().map(|m| Json::Array(m.iter().map(|&(k, _)| Json::Int(k as i64)).collect())).collect();
                        let fv: Vec<Json> = freqs.iter().map(|m| Json::Array(m.iter().map(|&(_, v)| Json::Int(v as i64)).collect())).collect();
                        obj! {
                            "kind" => "bm25",
                            "tok_idx" => c.tok_idx as i64,
                            "dict_idx" => c.dict_idx as i64,
                            "active" => active,
                            "num_classes" => *num_classes as i64,
                            "k" => Json::Float(*k),
                            "b" => Json::Float(*b),
                            "prior" => Json::Float(*prior),
                            "total_tokens" => *total_tokens as i64,
                            "class_total_tokens" => class_total_tokens.iter().map(|&v| Json::Int(v as i64)).collect::<Vec<_>>(),
                            "freq_keys" => fk,
                            "freq_vals" => fv,
                        }
                    }
                }
            })
            .collect();
        let ecalc_json: Vec<Json> = m
            .embed_calcers
            .iter()
            .map(|c| {
                let active: Vec<Json> = c.active.iter().map(|&v| Json::Int(v as i64)).collect();
                match &c.kind {
                    EmbedCalcerKind::Lda { dim, proj_dim, proj } => obj! {
                        "kind" => "lda",
                        "active" => active,
                        "dim" => *dim as i64,
                        "proj_dim" => *proj_dim as i64,
                        "proj" => proj.iter().map(|&v| Json::Float(f64::from(v))).collect::<Vec<_>>(),
                    },
                    EmbedCalcerKind::Knn { dim, k, is_classification, targets_cls, targets_reg, vecs } => obj! {
                        "kind" => "knn",
                        "active" => active,
                        "dim" => *dim as i64,
                        "k" => *k as i64,
                        "is_classification" => i64::from(*is_classification),
                        "targets_cls" => targets_cls.iter().map(|&v| Json::Int(v as i64)).collect::<Vec<_>>(),
                        "targets_reg" => targets_reg.iter().map(|&v| Json::Float(f64::from(v))).collect::<Vec<_>>(),
                        "vecs" => vecs.iter().map(|&v| Json::Float(f64::from(v))).collect::<Vec<_>>(),
                    },
                }
            })
            .collect();
        let est_json: Vec<Json> = m
            .estimated
            .iter()
            .map(|e| {
                obj! {
                    "source_type" => e.source_type as i64,
                    "source_idx" => e.source_idx as i64,
                    "calcer_idx" => e.calcer_idx as i64,
                    "local_idx" => e.local_idx as i64,
                }
            })
            .collect();
        prep_attrs.insert("text_tokenizers", toks_json);
        prep_attrs.insert("text_dicts", dicts_json);
        prep_attrs.insert("text_calcers", tcalc_json);
        prep_attrs.insert("embed_calcers", ecalc_json);
        prep_attrs.insert("estimated_specs", est_json);
    }

    let last_outputs: Vec<&str> = if classifier { vec!["label", "probabilities"] } else { vec!["variable"] };
    let nodes = vec![
        obj! {
            "name" => "CatBoostPreprocess_0",
            "op" => "CatBoostPreprocess",
            "domain" => "ai.onnx.ml",
            "inputs" => prep_inputs,
            "outputs" => vec!["cb_features"],
            "attrs" => prep_attrs,
        },
        obj! {
            "name" => format!("{tree_op}_1"),
            "op" => tree_op,
            "domain" => "ai.onnx.ml",
            "inputs" => vec!["cb_features"],
            "outputs" => last_outputs.iter().map(|s| Json::Str((*s).into())).collect::<Vec<_>>(),
            "attrs" => tree_attrs,
        },
    ];
    let outputs: Vec<Json> = last_outputs.iter().map(|o| obj! { "name" => *o, "shape" => Json::Array(vec![]) }).collect();
    obj! {
        "nodes" => nodes,
        "inputs" => graph_inputs,
        "outputs" => outputs,
        "tabular" => true,
    }
}

fn build_flat_splits(
    floats: &[(usize, Vec<f64>, bool)],
    onehot_splits: &[(usize, i32)],
    ctrs: &[CtrSpec],
    estimated: &[EstimatedSpec],
) -> Vec<SplitRef> {
    // Canonical CatBoost global binary feature order:
    // FloatFeatures -> EstimatedFeatures -> OneHotFeatures -> CtrFeatures.
    let mut flat = Vec::new();
    for (feat, f) in floats.iter().enumerate() {
        for &border in &f.1 {
            flat.push(SplitRef::Float { feat, border });
        }
    }
    for (est_idx, e) in estimated.iter().enumerate() {
        for &border in &e.borders {
            flat.push(SplitRef::Estimated { est_idx, border });
        }
    }
    for slot in 0..onehot_splits.len() {
        flat.push(SplitRef::OneHot { slot });
    }
    for (ctr_idx, c) in ctrs.iter().enumerate() {
        for &border in &c.borders {
            flat.push(SplitRef::Ctr { ctr_idx, border });
        }
    }
    flat
}

fn from_json(j: &Json) -> Result<Model> {
    let num = |v: Option<&Json>| v.and_then(Json::as_f64);
    let floats: Vec<(usize, Vec<f64>, bool)> = j
        .at(&["features_info", "float_features"])
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|f| {
            let col = num(f.get("flat_feature_index")).or_else(|| num(f.get("feature_index"))).unwrap_or(0.0).max(0.0) as usize;
            let borders = f.get("borders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
            (col, borders, f.get("nan_value_treatment").and_then(Json::as_str) == Some("AsTrue"))
        })
        .collect();

    let raw_cats = j.at(&["features_info", "categorical_features"]).and_then(Json::as_array).unwrap_or(&[]);
    let mut cats = Vec::with_capacity(raw_cats.len());
    let mut onehot_splits = Vec::new();
    for (ci, c) in raw_cats.iter().enumerate() {
        let col = num(c.get("flat_feature_index")).or_else(|| num(c.get("feature_index"))).unwrap_or(ci as f64).max(0.0) as usize;
        cats.push(col);
        if let Some(vals) = c.get("values").and_then(Json::as_array) {
            for v in vals {
                if let Some(iv) = v.as_i64() {
                    onehot_splits.push((ci, iv as i32));
                } else if let Some(sv) = v.as_str() {
                    onehot_splits.push((ci, cityhash64_v103(sv.as_bytes()) as i32));
                }
            }
        }
    }

    // Parse JSON `ctr_data` object: identifier string -> CtrTable.
    let mut ctr_tables = Vec::new();
    let mut ident_to_table: HashMap<String, usize> = HashMap::new();
    if let Some(Json::Object(entries)) = j.get("ctr_data") {
        for (ident, td) in entries {
            let stride = td.get("hash_stride").and_then(Json::as_i64).unwrap_or(2).max(2) as usize;
            let counter_denominator = td.get("counter_denominator").and_then(Json::as_i64).unwrap_or(0) as i32;
            let ctr_type = Json::parse(ident)
                .ok()
                .and_then(|p| p.get("type").and_then(Json::as_str).map(ctr_type_from_str))
                .unwrap_or(if counter_denominator > 0 { CTR_COUNTER } else { CTR_BORDERS });
            let hm = td.get("hash_map").and_then(Json::as_array).unwrap_or(&[]);
            let mut keys = Vec::new();
            let mut values = Vec::new();
            let mut mean_sums = Vec::new();
            let mut i = 0;
            while i + stride <= hm.len() {
                let key = hm[i]
                    .as_str()
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| hm[i].as_i64().map(|v| v as u64));
                if let Some(k) = key.filter(|&k| k != u64::MAX) {
                    keys.push(k);
                    if matches!(ctr_type, CTR_BINARIZED_TARGET_MEAN | CTR_FLOAT_TARGET_MEAN) && stride >= 3 {
                        mean_sums.push(hm[i + 1].as_f64().unwrap_or(0.0));
                        values.push(hm[i + 2].as_i64().unwrap_or(0));
                    } else {
                        for item in &hm[i + 1..i + stride] {
                            values.push(item.as_i64().unwrap_or_else(|| item.as_f64().unwrap_or(0.0) as i64));
                        }
                    }
                }
                i += stride;
            }
            let target_classes_count = if matches!(ctr_type, CTR_BORDERS | CTR_BUCKETS) { (stride - 1) as i32 } else { 0 };
            let idx = ctr_tables.len();
            ctr_tables.push(CtrTable { ctr_type, counter_denominator, target_classes_count, keys, values, mean_sums });
            ident_to_table.insert(ident.clone(), idx);
        }
    }

    let mut ctrs = Vec::new();
    for c in j.at(&["features_info", "ctrs"]).and_then(Json::as_array).unwrap_or(&[]) {
        let ctr_type = c.get("ctr_type").and_then(Json::as_str).map(ctr_type_from_str).unwrap_or(CTR_BORDERS);
        let ident = c.get("identifier").and_then(Json::as_str).unwrap_or("");
        let table_idx = ident_to_table.get(ident).copied().unwrap_or(usize::MAX);
        if table_idx == usize::MAX {
            bail!("CatBoost JSON CTR '{ident}' is missing its ctr_data table");
        }
        // Keep table ctr_type consistent with the CTR feature's declared type.
        ctr_tables[table_idx].ctr_type = ctr_type;
        let mut comb_cats = Vec::new();
        let mut float_splits = Vec::new();
        let mut oh_splits = Vec::new();
        for e in c.get("elements").and_then(Json::as_array).unwrap_or(&[]) {
            match e.get("combination_element").and_then(Json::as_str).unwrap_or("") {
                "cat_feature_value" => {
                    comb_cats.push(e.get("cat_feature_index").and_then(Json::as_i64).unwrap_or(0) as i32);
                }
                "float_feature" => {
                    let fi = e.get("float_feature_index").and_then(Json::as_i64).unwrap_or(0) as i32;
                    let b = e.get("border").and_then(Json::as_f64).unwrap_or(0.0);
                    float_splits.push((fi, b));
                }
                "cat_feature_exact_value" | "one_hot_feature" => {
                    let ci = e.get("cat_feature_index").and_then(Json::as_i64).unwrap_or(0) as i32;
                    let val = e
                        .get("value")
                        .and_then(Json::as_i64)
                        .map(|v| v as i32)
                        .or_else(|| e.get("value").and_then(Json::as_str).map(|s| cityhash64_v103(s.as_bytes()) as i32))
                        .unwrap_or(0);
                    oh_splits.push((ci, val));
                }
                _ => {}
            }
        }
        let borders = c.get("borders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        ctrs.push(CtrSpec {
            table_idx,
            ctr_type,
            target_border_idx: c.get("target_border_idx").and_then(Json::as_i64).unwrap_or(0) as i32,
            prior_num: num(c.get("prior_numerator")).unwrap_or(0.0),
            // Note: CatBoost's JSON writer spells this "prior_denomerator".
            prior_denom: num(c.get("prior_denomerator")).or_else(|| num(c.get("prior_denominator"))).unwrap_or(1.0),
            shift: num(c.get("shift")).unwrap_or(0.0),
            scale: num(c.get("scale")).unwrap_or(1.0),
            cats: comb_cats,
            float_splits,
            oh_splits,
            borders,
        });
    }

    // Parse optional JSON text / embedding / estimated features when present.
    let raw_texts = j.at(&["features_info", "text_features"]).and_then(Json::as_array).unwrap_or(&[]);
    let mut texts = Vec::with_capacity(raw_texts.len());
    for (ti, tf) in raw_texts.iter().enumerate() {
        let col = num(tf.get("flat_feature_index")).or_else(|| num(tf.get("feature_index"))).unwrap_or(ti as f64).max(0.0) as usize;
        texts.push(col);
    }
    let raw_embs = j.at(&["features_info", "embedding_features"]).and_then(Json::as_array).unwrap_or(&[]);
    let mut embeddings = Vec::with_capacity(raw_embs.len());
    for (ei, ef) in raw_embs.iter().enumerate() {
        let col = num(ef.get("flat_feature_index")).or_else(|| num(ef.get("feature_index"))).unwrap_or(ei as f64).max(0.0) as usize;
        let edim = ef.get("dimension").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        embeddings.push((col, edim));
    }
    let (text_tokenizers, text_dicts, text_calcers, embed_calcers, estimated) = parse_json_estimated(j);

    let flat = build_flat_splits(&floats, &onehot_splits, &ctrs, &estimated);

    let mut trees = Vec::new();
    let mut general = Vec::new();
    if let Some(raw) = j.get("trees").and_then(Json::as_array) {
        for t in raw {
            let mut nodes = Vec::new();
            gtree(t, &flat, &onehot_splits, &mut nodes, 0)?;
            general.push(nodes);
        }
    }
    let empty = Vec::new();
    let raw = match j.get("oblivious_trees").and_then(Json::as_array) {
        Some(r) => r,
        None if !general.is_empty() => &empty[..],
        None => bail!("no oblivious_trees or trees in this CatBoost export"),
    };
    for t in raw {
        let mut splits = Vec::new();
        for s in t.get("splits").and_then(Json::as_array).unwrap_or(&[]) {
            splits.push(parse_json_split(s, &flat, &onehot_splits)?);
        }
        let leaves = t.get("leaf_values").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        trees.push((splits, leaves));
    }
    let sb = j.get("scale_and_bias").and_then(Json::as_array).unwrap_or(&[]);
    let scale = sb.first().and_then(Json::as_f64).unwrap_or(1.0);
    let bias: Vec<f64> = match sb.get(1) {
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_f64).collect(),
        Some(v) => v.as_f64().into_iter().collect(),
        None => vec![],
    };
    let loss = j.at(&["model_info", "params", "loss_function", "type"]).and_then(Json::as_str).unwrap_or("RMSE").to_string();
    let leaf_dim = general.first().and_then(|n: &Vec<GNode>| n.iter().find_map(|g| if let GNode::Leaf(v) = g { Some(v.len()) } else { None }));
    let dim = trees
        .first()
        .map(|(s, l): &(Vec<SplitRef>, Vec<f64>)| {
            if s.len() > 16 {
                0
            } else {
                (l.len() >> s.len()).max(1)
            }
        })
        .or(leaf_dim)
        .unwrap_or(1);
    if dim == 0 || dim > 1 << 16 {
        bail!("CatBoost model has invalid output dimension {dim}");
    }
    let mut names: Vec<(usize, String)> = j
        .at(&["features_info", "float_features"])
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|f| Some((num(f.get("flat_feature_index")).or_else(|| num(f.get("feature_index")))?.max(0.0) as usize, f.get("feature_id")?.as_str()?.to_string())))
        .collect();
    for c in raw_cats {
        if let (Some(col), Some(name)) = (num(c.get("flat_feature_index")).or_else(|| num(c.get("feature_index"))), c.get("feature_id").and_then(Json::as_str).filter(|s| !s.is_empty())) {
            names.push((col.max(0.0) as usize, name.to_string()));
        }
    }
    for tf in raw_texts {
        if let (Some(col), Some(name)) = (num(tf.get("flat_feature_index")).or_else(|| num(tf.get("feature_index"))), tf.get("feature_id").and_then(Json::as_str).filter(|s| !s.is_empty())) {
            names.push((col.max(0.0) as usize, name.to_string()));
        }
    }
    for ef in raw_embs {
        if let (Some(col), Some(name)) = (num(ef.get("flat_feature_index")).or_else(|| num(ef.get("feature_index"))), ef.get("feature_id").and_then(Json::as_str).filter(|s| !s.is_empty())) {
            names.push((col.max(0.0) as usize, name.to_string()));
        }
    }
    Ok(Model {
        dim,
        floats,
        cats,
        texts,
        embeddings,
        onehot_splits,
        ctrs,
        ctr_tables,
        text_tokenizers,
        text_dicts,
        text_calcers,
        embed_calcers,
        estimated,
        trees,
        scale,
        bias,
        loss,
        info: obj! { "format" => "json" },
        names,
        general,
    })
}

/// Optional JSON parser for text/embedding processing collections and estimated features.
#[allow(clippy::type_complexity)]
fn parse_json_estimated(j: &Json) -> (Vec<TextTokenizer>, Vec<TextDictionary>, Vec<TextCalcer>, Vec<EmbedCalcer>, Vec<EstimatedSpec>) {
    let mut toks = Vec::new();
    let mut dicts = Vec::new();
    let mut tcalcers = Vec::new();
    let mut ecalcers = Vec::new();
    let mut estimated = Vec::new();
    let mut tcalc_by_id: HashMap<String, usize> = HashMap::new();
    let mut ecalc_by_id: HashMap<String, usize> = HashMap::new();

    if let Some(tp) = j.get("text_processing") {
        for tk in tp.get("tokenizers").and_then(Json::as_array).unwrap_or(&[]) {
            toks.push(TextTokenizer {
                lowercasing: tk.get("lowercasing").and_then(Json::as_i64).unwrap_or(0) != 0
                    || tk.get("lowercasing").and_then(Json::as_bool).unwrap_or(false),
                separator_type: tk.get("separator_type").and_then(Json::as_i64).unwrap_or(0).max(0) as u32,
                delimiter: tk.get("delimiter").and_then(Json::as_str).unwrap_or(" ").to_string(),
                split_by_set: tk.get("split_by_set").and_then(Json::as_i64).unwrap_or(0) != 0,
                skip_empty: tk.get("skip_empty").and_then(Json::as_i64).unwrap_or(1) != 0,
                number_process_policy: tk.get("number_process_policy").and_then(Json::as_i64).unwrap_or(0).max(0) as u32,
                number_token: tk.get("number_token").and_then(Json::as_str).unwrap_or("").to_string(),
            });
        }
        for d in tp.get("dictionaries").and_then(Json::as_array).unwrap_or(&[]) {
            let mut unigrams = Vec::new();
            if let Some(Json::Object(m)) = d.get("unigrams") {
                for (w, id) in m {
                    if let Some(iv) = id.as_i64() {
                        unigrams.push((murmurhash64a(w.as_bytes(), 0), iv as u32));
                    }
                }
            }
            let gram_order = d.get("gram_order").and_then(Json::as_i64).unwrap_or(1).max(1) as u32;
            let skip_step = d.get("skip_step").and_then(Json::as_i64).unwrap_or(0).max(0) as u32;
            dicts.push(TextDictionary { gram_order, skip_step, unigrams, ngrams: Vec::new() });
        }
        for c in tp.get("calcers").and_then(Json::as_array).unwrap_or(&[]) {
            let id = c.get("id").and_then(Json::as_str).unwrap_or("").to_string();
            let tok_idx = c.get("tokenizer_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
            let dict_idx = c.get("dictionary_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
            let active: Vec<u32> = c.get("active").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
            let kind = match c.get("kind").and_then(Json::as_str).unwrap_or("BoW") {
                "NaiveBayes" => TextCalcerKind::NaiveBayes {
                    num_classes: c.get("num_classes").and_then(Json::as_i64).unwrap_or(2).max(2) as u32,
                    class_prior: c.get("class_prior").and_then(Json::as_f64).unwrap_or(0.5),
                    token_prior: c.get("token_prior").and_then(Json::as_f64).unwrap_or(0.5),
                    num_seen_tokens: c.get("num_seen_tokens").and_then(Json::as_i64).unwrap_or(0).max(0) as u32,
                    class_docs: c.get("class_docs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect(),
                    class_total_tokens: c.get("class_total_tokens").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u64).collect(),
                    freqs: Vec::new(),
                },
                "BM25" => TextCalcerKind::Bm25 {
                    num_classes: c.get("num_classes").and_then(Json::as_i64).unwrap_or(2).max(2) as u32,
                    k: c.get("k").and_then(Json::as_f64).unwrap_or(1.5),
                    b: c.get("b").and_then(Json::as_f64).unwrap_or(0.75),
                    prior: c.get("prior").and_then(Json::as_f64).unwrap_or(1e-3),
                    total_tokens: c.get("total_tokens").and_then(Json::as_i64).unwrap_or(0).max(0) as u64,
                    class_total_tokens: c.get("class_total_tokens").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u64).collect(),
                    freqs: Vec::new(),
                },
                _ => TextCalcerKind::Bow,
            };
            let idx = tcalcers.len();
            tcalcers.push(TextCalcer { tok_idx, dict_idx, active, kind });
            if !id.is_empty() {
                tcalc_by_id.insert(id, idx);
            }
        }
    }
    if let Some(ep) = j.get("embedding_processing") {
        for c in ep.get("calcers").and_then(Json::as_array).unwrap_or(&[]) {
            let id = c.get("id").and_then(Json::as_str).unwrap_or("").to_string();
            let active: Vec<u32> = c.get("active").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
            let kind = match c.get("kind").and_then(Json::as_str).unwrap_or("LDA") {
                "KNN" => {
                    let is_cls = c.get("is_classification").and_then(Json::as_i64).unwrap_or(1) != 0;
                    EmbedCalcerKind::Knn {
                        dim: c.get("dim").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
                        k: c.get("k").and_then(Json::as_i64).unwrap_or(5).max(1) as usize,
                        is_classification: is_cls,
                        targets_cls: c.get("targets_cls").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect(),
                        targets_reg: c.get("targets_reg").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
                        vecs: c.get("vecs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
                    }
                }
                _ => EmbedCalcerKind::Lda {
                    dim: c.get("dim").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
                    proj_dim: c.get("proj_dim").and_then(Json::as_i64).unwrap_or(1).max(1) as usize,
                    proj: c.get("proj").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
                },
            };
            let idx = ecalcers.len();
            ecalcers.push(EmbedCalcer { active, kind });
            if !id.is_empty() {
                ecalc_by_id.insert(id, idx);
            }
        }
    }
    for ef in j.at(&["features_info", "estimated_features"]).and_then(Json::as_array).unwrap_or(&[]) {
        let source_type = match ef.get("source_feature_type").and_then(Json::as_str) {
            Some("Embedding") => 1,
            _ => ef.get("source_feature_type").and_then(Json::as_i64).unwrap_or(0) as u8,
        };
        let source_idx = ef.get("source_feature_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let local_idx = ef.get("local_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let cid = ef.get("calcer_id").and_then(Json::as_str).unwrap_or("");
        let calcer_idx = if source_type == 1 {
            ecalc_by_id.get(cid).copied().unwrap_or_else(|| ef.get("calcer_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize)
        } else {
            tcalc_by_id.get(cid).copied().unwrap_or_else(|| ef.get("calcer_index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize)
        };
        let borders = ef.get("borders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        estimated.push(EstimatedSpec { source_type, source_idx, calcer_idx, local_idx, borders });
    }
    (toks, dicts, tcalcers, ecalcers, estimated)
}

/// MurmurHash64A (seed 0) matching CatBoost's `MMapDictionary` token & n-gram hashing.
fn murmurhash64a(data: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4a7935bd1e995;
    const R: u32 = 47;
    let mut h = seed ^ (data.len() as u64).wrapping_mul(M);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let mut k = u64::from_le_bytes(c.try_into().unwrap());
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }
    let rem = chunks.remainder();
    for (i, &b) in rem.iter().enumerate().rev() {
        h ^= (b as u64) << (8 * i);
    }
    if !rem.is_empty() {
        h = h.wrapping_mul(M);
    }
    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

#[allow(clippy::too_many_arguments)]
fn cbm_gtree(
    idx: usize,
    end: usize,
    splits: &[i32],
    steps: &[i32],
    lids: &[i32],
    flat: &[SplitRef],
    leaves: &[f64],
    dim: usize,
    out: &mut Vec<GNode>,
    depth: usize,
) -> Result<usize> {
    if depth > 64 || out.len() > 1 << 20 {
        bail!("a CatBoost tree is too deep");
    }
    if idx >= end || idx >= steps.len() || idx >= lids.len() {
        bail!("a CatBoost non-symmetric tree node points outside the table");
    }
    let raw_step = steps[idx] as u32;
    let left_diff = (raw_step & 0xFFFF) as usize;
    let right_diff = ((raw_step >> 16) & 0xFFFF) as usize;
    let make_leaf = |out: &mut Vec<GNode>| -> Result<usize> {
        let lid = lids[idx] as u32 as usize;
        let slice = leaves
            .get(lid..lid.saturating_add(dim))
            .ok_or_else(|| crate::Error::new("CatBoost leaf index points outside leaf values"))?;
        let at = out.len();
        out.push(GNode::Leaf(slice.to_vec()));
        Ok(at)
    };
    if left_diff == 0 && right_diff == 0 {
        return make_leaf(out);
    }
    let split_idx = splits.get(idx).copied().unwrap_or(-1);
    let &sr = usize::try_from(split_idx)
        .ok()
        .and_then(|s| flat.get(s))
        .ok_or_else(|| crate::Error::new("a CatBoost tree split points outside the borders"))?;
    let at = out.len();
    out.push(GNode::Split(sr, 0, 0));
    let li = if left_diff == 0 {
        make_leaf(out)?
    } else {
        cbm_gtree(idx + left_diff, end, splits, steps, lids, flat, leaves, dim, out, depth + 1)?
    };
    let ri = if right_diff == 0 {
        make_leaf(out)?
    } else {
        cbm_gtree(idx + right_diff, end, splits, steps, lids, flat, leaves, dim, out, depth + 1)?
    };
    out[at] = GNode::Split(sr, li, ri);
    Ok(at)
}

fn read_feature_combination(fc: flatbuf::Table<'_>) -> (Vec<i32>, Vec<(i32, f32)>, Vec<(i32, i32)>) {
    let cats = fc.i32s(0);
    let floats: Vec<(i32, f32)> = fc
        .structs(1, 8)
        .unwrap_or(&[])
        .chunks_exact(8)
        .map(|b| (i32::from_le_bytes(b[0..4].try_into().unwrap()), f32::from_le_bytes(b[4..8].try_into().unwrap())))
        .collect();
    let one_hots: Vec<(i32, i32)> = fc
        .structs(2, 8)
        .unwrap_or(&[])
        .chunks_exact(8)
        .map(|b| (i32::from_le_bytes(b[0..4].try_into().unwrap()), i32::from_le_bytes(b[4..8].try_into().unwrap())))
        .collect();
    (cats, floats, one_hots)
}

fn read_ctr_base_key(base: flatbuf::Table<'_>) -> (CtrBaseKey, Vec<i32>, Vec<(i32, f64)>, Vec<(i32, i32)>) {
    let (cats, f32_splits, one_hots) = base.table(0).map(read_feature_combination).unwrap_or_default();
    let ctr_type = base.u8(1, CTR_BORDERS);
    let target_border_classifier_idx = base.i32(2, 0);
    let key = CtrBaseKey {
        cats: cats.clone(),
        floats: f32_splits.iter().map(|&(i, b)| (i, b.to_bits())).collect(),
        one_hots: one_hots.clone(),
        ctr_type,
        target_border_classifier_idx,
    };
    let f64_splits = f32_splits.into_iter().map(|(i, b)| (i, f64::from(b))).collect();
    (key, cats, f64_splits, one_hots)
}

/// Minimal bounds-checked FlatBuffer table cursor for reading inline 16-byte `TGuid` structs.
#[derive(Clone, Copy)]
struct RawFb<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vt_len: usize,
}

impl<'a> RawFb<'a> {
    fn root(buf: &'a [u8]) -> Option<Self> {
        let off = u32::from_le_bytes(buf.get(0..4)?.try_into().ok()?) as usize;
        Self::at(buf, off)
    }
    fn at(buf: &'a [u8], pos: usize) -> Option<Self> {
        let soff = i32::from_le_bytes(buf.get(pos..pos.checked_add(4)?)?.try_into().ok()?) as i64;
        let vtable = usize::try_from(pos as i64 - soff).ok()?;
        let vt_len = u16::from_le_bytes(buf.get(vtable..vtable.checked_add(2)?)?.try_into().ok()?) as usize;
        if vt_len < 4 || vtable.checked_add(vt_len)? > buf.len() {
            return None;
        }
        Some(Self { buf, pos, vtable, vt_len })
    }
    fn field(&self, i: usize) -> Option<usize> {
        let slot = 4 + 2 * i;
        if slot + 2 > self.vt_len {
            return None;
        }
        let off = u16::from_le_bytes(self.buf.get(self.vtable + slot..self.vtable + slot + 2)?.try_into().ok()?) as usize;
        (off != 0).then(|| self.pos + off)
    }
    fn guid(&self, i: usize) -> Option<[u8; 16]> {
        let p = self.field(i)?;
        self.buf.get(p..p.checked_add(16)?)?.try_into().ok()
    }
    fn table(&self, i: usize) -> Option<Self> {
        let p = self.field(i)?;
        let rel = u32::from_le_bytes(self.buf.get(p..p.checked_add(4)?)?.try_into().ok()?) as usize;
        Self::at(self.buf, p.checked_add(rel)?)
    }
    fn tables(&self, i: usize) -> Vec<Self> {
        let Some(p) = self.field(i) else { return Vec::new() };
        let Some(rel) = self.buf.get(p..p.saturating_add(4)).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes) else {
            return Vec::new();
        };
        let Some(v) = p.checked_add(rel as usize) else { return Vec::new() };
        let Some(n) = self.buf.get(v..v.saturating_add(4)).and_then(|b| b.try_into().ok()).map(|b| u32::from_le_bytes(b) as usize) else {
            return Vec::new();
        };
        let Some(start) = v.checked_add(4) else { return Vec::new() };
        let mut out = Vec::with_capacity(n.min(1 << 20));
        for k in 0..n {
            let Some(ep) = start.checked_add(k.saturating_mul(4)) else { break };
            let Some(erel) = self.buf.get(ep..ep.saturating_add(4)).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes) else {
                break;
            };
            if let Some(t) = ep.checked_add(erel as usize).and_then(|tp| Self::at(self.buf, tp)) {
                out.push(t);
            }
        }
        out
    }
}

fn read_u32_le(b: &[u8], pos: &mut usize) -> Result<u32> {
    let Some(s) = b.get(*pos..pos.saturating_add(4)) else { bail!("truncated CatBoost trailer u32") };
    *pos += 4;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

fn read_u64_le(b: &[u8], pos: &mut usize) -> Result<u64> {
    let Some(s) = b.get(*pos..pos.saturating_add(8)) else { bail!("truncated CatBoost trailer u64") };
    *pos += 8;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

fn read_dense_hash_u32(b: &[u8], pos: &mut usize) -> Result<Vec<(u32, u32)>> {
    // TDenseHash<u32, u32>: u64 mask, u64 nfill, u64 grow, u32 nbuck, [(u32, u32); nbuck], (u32 empty_k, u32 empty_v).
    if b.len().saturating_sub(*pos) < 28 {
        bail!("truncated CatBoost TDenseHash header");
    }
    *pos += 24;
    let nbuck = read_u32_le(b, pos)? as usize;
    let body_bytes = nbuck.checked_mul(8).and_then(|n| n.checked_add(8)).ok_or_else(|| crate::Error::new("CatBoost TDenseHash overflow"))?;
    let Some(slice) = b.get(*pos..pos.saturating_add(body_bytes)) else {
        bail!("truncated CatBoost TDenseHash buckets");
    };
    *pos += body_bytes;
    let empty_k = u32::from_le_bytes(slice[nbuck * 8..nbuck * 8 + 4].try_into().unwrap());
    let mut out = Vec::new();
    for entry in slice[..nbuck * 8].chunks_exact(8) {
        let k = u32::from_le_bytes(entry[0..4].try_into().unwrap());
        if k != empty_k {
            let v = u32::from_le_bytes(entry[4..8].try_into().unwrap());
            out.push((k, v));
        }
    }
    Ok(out)
}

fn read_mmap_hash_table(b: &[u8], pos: &mut usize) -> Result<Vec<(u64, u32)>> {
    let sz = read_u64_le(b, pos)? as usize;
    let _pad = read_u64_le(b, pos)?;
    let Some(slice) = b.get(*pos..pos.saturating_add(sz)) else {
        bail!("truncated CatBoost MMapHashTable");
    };
    *pos += sz;
    let mut out = Vec::new();
    for entry in slice.chunks_exact(16) {
        let k = u64::from_le_bytes(entry[0..8].try_into().unwrap());
        if k != u64::MAX {
            let v = u64::from_le_bytes(entry[8..16].try_into().unwrap()) as u32;
            out.push((k, v));
        }
    }
    Ok(out)
}

fn parse_cbm_ctr_tables(trailer: &[u8]) -> Result<(Vec<CtrTable>, HashMap<CtrBaseKey, usize>, usize)> {
    let mut tables = Vec::new();
    let mut index = HashMap::new();
    if trailer.len() < 4 {
        return Ok((tables, index, 0));
    }
    let n_tables = u32::from_le_bytes(trailer[0..4].try_into().unwrap()) as usize;
    if n_tables > trailer.len() / 4 {
        bail!("CatBoost CTR table count {n_tables} exceeds trailer size");
    }
    let mut pos = 4usize;
    for _ in 0..n_tables {
        let Some(sz_bytes) = trailer.get(pos..pos.saturating_add(4)) else {
            bail!("truncated CatBoost CTR table header");
        };
        let sz = u32::from_le_bytes(sz_bytes.try_into().unwrap()) as usize;
        pos += 4;
        let Some(slice) = trailer.get(pos..pos.saturating_add(sz)) else {
            bail!("truncated CatBoost CTR table payload");
        };
        pos += sz;
        let Some(tb) = flatbuf::root(slice) else {
            bail!("corrupt CatBoost TCtrValueTable FlatBuffer");
        };
        let Some(base) = tb.table(0) else {
            bail!("CatBoost TCtrValueTable missing ModelCtrBase");
        };
        let (key, _, _, _) = read_ctr_base_key(base);
        let ctr_type = key.ctr_type;
        let ihr = tb.bytes(1).unwrap_or(&[]);
        let blob = tb.bytes(2).unwrap_or(&[]);
        let counter_denominator = tb.i32(3, 0);
        let target_classes_count = tb.i32(4, 0);
        if matches!(ctr_type, CTR_BORDERS | CTR_BUCKETS) && target_classes_count > 1 << 16 {
            bail!("CatBoost CTR table has unreasonable target_classes_count {target_classes_count}");
        }
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let mut mean_sums = Vec::new();
        // IndexHashRaw is an open-addressing array of packed 12-byte entries: (u64 key, u32 bucket_idx).
        // Empty buckets hold sentinel key u64::MAX (0xffffffffffffffff).
        for entry in ihr.chunks_exact(12) {
            let h = u64::from_le_bytes(entry[0..8].try_into().unwrap());
            if h == u64::MAX {
                continue;
            }
            let bidx = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
            keys.push(h);
            match ctr_type {
                CTR_BORDERS | CTR_BUCKETS => {
                    let tcc = target_classes_count.max(2) as usize;
                    let off = bidx.saturating_mul(tcc).saturating_mul(4);
                    for c in 0..tcc {
                        let p = off + c * 4;
                        let v = blob.get(p..p + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as i64);
                        values.push(v);
                    }
                }
                CTR_BINARIZED_TARGET_MEAN | CTR_FLOAT_TARGET_MEAN => {
                    let off = bidx.saturating_mul(8);
                    let sum = blob.get(off..off + 4).map_or(0.0, |b| f64::from(f32::from_le_bytes(b.try_into().unwrap())));
                    let cnt = blob.get(off + 4..off + 8).map_or(0, |b| i32::from_le_bytes(b.try_into().unwrap()) as i64);
                    mean_sums.push(sum);
                    values.push(cnt);
                }
                _ => {
                    // Counter / FeatureFreq: 1 x u32 LE count per bucket.
                    let off = bidx.saturating_mul(4);
                    let cnt = blob.get(off..off + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as i64);
                    values.push(cnt);
                }
            }
        }
        let tid = tables.len();
        tables.push(CtrTable { ctr_type, counter_denominator, target_classes_count, keys, values, mean_sums });
        index.insert(key, tid);
    }
    Ok((tables, index, pos))
}

#[allow(clippy::type_complexity)]
fn parse_text_process_v2(
    data: &[u8],
) -> Result<(Vec<TextTokenizer>, Vec<TextDictionary>, Vec<TextCalcer>, HashMap<[u8; 16], usize>, usize)> {
    if data.len() < 24 || !data.starts_with(b"text_process_v2") {
        bail!("corrupt CatBoost text_process_v2 section");
    }
    let mut pos = 16usize;
    let hsz = read_u64_le(data, &mut pos)? as usize;
    let Some(hslice) = data.get(pos..pos.saturating_add(hsz)) else {
        bail!("truncated CatBoost text_process_v2 header");
    };
    pos += hsz;
    let Some(hdr) = flatbuf::root(hslice) else {
        bail!("corrupt CatBoost TTextProcessingCollectionHeader");
    };
    let read_guids = |slot: usize| -> Vec<[u8; 16]> {
        hdr.structs(slot, 16)
            .unwrap_or(&[])
            .chunks_exact(16)
            .map(|c| c.try_into().unwrap())
            .collect()
    };
    let tok_ids = read_guids(0);
    let dict_ids = read_guids(1);
    let calc_ids = read_guids(2);
    let pfd: Vec<Vec<usize>> = hdr.tables(3).iter().map(|t| t.i32s(0).into_iter().map(|v| v as u32 as usize).collect()).collect();
    let ptfc: Vec<Vec<usize>> = hdr.tables(4).iter().map(|t| t.i32s(0).into_iter().map(|v| v as u32 as usize).collect()).collect();

    let mut toks_by_guid: HashMap<[u8; 16], TextTokenizer> = HashMap::new();
    let mut dicts_by_guid: HashMap<[u8; 16], TextDictionary> = HashMap::new();
    let mut calcers_raw: HashMap<[u8; 16], (Vec<u32>, TextCalcerKind)> = HashMap::new();

    while pos + 8 <= data.len() {
        let psz = read_u64_le(data, &mut pos)? as usize;
        let Some(pslice) = data.get(pos..pos.saturating_add(psz)) else {
            bail!("truncated CatBoost text_process_v2 part header");
        };
        pos += psz;
        let Some(pfb) = flatbuf::root(pslice) else { bail!("corrupt CatBoost TCollectionPart") };
        let ptype = pfb.u8(0, 0);
        if ptype == 3 {
            break;
        }
        let guid = RawFb::root(pslice).and_then(|r| r.guid(1)).unwrap_or([0u8; 16]);
        let Some(magic) = data.get(pos..pos.saturating_add(16)) else {
            bail!("truncated CatBoost text_process_v2 object magic");
        };
        pos += 16;
        if magic.starts_with(b"TokenizerV1") {
            if pos + 18 > data.len() {
                bail!("truncated CatBoost TokenizerV1");
            }
            pos += 16; // duplicate guid
            let lowercasing = data[pos] != 0;
            let _lemmatizing = data[pos + 1] != 0;
            pos += 2;
            let number_process_policy = read_u32_le(data, &mut pos)?;
            let ntlen = read_u32_le(data, &mut pos)? as usize;
            let Some(nt_bytes) = data.get(pos..pos.saturating_add(ntlen)) else { bail!("truncated CatBoost number_token") };
            let number_token = String::from_utf8_lossy(nt_bytes).into_owned();
            pos += ntlen;
            let separator_type = read_u32_le(data, &mut pos)?;
            let dlen = read_u32_le(data, &mut pos)? as usize;
            let Some(d_bytes) = data.get(pos..pos.saturating_add(dlen)) else { bail!("truncated CatBoost delimiter") };
            let delimiter = String::from_utf8_lossy(d_bytes).into_owned();
            pos += dlen;
            if pos + 2 > data.len() {
                bail!("truncated CatBoost TokenizerV1 flags");
            }
            let split_by_set = data[pos] != 0;
            let skip_empty = data[pos + 1] != 0;
            pos += 2;
            let tt_n = read_u32_le(data, &mut pos)? as usize;
            pos = pos.checked_add(tt_n.saturating_mul(4)).filter(|&p| p <= data.len()).ok_or_else(|| crate::Error::new("TokenizerV1 overflow"))?;
            let _sub_tokens_policy = read_u32_le(data, &mut pos)?;
            let lang_n = read_u32_le(data, &mut pos)? as usize;
            pos = pos.checked_add(lang_n.saturating_mul(4)).filter(|&p| p <= data.len()).ok_or_else(|| crate::Error::new("TokenizerV1 overflow"))?;
            toks_by_guid.insert(
                guid,
                TextTokenizer { lowercasing, separator_type, delimiter, split_by_set, skip_empty, number_process_policy, number_token },
            );
        } else if magic.starts_with(b"DictionaryV1") {
            if pos + 40 > data.len() {
                bail!("truncated CatBoost DictionaryV1");
            }
            pos += 32; // 16B guid + 16B "MMapDictionary\0\0"
            let tot_start = pos;
            let tot = read_u64_le(data, &mut pos)? as usize;
            let d_end = tot_start.checked_add(tot).ok_or_else(|| crate::Error::new("DictionaryV1 size overflow"))?;
            if d_end > data.len() {
                bail!("truncated CatBoost MMapDictionary payload");
            }
            let fbsz = read_u64_le(data, &mut pos)? as usize;
            let Some(dfbslice) = data.get(pos..pos.saturating_add(fbsz)) else {
                bail!("truncated CatBoost TDictionaryMetaInfo");
            };
            pos += fbsz;
            let Some(dfb) = flatbuf::root(dfbslice) else { bail!("corrupt CatBoost TDictionaryMetaInfo") };
            let opt = dfb.table(1);
            let gram_order = opt.map_or(1, |o| o.u32(1, 1)).max(1);
            let skip_step = opt.map_or(0, |o| o.u32(2, 0));
            let unigrams = if pos + 16 <= d_end { read_mmap_hash_table(data, &mut pos)? } else { Vec::new() };
            let ngrams = if pos + 16 <= d_end { read_mmap_hash_table(data, &mut pos)? } else { Vec::new() };
            pos = d_end;
            dicts_by_guid.insert(guid, TextDictionary { gram_order, skip_step, unigrams, ngrams });
        } else if magic.starts_with(b"FeatureCalcerV1") {
            let ctype = read_u32_le(data, &mut pos)?;
            let fbsz = read_u64_le(data, &mut pos)? as usize;
            let Some(cfbslice) = data.get(pos..pos.saturating_add(fbsz)) else {
                bail!("truncated CatBoost TFeatureCalcer");
            };
            pos += fbsz;
            let Some(cfb) = flatbuf::root(cfbslice) else { bail!("corrupt CatBoost TFeatureCalcer") };
            let active: Vec<u32> = cfb.i32s(1).into_iter().map(|v| v as u32).collect();
            let impl_t = cfb.table(3);
            let kind = match ctype {
                0 => TextCalcerKind::Bow,
                1 => {
                    let Some(imp) = impl_t else { bail!("CatBoost NaiveBayes calcer missing impl table") };
                    let num_classes = imp.u32(0, 2);
                    let class_prior = f64::from(imp.f32(1, 0.5));
                    let token_prior = f64::from(imp.f32(2, 0.5));
                    let num_seen_tokens = imp.u32(3, 0);
                    let class_docs: Vec<u32> = imp.i32s(4).into_iter().map(|v| v as u32).collect();
                    let class_total_tokens: Vec<u64> = imp.i64s(5).into_iter().map(|v| v as u64).collect();
                    let nc = read_u32_le(data, &mut pos)? as usize;
                    if nc > 1 << 16 || nc > data.len().saturating_sub(pos) / 28 {
                        bail!("CatBoost NaiveBayes calcer claims {nc} frequency tables");
                    }
                    let mut freqs = Vec::with_capacity(nc);
                    for _ in 0..nc {
                        freqs.push(read_dense_hash_u32(data, &mut pos)?);
                    }
                    TextCalcerKind::NaiveBayes {
                        num_classes,
                        class_prior,
                        token_prior,
                        num_seen_tokens,
                        class_docs,
                        class_total_tokens,
                        freqs,
                    }
                }
                2 => {
                    let Some(imp) = impl_t else { bail!("CatBoost BM25 calcer missing impl table") };
                    let num_classes = imp.u32(0, 2);
                    let k = f64::from(imp.f32(1, 1.5));
                    let b = f64::from(imp.f32(2, 0.75));
                    let prior = f64::from(imp.f32(3, 1e-3));
                    let total_tokens = imp.u64(4, 0);
                    let class_total_tokens: Vec<u64> = imp.i64s(5).into_iter().map(|v| v as u64).collect();
                    let nc = read_u32_le(data, &mut pos)? as usize;
                    if nc > 1 << 16 || nc > data.len().saturating_sub(pos) / 28 {
                        bail!("CatBoost BM25 calcer claims {nc} frequency tables");
                    }
                    let mut freqs = Vec::with_capacity(nc);
                    for _ in 0..nc {
                        freqs.push(read_dense_hash_u32(data, &mut pos)?);
                    }
                    TextCalcerKind::Bm25 { num_classes, k, b, prior, total_tokens, class_total_tokens, freqs }
                }
                other => bail!("unsupported CatBoost text feature calcer type {other}"),
            };
            calcers_raw.insert(guid, (active, kind));
        } else {
            bail!("unknown CatBoost text_process_v2 object tag");
        }
    }

    // Assemble indexed tokenizers, dictionaries, and calcers linked via PerFeatureDigitizers -> PerTokenizedFeatureCalcers.
    let mut tok_idx_by_guid: HashMap<[u8; 16], usize> = HashMap::new();
    let mut tokenizers = Vec::new();
    for g in &tok_ids {
        if !tok_idx_by_guid.contains_key(g) {
            if let Some(tk) = toks_by_guid.remove(g) {
                let id = tokenizers.len();
                tokenizers.push(tk);
                tok_idx_by_guid.insert(*g, id);
            }
        }
    }
    for (g, tk) in toks_by_guid {
        let id = tokenizers.len();
        tokenizers.push(tk);
        tok_idx_by_guid.insert(g, id);
    }

    let mut dict_idx_by_guid: HashMap<[u8; 16], usize> = HashMap::new();
    let mut dicts = Vec::new();
    for g in &dict_ids {
        if !dict_idx_by_guid.contains_key(g) {
            if let Some(d) = dicts_by_guid.remove(g) {
                let id = dicts.len();
                dicts.push(d);
                dict_idx_by_guid.insert(*g, id);
            }
        }
    }
    for (g, d) in dicts_by_guid {
        let id = dicts.len();
        dicts.push(d);
        dict_idx_by_guid.insert(g, id);
    }

    let mut calcer_td: HashMap<[u8; 16], (usize, usize)> = HashMap::new();
    let mut tf_idx = 0usize;
    for src_digs in &pfd {
        for &dig in src_digs {
            let d_idx = dict_ids.get(dig).and_then(|g| dict_idx_by_guid.get(g)).copied().unwrap_or(0);
            let t_idx = tok_ids
                .get(dig)
                .or_else(|| tok_ids.first())
                .and_then(|g| tok_idx_by_guid.get(g))
                .copied()
                .unwrap_or(0);
            if let Some(c_list) = ptfc.get(tf_idx) {
                for &ci in c_list {
                    if let Some(&cg) = calc_ids.get(ci) {
                        calcer_td.insert(cg, (t_idx, d_idx));
                    }
                }
            }
            tf_idx += 1;
        }
    }

    let mut calcers = Vec::new();
    let mut calcer_by_guid = HashMap::new();
    for cg in &calc_ids {
        if let Some((active, kind)) = calcers_raw.remove(cg) {
            let (tok_idx, dict_idx) = calcer_td.get(cg).copied().unwrap_or((0, 0));
            let id = calcers.len();
            calcers.push(TextCalcer { tok_idx, dict_idx, active, kind });
            calcer_by_guid.insert(*cg, id);
        }
    }
    for (cg, (active, kind)) in calcers_raw {
        let (tok_idx, dict_idx) = calcer_td.get(&cg).copied().unwrap_or((0, 0));
        let id = calcers.len();
        calcers.push(TextCalcer { tok_idx, dict_idx, active, kind });
        calcer_by_guid.insert(cg, id);
    }
    Ok((tokenizers, dicts, calcers, calcer_by_guid, pos))
}

#[allow(clippy::type_complexity)]
fn parse_embed_process_1(data: &[u8]) -> Result<(Vec<EmbedCalcer>, HashMap<[u8; 16], usize>, usize)> {
    if data.len() < 24 || !data.starts_with(b"embed_process_1") {
        bail!("corrupt CatBoost embed_process_1 section");
    }
    let mut pos = 16usize;
    let hsz = read_u64_le(data, &mut pos)? as usize;
    if pos.saturating_add(hsz) > data.len() {
        bail!("truncated CatBoost embed_process_1 header");
    }
    pos += hsz;

    let mut calcers = Vec::new();
    let mut calcer_by_guid = HashMap::new();

    while pos + 8 <= data.len() {
        let psz = read_u64_le(data, &mut pos)? as usize;
        let Some(pslice) = data.get(pos..pos.saturating_add(psz)) else {
            bail!("truncated CatBoost embed_process_1 part header");
        };
        pos += psz;
        let Some(pfb) = flatbuf::root(pslice) else { bail!("corrupt CatBoost embedding TCollectionPart") };
        let ptype = pfb.u8(0, 0);
        if ptype == 3 {
            break;
        }
        let guid = RawFb::root(pslice).and_then(|r| r.guid(1)).unwrap_or([0u8; 16]);
        let Some(magic) = data.get(pos..pos.saturating_add(16)) else {
            bail!("truncated CatBoost embed_process_1 object magic");
        };
        if !magic.starts_with(b"EmbedCalcerV1") {
            bail!("unexpected CatBoost embed_process_1 object tag");
        }
        pos += 16;
        let ctype = read_u32_le(data, &mut pos)?;
        let fbsz = read_u64_le(data, &mut pos)? as usize;
        let Some(cfbslice) = data.get(pos..pos.saturating_add(fbsz)) else {
            bail!("truncated CatBoost TEmbeddingFeatureCalcer");
        };
        pos += fbsz;
        let Some(cfb) = flatbuf::root(cfbslice) else { bail!("corrupt CatBoost TEmbeddingFeatureCalcer") };
        let active: Vec<u32> = cfb.i32s(1).into_iter().map(|v| v as u32).collect();
        let Some(imp) = cfb.table(3) else { bail!("CatBoost embedding calcer missing impl table") };
        let kind = match ctype {
            3 => {
                // TLDA: TotalDimension 0, NumClasses 1, ProjectionDimension 2, ComputeProbabilities 3, ProjectionMatrix 4.
                let dim = imp.i32(0, 0).max(0) as usize;
                let proj_dim = imp.i32(2, 1).max(1) as usize;
                let proj = imp.f32s(4);
                EmbedCalcerKind::Lda { dim, proj_dim, proj }
            }
            4 => {
                // TKNN: EmbeddingDim 0, NumClasses 1, K 2, Size 3, IsClassification 4 (default true).
                let dim = imp.u32(0, 0) as usize;
                let num_classes = imp.u32(1, 1);
                let k = imp.u32(2, 5).max(1) as usize;
                let is_classification = imp.u8(4, 1) != 0 && num_classes > 1;
                let n_targets = read_u32_le(data, &mut pos)? as usize;
                let t_bytes = n_targets.checked_mul(4).ok_or_else(|| crate::Error::new("KNN targets overflow"))?;
                let Some(tslice) = data.get(pos..pos.saturating_add(t_bytes)) else {
                    bail!("truncated CatBoost KNN targets");
                };
                pos += t_bytes;
                let (targets_cls, targets_reg) = if is_classification {
                    (tslice.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(), Vec::new())
                } else {
                    (Vec::new(), tslice.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
                };
                let hnsw_sz = read_u32_le(data, &mut pos)? as usize;
                if pos.saturating_add(hnsw_sz) > data.len() {
                    bail!("truncated CatBoost KNN HNSW payload");
                }
                pos += hnsw_sz;
                let n_vecs = read_u32_le(data, &mut pos)? as usize;
                let v_bytes = n_vecs.checked_mul(4).ok_or_else(|| crate::Error::new("KNN vectors overflow"))?;
                let Some(vslice) = data.get(pos..pos.saturating_add(v_bytes)) else {
                    bail!("truncated CatBoost KNN vectors");
                };
                pos += v_bytes;
                let vecs: Vec<f32> = vslice.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                EmbedCalcerKind::Knn { dim, k, is_classification, targets_cls, targets_reg, vecs }
            }
            other => bail!("unsupported CatBoost embedding calcer type {other}"),
        };
        let id = calcers.len();
        calcers.push(EmbedCalcer { active, kind });
        calcer_by_guid.insert(guid, id);
    }
    Ok((calcers, calcer_by_guid, pos))
}

fn from_cbm(bytes: &[u8]) -> Result<Model> {
    let size = bytes.get(4..8).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).unwrap_or(0);
    let core_end = 8usize.saturating_add(size);
    let Some(core_slice) = bytes.get(8..core_end) else { bail!("corrupt CatBoost model header") };
    let Some(core) = flatbuf::root(core_slice) else { bail!("corrupt CatBoost model header") };
    let Some(mt) = core.table(1) else { bail!("the CatBoost model has no trees") };
    let dim = mt.i32(0, 1).max(1) as usize;
    if dim > 1 << 16 {
        bail!("CatBoost model has unreasonable output dimension {dim}");
    }
    // TFloatFeature: HasNans 0, Index 1, FlatIndex 2, Borders 3, FeatureId 4, NanValueTreatment 5 (cb_features.fbs).
    let mut names: Vec<(usize, String)> = mt
        .tables(5)
        .iter()
        .filter_map(|f| Some((f.i32(2, f.i32(1, 0)).max(0) as usize, f.string(4).filter(|s| !s.is_empty())?)))
        .collect();
    let floats: Vec<(usize, Vec<f64>, bool)> = mt
        .tables(5)
        .iter()
        .map(|f| (f.i32(2, f.i32(1, 0)).max(0) as usize, f.f32s(3).into_iter().map(f64::from).collect(), f.u8(5, 0) == 2))
        .collect();

    // TCatFeature: Index 0, FlatIndex 1, FeatureId 2, UsedInModel 3.
    let mut cats = Vec::new();
    for c in mt.tables(4) {
        let flat_idx = c.i32(1, c.i32(0, 0)).max(0) as usize;
        cats.push(flat_idx);
        if let Some(name) = c.string(2).filter(|s| !s.is_empty()) {
            names.push((flat_idx, name));
        }
    }

    // TTextFeature: Index 0, FlatIndex 1, FeatureId 2, UsedInModel 3 (slot 12).
    let mut texts = Vec::new();
    for tf in mt.tables(12) {
        let flat_idx = tf.i32(1, tf.i32(0, 0)).max(0) as usize;
        texts.push(flat_idx);
        if let Some(name) = tf.string(2).filter(|s| !s.is_empty()) {
            names.push((flat_idx, name));
        }
    }

    // TEmbeddingFeature: Index 0, FlatIndex 1, FeatureId 2, Dimension 3, UsedInModel 4 (slot 18).
    let mut embeddings = Vec::new();
    for ef in mt.tables(18) {
        let flat_idx = ef.i32(1, ef.i32(0, 0)).max(0) as usize;
        let edim = ef.i32(3, 0).max(0) as usize;
        embeddings.push((flat_idx, edim));
        if let Some(name) = ef.string(2).filter(|s| !s.is_empty()) {
            names.push((flat_idx, name));
        }
    }

    // TOneHotFeature: Index 0 (cat_feature_index), Values 1 ([i32]), StringValues 2 ([string]).
    let mut onehot_splits = Vec::new();
    for oh in mt.tables(6) {
        let cat_idx = oh.i32(0, 0).max(0) as usize;
        let vals = oh.i32s(1);
        if !vals.is_empty() {
            for v in vals {
                onehot_splits.push((cat_idx, v));
            }
        } else {
            for sv in oh.strings(2) {
                onehot_splits.push((cat_idx, cityhash64_v103(sv.as_bytes()) as i32));
            }
        }
    }

    // Parse trailer parts in the order declared by TModelCore.ModelPartIds (slot 3).
    let raw_ctrs = mt.tables(7);
    let part_ids: Vec<String> = core.strings(3).into_iter().map(|s| s.trim_end_matches('\0').to_string()).collect();
    let mut ctr_tables = Vec::new();
    let mut ctr_index = HashMap::new();
    let mut text_tokenizers = Vec::new();
    let mut text_dicts = Vec::new();
    let mut text_calcers = Vec::new();
    let mut text_calcer_by_guid: HashMap<[u8; 16], usize> = HashMap::new();
    let mut embed_calcers = Vec::new();
    let mut embed_calcer_by_guid: HashMap<[u8; 16], usize> = HashMap::new();

    if bytes.len() > core_end {
        let mut tpos = core_end;
        if part_ids.is_empty() {
            if !raw_ctrs.is_empty() {
                let (ct, ci, used) = parse_cbm_ctr_tables(&bytes[tpos..])?;
                ctr_tables = ct;
                ctr_index = ci;
                tpos += used;
                let _ = tpos;
            }
        } else {
            for pid in &part_ids {
                if tpos >= bytes.len() {
                    break;
                }
                match pid.as_str() {
                    "static_provider_v1" => {
                        let (ct, ci, used) = parse_cbm_ctr_tables(&bytes[tpos..])?;
                        ctr_tables = ct;
                        ctr_index = ci;
                        tpos += used;
                    }
                    "text_process_v2" => {
                        let (tk, dk, tc, map, used) = parse_text_process_v2(&bytes[tpos..])?;
                        text_tokenizers = tk;
                        text_dicts = dk;
                        text_calcers = tc;
                        text_calcer_by_guid = map;
                        tpos += used;
                    }
                    "embed_process_1" => {
                        let (ec, map, used) = parse_embed_process_1(&bytes[tpos..])?;
                        embed_calcers = ec;
                        embed_calcer_by_guid = map;
                        tpos += used;
                    }
                    _ => break,
                }
            }
        }
    }

    let mut ctrs = Vec::with_capacity(raw_ctrs.len());
    for cf in raw_ctrs {
        // TCtrFeature: Ctr 0 (TModelCtr), Borders 1 ([f32]).
        let Some(ctr) = cf.table(0) else { bail!("CatBoost TCtrFeature missing TModelCtr") };
        let Some(base) = ctr.table(0) else { bail!("CatBoost TModelCtr missing Base") };
        let (key, comb_cats, float_splits, oh_splits) = read_ctr_base_key(base);
        let table_idx = ctr_index
            .get(&key)
            .copied()
            .or_else(|| {
                ctr_index
                    .iter()
                    .find(|(k, _)| k.cats == key.cats && k.floats == key.floats && k.one_hots == key.one_hots && k.ctr_type == key.ctr_type)
                    .map(|(_, &v)| v)
            })
            .ok_or_else(|| crate::Error::new("CatBoost .cbm CTR feature has no matching TCtrValueTable in trailer"))?;
        ctrs.push(CtrSpec {
            table_idx,
            ctr_type: key.ctr_type,
            target_border_idx: ctr.i32(1, 0),
            prior_num: f64::from(ctr.f32(2, 0.0)),
            prior_denom: f64::from(ctr.f32(3, 1.0)),
            shift: f64::from(ctr.f32(4, 0.0)),
            scale: f64::from(ctr.f32(5, 1.0)),
            cats: comb_cats,
            float_splits,
            oh_splits,
            borders: cf.f32s(1).into_iter().map(f64::from).collect(),
        });
    }

    // TEstimatedFeature: SourceFeatureIndex 0, CalcerId 1 (inline 16B TGuid), LocalIndex 2, Borders 3, SourceFeatureType 4 (0=Text, 1=Embedding).
    let raw_est = mt.tables(13);
    let raw_est_guids: Vec<[u8; 16]> = RawFb::root(core_slice)
        .and_then(|c| c.table(1))
        .map(|m| m.tables(13).into_iter().map(|t| t.guid(1).unwrap_or([0u8; 16])).collect())
        .unwrap_or_default();
    let mut estimated = Vec::with_capacity(raw_est.len());
    for (idx, ef) in raw_est.iter().enumerate() {
        let source_idx = ef.i32(0, 0).max(0) as usize;
        let guid = raw_est_guids.get(idx).copied().unwrap_or([0u8; 16]);
        let local_idx = ef.i32(2, 0).max(0) as usize;
        let borders: Vec<f64> = ef.f32s(3).into_iter().map(f64::from).collect();
        let source_type = ef.u8(4, 0);
        let calcer_idx = if source_type == 1 {
            embed_calcer_by_guid
                .get(&guid)
                .copied()
                .ok_or_else(|| crate::Error::new("CatBoost embedding estimated feature has no matching calcer in embed_process_1"))?
        } else {
            text_calcer_by_guid
                .get(&guid)
                .copied()
                .ok_or_else(|| crate::Error::new("CatBoost text estimated feature has no matching calcer in text_process_v2"))?
        };
        estimated.push(EstimatedSpec { source_type, source_idx, calcer_idx, local_idx, borders });
    }
    // Backfill embedding feature dimensions from their calcers when TEmbeddingFeature omits Dimension.
    for es in &estimated {
        if es.source_type == 1 {
            if let Some(slot) = embeddings.get_mut(es.source_idx) {
                if slot.1 == 0 {
                    if let Some(ec) = embed_calcers.get(es.calcer_idx) {
                        slot.1 = match &ec.kind {
                            EmbedCalcerKind::Lda { dim, .. } => *dim,
                            EmbedCalcerKind::Knn { dim, .. } => *dim,
                        };
                    }
                }
            }
        }
    }

    // Global border index order (CatBoost `TModelTrees::CalcBinFeatures`):
    // FloatFeatures -> EstimatedFeatures -> OneHotFeatures -> CtrFeatures.
    let flat = build_flat_splits(&floats, &onehot_splits, &ctrs, &estimated);
    let (splits, sizes, starts) = (mt.i32s(1), mt.i32s(2), mt.i32s(3));
    let leaves = mt.f64s(8);
    // Field 10: NonSymmetricStepNodes (struct of two u16: LeftSubtreeDiff, RightSubtreeDiff).
    // Field 11: NonSymmetricNodeIdToLeafId (u32 flat offset into LeafValues).
    let steps = mt.i32s(10);
    let lids = mt.i32s(11);
    let mut trees = Vec::new();
    let mut general = Vec::new();
    if !steps.is_empty() {
        let mut at = 0usize;
        for (k, &sz) in sizes.iter().enumerate() {
            let len = sz.max(0) as usize;
            let start = starts.get(k).and_then(|&s| usize::try_from(s).ok()).unwrap_or(at);
            let end = start.saturating_add(len);
            if len == 0 || end > steps.len() {
                bail!("a CatBoost non-symmetric tree ends past the step table");
            }
            let mut nodes = Vec::new();
            cbm_gtree(start, end, &splits, &steps, &lids, &flat, &leaves, dim, &mut nodes, 0)?;
            general.push(nodes);
            at = end;
        }
    } else {
        trees.reserve(sizes.len().min(1 << 16));
        let (mut at, mut leaf_at) = (0usize, 0usize);
        for &raw_d in &sizes {
            if !(0..=16).contains(&raw_d) {
                bail!("CatBoost tree depth {raw_d} out of supported range 0..=16");
            }
            let d = raw_d as usize;
            let mut s = Vec::with_capacity(d);
            for &i in splits.get(at..at.saturating_add(d)).unwrap_or(&[]) {
                let Some(&sr) = usize::try_from(i).ok().and_then(|u| flat.get(u)) else {
                    bail!("a CatBoost tree split points outside the borders");
                };
                s.push(sr);
            }
            if s.len() != d {
                bail!("a CatBoost tree split points outside the borders");
            }
            let n = (1usize << d).checked_mul(dim).ok_or_else(|| crate::Error::new("CatBoost leaf count overflow"))?;
            let end = leaf_at.checked_add(n).ok_or_else(|| crate::Error::new("CatBoost leaf offset overflow"))?;
            let l = leaves.get(leaf_at..end).ok_or_else(|| crate::Error::new("CatBoost leaf values end early"))?.to_vec();
            trees.push((s, l));
            at += d;
            leaf_at = end;
        }
    }
    let mut info = Json::object();
    let mut loss = "RMSE".to_string();
    for kv in core.tables(2) {
        let (k, v) = (kv.string(0).unwrap_or_default(), kv.string(1).unwrap_or_default());
        if k == "params" {
            if let Ok(p) = Json::parse(&v) {
                if let Some(l) = p.at(&["loss_function", "type"]).and_then(Json::as_str) {
                    loss = l.to_string();
                }
            }
        } else if v.len() < 200 {
            info.insert(k, v);
        }
    }
    let multi = mt.f64s(16);
    let bias = if multi.is_empty() { vec![mt.f64(15, 0.0)] } else { multi };
    Ok(Model {
        dim,
        floats,
        cats,
        texts,
        embeddings,
        onehot_splits,
        ctrs,
        ctr_tables,
        text_tokenizers,
        text_dicts,
        text_calcers,
        embed_calcers,
        estimated,
        trees,
        scale: mt.f64(14, 1.0),
        bias,
        loss,
        info,
        names,
        general,
    })
}
