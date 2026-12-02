//! `modeldive recommend MODEL [user=N] [history=a,b,..] [seen=a,b,..] [k=N] [data=FILE|ml-100k]
//! [explain=ITEM] [near=ITEM] [values] [all]`: run a recommender (MF, two-tower, NeuMF, Wide &
//! Deep, DeepFM, DCN-v2, SASRec, BERT4Rec; state dict + rec.json, pickle, TorchScript, ONNX) and
//! print the top-k items. `all`: every user of the dataset's leave-one-out split (history = the
//! training items, which are also left out of the list), as `tops` / `top_scores`.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::rec::{PartKind, Query};
use modeldive_engine::rec_data::{self, RecData};
use modeldive_engine::rec_load;

fn ids(s: &str) -> Vec<usize> {
    s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

/// The dataset a model uses: `data=` (a JSON file, MovieLens folder / zip, or `ml-100k`, fetched
/// once into the settings cache), else what its sidecar names.
pub fn data_for(model: &Path, spec: Option<&str>) -> Result<Option<RecData>> {
    let cache = modeldive_studio::settings::dir().join("cache");
    let path: Option<PathBuf> = match spec {
        Some("ml-100k") | Some("movielens") => Some(rec_data::fetch_movielens(&cache)?),
        Some(p) => Some(PathBuf::from(p)),
        None => match rec_load::sidecar(model).0.get("data").and_then(Json::as_str) {
            Some("ml-100k") | Some("movielens") => Some(rec_data::fetch_movielens(&cache)?),
            _ => rec_load::sidecar_data(model, Some(&cache)),
        },
    };
    path.map(|p| RecData::open(&p)).transpose()
}

fn kind(k: PartKind) -> &'static str {
    match k {
        PartKind::Bias => "bias",
        PartKind::Dim => "dim",
        PartKind::Field => "field",
        PartKind::Pair => "pair",
        PartKind::Deep => "deep",
        PartKind::Cross => "cross",
        PartKind::History => "history",
    }
}

pub fn rec_cmd(model: &Path, args: &[String]) -> Result<Json> {
    let get = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let flag = |k: &str| args.iter().any(|a| a == k);
    let rec = rec_load::open(model)?;
    let data = data_for(model, get("data").as_deref())?;
    let k: usize = get("k").and_then(|v| v.parse().ok()).unwrap_or(10);
    let started = std::time::Instant::now();
    if flag("all") {
        let d = data.as_ref().ok_or_else(|| Error::new("`all` needs a dataset"))?;
        let (mut tops, mut top_scores, mut users) = (Vec::new(), Vec::new(), Vec::new());
        let mut m = rec_data::Metrics::default();
        for (u, train, test) in d.leave_one_out() {
            let q = Query { user: Some(u), history: train.clone() };
            let s = rec.score_all(&q, Some(d))?;
            let t = rec.top(&s, k, &train);
            let ex: std::collections::HashSet<usize> = train.iter().copied().collect();
            if let Some(r) = rec_data::rank_of(rec.item_ids(), &s, test, &ex) {
                rec_data::add_rank(&mut m, r, 10, &[10, 20, 50]);
            }
            users.push(Json::from(u as i64));
            tops.push(Json::Array(t.iter().map(|x| Json::from(x.0 as i64)).collect()));
            top_scores.push(Json::Array(t.iter().map(|x| Json::from(x.1 as f64)).collect()));
        }
        rec_data::finish(&mut m);
        let out = obj! {
            "arch" => rec.arch.id(), "origin" => rec.origin.clone(), "users" => Json::Array(users), "tops" => Json::Array(tops), "top_scores" => Json::Array(top_scores),
            "hr10" => m.hr, "ndcg10" => m.ndcg, "mrr" => m.mrr, "recall" => Json::Array(m.recall.iter().map(|r| obj! { "k" => r.0, "value" => r.1 }).collect()),
            "seconds" => started.elapsed().as_secs_f64()
        };
        return Ok(out);
    }
    let user = get("user").and_then(|v| v.parse().ok());
    let mut history = get("history").map(|h| ids(&h)).unwrap_or_default();
    if history.is_empty() && rec.arch.sequential() {
        if let (Some(u), Some(d)) = (user, &data) {
            history = d.history.get(u).cloned().unwrap_or_default();
        }
    }
    let q = Query { user, history: history.clone() };
    let s = rec.score_all(&q, data.as_ref())?;
    let mut seen = get("seen").map(|h| ids(&h)).unwrap_or_default();
    seen.extend(&history);
    let t = rec.top(&s, k, &seen);
    let title = |i: usize| data.as_ref().map(|d| d.title(i)).unwrap_or_else(|| format!("#{i}"));
    let mut out = obj! {
        "arch" => rec.arch.id(), "name" => rec.arch.name(), "origin" => rec.origin.clone(), "summary" => rec.summary(),
        "top" => Json::Array(t.iter().map(|x| Json::from(x.0 as i64)).collect()),
        "top_scores" => Json::Array(t.iter().map(|x| Json::from(x.1 as f64)).collect()),
        "titles" => Json::Array(t.iter().map(|x| Json::from(title(x.0))).collect()),
        "notes" => Json::Array(rec.notes.iter().map(|n| Json::from(n.as_str())).collect()),
        "seconds" => started.elapsed().as_secs_f64()
    };
    if flag("values") {
        out.insert("scores", Json::Array(s.iter().map(|&v| Json::from(v as f64)).collect()));
    }
    if let Some(item) = get("explain").and_then(|v| v.parse().ok()) {
        let e = rec.explain(&q, item, data.as_ref())?;
        out.insert(
            "explain",
            obj! {
                "item" => item, "score" => e.score as f64, "exact" => e.exact,
                "parts" => Json::Array(e.parts.iter().map(|p| obj! { "kind" => kind(p.kind), "name" => p.name.clone(), "value" => p.value as f64 }).collect()),
                "attention" => Json::Array(e.attention.iter().map(|&a| Json::from(a as f64)).collect()),
                "history" => Json::Array(e.history.iter().map(|&h| Json::from(h as i64)).collect())
            },
        );
    }
    if let Some(item) = get("near").and_then(|v| v.parse().ok()) {
        let (vecs, what) = rec.item_vectors(data.as_ref())?;
        let near = rec.nearest(&vecs, item, k);
        out.insert("near_space", what);
        out.insert("near", Json::Array(near.iter().map(|(i, c)| obj! { "item" => *i, "title" => title(*i), "cosine" => *c as f64 }).collect()));
    }
    Ok(out)
}
