//! A loaded recommender with its dataset and what every view of it shares: the item vectors, a
//! 2-D map of them (first two principal components), k-means clusters, item popularity, and one
//! answered query (top-k, explanation, nearest items).

use std::sync::Arc;

use modeldive_engine::rec::{Explain, Query, Rec};
use modeldive_engine::rec_data::RecData;

pub struct RecRun {
    pub model: Rec,
    pub data: Option<RecData>,
    /// Why the dataset is missing, when it is.
    pub data_note: Option<String>,
    pub vectors: Vec<Vec<f32>>,
    pub space: String,
    /// Per item (`item_ids()` order): map position in −1..1.
    pub map: Vec<[f32; 2]>,
    pub cluster: Vec<usize>,
    pub clusters: usize,
    /// Interactions per item (`item_ids()` order).
    pub popularity: Vec<usize>,
    /// Users with a history, for the picker.
    pub users: Vec<usize>,
    pub seconds: f64,
}

/// One answered query.
#[derive(Clone)]
pub struct Answer {
    pub query: Query,
    pub top: Vec<(usize, f32)>,
    pub explain: Option<Explain>,
    pub near: Vec<(usize, f32)>,
    pub seconds: f64,
}

/// Open a recommender and its dataset (MovieLens-100K is fetched once into the settings cache).
pub fn open(path: &std::path::Path) -> Result<RecRun, String> {
    let t0 = std::time::Instant::now();
    let model = modeldive_engine::rec_load::open(path).map_err(|e| e.to_string())?;
    let cache = crate::settings::dir().join("cache");
    let (side, _) = modeldive_engine::rec_load::sidecar(path);
    let want_ml = matches!(side.get("data").and_then(modeldive_core::Json::as_str), Some("ml-100k") | Some("movielens")) || model.dataset.as_deref() == Some("ml-100k");
    let (data, data_note) = if want_ml {
        match modeldive_engine::rec_data::fetch_movielens(&cache).and_then(|p| RecData::open(&p)) {
            Ok(d) => (Some(d), None),
            Err(e) => (None, Some(e.to_string())),
        }
    } else {
        match modeldive_engine::rec_load::sidecar_data(path, Some(&cache)) {
            Some(p) => match RecData::open(&p) {
                Ok(d) => (Some(d), None),
                Err(e) => (None, Some(e.to_string())),
            },
            None => (None, None),
        }
    };
    let (vectors, space) = model.item_vectors(data.as_ref()).map(|(v, s)| (v, s.to_string())).unwrap_or_default();
    let map = pca2(&vectors);
    let clusters = 8.min(vectors.len().max(1));
    let cluster = kmeans(&vectors, clusters);
    let mut popularity = vec![0usize; model.items];
    let mut users = Vec::new();
    if let Some(d) = &data {
        for &(_, i, _, _) in &d.ratings {
            if let Some(p) = i.checked_sub(model.first_item).and_then(|k| popularity.get_mut(k)) {
                *p += 1;
            }
        }
        users = (0..d.history.len()).filter(|&u| !d.history[u].is_empty() && (model.arch.sequential() || u < model.users)).collect();
    } else if !model.arch.sequential() {
        users = (model.first_item.min(1)..model.users).collect();
    }
    Ok(RecRun { model, data, data_note, vectors, space, map, cluster, clusters, popularity, users, seconds: t0.elapsed().as_secs_f64() })
}

impl RecRun {
    pub fn title(&self, item: usize) -> String {
        match &self.data {
            Some(d) => d.title(item),
            None => format!("#{item}"),
        }
    }

    /// The query for a user: their history (oldest first) from the dataset.
    pub fn user_query(&self, user: usize) -> Query {
        let history = self.data.as_ref().and_then(|d| d.history.get(user).cloned()).unwrap_or_default();
        Query { user: (!self.model.arch.sequential()).then_some(user), history }
    }

    /// Top-k (history left out), the explanation of `focus` (else the best item), nearest items.
    pub fn answer(&self, q: &Query, k: usize, focus: Option<usize>) -> Result<Answer, String> {
        let t0 = std::time::Instant::now();
        let scores = self.model.score_all(q, self.data.as_ref()).map_err(|e| e.to_string())?;
        let top = self.model.top(&scores, k, &q.history);
        let item = focus.or_else(|| top.first().map(|t| t.0));
        let explain = item.and_then(|i| self.model.explain(q, i, self.data.as_ref()).ok());
        let near = item.map(|i| self.model.nearest(&self.vectors, i, 8)).unwrap_or_default();
        Ok(Answer { query: q.clone(), top, explain, near, seconds: t0.elapsed().as_secs_f64() })
    }

    /// The colour key of an item: its cluster, or its first genre.
    pub fn genre(&self, item: usize) -> Option<usize> {
        self.data.as_ref().and_then(|d| d.genre_of(item))
    }

    pub fn genre_names(&self) -> Vec<String> {
        self.data.as_ref().map(|d| d.genre_names.clone()).unwrap_or_default()
    }
}

/// Items projected on their first two principal components (power iteration), scaled to −1..1.
pub fn pca2(v: &[Vec<f32>]) -> Vec<[f32; 2]> {
    let n = v.len();
    let d = v.first().map_or(0, Vec::len);
    if n == 0 || d == 0 {
        return vec![[0.0, 0.0]; n];
    }
    let mean: Vec<f32> = (0..d).map(|k| v.iter().map(|r| r[k]).sum::<f32>() / n as f32).collect();
    let x: Vec<Vec<f32>> = v.iter().map(|r| r.iter().zip(&mean).map(|(a, b)| a - b).collect()).collect();
    let mut comps: Vec<Vec<f32>> = Vec::new();
    for c in 0..2.min(d) {
        let mut w: Vec<f32> = (0..d).map(|k| if k % 2 == c { 1.0 } else { 0.5 } / (1.0 + k as f32)).collect();
        for _ in 0..60 {
            let mut nw = vec![0f32; d];
            for r in &x {
                let p: f32 = r.iter().zip(&w).map(|(a, b)| a * b).sum();
                nw.iter_mut().zip(r).for_each(|(o, a)| *o += p * a);
            }
            for prev in &comps {
                let p: f32 = nw.iter().zip(prev).map(|(a, b)| a * b).sum();
                nw.iter_mut().zip(prev).for_each(|(o, a)| *o -= p * a);
            }
            let norm = nw.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            w = nw.into_iter().map(|a| a / norm).collect();
        }
        comps.push(w);
    }
    let mut out: Vec<[f32; 2]> = x.iter().map(|r| {
        let p = |k: usize| comps.get(k).map_or(0.0, |w| r.iter().zip(w).map(|(a, b)| a * b).sum::<f32>());
        [p(0), p(1)]
    }).collect();
    for k in 0..2 {
        // Robust scale: the 98th percentile of |coordinate| maps to 0.95.
        let mut a: Vec<f32> = out.iter().map(|p| p[k].abs()).collect();
        a.sort_by(f32::total_cmp);
        let s = a[(a.len() * 98 / 100).min(a.len() - 1)].max(1e-9);
        out.iter_mut().for_each(|p| p[k] = (p[k] / s * 0.95).clamp(-1.0, 1.0));
    }
    out
}

/// Deterministic k-means (farthest-point start, 25 rounds) on cosine-normalised vectors.
pub fn kmeans(v: &[Vec<f32>], k: usize) -> Vec<usize> {
    let n = v.len();
    if n == 0 || k == 0 {
        return vec![0; n];
    }
    let unit: Vec<Vec<f32>> = v.iter().map(|r| {
        let s = r.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
        r.iter().map(|a| a / s).collect()
    }).collect();
    let dist = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>();
    let mut centres = vec![unit[0].clone()];
    while centres.len() < k {
        let far = (0..n).max_by(|&a, &b| {
            let da = centres.iter().map(|c| dist(&unit[a], c)).fold(f32::MAX, f32::min);
            let db = centres.iter().map(|c| dist(&unit[b], c)).fold(f32::MAX, f32::min);
            da.total_cmp(&db)
        });
        centres.push(unit[far.unwrap_or(0)].clone());
    }
    let mut label = vec![0usize; n];
    for _ in 0..25 {
        for (i, u) in unit.iter().enumerate() {
            label[i] = (0..k).min_by(|&a, &b| dist(u, &centres[a]).total_cmp(&dist(u, &centres[b]))).unwrap_or(0);
        }
        for (c, centre) in centres.iter_mut().enumerate() {
            let members: Vec<&Vec<f32>> = unit.iter().zip(&label).filter(|(_, l)| **l == c).map(|(u, _)| u).collect();
            if !members.is_empty() {
                for (d, x) in centre.iter_mut().enumerate() {
                    *x = members.iter().map(|m| m[d]).sum::<f32>() / members.len() as f32;
                }
            }
        }
    }
    label
}

pub type Shared = Arc<RecRun>;
