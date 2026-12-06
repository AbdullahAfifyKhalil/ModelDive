//! Recommender data: MovieLens-100K (the GroupLens archive, fetched once into a cache folder, or
//! an extracted `ml-100k` folder) or a small JSON file of the same shape; the leave-one-out split
//! (each user's last interaction by time, ties by item id, held out) and ranking metrics
//! (HR@k, NDCG@k, recall@k over the full catalogue, the user's training items excluded).
//!
//! Field values the feature models read: `user`, `item`, `gender` (M 0, F 1), `age`
//! (min(age / 10, 6)), `occupation` (index in u.occupation), `genre` (a bag of genre indices).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Error, Json, Result};

pub const MOVIELENS_URL: &str = "https://files.grouplens.org/datasets/movielens/ml-100k.zip";

#[derive(Clone, Debug, Default)]
pub struct User {
    pub age: usize,
    pub gender: usize,
    pub occupation: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Item {
    pub title: String,
    pub genres: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct RecData {
    pub name: String,
    /// Indexed by user id (row 0 unused for MovieLens).
    pub users: Vec<User>,
    /// Indexed by item id.
    pub items: Vec<Item>,
    pub genre_names: Vec<String>,
    pub occupations: Vec<String>,
    /// (user, item, rating, time).
    pub ratings: Vec<(usize, usize, f32, u64)>,
    /// Per user: items in time order (ties by item id).
    pub history: Vec<Vec<usize>>,
}

impl RecData {
    pub fn field(&self, name: &str, user: usize, item: usize) -> Option<Vec<usize>> {
        Some(match name {
            "user" => vec![user],
            "item" => vec![item],
            "gender" => vec![self.users.get(user)?.gender],
            "age" => vec![(self.users.get(user)?.age / 10).min(6)],
            "occupation" => vec![self.users.get(user)?.occupation],
            "genre" => self.items.get(item)?.genres.clone(),
            _ => return None,
        })
    }

    pub fn title(&self, item: usize) -> String {
        self.items.get(item).map(|i| i.title.clone()).filter(|t| !t.is_empty()).unwrap_or_else(|| format!("#{item}"))
    }

    /// The first genre's name (for colouring the map).
    pub fn genre_of(&self, item: usize) -> Option<usize> {
        self.items.get(item)?.genres.iter().copied().find(|&g| g > 0 || self.genre_names.first().is_some_and(|n| n != "unknown")).or_else(|| self.items.get(item)?.genres.first().copied())
    }

    fn finish(mut self) -> RecData {
        let n = self.users.len().max(self.ratings.iter().map(|r| r.0 + 1).max().unwrap_or(0));
        self.users.resize(n, User::default());
        let mut per: Vec<Vec<(u64, usize)>> = vec![Vec::new(); n];
        for &(u, i, _, t) in &self.ratings {
            per[u].push((t, i));
        }
        self.history = per
            .into_iter()
            .map(|mut v| {
                v.sort();
                v.into_iter().map(|x| x.1).collect()
            })
            .collect();
        self
    }

    /// Leave-one-out: (training history, held-out item) per user with at least two interactions.
    pub fn leave_one_out(&self) -> Vec<(usize, Vec<usize>, usize)> {
        self.history
            .iter()
            .enumerate()
            .filter(|(_, h)| h.len() >= 2)
            .map(|(u, h)| (u, h[..h.len() - 1].to_vec(), h[h.len() - 1]))
            .collect()
    }

    /// A JSON file `{"users": [{"age", "gender", "occupation"}], "items": [{"title", "genres"}],
    /// "ratings": [[user, item, rating, time]], "genre_names": [...]}`.
    pub fn from_json(path: &Path) -> Result<RecData> {
        let j = Json::parse(&std::fs::read_to_string(path)?)?;
        let num = |v: &Json, k: &str| v.get(k).and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let users = j.get("users").and_then(Json::as_array).unwrap_or(&[]).iter().map(|u| User { age: num(u, "age"), gender: num(u, "gender"), occupation: num(u, "occupation") }).collect();
        let items = j
            .get("items")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|i| Item { title: i.get("title").and_then(Json::as_str).unwrap_or("").to_string(), genres: i.get("genres").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|g| g.max(0) as usize).collect() })
            .collect();
        let ratings = j
            .get("ratings")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(|r| {
                let a = r.as_array()?;
                Some((a.first()?.as_i64()? as usize, a.get(1)?.as_i64()? as usize, a.get(2).and_then(Json::as_f64).unwrap_or(1.0) as f32, a.get(3).and_then(Json::as_i64).unwrap_or(0) as u64))
            })
            .collect();
        let names = |k: &str| j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect();
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("data").to_string();
        Ok(RecData { name, users, items, genre_names: names("genre_names"), occupations: names("occupations"), ratings, history: Vec::new() }.finish())
    }

    /// MovieLens-100K from an extracted folder (u.data, u.item, u.user, u.genre, u.occupation)
    /// or the zip archive.
    pub fn movielens(path: &Path) -> Result<RecData> {
        let read = movielens_reader(path)?;
        let text = |name: &str| -> Result<String> { Ok(read(name)?.iter().map(|&b| b as char).collect()) }; // latin-1
        let genre_names: Vec<String> = text("u.genre")?.lines().filter_map(|l| l.split('|').next()).filter(|s| !s.is_empty()).map(str::to_string).collect();
        let occupations: Vec<String> = text("u.occupation")?.lines().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
        let mut items = vec![Item::default()];
        for l in text("u.item")?.lines() {
            let f: Vec<&str> = l.split('|').collect();
            if f.len() < 6 {
                continue;
            }
            let id: usize = f[0].parse().map_err(|_| Error::new("u.item has a bad id"))?;
            if items.len() <= id {
                items.resize(id + 1, Item::default());
            }
            items[id] = Item { title: f[1].to_string(), genres: f[5..].iter().enumerate().filter(|(_, v)| v.trim() == "1").map(|(g, _)| g).collect() };
        }
        let mut users = vec![User::default()];
        for l in text("u.user")?.lines() {
            let f: Vec<&str> = l.split('|').collect();
            if f.len() < 4 {
                continue;
            }
            let id: usize = f[0].parse().map_err(|_| Error::new("u.user has a bad id"))?;
            if users.len() <= id {
                users.resize(id + 1, User::default());
            }
            users[id] = User { age: f[1].parse().unwrap_or(0), gender: usize::from(f[2] == "F"), occupation: occupations.iter().position(|o| o == f[3]).unwrap_or(0) };
        }
        let mut ratings = Vec::new();
        for l in text("u.data")?.lines() {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 4 {
                continue;
            }
            let p = |s: &str| s.parse::<u64>().unwrap_or(0);
            ratings.push((p(f[0]) as usize, p(f[1]) as usize, f[2].parse().unwrap_or(0.0), p(f[3])));
        }
        if ratings.is_empty() {
            bail!("no ratings in u.data");
        }
        Ok(RecData { name: "MovieLens-100K".into(), users, items, genre_names, occupations, ratings, history: Vec::new() }.finish())
    }

    /// Open a dataset path: a JSON file, a MovieLens folder or zip.
    pub fn open(path: &Path) -> Result<RecData> {
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            RecData::from_json(path)
        } else {
            RecData::movielens(path)
        }
    }
}

type Reader = Box<dyn Fn(&str) -> Result<Vec<u8>>>;

fn movielens_reader(path: &Path) -> Result<Reader> {
    if path.is_dir() {
        let dir = if path.join("ml-100k").is_dir() { path.join("ml-100k") } else { path.to_path_buf() };
        return Ok(Box::new(move |name: &str| Ok(std::fs::read(dir.join(name))?)));
    }
    let blob = modeldive_core::blob::Blob::open(path)?;
    let zip = modeldive_core::readers::zip::Zip::open(&blob)?;
    Ok(Box::new(move |name: &str| {
        let e = zip.entries.iter().find(|e| e.name.ends_with(&format!("/{name}")) || e.name == name).ok_or_else(|| Error::new(format!("the archive has no {name}")))?;
        e.read_all(&blob)
    }))
}

/// The MovieLens-100K archive in `cache` (downloaded once, ~5 MB).
pub fn fetch_movielens(cache: &Path) -> Result<PathBuf> {
    let out = cache.join("ml-100k.zip");
    if out.exists() && std::fs::metadata(&out).map(|m| m.len() > 4_000_000).unwrap_or(false) {
        return Ok(out);
    }
    std::fs::create_dir_all(cache)?;
    let part = cache.join("ml-100k.zip.part");
    modeldive_core::remote::http::download(MOVIELENS_URL, None, &part).map_err(|e| Error::new(format!("could not fetch MovieLens-100K: {e}")))?;
    std::fs::rename(&part, &out)?;
    Ok(out)
}

/// Ranking metrics of one evaluation.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub users: usize,
    pub hr: f64,
    pub ndcg: f64,
    pub recall: Vec<(usize, f64)>,
    pub mrr: f64,
    pub seconds: f64,
}

/// The rank (0 = best) of `target` among the items not in `exclude`: how many score higher.
pub fn rank_of(ids: std::ops::Range<usize>, scores: &[f32], target: usize, exclude: &std::collections::HashSet<usize>) -> Option<usize> {
    let at = target.checked_sub(ids.start)?;
    let s = *scores.get(at)?;
    Some(ids.zip(scores).filter(|(i, v)| *i != target && !exclude.contains(i) && **v > s).count())
}

/// Accumulate one user's rank into HR@k / NDCG@k / recall@ks / MRR sums.
pub fn add_rank(m: &mut Metrics, rank: usize, k: usize, ks: &[usize]) {
    m.users += 1;
    if rank < k {
        m.hr += 1.0;
        m.ndcg += 1.0 / ((rank + 2) as f64).log2();
    }
    if m.recall.is_empty() {
        m.recall = ks.iter().map(|&k| (k, 0.0)).collect();
    }
    for r in m.recall.iter_mut() {
        if rank < r.0 {
            r.1 += 1.0;
        }
    }
    m.mrr += 1.0 / (rank + 1) as f64;
}

pub fn finish(m: &mut Metrics) {
    let n = m.users.max(1) as f64;
    m.hr /= n;
    m.ndcg /= n;
    m.mrr /= n;
    m.recall.iter_mut().for_each(|r| r.1 /= n);
}
