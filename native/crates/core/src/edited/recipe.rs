//! The changes as a small file (`name.mindbreaker`): which model, what was changed. Opening it
//! opens the model changed, whatever its format, and the model's own file stays as it is.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{Block, Change, Edits};
use crate::{bail, obj, Error, Json, Result};

pub const EXTENSION: &str = "mindbreaker";

fn numbers(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|x| Json::from(f64::from(*x))).collect())
}
fn places(v: &[usize]) -> Json {
    Json::Array(v.iter().map(|x| Json::from(*x)).collect())
}

fn change_json(c: &Change) -> Json {
    match c {
        Change::Scale(k) => obj! { "do" => "scale", "by" => f64::from(*k) },
        Change::Noise { share, seed } => obj! { "do" => "noise", "share" => f64::from(*share), "seed" => *seed as i64 },
        Change::Prune(s) => obj! { "do" => "prune", "share" => f64::from(*s) },
        Change::Rows { rows, by } => obj! { "do" => "rows", "which" => places(rows), "by" => f64::from(*by) },
        Change::Cols { cols, by } => obj! { "do" => "cols", "which" => places(cols), "by" => f64::from(*by) },
        Change::Along { dir, scale } => obj! { "do" => "along", "dir" => numbers(dir), "scale" => f64::from(*scale) },
        Change::Add(v) => obj! { "do" => "add", "values" => numbers(v) },
        Change::Low { a, b, r, scale } => obj! { "do" => "low", "a" => numbers(a), "b" => numbers(b), "r" => *r, "scale" => f64::from(*scale) },
        Change::Set(v) => obj! { "do" => "set", "which" => places(&v.iter().map(|x| x.0).collect::<Vec<_>>()), "values" => numbers(&v.iter().map(|x| x.1).collect::<Vec<_>>()) },
        Change::From { model, name } => obj! { "do" => "from", "model" => model.map(|m| m as i64), "name" => name.clone() },
    }
}

fn change_of(j: &Json) -> Result<Change> {
    let num = |k: &str| j.get(k).and_then(Json::as_f64).map(|v| v as f32).ok_or_else(|| Error::new(format!("The change has no {k}")));
    let list = |k: &str| j.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect::<Vec<f32>>()).unwrap_or_default();
    let which = || j.get("which").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect::<Vec<_>>()).unwrap_or_default();
    Ok(match j.get("do").and_then(Json::as_str).unwrap_or("") {
        "scale" => Change::Scale(num("by")?),
        "noise" => Change::Noise { share: num("share")?, seed: j.get("seed").and_then(Json::as_i64).unwrap_or(1) as u64 },
        "prune" => Change::Prune(num("share")?),
        "rows" => Change::Rows { rows: which(), by: num("by")? },
        "cols" => Change::Cols { cols: which(), by: num("by")? },
        "along" => Change::Along { dir: Arc::new(list("dir")), scale: num("scale")? },
        "add" => Change::Add(Arc::new(list("values"))),
        "low" => Change::Low { a: Arc::new(list("a")), b: Arc::new(list("b")), r: num("r")? as usize, scale: num("scale")? },
        "set" => Change::Set(which().into_iter().zip(list("values")).collect()),
        "from" => Change::From { model: j.get("model").and_then(Json::as_i64).map(|v| v.max(0) as usize), name: j.get("name").and_then(Json::as_str).unwrap_or("").to_string() },
        k => bail!("Unknown change {k:?}"),
    })
}

impl Edits {
    pub fn to_json(&self) -> Json {
        let mut changes = Json::object();
        for (name, c) in self.changes.iter().filter(|(_, c)| !c.is_empty()) {
            changes.insert(name.as_str(), Json::Array(c.iter().map(change_json).collect()));
        }
        let mut order = Json::object();
        for (p, o) in &self.order {
            order.insert(p.as_str(), Json::Array(o.iter().map(|b| match b.model {
                None => Json::from(b.index),
                Some(m) => Json::Array(vec![Json::from(m), Json::from(b.index)]),
            }).collect()));
        }
        obj! {
            "mindbreaker" => 1,
            "after" => self.base.as_ref().filter(|b| !b.is_empty()).map_or(Json::Null, |b| b.to_json()),
            "model" => self.path.to_string_lossy().to_string(),
            "donors" => Json::Array(self.donors.iter().map(|d| Json::from(d.path().to_string_lossy().to_string())).collect()),
            "order" => order,
            "changes" => changes
        }
    }

    /// `beside`: the folder of the file, for a model that moved together with it.
    pub fn from_json(j: &Json, beside: &Path) -> Result<Edits> {
        if j.get("mindbreaker").is_none() {
            bail!("This is not a Mindbreaker file");
        }
        let find = |p: &str| -> Result<PathBuf> {
            let own = PathBuf::from(p);
            if own.exists() {
                return Ok(own);
            }
            own.file_name().map(|n| beside.join(n)).filter(|p| p.exists()).ok_or_else(|| Error::new(format!("The model these changes belong to is not there any more: {p}")))
        };
        // One small file cannot belong to another, let alone to itself.
        if j.get("model").and_then(Json::as_str).is_some_and(|m| Path::new(m).extension().is_some_and(|x| x == EXTENSION)) {
            bail!("The model of a Mindbreaker file cannot be a Mindbreaker file");
        }
        let mut e = Edits { path: find(j.get("model").and_then(Json::as_str).unwrap_or(""))?, ..Default::default() };
        if let Some(b) = j.get("after").filter(|b| !matches!(b, Json::Null)) {
            e.base = Some(Arc::new(Edits::from_json(b, beside)?));
        }
        for d in j.get("donors").and_then(Json::as_array).into_iter().flatten().filter_map(Json::as_str) {
            e.donors.push(Arc::from(super::with(None, || crate::open(&find(d)?))?));
        }
        if let Some(Json::Object(m)) = j.get("order") {
            for (p, o) in m {
                let blocks = o.as_array().into_iter().flatten().filter_map(|b| match b {
                    Json::Array(a) => Some(Block { model: Some(a.first()?.as_i64()? as usize), index: a.get(1)?.as_i64()? as usize }),
                    b => Some(Block::own(b.as_i64()?.max(0) as usize)),
                });
                e.order.insert(p.to_string(), blocks.collect());
            }
        }
        if let Some(Json::Object(m)) = j.get("changes") {
            for (name, c) in m {
                e.changes.insert(name.to_string(), c.as_array().into_iter().flatten().map(change_of).collect::<Result<_>>()?);
            }
        }
        Ok(e)
    }

    pub fn load(path: &Path) -> Result<Edits> {
        let j = Json::parse(&std::fs::read_to_string(path)?).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        Edits::from_json(&j, path.parent().unwrap_or(Path::new(".")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recipe_comes_back_as_it_was() {
        let here = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let mut e = Edits { path: here.clone(), ..Default::default() };
        e.order.insert("a.".into(), vec![Block::own(2), Block { model: Some(0), index: 1 }]);
        let all = vec![Change::Scale(0.5), Change::Noise { share: 0.25, seed: 9 }, Change::Prune(0.5), Change::Rows { rows: vec![1, 2], by: 0.0 }, Change::Cols { cols: vec![3], by: 2.0 }, Change::Along { dir: Arc::new(vec![0.5, -1.0]), scale: 0.0 }, Change::Add(Arc::new(vec![1.5])), Change::Set(vec![(7, 0.5)]), Change::Low { a: Arc::new(vec![1.0]), b: Arc::new(vec![2.0]), r: 1, scale: 0.5 }, Change::From { model: None, name: "x".into() }];
        e.changes.insert("a.0.w".into(), all);
        let j = e.to_json();
        assert_eq!(Edits::from_json(&j, Path::new(".")).unwrap().to_json().to_compact(), j.to_compact());
        // Work that goes on from it holds it.
        let next = Edits { path: here, base: Some(Arc::new(e)), ..Default::default() };
        assert_eq!(Edits::from_json(&next.to_json(), Path::new(".")).unwrap().base.unwrap().to_json().to_compact(), j.to_compact());
        assert!(Edits::from_json(&crate::obj! { "a" => 1 }, Path::new(".")).is_err());
    }
}
