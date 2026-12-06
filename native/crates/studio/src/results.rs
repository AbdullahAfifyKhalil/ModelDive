//! A history of runs of every kind (benchmarks, generations, measurements, and later conversions,
//! training runs and edits), one JSON object per line in `results.jsonl` in the settings folder.
//! Each record carries a few named numbers, so any two runs of the same kind can be compared.

use modeldive_core::{obj, Json};

#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// "benchmark", "generation", "perplexity", "convert", "train"…
    pub kind: String,
    /// Unique within the file: kind, time and a counter.
    pub id: String,
    pub model: String,
    pub when: String,
    /// What was run, in a few words ("MMLU · 100 questions").
    pub title: String,
    pub metrics: Vec<(String, f64)>,
    /// Anything else the producer wants to keep.
    pub detail: Json,
}

impl Record {
    pub fn new(kind: &str, model: &str, title: &str, metrics: Vec<(String, f64)>) -> Record {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let when = crate::bench::now_string();
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        Record { kind: kind.into(), id: format!("{kind}-{stamp}-{n}"), model: model.into(), when, title: title.into(), metrics, detail: Json::Null }
    }

    pub fn to_json(&self) -> Json {
        let metrics = Json::Array(self.metrics.iter().map(|(k, v)| obj! { "name" => k.clone(), "value" => *v }).collect());
        obj! { "kind" => self.kind.clone(), "id" => self.id.clone(), "model" => self.model.clone(), "when" => self.when.clone(), "title" => self.title.clone(), "metrics" => metrics, "detail" => self.detail.clone() }
    }

    pub fn from_json(j: &Json) -> Option<Record> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let metrics = j.get("metrics")?.as_array()?.iter().filter_map(|m| Some((m.get("name")?.as_str()?.to_string(), m.get("value")?.as_f64()?))).collect();
        Some(Record { kind: s("kind")?, id: s("id")?, model: s("model").unwrap_or_default(), when: s("when").unwrap_or_default(), title: s("title").unwrap_or_default(), metrics, detail: j.get("detail").cloned().unwrap_or(Json::Null) })
    }

    pub fn metric(&self, name: &str) -> Option<f64> {
        self.metrics.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
    }
}

pub fn path() -> std::path::PathBuf {
    crate::settings::dir().join("results.jsonl")
}

/// Add a record; returns false if the file could not be written.
pub fn append(r: &Record) -> bool {
    use std::io::Write;
    let _ = std::fs::create_dir_all(crate::settings::dir());
    std::fs::OpenOptions::new().create(true).append(true).open(path()).and_then(|mut f| writeln!(f, "{}", r.to_json().to_compact())).is_ok()
}

/// Every record of a kind (all kinds when `kind` is empty), oldest first. Damaged lines are skipped.
pub fn load(kind: &str) -> Vec<Record> {
    std::fs::read_to_string(path()).map(|t| t.lines().filter_map(|l| Json::parse(l).ok()).filter_map(|j| Record::from_json(&j)).filter(|r| kind.is_empty() || r.kind == kind).collect()).unwrap_or_default()
}

/// The metrics two runs share, with both values and the change: (name, a, b, b − a).
pub fn compare(a: &Record, b: &Record) -> Vec<(String, f64, f64, f64)> {
    a.metrics.iter().filter_map(|(k, va)| b.metric(k).map(|vb| (k.clone(), *va, vb, vb - va))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_and_compare() {
        let a = Record::new("benchmark", "m", "quick", vec![("accuracy".into(), 0.5), ("seconds".into(), 3.0)]);
        let b = Record { metrics: vec![("accuracy".into(), 0.75)], ..a.clone() };
        assert_eq!(Record::from_json(&a.to_json()), Some(a.clone()));
        assert_eq!(compare(&a, &b), vec![("accuracy".to_string(), 0.5, 0.75, 0.25)]);
        assert_ne!(Record::new("x", "", "", vec![]).id, Record::new("x", "", "", vec![]).id);
    }
}
