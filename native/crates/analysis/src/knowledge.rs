//! The knowledge layer: plain-language explanations of everything ModelDive shows.

use std::collections::HashMap;
use std::sync::OnceLock;

use modeldive_core::Json;

const ENTRIES: &str = include_str!("../data/knowledge.json");
const ARCHITECTURES: &str = include_str!("../data/architectures.json");

pub struct Knowledge {
    pub entries: Vec<Json>,
    by_id: HashMap<String, usize>,
    /// config `model_type` (lower case) -> architecture entry id
    pub model_types: HashMap<String, String>,
    /// architecture entry id -> techniques typical of it that leave no trace in the files
    pub typical: HashMap<String, Vec<String>>,
}

impl Knowledge {
    pub fn get(&self, id: &str) -> Option<&Json> {
        self.by_id.get(id).map(|&i| &self.entries[i])
    }

    /// The interpretation of a value given by an entry's readings, if any.
    pub fn read(&self, id: &str, value: f64) -> Option<String> {
        let readings = self.get(id)?.get("readings")?.as_array()?;
        readings.iter().find_map(|r| {
            let below = r.get("below").and_then(Json::as_f64);
            (below.is_none_or(|b| value < b)).then(|| r.get("text").and_then(Json::as_str).unwrap_or("").to_string())
        })
    }
}

pub fn knowledge() -> &'static Knowledge {
    static CELL: OnceLock<Knowledge> = OnceLock::new();
    CELL.get_or_init(|| {
        let entries = match Json::parse(ENTRIES) {
            Ok(Json::Array(items)) => items,
            _ => Vec::new(),
        };
        let by_id = entries.iter().enumerate().filter_map(|(i, e)| e.get("id").and_then(Json::as_str).map(|id| (id.to_string(), i))).collect();
        let arch = Json::parse(ARCHITECTURES).unwrap_or_default();
        let model_types = arch
            .get("model_types")
            .and_then(Json::as_object)
            .unwrap_or(&[])
            .iter()
            .filter_map(|(k, v)| v.as_str().map(|v| (k.to_lowercase(), v.to_string())))
            .collect();
        let typical = arch
            .get("typical")
            .and_then(Json::as_object)
            .unwrap_or(&[])
            .iter()
            .map(|(k, v)| (k.clone(), v.as_array().unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect()))
            .collect();
        Knowledge { entries, by_id, model_types, typical }
    })
}
