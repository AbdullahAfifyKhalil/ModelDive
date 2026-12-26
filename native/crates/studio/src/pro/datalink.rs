//! Dataset–model link (ROADMAP E25): which datasets a model says it was trained on, the model's
//! loss on every row of a dataset (hardest rows first), and an overlap check of an eval set
//! against a training set (n-gram contamination, as GPT-3 §4 and lm-eval-harness'
//! decontamination do it, with 13-word n-grams) next to the model's own familiarity with each
//! eval row (Min-K% probability, Shi et al. 2023).

use modeldive_core::{obj, Json};
use std::collections::HashSet;
use std::path::Path;

/// The dataset names a model's files claim: README front matter `datasets`, then config /
/// training-args keys that name a dataset.
pub fn trained_on(model: &Path, metadata: &Json, config: &Json, format: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut add = |name: &str, from: &str| {
        let n = name.trim().trim_matches('"').trim_matches('\'');
        if !n.is_empty() && !out.iter().any(|(x, _)| x == n) {
            out.push((n.to_string(), from.to_string()));
        }
    };
    let card = crate::trust::provenance::card(model, metadata, config, format);
    let fields = card.get("fields").cloned().unwrap_or(Json::Null);
    let from_card = |k: &str| -> Option<(Json, String)> {
        match &fields {
            Json::Array(a) => a.iter().find(|f| f.get("key").and_then(Json::as_str) == Some(k)).map(|f| (f.get("value").cloned().unwrap_or(Json::Null), f.get("from").and_then(Json::as_str).unwrap_or("").to_string())),
            Json::Object(_) => fields.get(k).map(|v| (v.get("value").cloned().unwrap_or(v.clone()), v.get("from").and_then(Json::as_str).unwrap_or("").to_string())),
            _ => None,
        }
        .or_else(|| card.get(k).map(|v| (v.clone(), "README.md".to_string())))
    };
    if let Some((v, from)) = from_card("datasets") {
        match v {
            Json::Array(a) => a.iter().filter_map(Json::as_str).for_each(|d| add(d, &from)),
            Json::Str(s) => s.split(',').for_each(|d| add(d, &from)),
            _ => {}
        }
    }
    let dir = if model.is_dir() { model.to_path_buf() } else { model.parent().unwrap_or(Path::new(".")).to_path_buf() };
    for (file, j) in [("config.json", config.clone()), ("training_args.json", read_json(&dir.join("training_args.json"))), ("adapter_config.json", read_json(&dir.join("adapter_config.json")))] {
        for key in ["dataset", "datasets", "dataset_name", "train_dataset", "dataset_config_name"] {
            match j.get(key) {
                Some(Json::Str(s)) => add(s, file),
                Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).for_each(|d| add(d, file)),
                _ => {}
            }
        }
    }
    for k in ["general.dataset", "general.datasets"] {
        if let Some(Json::Str(s)) = metadata.get(k) {
            add(s, "GGUF");
        }
    }
    out
}

fn read_json(p: &Path) -> Json {
    std::fs::read_to_string(p).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or(Json::Null)
}

/// The rows of a file: JSON lines, JSON and CSV as they are, plain text cut at its empty lines
/// (or line by line when it has none).
pub fn read(path: &str) -> Result<Vec<Json>, String> {
    let low = path.to_lowercase();
    let rows = if low.ends_with(".txt") || low.ends_with(".md") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?.replace("\r\n", "\n");
        let parts: Vec<&str> = if text.trim().contains("\n\n") { text.split("\n\n").collect() } else { text.lines().collect() };
        parts.into_iter().map(str::trim).filter(|p| !p.is_empty()).map(|p| obj! {"text" => p}).collect()
    } else {
        crate::bench::read_rows(path)?
    };
    if rows.is_empty() {
        return Err(crate::lang::tr("There are no rows in it."));
    }
    Ok(rows)
}

/// The text of a dataset row: `text`, else prompt/question/input + answer/output/completion,
/// else every string field joined.
pub fn row_text(row: &Json) -> String {
    if let Some(t) = row.as_str() {
        return t.to_string();
    }
    // A chat: what everybody said, one after the other.
    if let Some(m) = row.get("messages").or(row.get("conversations")).and_then(Json::as_array) {
        return m.iter().filter_map(|x| x.get("content").or(x.get("value")).and_then(Json::as_str)).collect::<Vec<_>>().join(" ");
    }
    // A question with choices: the right one in words, not its number.
    if let (Some(q), Some(c), Some(i)) = (row.get("question").and_then(Json::as_str), row.get("choices").and_then(Json::as_array), row.get("answer").and_then(Json::as_i64)) {
        if let Some(a) = c.get(i.max(0) as usize).and_then(Json::as_str) {
            return format!("{q} {a}");
        }
    }
    for k in ["text", "content", "document", "sentence"] {
        if let Some(t) = row.get(k).and_then(Json::as_str) {
            return t.to_string();
        }
    }
    let first = ["prompt", "question", "input", "instruction", "query", "context"].iter().find_map(|k| row.get(k).and_then(Json::as_str));
    let second = ["answer", "output", "completion", "response", "target", "label"].iter().find_map(|k| row.get(k).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())));
    match (first, second) {
        (Some(a), Some(b)) => format!("{a} {b}"),
        (Some(a), None) => a.to_string(),
        _ => match row {
            Json::Object(m) => m.iter().filter_map(|(_, v)| v.as_str()).collect::<Vec<_>>().join(" "),
            _ => row.to_compact(),
        },
    }
}

/// Lower-cased words with punctuation removed (lm-eval-harness' decontamination normalises the
/// same way before taking n-grams).
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

fn hash_gram(ws: &[String]) -> u64 {
    // FNV-1a over the words with a separator.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in ws {
        for b in w.bytes().chain(std::iter::once(0x1f)) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The training side of a contamination check: every n-gram of every training row (hashed) and
/// every short row whole.
pub struct Index {
    pub n: usize,
    grams: HashSet<u64>,
    short: HashSet<u64>,
    pub rows: usize,
}

impl Index {
    pub fn build<'a>(texts: impl Iterator<Item = &'a str>, n: usize) -> Index {
        let mut ix = Index { n, grams: HashSet::new(), short: HashSet::new(), rows: 0 };
        for t in texts {
            ix.rows += 1;
            let w = words(t);
            if w.len() < n {
                ix.short.insert(hash_gram(&w));
            }
            for g in w.windows(n) {
                ix.grams.insert(hash_gram(g));
            }
        }
        ix
    }
    /// (share of the row's n-grams seen in training, n-grams seen, n-grams in the row). A row
    /// shorter than n counts as seen when it appears whole in a training row's n-grams or as a
    /// whole short training row.
    pub fn overlap(&self, text: &str) -> (f64, usize, usize) {
        let w = words(text);
        if w.is_empty() {
            return (0.0, 0, 0);
        }
        if w.len() < self.n {
            let hit = self.short.contains(&hash_gram(&w));
            return (if hit { 1.0 } else { 0.0 }, hit as usize, 1);
        }
        let total = w.len() - self.n + 1;
        let seen = w.windows(self.n).filter(|g| self.grams.contains(&hash_gram(g))).count();
        (seen as f64 / total as f64, seen, total)
    }
}

/// The model's loss on one text: mean negative log-likelihood per token (nats), perplexity,
/// Min-20% log-probability, tokens scored.
pub fn row_loss(e: &crate::Engine, text: &str, max_tokens: usize) -> Result<(f64, f64, f64, usize), String> {
    let ids: Vec<u32> = e.tokenizer.with_start(e.tokenizer.encode(text)).into_iter().take(max_tokens.min(e.model.max_positions.max(8))).collect();
    if ids.len() < 2 {
        return Err("too short".into());
    }
    let nll = modeldive_engine::memo::token_nll(&e.model, &ids).map_err(|x| x.to_string())?;
    let mean = nll.iter().map(|&v| v as f64).sum::<f64>() / nll.len().max(1) as f64;
    Ok((mean, mean.exp(), modeldive_engine::memo::min_k_prob(&nll, 0.2), nll.len()))
}

/// Verdict for an eval row from its overlap and the model's familiarity.
pub fn row_verdict(overlap: f64, min_k: Option<f64>) -> &'static str {
    if overlap >= 0.5 {
        "contaminated"
    } else if overlap > 0.0 {
        "partial overlap"
    } else if min_k.is_some_and(|m| m > -3.0) {
        "familiar to the model"
    } else {
        "clean"
    }
}

pub fn summary(rows: &[Json]) -> Json {
    let n = rows.len().max(1) as f64;
    let c = |v: &str| rows.iter().filter(|r| r.get("verdict").and_then(Json::as_str) == Some(v)).count() as i64;
    obj! { "rows" => rows.len() as i64, "contaminated" => c("contaminated"), "partial" => c("partial overlap"), "familiar" => c("familiar to the model"), "clean" => c("clean"), "contaminated_share" => c("contaminated") as f64 / n }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_counts_13_grams() {
        let train = ["the quick brown fox jumps over the lazy dog while the cat sleeps on the warm mat by the fire"];
        let ix = Index::build(train.iter().copied(), 13);
        let (share, seen, total) = ix.overlap("The quick brown fox jumps over the lazy dog, while the cat sleeps on the warm mat!");
        assert_eq!(total, 5);
        assert_eq!(seen, 5);
        assert!((share - 1.0).abs() < 1e-12);
        assert_eq!(ix.overlap("something else entirely that was never seen in any training row at all ok").1, 0);
        assert_eq!(row_verdict(share, None), "contaminated");
    }

    #[test]
    fn row_text_fields() {
        assert_eq!(row_text(&Json::parse(r#"{"question":"2+2?","answer":"4"}"#).unwrap()), "2+2? 4");
        assert_eq!(row_text(&Json::parse(r#"{"text":"hi"}"#).unwrap()), "hi");
        assert_eq!(row_text(&Json::parse(r#"{"messages":[{"role":"user","content":"a b"},{"role":"assistant","content":"c"}]}"#).unwrap()), "a b c");
        assert_eq!(row_text(&Json::parse(r#"{"question":"q?","choices":["x","y"],"answer":1}"#).unwrap()), "q? y");
    }
}
