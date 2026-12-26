//! What the person really did, one JSON line per event in `journal.jsonl` in the settings folder:
//! a run finished, a model was exported, an eval ended, the server answered, a dataset was opened
//! or cleaned. Guided projects read it to check a student's work. It stays on this machine, holds
//! no text from chats, and keeps only the newest events.
//!
//! Kinds and fields are listed on the constants. Every entry also has `kind` and `ts`
//! (milliseconds since 1970).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use modeldive_core::{obj, Json};

/// A training run or fine-tune ended: `task` (classify, regress, language, or the fine-tuning
/// method), `folder`, `checkpoint`, `dataset`, `steps`, `stopped`, `val_loss` (best, lower is
/// better), `accuracy` (best, 0..1, classification only).
pub const TRAINED: &str = "trained";
/// A model file was written: `how` (convert, quantise, merge, export…), `from`, `path`, `format`.
pub const EXPORTED: &str = "exported";
/// An eval ended: `model`, `set` (the file), `task`, `score` (0..1; absent for perplexity), `rows`,
/// `metrics`.
pub const EVALUATED: &str = "evaluated";
/// The local server went on: `port`.
pub const SERVER_ON: &str = "server_on";
/// The local server answered a request for the model: `route`, `status`.
pub const SERVED: &str = "served";
/// A dataset was opened: `path`, `rows`.
pub const DATASET_OPENED: &str = "dataset_opened";
/// A cleaned or prepared dataset was written: `from`, `path`, `rows`.
pub const DATASET_CLEANED: &str = "dataset_cleaned";
/// An exercise of the Code lab was solved: `id`.
pub const CODE_SOLVED: &str = "code_solved";

/// Past this size the oldest events go.
const CAP_BYTES: u64 = 512 * 1024;
const KEEP: usize = 1000;
const SERVED_MARK: &str = "\"kind\":\"served\"";

static LOCK: Mutex<()> = Mutex::new(());

pub fn path() -> PathBuf {
    crate::settings::dir().join("journal.jsonl")
}

pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// Remember that something happened. `data` is an object; failures to write are ignored (the
/// journal never stands in the way of the work itself).
pub fn note(kind: &str, data: Json) {
    #[cfg(test)]
    if std::env::var_os("MODELDIVE_SETTINGS_DIR").is_none() {
        return;
    }
    note_in(&path(), kind, data)
}

/// A weights operation ended (`engine::weights::ops`): noted when it wrote a model.
pub fn wrote(op: &str, args: &Json) {
    let how = match op {
        "quantize" | "mlx" | "hfquant" => "quantise",
        "merge" | "lora_merge" => "merge",
        "cast" => "convert",
        _ => return,
    };
    let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or_default().to_string();
    let out = s("output");
    let from = Some(s("input")).filter(|v| !v.is_empty()).unwrap_or_else(|| s("base"));
    exported(how, &from, &out, &s(if op == "cast" { "dtype" } else { "preset" }));
}

pub fn exported(how: &str, from: &str, path: &str, detail: &str) {
    let format = if path.ends_with(".gguf") { "gguf" } else { "safetensors" };
    note(EXPORTED, obj! { "how" => how, "from" => from, "path" => path, "format" => format, "detail" => detail });
}

/// A cleaned or prepared dataset was written.
pub fn cleaned(from: &str, path: &str, rows: usize) {
    note(DATASET_CLEANED, obj! { "from" => from, "path" => path, "rows" => rows });
}

/// The local server answered a request for the model.
pub fn served(route: &str, status: u16) {
    note(SERVED, obj! { "route" => route, "status" => status as i64 });
}

/// Every event at or after `ts` (milliseconds since 1970; 0 = all), oldest first.
pub fn since(ts: i64) -> Vec<Json> {
    since_in(&path(), ts)
}

/// The newest event of a kind.
pub fn last(kind: &str) -> Option<Json> {
    since(0).into_iter().rev().find(|e| e.get("kind").and_then(Json::as_str) == Some(kind))
}

fn note_in(file: &Path, kind: &str, data: Json) {
    use std::io::Write;
    let mut e = obj! { "ts" => now(), "kind" => kind };
    for (k, v) in data.as_object().unwrap_or(&[]) {
        if k != "ts" && k != "kind" {
            e.insert(k.clone(), v.clone());
        }
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if std::fs::metadata(file).is_ok_and(|m| m.len() > CAP_BYTES) {
        if let Ok(t) = std::fs::read_to_string(file) {
            // A busy server must not push out everything else: only its last answers stay.
            let mut spare = t.lines().filter(|l| l.contains(SERVED_MARK)).count().saturating_sub(50);
            let lines: Vec<&str> = t.lines().filter(|l| !(l.contains(SERVED_MARK) && spare > 0 && { spare -= 1; true })).collect();
            // Half of what fits, so this is rare.
            let mut keep = &lines[lines.len().saturating_sub(KEEP)..];
            while keep.len() > 1 && keep.iter().map(|l| l.len() as u64 + 1).sum::<u64>() > CAP_BYTES / 2 {
                keep = &keep[keep.len() / 4 + 1..];
            }
            let _ = modeldive_core::map::atomic_write(file, format!("{}\n", keep.join("\n")).as_bytes());
        }
    }
    // One write call per line: lines of two processes (the app and the CLI) do not mix.
    let line = format!("{}\n", e.to_compact());
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(file).and_then(|mut f| f.write_all(line.as_bytes()));
}

fn since_in(file: &Path, ts: i64) -> Vec<Json> {
    let text = std::fs::read(file).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    text.lines().filter_map(|l| Json::parse(l).ok()).filter(|e| e.get("ts").and_then(Json::as_i64).is_some_and(|t| t >= ts)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_come_back_in_order_and_the_file_stays_small() {
        let f = std::env::temp_dir().join(format!("modeldive-journal-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&f);
        let start = now();
        note_in(&f, TRAINED, obj! { "accuracy" => 0.9, "kind" => "not this" });
        std::fs::OpenOptions::new().append(true).open(&f).and_then(|mut x| std::io::Write::write_all(&mut x, b"half a li\n")).unwrap();
        note_in(&f, SERVED, obj! { "status" => 200 });
        let all = since_in(&f, start);
        assert_eq!(all.iter().map(|e| e.get("kind").and_then(Json::as_str).unwrap()).collect::<Vec<_>>(), [TRAINED, SERVED]);
        assert!(since_in(&f, now() + 10_000).is_empty());
        for i in 0..40 {
            note_in(&f, "big", obj! { "i" => i, "x" => "y".repeat(30_000) });
        }
        assert!(std::fs::metadata(&f).unwrap().len() < CAP_BYTES + 32_000);
        assert_eq!(since_in(&f, 0).last().unwrap().get("i").and_then(Json::as_i64), Some(39));
        // Thousands of answered requests leave the rest alone.
        note_in(&f, EVALUATED, obj! { "score" => 0.5 });
        let many = "{\"ts\":1,\"kind\":\"served\",\"route\":\"/v1/chat/completions\",\"status\":200}\n".repeat(9000);
        std::fs::OpenOptions::new().append(true).open(&f).and_then(|mut x| std::io::Write::write_all(&mut x, many.as_bytes())).unwrap();
        note_in(&f, SERVED, obj! { "status" => 200 });
        assert!(since_in(&f, 0).len() < 400);
        assert!(since_in(&f, 0).iter().any(|e| e.get("kind").and_then(Json::as_str) == Some(EVALUATED)));
        std::fs::remove_file(&f).unwrap();
    }
}
