//! The data toolkit (ROADMAP 6q): profiling, cleaning, transforms, feature engineering, splits,
//! sampling and balancing, chart data — every step a JSON recipe entry that can be undone,
//! replayed, exported as a pandas script, and streamed over files larger than memory.
//!
//! - `frame`: the column table, readers (whole / chunked) and writers.
//! - `stats`: pandas / NumPy / SciPy / scikit-learn-compatible statistics.
//! - `profile`: per-column profiles, correlations, duplicates; streaming profile.
//! - `expr`: the filter / derive expression language (and its pandas translation).
//! - `ops`: the steps; `recipe`: recipes, undo/redo history, Python export.
//! - `stream`: out-of-core recipe runs and profiles.
//! - `chart`: data for the chart gallery.
//! - `text`: normalisation, PII scanners, token statistics, chunking.
//! - `media`, `image`, `audio`: pictures and sounds (decode / encode, preprocessing, quality).
//! - `checks`: drift, leakage, anomaly scores, iterative imputer, schema, units.
//! - `export`: Parquet, Arrow IPC and WebDataset writers; `ops2`: the round-two steps.

pub mod audio;
pub mod chart;
pub mod checks;
pub mod export;
pub mod image;
pub mod media;
pub mod ops2;
pub mod expr;
pub mod frame;
pub mod ops;
pub mod profile;
pub mod recipe;
pub mod stats;
pub mod stream;
pub mod text;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests2;

pub use frame::{Column, Data, Frame};
pub use recipe::{History, Recipe};

/// What every op does, for the catalog and the assistant.
pub fn ops_help() -> crate::Json {
    crate::Json::Array(
        ops::OPS
            .iter()
            .chain(ops::ops2_table())
            .map(|(op, family, mode)| crate::obj! {"op" => *op, "family" => *family, "streams" => *mode != "memory", "mode" => *mode, "params" => params(op)})
            .collect(),
    )
}

/// Parameters of an op, in words.
pub fn params(op: &str) -> &'static str {
    match op {
        "drop_missing" => "columns (default all), how any|all",
        "fill_missing" => "columns, strategy constant|mean|median|mode|ffill|bfill|interpolate|knn|iterative, value (constant), k (knn), max_iter (iterative)",
        "cast" => "columns, to number|integer|text|datetime|boolean, dayfirst",
        "infer_types" => "share (default 0.95 of values must parse)",
        "outliers" => "columns (default numeric), method iqr|zscore|robust_z, threshold, action remove|clip|flag",
        "dedup" => "columns (default all), keep first|last",
        "near_dedup" => "column, threshold (Jaccard, 0.8), shingle (words, 3), action remove|flag",
        "normalize_text" => "columns, ops [nfkc, strip_html, strip_control, trim, collapse_spaces, lower, upper, strip_accents, strip_punct]",
        "pii" => "columns, kinds [email, phone, card, iban, ip, url, ssn], action redact|flag|drop_rows",
        "label_noise" => "label, features (default numeric), k (10), action flag|remove",
        "replace" => "columns, from, to",
        "clip" => "columns, lower, upper",
        "filter" => "expr (e.g. age >= 18 and not isnull(city))",
        "select" | "drop" => "columns",
        "rename" => "map {old: new}",
        "sort" => "by [columns], descending bool or [bool]",
        "derive" => "name, expr (e.g. price * qty, log1p(x), year(date))",
        "group" => "by [columns], aggs [{column, fn size|count|sum|mean|median|min|max|std|var|nunique|first|last, as}]",
        "join" => "path (other file), on [keys], how inner|left|right|outer",
        "pivot" => "index, columns, values, fn (mean)",
        "melt" => "id_vars, value_vars, var_name, value_name",
        "window" => "column, fn rolling_mean|rolling_sum|rolling_min|rolling_max|rolling_std|lag|lead|diff|pct_change|cumsum|rank, window, by, as",
        "scale" => "columns (default numeric), method standard|minmax|robust|maxabs|log1p",
        "encode" => "columns, method onehot|ordinal|frequency|target|hash, target, smoothing, n",
        "bin" => "columns, method width|quantile|edges, bins, edges, as",
        "datetime_parts" => "columns, parts [year, month, day, weekday, hour]",
        "text_features" => "columns (adds _chars and _words)",
        "chunk_text" => "column, size (words), overlap",
        "split" => "method random|stratified|group|time, ratios [0.8, 0.1, 0.1], by, seed, as",
        "sample" => "n or frac, method random|stratified|weighted, by, weights, seed",
        "balance" => "label, method undersample|oversample|smote, k, seed",
        "image" => "column (paths), steps [{op resize|resize_short|crop|center_crop|gray|hsv|ycbcr|hflip|vflip|rotate90|enhance|augment, ...}], out_dir, format png|ppm, seed, as",
        "image_quality" => "column (paths), blur_below (100), prefix — adds width/height/sharpness/brightness/dark/bright/phash/ok/issue",
        "image_dedup" => "column (paths), max_distance (pHash bits, 4), action remove|flag",
        "audio" => "column (paths), steps [{op resample (rate)|mono|stereo|normalise (mode peak|rms, db)|trim (top_db)|gain (db)|segment (seconds, index)}], out_dir, as",
        "audio_quality" => "column (paths), prefix — adds seconds/rate/channels/clipped/snr_db/silence/peak_db/rms_db/issue",
        "audio_features" => "column (paths), n_mfcc (13), rate (16000) — mean MFCCs",
        "anomalies" => "columns (default numeric), method isolation_forest|lof, threshold (0.6 / 1.5), k (20), trees (100), seed, action flag|remove",
        "validate" => "schema {column: {type, nullable, min, max, allowed, unique, min_length, max_length, pattern}} (default: inferred), action flag|drop|fail",
        "parse_units" => "columns, to (unit, e.g. kg, m, s, MB, °C, km/h), default (unit of bare numbers), as",
        "relabel" => "column, fixes [{row, to}] (from the review queue)",
        "embed_dedup" => "column, model (encoder path), images bool, threshold (cosine, 0.95), action remove|flag",
        _ => "",
    }
}
