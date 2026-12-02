//! Small helpers shared by the views: number formatting, JSON access, remembered settings.

use modeldive_core::Json;

/// 1.5B, 340M, 12K…
pub fn count(n: f64) -> String {
    crate::lang::digits(&count_western(n))
}

fn count_western(n: f64) -> String {
    let a = n.abs();
    if a >= 1e12 {
        format!("{:.1}T", n / 1e12)
    } else if a >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if a >= 1e6 {
        format!("{:.0}M", n / 1e6)
    } else if a >= 1e3 {
        format!("{:.0}K", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

pub fn bytes(n: f64) -> String {
    let s = crate::lang::digits(&bytes_western(n));
    if crate::lang::rtl() { format!("\u{2066}{s}\u{2069}") } else { s }
}

fn bytes_western(n: f64) -> String {
    let a = n.abs();
    if a >= 1e12 {
        format!("{:.2} TB", n / 1e12)
    } else if a >= 1e9 {
        format!("{:.2} GB", n / 1e9)
    } else if a >= 1e6 {
        format!("{:.1} MB", n / 1e6)
    } else if a >= 1e3 {
        format!("{:.1} KB", n / 1e3)
    } else {
        format!("{n:.0} B")
    }
}

/// 1,234,567 (in the interface's digits).
pub fn thousands(n: u64) -> String {
    crate::lang::digits(&thousands_western(n))
}

/// 1,234,567 in Western digits.
pub fn thousands_western(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn num(v: f64) -> String {
    crate::lang::digits(&modeldive_ui::charts::fmt(v as f32))
}

pub fn shape(j: Option<&Json>) -> String {
    match j.and_then(Json::as_array) {
        Some(a) => a.iter().filter_map(Json::as_i64).map(|v| v.to_string()).collect::<Vec<_>>().join(" × "),
        None => String::new(),
    }
}

pub fn f(j: &Json, key: &str) -> f64 {
    j.get(key).and_then(Json::as_f64).unwrap_or(0.0)
}

pub fn s<'a>(j: &'a Json, key: &str) -> &'a str {
    j.get(key).and_then(Json::as_str).unwrap_or("")
}

pub fn arr<'a>(j: &'a Json, key: &str) -> &'a [Json] {
    j.get(key).and_then(Json::as_array).unwrap_or(&[])
}

pub fn floats(j: &Json, key: &str) -> Vec<f32> {
    arr(j, key).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn settings_dir() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default();
    home.join("Library/Application Support/ModelDive")
}

pub fn load_recent() -> Vec<String> {
    std::fs::read_to_string(settings_dir().join("recent.txt")).map(|t| t.lines().filter(|l| !l.is_empty()).map(String::from).collect()).unwrap_or_default()
}

pub fn save_recent(list: &[String]) {
    let dir = settings_dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("recent.txt"), list.join("\n"));
}

/// A token as it reads on screen: spaces and newlines made visible.
pub fn visible(token: &str) -> String {
    token.replace('\n', "↵").replace('\t', "⇥").replace("Ġ", " ").replace('▁', " ")
}
