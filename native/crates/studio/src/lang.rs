//! Languages: every string the interface shows goes through `tr`, which returns it in the
//! chosen language. Translations live in `assets/lang/<code>.tsv`, one line per string:
//! the English text, a tab, the translation (`\n` stands for a line break). A missing line falls
//! back to English, so a half-translated language still works.
//!
//! In code: `tr("Text")` for a plain string, `trf("{} of {}", &[&a, &b])` to fill in values,
//! `mark("Text")` for text kept as `&'static str` and translated where it is drawn (view names,
//! tables of labels), and `tr_dyn` for those at draw time.
//!
//! Right-to-left languages mirror the layout: the sidebar moves to the right, labels align to
//! the right, and `Ui::lead`/`Ui::trail` give the leading and trailing sides.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

pub struct Language {
    pub code: &'static str,
    /// The language's own name for itself.
    pub native: &'static str,
    pub rtl: bool,
    /// The system voice name (`say -v`) and a BCP-47 tag for speech.
    pub tag: &'static str,
}

/// The 25 languages the app speaks, roughly by number of speakers.
pub const LANGUAGES: [Language; 25] = [
    Language { code: "en", native: "English", rtl: false, tag: "en-US" },
    Language { code: "zh", native: "中文", rtl: false, tag: "zh-CN" },
    Language { code: "hi", native: "हिन्दी", rtl: false, tag: "hi-IN" },
    Language { code: "es", native: "Español", rtl: false, tag: "es-ES" },
    Language { code: "ar", native: "العربية", rtl: true, tag: "ar-SA" },
    Language { code: "fr", native: "Français", rtl: false, tag: "fr-FR" },
    Language { code: "bn", native: "বাংলা", rtl: false, tag: "bn-IN" },
    Language { code: "pt", native: "Português", rtl: false, tag: "pt-BR" },
    Language { code: "ru", native: "Русский", rtl: false, tag: "ru-RU" },
    Language { code: "ur", native: "اردو", rtl: true, tag: "ur-PK" },
    Language { code: "id", native: "Bahasa Indonesia", rtl: false, tag: "id-ID" },
    Language { code: "de", native: "Deutsch", rtl: false, tag: "de-DE" },
    Language { code: "ja", native: "日本語", rtl: false, tag: "ja-JP" },
    Language { code: "tr", native: "Türkçe", rtl: false, tag: "tr-TR" },
    Language { code: "ko", native: "한국어", rtl: false, tag: "ko-KR" },
    Language { code: "vi", native: "Tiếng Việt", rtl: false, tag: "vi-VN" },
    Language { code: "it", native: "Italiano", rtl: false, tag: "it-IT" },
    Language { code: "fa", native: "فارسی", rtl: true, tag: "fa-IR" },
    Language { code: "pl", native: "Polski", rtl: false, tag: "pl-PL" },
    Language { code: "uk", native: "Українська", rtl: false, tag: "uk-UA" },
    Language { code: "nl", native: "Nederlands", rtl: false, tag: "nl-NL" },
    Language { code: "th", native: "ไทย", rtl: false, tag: "th-TH" },
    Language { code: "he", native: "עברית", rtl: true, tag: "he-IL" },
    Language { code: "sv", native: "Svenska", rtl: false, tag: "sv-SE" },
    Language { code: "ms", native: "Bahasa Melayu", rtl: false, tag: "ms-MY" },
];

/// The translation files, embedded so the app is one file.
const FILES: [(&str, &str); 24] = [
    ("zh", include_str!("../assets/lang/zh.tsv")),
    ("hi", include_str!("../assets/lang/hi.tsv")),
    ("es", include_str!("../assets/lang/es.tsv")),
    ("ar", include_str!("../assets/lang/ar.tsv")),
    ("fr", include_str!("../assets/lang/fr.tsv")),
    ("bn", include_str!("../assets/lang/bn.tsv")),
    ("pt", include_str!("../assets/lang/pt.tsv")),
    ("ru", include_str!("../assets/lang/ru.tsv")),
    ("ur", include_str!("../assets/lang/ur.tsv")),
    ("id", include_str!("../assets/lang/id.tsv")),
    ("de", include_str!("../assets/lang/de.tsv")),
    ("ja", include_str!("../assets/lang/ja.tsv")),
    ("tr", include_str!("../assets/lang/tr.tsv")),
    ("ko", include_str!("../assets/lang/ko.tsv")),
    ("vi", include_str!("../assets/lang/vi.tsv")),
    ("it", include_str!("../assets/lang/it.tsv")),
    ("fa", include_str!("../assets/lang/fa.tsv")),
    ("pl", include_str!("../assets/lang/pl.tsv")),
    ("uk", include_str!("../assets/lang/uk.tsv")),
    ("nl", include_str!("../assets/lang/nl.tsv")),
    ("th", include_str!("../assets/lang/th.tsv")),
    ("he", include_str!("../assets/lang/he.tsv")),
    ("sv", include_str!("../assets/lang/sv.tsv")),
    ("ms", include_str!("../assets/lang/ms.tsv")),
];

/// Lock-free index into `LANGUAGES` (`0` = English). Each non-English table is parsed at most
/// once and stored in a static `OnceLock`, so `tr_s`, `tr`, `code`, and `rtl` take zero locks.
static LANG_IDX: AtomicUsize = AtomicUsize::new(0);
static TABLES: [OnceLock<HashMap<String, String>>; 25] = [const { OnceLock::new() }; 25];

fn table_for(idx: usize) -> Option<&'static HashMap<String, String>> {
    if idx == 0 || idx >= LANGUAGES.len() {
        return None;
    }
    let code = LANGUAGES[idx].code;
    Some(TABLES[idx].get_or_init(|| FILES.iter().find(|(c, _)| *c == code).map(|(_, t)| parse(t)).unwrap_or_default()))
}

/// Turn the file's `\n`, `\t` and `\\` back into the characters they stand for.
fn unescape(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

/// Platform primary command-modifier glyph (`⌘` on macOS, `Ctrl+` on Windows & Linux).
#[cfg(target_os = "macos")]
pub const MOD: &str = "⌘";
#[cfg(not(target_os = "macos"))]
pub const MOD: &str = "Ctrl+";

/// Adapt translated or static shortcut hints to the running OS (`⌘` → `Ctrl+`, `⇧⌘` → `Ctrl+Shift+`
/// on Windows and Linux; unchanged on macOS).
pub fn shortcuts(s: &str) -> String {
    #[cfg(target_os = "macos")]
    {
        s.to_string()
    }
    #[cfg(not(target_os = "macos"))]
    {
        s.replace("⇧⌘", "Ctrl+Shift+").replace('⌘', "Ctrl+")
    }
}

fn parse(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter(|l| !l.starts_with("# ") && (!l.starts_with('#') || l.contains('\t')))
        .filter_map(|l| {
            let (k, v) = l.split_once('\t')?;
            // Preserve intentional leading/trailing spaces (e.g. " · {} new") while ignoring empty values.
            let v = v.trim_end_matches('\r');
            (!v.trim().is_empty()).then(|| (unescape(k), unescape(v)))
        })
        .collect()
}

/// Choose the interface language by code ("en", "ar"…); unknown codes mean English. Setting
/// `MODELDIVE_LANG` overrides the choice (for screenshots and tests).
pub fn set(code: &str) {
    let forced = std::env::var("MODELDIVE_LANG").ok();
    let code = forced.as_deref().unwrap_or(code);
    let idx = LANGUAGES.iter().position(|l| l.code == code).unwrap_or(0);
    let _ = table_for(idx);
    LANG_IDX.store(idx, Ordering::Release);
}

fn match_locale_tag(tag: &str) -> Option<&'static str> {
    let tag = tag.trim();
    if tag.is_empty() || tag.eq_ignore_ascii_case("C") || tag.eq_ignore_ascii_case("POSIX") {
        return None;
    }
    let code: String = tag.chars().take_while(|c| c.is_ascii_alphabetic()).collect::<String>().to_ascii_lowercase();
    LANGUAGES.iter().find(|l| l.code == code).map(|l| l.code)
}

#[cfg(target_os = "macos")]
fn macos_preferred_language() -> Option<&'static str> {
    use std::ffi::c_void;
    const UTF8: u32 = 0x0800_0100;
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFLocaleCopyPreferredLanguages() -> *const c_void;
        fn CFArrayGetCount(arr: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(arr: *const c_void, idx: isize) -> *const c_void;
        fn CFStringGetCString(s: *const c_void, buf: *mut u8, size: isize, encoding: u32) -> u8;
        fn CFRelease(cf: *const c_void);
    }
    unsafe {
        let arr = CFLocaleCopyPreferredLanguages();
        if arr.is_null() {
            return None;
        }
        let n = CFArrayGetCount(arr);
        let mut found = None;
        let mut buf = [0u8; 128];
        for i in 0..n {
            let item = CFArrayGetValueAtIndex(arr, i);
            if !item.is_null() && CFStringGetCString(item, buf.as_mut_ptr(), buf.len() as isize, UTF8) != 0 {
                let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                if let Ok(tag) = std::str::from_utf8(&buf[..len]) {
                    if let Some(code) = match_locale_tag(tag) {
                        found = Some(code);
                        break;
                    }
                }
            }
        }
        CFRelease(arr);
        found
    }
}

#[cfg(target_os = "windows")]
fn windows_preferred_language() -> Option<&'static str> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetUserDefaultLocaleName(lp_locale_name: *mut u16, cch_locale_name: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    let n = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    if n <= 1 {
        return None;
    }
    let len = (n as usize).saturating_sub(1).min(buf.len());
    let tag = String::from_utf16_lossy(&buf[..len]);
    match_locale_tag(&tag)
}

/// The system's language, as a code we know, for the first launch.
pub fn system() -> &'static str {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var) {
            if let Some(code) = match_locale_tag(&val) {
                return code;
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(code) = macos_preferred_language() {
        return code;
    }
    #[cfg(target_os = "windows")]
    if let Some(code) = windows_preferred_language() {
        return code;
    }
    "en"
}

#[inline]
pub fn code() -> &'static str {
    LANGUAGES[LANG_IDX.load(Ordering::Acquire).min(LANGUAGES.len() - 1)].code
}

#[inline]
pub fn rtl() -> bool {
    LANGUAGES[LANG_IDX.load(Ordering::Acquire).min(LANGUAGES.len() - 1)].rtl
}

pub fn language() -> &'static Language {
    &LANGUAGES[LANG_IDX.load(Ordering::Acquire).min(LANGUAGES.len() - 1)]
}

/// Zero-allocation, lock-free static lookup in the active language (all 25 languages).
#[inline]
pub fn tr_s(english: &'static str) -> &'static str {
    let idx = LANG_IDX.load(Ordering::Acquire);
    if idx == 0 {
        return english;
    }
    table_for(idx).and_then(|t| t.get(english).map(String::as_str)).unwrap_or(english)
}

/// The text in the current language (English when there is no translation).
#[inline]
pub fn tr(english: &'static str) -> String {
    tr_s(english).to_string()
}

/// Marks text for translation and returns it unchanged: for names and tables that stay
/// `&'static str` and go through `tr`, `tr_s`, or `tr_dyn` where they are drawn.
pub const fn mark(english: &'static str) -> &'static str {
    english
}

/// Zero-allocation dynamic lookup in the active language.
#[inline]
pub fn tr_dyn_cow<'a>(english: &'a str) -> Cow<'a, str> {
    let idx = LANG_IDX.load(Ordering::Acquire);
    if idx == 0 {
        return Cow::Borrowed(english);
    }
    match table_for(idx).and_then(|t| t.get(english)) {
        Some(s) => Cow::Borrowed(s.as_str()),
        None => Cow::Borrowed(english),
    }
}

/// `tr` for text that is not a literal (looked up by value).
#[inline]
pub fn tr_dyn(english: &str) -> String {
    tr_dyn_cow(english).into_owned()
}

/// `tr` with `{}` placeholders filled in order. A translation whose grammar needs another
/// order names the values instead: `{1}` is the first, `{2}` the second, and so on.
pub fn trf(english: &'static str, args: &[&dyn std::fmt::Display]) -> String {
    let text = tr_s(english);
    // In a right-to-left sentence each value is isolated, so "109.9 MB" or a file name keeps
    // its own order instead of being rearranged around the words next to it.
    let isolate = rtl();
    let localize_digits = native_zero(code()).is_some();
    let mut out = String::with_capacity(text.len() + 16);
    let mut next = 0;
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            rest = &rest[open..];
            break;
        };
        let inside = &after[..close];
        let index = if inside.is_empty() {
            next += 1;
            Some(next - 1)
        } else {
            inside.parse::<usize>().ok().and_then(|n| n.checked_sub(1))
        };
        match index.and_then(|i| args.get(i)) {
            Some(value) => {
                if isolate {
                    out.push('\u{2068}');
                }
                if localize_digits {
                    out.push_str(&number_digits(&value.to_string()));
                } else {
                    let _ = write!(out, "{value}");
                }
                if isolate {
                    out.push('\u{2069}');
                }
            }
            None => out.push_str(&rest[open..open + close + 2]),
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

static WESTERN_DIGITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Show Western digits (0–9) even where the language's locale writes its own.
pub fn set_western_digits(on: bool) {
    WESTERN_DIGITS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The first of the ten digits this language's locale writes by default (CLDR): Arabic-Indic
/// for Arabic, Extended Arabic-Indic for Persian, Bengali for Bangla. Urdu, Hindi and Thai
/// locales default to Western digits. None means 0–9.
fn native_zero(code: &str) -> Option<u32> {
    if WESTERN_DIGITS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    match code {
        "ar" => Some(0x0660),
        "fa" => Some(0x06F0),
        "bn" => Some(0x09E6),
        _ => None,
    }
}

/// A number written for display in the interface's digits: 0–9 become the locale's digits, and
/// in Arabic and Persian the decimal point and thousands comma become ٫ and ٬. Call it only on
/// numbers shown as quantities, never on code, ids or hex.
pub fn digits(s: &str) -> String {
    digits_for(s, code())
}

pub fn digits_for(s: &str, code: &str) -> String {
    let Some(zero) = native_zero(code) else { return s.to_string() };
    let arabic = matches!(code, "ar" | "fa");
    let chars: Vec<char> = s.chars().collect();
    let digit_at = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    chars
        .iter()
        .enumerate()
        .map(|(i, &c)| match c {
            '0'..='9' => char::from_u32(zero + c as u32 - '0' as u32).unwrap_or(c),
            '.' if arabic && i > 0 && digit_at(i - 1) && digit_at(i + 1) => '٫',
            ',' if arabic && i > 0 && digit_at(i - 1) && digit_at(i + 1) => '٬',
            _ => c,
        })
        .collect()
}

/// `digits` for a value put into a sentence, when the value is a plain number (12, 3.5, 1,024,
/// 40%, −2): names, ids and code pass unchanged.
pub fn number_digits(s: &str) -> String {
    let body = s.trim_start_matches(['-', '−', '+']).trim_end_matches('%');
    let plain = body.chars().next().is_some_and(|c| c.is_ascii_digit()) && body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '\u{202F}'));
    if plain {
        digits(s)
    } else {
        s.to_string()
    }
}

/// Which strings a language's file is missing, for the translation check.
pub fn missing(code: &str, keys: &[String]) -> Vec<String> {
    let table = FILES.iter().find(|(c, _)| *c == code).map(|(_, t)| parse(t)).unwrap_or_default();
    keys.iter().filter(|k| !table.contains_key(*k)).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Rust string literal's body with its escapes resolved.
    fn literal(body: &str) -> String {
        let mut out = String::new();
        let mut chars = body.chars().peekable();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('u') => {
                    let hex: String = chars.by_ref().skip(1).take_while(|c| *c != '}').collect();
                    out.extend(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32));
                }
                // A backslash at the end of a line joins it to the next, dropping the indent.
                Some('\n') => {
                    while chars.peek().is_some_and(|c| c.is_whitespace()) {
                        chars.next();
                    }
                }
                Some(other) => out.push(other),
                None => {}
            }
        }
        out
    }

    /// Every string the code hands to `tr`, `trf`, `tr_dyn` or `mark` as a literal.
    fn keys() -> Vec<String> {
        fn walk(dir: &std::path::Path, out: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).expect("the source folder").flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") && path.file_name().is_some_and(|n| n != "lang.rs") {
                    let src = std::fs::read_to_string(&path).unwrap_or_default();
                    for call in ["tr(", "tr_s(", "trf(", "tr_dyn(", "tr_dyn_cow(", "mark(", "Column::new("] {
                        let mut rest = src.as_str();
                        while let Some(at) = rest.find(call) {
                            let before = rest[..at].chars().next_back();
                            let after = rest[at + call.len()..].trim_start();
                            rest = &rest[at + call.len()..];
                            if before.is_some_and(|c| c.is_alphanumeric() || c == '_') || !after.starts_with('"') {
                                continue;
                            }
                            let body = &after[1..];
                            let mut end = 0;
                            let bytes = body.as_bytes();
                            while end < bytes.len() && bytes[end] != b'"' {
                                end += if bytes[end] == b'\\' { 2 } else { 1 };
                            }
                            let s = literal(&body[..end]);
                            if s.chars().any(char::is_alphabetic) {
                                out.push(s);
                            }
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut out);
        out.sort();
        out.dedup();
        out
    }

    /// Report (run by hand, alone): for every Tutorial sentence, the glossary terms underlined in
    /// English that are not found in each translation, i.e. where the narration names a term
    /// differently from the glossary. `cargo test -p modeldive-studio term_coverage -- --ignored
    /// --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn term_coverage() {
        let src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/views/tutorial.rs")).unwrap_or_default();
        let keys: Vec<String> = keys().into_iter().filter(|k| k.len() > 30 && src.contains(&k.replace('\n', "\\n").replace('"', "\\\""))).collect();
        set("en");
        let english: Vec<Vec<&str>> = keys.iter().map(|k| crate::glossary::find_terms(k).into_iter().map(|t| t.1).collect()).collect();
        for (code, _) in FILES {
            set(code);
            let mut lost: Vec<String> = Vec::new();
            for (k, terms) in keys.iter().zip(&english) {
                let text = tr_dyn(k);
                let found: Vec<&str> = crate::glossary::find_terms(&text).into_iter().map(|t| t.1).collect();
                for t in terms {
                    if !found.contains(t) {
                        lost.push(format!("{t} in {:?}", text.chars().take(70).collect::<String>()));
                    }
                }
            }
            println!("{code}: {} of {} underlined terms not found", lost.len(), english.iter().map(Vec::len).sum::<usize>());
            for l in lost.iter().take(400) {
                println!("  {code} {l}");
            }
        }
        set("en");
    }

    /// The strings a language still lacks, one per line (for translating new ones):
    /// `MODELDIVE_LANG_CODE=ar cargo test -p modeldive-studio missing_strings -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn missing_strings() {
        let code = std::env::var("MODELDIVE_LANG_CODE").unwrap_or_else(|_| "ar".into());
        for g in missing(&code, &keys()) {
            println!("MISSING|{}", g.replace('\n', "\\n"));
        }
    }

    #[test]
    fn every_language_has_every_string() {
        let keys = keys();
        assert!(keys.len() > 100, "the scan found only {} strings", keys.len());
        for (code, _) in FILES {
            let gaps = missing(code, &keys);
            assert!(gaps.is_empty(), "{code} is missing {} strings, e.g. {:?}", gaps.len(), &gaps[..gaps.len().min(5)]);
        }
    }

    /// How many values a string takes: `{}` and `{1}`-style slots alike.
    fn slots(s: &str) -> usize {
        s.matches("{}").count() + (1..=9).map(|n| s.matches(&format!("{{{n}}}")).count()).sum::<usize>()
    }

    #[test]
    fn values_fill_in_order_or_by_number() {
        assert_eq!(trf("{} of {}", &[&1, &2]), "1 of 2");
        assert_eq!(trf("{2} then {1}", &[&"a", &"b"]), "b then a");
    }

    #[test]
    fn placeholders_survive_translation() {
        for (code, text) in FILES {
            for (k, v) in parse(text) {
                assert_eq!(slots(&k), slots(&v), "{code}: placeholders differ in {k:?}");
            }
        }
    }

    #[test]
    fn no_duplicate_keys_in_tsv() {
        for (code, text) in FILES {
            let mut seen = std::collections::HashSet::new();
            for line in text.lines() {
                if let Some((k, _)) = line.split_once('\t') {
                    assert!(seen.insert(k), "{code}.tsv has duplicate key {k:?}");
                }
            }
        }
    }

    #[test]
    fn leading_space_survives_parse() {
        let map = parse(" · ETA {}\t · متبقي {}\n");
        assert_eq!(map.get(" · ETA {}").map(String::as_str), Some(" · متبقي {}"));
    }

    #[test]
    fn escapes_round_trip() {
        assert_eq!(unescape("a\\nb\\\\c"), "a\nb\\c");
    }
}
