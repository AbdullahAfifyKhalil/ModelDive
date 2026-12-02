//! Text: normalisation, PII detection / redaction (own scanners, no regex engine), token
//! statistics and n-grams, chunking.

use std::collections::HashMap;

use crate::{obj, Json};

// ---------------------------------------------------------------------------------------------
// Normalisation

pub const NORMALISE: &[&str] = &["nfkc", "strip_html", "strip_control", "trim", "collapse_spaces", "lower", "upper", "strip_accents", "strip_punct"];

/// Apply normalisation operations in the order given.
pub fn normalise(s: &str, ops: &[String]) -> String {
    let mut t = s.to_string();
    for op in ops {
        t = match op.as_str() {
            "nfkc" => nfkc_basic(&t),
            "strip_html" => strip_html(&t),
            "strip_control" => t.chars().filter(|c| !c.is_control() || *c == '\n' || *c == '\t').collect(),
            "trim" => t.trim().to_string(),
            "collapse_spaces" => t.split_whitespace().collect::<Vec<_>>().join(" "),
            "lower" => t.to_lowercase(),
            "upper" => t.to_uppercase(),
            "strip_accents" => t.chars().map(strip_accent).collect(),
            "strip_punct" => t.chars().filter(|c| !is_punct(*c)).collect(),
            _ => t,
        };
    }
    t
}

/// ASCII punctuation as Python's `string.punctuation`.
fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
}

/// The compatibility mappings that matter most in practice: full-width ASCII, ideographic and
/// no-break spaces, common Latin ligatures, superscript digits, the ellipsis. (Not the whole
/// Unicode NFKC table.)
pub fn nfkc_basic(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let u = c as u32;
        match u {
            0xFF01..=0xFF5E => out.push(char::from_u32(u - 0xFEE0).unwrap_or(c)),
            0x3000 | 0x00A0 | 0x2000..=0x200A | 0x202F | 0x205F => out.push(' '),
            0xFB00 => out.push_str("ff"),
            0xFB01 => out.push_str("fi"),
            0xFB02 => out.push_str("fl"),
            0xFB03 => out.push_str("ffi"),
            0xFB04 => out.push_str("ffl"),
            0x2026 => out.push_str("..."),
            0x00B2 => out.push('2'),
            0x00B3 => out.push('3'),
            0x00B9 => out.push('1'),
            0x2070 => out.push('0'),
            0x2074..=0x2079 => out.push(char::from_u32(u - 0x2074 + '4' as u32).unwrap_or(c)),
            0x2122 => out.push_str("TM"),
            0x00BD => out.push_str("1⁄2"),
            _ => out.push(c),
        }
    }
    out
}

/// Remove tags, comments, script/style bodies; decode the common entities.
pub fn strip_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let lower = s.to_ascii_lowercase();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let rest = &lower[i..];
            let skip_to = |end: &str| rest.find(end).map(|e| i + e + end.len());
            let next = if rest.starts_with("<!--") {
                skip_to("-->")
            } else if rest.starts_with("<script") {
                skip_to("</script>")
            } else if rest.starts_with("<style") {
                skip_to("</style>")
            } else if rest.len() > 1 && (rest.as_bytes()[1].is_ascii_alphabetic() || rest.as_bytes()[1] == b'/' || rest.as_bytes()[1] == b'!') {
                rest.find('>').map(|e| i + e + 1)
            } else {
                None
            };
            if let Some(n) = next {
                // Block tags become a space so words do not run together.
                out.push(' ');
                i = n;
                continue;
            }
        }
        if b[i] == b'&' {
            if let Some(e) = s[i..].find(';').filter(|&e| e <= 10) {
                let ent = &s[i + 1..i + e];
                let rep = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" | "#39" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32),
                    _ if ent.starts_with('#') => ent[1..].parse().ok().and_then(char::from_u32),
                    _ => None,
                };
                if let Some(c) = rep {
                    out.push(c);
                    i += e + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Latin letters with diacritics to their base letter (Latin-1 Supplement and Extended-A).
pub fn strip_accent(c: char) -> char {
    const FROM: &str = "ÀÁÂÃÄÅàáâãäåÇçÈÉÊËèéêëÌÍÎÏìíîïÑñÒÓÔÕÖØòóôõöøÙÚÛÜùúûüÝýÿĀāĂăĄąĆćĈĉĊċČčĎďĒēĔĕĖėĘęĚěĜĝĞğĠġĢģĤĥĨĩĪīĬĭĮįİĴĵĶķĹĺĻļĽľŃńŅņŇňŌōŎŏŐőŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŨũŪūŬŭŮůŰűŲųŴŵŶŷŸŹźŻżŽž";
    const TO: &str = "AAAAAAaaaaaaCcEEEEeeeeIIIIiiiiNnOOOOOOooooooUUUUuuuuYyyAaAaAaCcCcCcCcDdEeEeEeEeEeGgGgGgGgHhIiIiIiIiIJjKkLlLlLlNnNnNnOoOoOoRrRrRrSsSsSsSsTtTtUuUuUuUuUuUuWwYyYZzZzZz";
    if (c as u32) < 0xC0 {
        return c;
    }
    FROM.chars().position(|f| f == c).and_then(|i| TO.chars().nth(i)).unwrap_or(c)
}

// ---------------------------------------------------------------------------------------------
// PII

pub const PII_KINDS: &[&str] = &["email", "phone", "card", "iban", "ip", "url", "ssn"];

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub kind: &'static str,
    pub start: usize,
    pub end: usize,
}

fn luhn(d: &[u8]) -> bool {
    let mut sum = 0u32;
    for (i, &x) in d.iter().rev().enumerate() {
        let mut v = (x - b'0') as u32;
        if i % 2 == 1 {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
    }
    sum.is_multiple_of(10)
}

fn iban_ok(s: &str) -> bool {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if s.len() < 15 || s.len() > 34 {
        return false;
    }
    let r = format!("{}{}", &s[4..], &s[..4]);
    let mut m = 0u32;
    for c in r.chars() {
        let v = if c.is_ascii_digit() { c as u32 - '0' as u32 } else if c.is_ascii_alphabetic() { c.to_ascii_uppercase() as u32 - 'A' as u32 + 10 } else { return false };
        m = if v >= 10 { (m * 100 + v) % 97 } else { (m * 10 + v) % 97 };
    }
    m == 1
}

/// Find PII spans (byte offsets) of the given kinds; overlapping finds keep the first.
pub fn find_pii(s: &str, kinds: &[String]) -> Vec<Span> {
    let want = |k: &str| kinds.is_empty() || kinds.iter().any(|x| x == k);
    let b = s.as_bytes();
    let n = b.len();
    let mut out: Vec<Span> = Vec::new();
    let word = |c: u8| c.is_ascii_alphanumeric();
    // URLs first (they may contain @ and digits).
    if want("url") {
        let mut i = 0;
        while i < n {
            if !s.is_char_boundary(i) {
                i += 1;
                continue;
            }
            let rest = &s[i..];
            if (rest.starts_with("http://") || rest.starts_with("https://") || rest.starts_with("www.")) && (i == 0 || !word(b[i - 1])) {
                let mut j = i;
                while j < n && !b[j].is_ascii_whitespace() && !matches!(b[j], b'"' | b'<' | b'>' | b')') {
                    j += 1;
                }
                while j > i && matches!(b[j - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
                    j -= 1;
                }
                out.push(Span { kind: "url", start: i, end: j });
                i = j;
            } else {
                i += 1;
            }
        }
    }
    if want("email") {
        for (at, _) in s.match_indices('@') {
            let local = |c: u8| c.is_ascii_alphanumeric() || b"._%+-".contains(&c);
            let mut st = at;
            while st > 0 && local(b[st - 1]) {
                st -= 1;
            }
            let mut en = at + 1;
            while en < n && (b[en].is_ascii_alphanumeric() || b[en] == b'.' || b[en] == b'-') {
                en += 1;
            }
            while en > at + 1 && b[en - 1] == b'.' {
                en -= 1;
            }
            let domain = &s[at + 1..en];
            let tld_ok = domain.rsplit('.').next().is_some_and(|t| t.len() >= 2 && t.bytes().all(|c| c.is_ascii_alphabetic()));
            if st < at && domain.contains('.') && tld_ok {
                push(&mut out, Span { kind: "email", start: st, end: en });
            }
        }
    }
    if want("iban") {
        let mut i = 0;
        while i + 15 <= n {
            if !s.is_char_boundary(i) {
                i += 1;
                continue;
            }
            if (i == 0 || !word(b[i - 1])) && b[i].is_ascii_uppercase() && b[i + 1].is_ascii_uppercase() && b[i + 2].is_ascii_digit() && b[i + 3].is_ascii_digit() {
                let mut j = i;
                while j < n && (b[j].is_ascii_alphanumeric() || (b[j] == b' ' && j + 1 < n && b[j + 1].is_ascii_alphanumeric())) && j - i < 42 {
                    j += 1;
                }
                // Try the longest, then shorter, ends.
                let mut found = None;
                let mut e = j;
                while e > i + 14 {
                    if !word(*b.get(e).unwrap_or(&b' ')) && iban_ok(&s[i..e]) {
                        found = Some(e);
                        break;
                    }
                    e -= 1;
                }
                if let Some(e) = found {
                    push(&mut out, Span { kind: "iban", start: i, end: e });
                    i = e;
                    continue;
                }
            }
            i += 1;
        }
    }
    // Digit runs with separators: SSNs, cards, phones, IPs.
    let mut i = 0;
    while i < n {
        let starts = b[i].is_ascii_digit() || (b[i] == b'+' && i + 1 < n && b[i + 1].is_ascii_digit()) || (b[i] == b'(' && i + 1 < n && b[i + 1].is_ascii_digit());
        if !starts || (i > 0 && (word(b[i - 1]) || b[i - 1] == b'.')) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && (b[j].is_ascii_digit() || b" -.()+".contains(&b[j])) {
            if b[j] == b' ' && !(j + 1 < n && (b[j + 1].is_ascii_digit() || b[j + 1] == b'(')) {
                break;
            }
            j += 1;
        }
        while j > i && !b[j - 1].is_ascii_digit() {
            j -= 1;
        }
        if j < n && word(b[j]) {
            i = j + 1;
            continue;
        }
        let run = &s[i..j];
        let digits: Vec<u8> = run.bytes().filter(|c| c.is_ascii_digit()).collect();
        let dots = run.bytes().filter(|&c| c == b'.').count();
        let rb = run.as_bytes();
        let date_like = (rb.len() == 10 && rb[4] == b'-' && rb[7] == b'-') || (rb.len() == 10 && (rb[2] == b'/' || rb[2] == b'-') && rb[2] == rb[5]);
        let kind = if want("ip") && dots == 3 && run.bytes().all(|c| c.is_ascii_digit() || c == b'.') && run.split('.').all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u32>().is_ok_and(|v| v <= 255)) {
            Some("ip")
        } else if want("ssn") && run.len() == 11 && run.as_bytes()[3] == b'-' && run.as_bytes()[6] == b'-' && digits.len() == 9 {
            Some("ssn")
        } else if want("card") && (13..=19).contains(&digits.len()) && dots == 0 && luhn(&digits) {
            Some("card")
        } else if want("phone") && !date_like && (7..=15).contains(&digits.len()) && dots == 0 && (run.contains(['-', ' ', '(', '+']) || digits.len() >= 10) {
            Some("phone")
        } else {
            None
        };
        if let Some(k) = kind {
            push(&mut out, Span { kind: k, start: i, end: j });
        }
        i = j.max(i + 1);
    }
    out.sort_by_key(|s| s.start);
    out
}

fn push(out: &mut Vec<Span>, s: Span) {
    if !out.iter().any(|o| o.start < s.end && s.start < o.end) {
        out.push(s);
    }
}

/// Replace every PII span with `[KIND]`.
pub fn redact(s: &str, kinds: &[String]) -> (String, usize) {
    let spans = find_pii(s, kinds);
    if spans.is_empty() {
        return (s.to_string(), 0);
    }
    let mut out = String::with_capacity(s.len());
    let mut at = 0;
    for sp in &spans {
        out.push_str(&s[at..sp.start]);
        out.push('[');
        out.push_str(&sp.kind.to_ascii_uppercase());
        out.push(']');
        at = sp.end;
    }
    out.push_str(&s[at..]);
    (out, spans.len())
}

// ---------------------------------------------------------------------------------------------
// Token statistics

/// Word tokens (Unicode letters/digits runs), lower-cased.
pub fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

/// Characters, words, vocabulary, type–token ratio, top uni/bi-grams, a length histogram.
pub fn token_stats(texts: &[&str], top: usize) -> Json {
    let mut uni: HashMap<String, usize> = HashMap::new();
    let mut bi: HashMap<String, usize> = HashMap::new();
    let mut lens = Vec::with_capacity(texts.len());
    let mut chars = Vec::with_capacity(texts.len());
    let mut total = 0usize;
    for t in texts {
        let w = words(t);
        total += w.len();
        lens.push(w.len() as f64);
        chars.push(t.chars().count() as f64);
        for x in &w {
            *uni.entry(x.clone()).or_insert(0) += 1;
        }
        for p in w.windows(2) {
            *bi.entry(format!("{} {}", p[0], p[1])).or_insert(0) += 1;
        }
    }
    let sort = |m: HashMap<String, usize>| {
        let mut v: Vec<(String, usize)> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    };
    let vocab = uni.len();
    let u = sort(uni);
    let b = sort(bi);
    let singletons = u.iter().filter(|x| x.1 == 1).count();
    obj! {
        "texts" => texts.len(),
        "tokens" => total,
        "vocabulary" => vocab,
        "type_token_ratio" => if total > 0 { vocab as f64 / total as f64 } else { 0.0 },
        "hapax" => singletons,
        "words" => super::profile::numeric(&lens),
        "characters" => super::profile::numeric(&chars),
        "top_words" => Json::Array(u.iter().take(top).map(|(w, n)| obj! {"value" => w.clone(), "count" => *n}).collect()),
        "top_bigrams" => Json::Array(b.iter().take(top).map(|(w, n)| obj! {"value" => w.clone(), "count" => *n}).collect()),
    }
}

/// Split into chunks of `size` words with `overlap` words shared between neighbours.
pub fn chunk_words(s: &str, size: usize, overlap: usize) -> Vec<String> {
    let w: Vec<&str> = s.split_whitespace().collect();
    if w.is_empty() {
        return vec![String::new()];
    }
    let size = size.max(1);
    let step = size.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut i = 0;
    loop {
        let e = (i + size).min(w.len());
        out.push(w[i..e].join(" "));
        if e == w.len() {
            break;
        }
        i += step;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_pii() {
        let s = "Mail jane.doe@example.com or call +1 (415) 555-2671; card 4111 1111 1111 1111, ip 192.168.0.1, ssn 123-45-6789, see https://x.org/a?b=1. IBAN GB82 WEST 1234 5698 7654 32 ok";
        let kinds: Vec<&str> = find_pii(s, &[]).iter().map(|s| s.kind).collect();
        assert_eq!(kinds, ["email", "phone", "card", "ip", "ssn", "url", "iban"]);
        let (r, n) = redact("write to a@b.co now", &[]);
        assert_eq!((r.as_str(), n), ("write to [EMAIL] now", 1));
        assert!(find_pii("version 1.2.3 and 2024-01-05 and 12345", &[]).is_empty());
    }

    #[test]
    fn normalises() {
        let ops: Vec<String> = ["nfkc", "strip_html", "collapse_spaces", "lower", "strip_accents"].iter().map(|s| s.to_string()).collect();
        assert_eq!(normalise("<p>Ｃafé&nbsp; <b>Crème</b></p>", &ops), "cafe creme");
        assert_eq!(chunk_words("a b c d e", 2, 1), vec!["a b", "b c", "c d", "d e"]);
    }
}
