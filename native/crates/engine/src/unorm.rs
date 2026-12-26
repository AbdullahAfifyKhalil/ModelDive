//! Unicode normalisation (NFD, NFC, NFKD, NFKC) and the character classes tokenisers ask about,
//! from the generated tables in `ucd`.

use crate::ucd;

fn within(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table.binary_search_by(|&(lo, hi)| if hi < cp { std::cmp::Ordering::Less } else if lo > cp { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }).is_ok()
}

/// Unicode punctuation (P*).
pub fn is_punctuation(c: char) -> bool {
    within(ucd::PUNCT, c)
}

/// Non-spacing marks (Mn): what BERT's accent stripping drops.
pub fn is_nonspacing_mark(c: char) -> bool {
    within(ucd::MARK_NONSPACING, c)
}

/// Any mark (M*).
pub fn is_mark(c: char) -> bool {
    crate::unicode::Category::Mark.contains(c)
}

/// Other (C*: controls, formats, surrogates, private use, unassigned).
pub fn is_other(c: char) -> bool {
    within(ucd::OTHER, c)
}

/// Space separators (Zs).
pub fn is_space_separator(c: char) -> bool {
    within(ucd::SPACE_SEP, c)
}

/// Symbols (S*).
pub fn is_symbol(c: char) -> bool {
    within(ucd::SYMBOL, c)
}

pub fn combining_class(c: char) -> u8 {
    let cp = c as u32;
    match ucd::CCC.binary_search_by(|&(lo, hi, _)| if hi < cp { std::cmp::Ordering::Less } else if lo > cp { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }) {
        Ok(i) => ucd::CCC[i].2,
        Err(_) => 0,
    }
}

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

fn push_decomposed(c: char, compat: bool, out: &mut Vec<char>) {
    let cp = c as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s = cp - S_BASE;
        out.extend([L_BASE + s / N_COUNT, V_BASE + (s % N_COUNT) / T_COUNT].into_iter().filter_map(char::from_u32));
        if !s.is_multiple_of(T_COUNT) {
            out.extend(char::from_u32(T_BASE + s % T_COUNT));
        }
        return;
    }
    let start = ucd::DECOMP.partition_point(|&(k, _)| k < cp);
    // A code point has at most two entries: canonical (flag 0), then compatibility (flag 1).
    let mut pick = None;
    for &(k, v) in &ucd::DECOMP[start..] {
        if k != cp {
            break;
        }
        let is_compat = v & 1 == 1;
        if !is_compat || compat {
            pick = Some(v);
        }
        if is_compat == compat {
            break;
        }
    }
    match pick {
        Some(v) => {
            let (off, n) = ((v >> 6) as usize, ((v >> 1) & 31) as usize);
            out.extend(ucd::DECOMP_DATA.get(off..off + n).unwrap_or(&[]).iter().filter_map(|&x| char::from_u32(x)));
        }
        None => out.push(c),
    }
}

/// Full decomposition with canonical ordering of combining marks.
pub fn decompose(text: &str, compat: bool) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        push_decomposed(c, compat, &mut out);
    }
    // Canonical ordering: stable sort of each run of non-starters by combining class.
    let mut i = 0;
    while i < out.len() {
        if combining_class(out[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < out.len() && combining_class(out[i]) != 0 {
            i += 1;
        }
        out[start..i].sort_by_key(|&c| combining_class(c));
    }
    out
}

fn compose_pair(a: char, b: char) -> Option<char> {
    let (a, b) = (a as u32, b as u32);
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return char::from_u32(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a) && (a - S_BASE).is_multiple_of(T_COUNT) && (T_BASE + 1..T_BASE + T_COUNT).contains(&b) {
        return char::from_u32(a + (b - T_BASE));
    }
    ucd::COMPOSE.binary_search_by(|&(x, y, _)| (x, y).cmp(&(a, b))).ok().and_then(|i| char::from_u32(ucd::COMPOSE[i].2))
}

/// Canonical composition of decomposed text.
pub fn compose(chars: &[char]) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_class: i32 = -1;
    for &c in chars {
        let class = combining_class(c) as i32;
        if let Some(s) = starter {
            // Blocked when a character in between has the same or higher class (or is a starter).
            let blocked = last_class != -1 && (last_class >= class || last_class == 0);
            if !blocked {
                if let Some(composed) = compose_pair(out[s], c) {
                    out[s] = composed;
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(out.len());
            last_class = -1;
        } else {
            last_class = class;
        }
        out.push(c);
    }
    out
}

fn hangul_kind(c: char) -> u8 {
    match c as u32 {
        0x1100..=0x115F | 0xA960..=0xA97C => 1,
        0x1160..=0x11A7 | 0xD7B0..=0xD7C6 => 2,
        0x11A8..=0x11FF | 0xD7CB..=0xD7FB => 3,
        cp @ S_BASE..=0xD7A3 => {
            if (cp - S_BASE).is_multiple_of(T_COUNT) {
                4
            } else {
                5
            }
        }
        _ => 0,
    }
}

fn extends(c: char) -> bool {
    is_mark(c) || matches!(c as u32, 0x200C | 0x200D | 0xFE00..=0xFE0F | 0x1F3FB..=0x1F3FF | 0xE0020..=0xE007F)
}

/// Characters a zero-width joiner ties together (Unicode's Extended_Pictographic).
fn is_pictographic(c: char) -> bool {
    matches!(c as u32,
        0xA9 | 0xAE | 0x203C | 0x2049 | 0x2122 | 0x2139 | 0x2194..=0x2199 | 0x21A9..=0x21AA | 0x231A..=0x231B | 0x2328 | 0x2388 | 0x23CF | 0x23E9..=0x23F3 | 0x23F8..=0x23FA
        | 0x24C2 | 0x25AA..=0x25AB | 0x25B6 | 0x25C0 | 0x25FB..=0x25FE | 0x2600..=0x2605 | 0x2607..=0x2612 | 0x2614..=0x2685 | 0x2690..=0x2705 | 0x2708..=0x2712 | 0x2714 | 0x2716
        | 0x271D | 0x2721 | 0x2728 | 0x2733..=0x2734 | 0x2744 | 0x2747 | 0x274C | 0x274E | 0x2753..=0x2755 | 0x2757 | 0x2763..=0x2767 | 0x2795..=0x2797 | 0x27A1 | 0x27B0 | 0x27BF
        | 0x2934..=0x2935 | 0x2B05..=0x2B07 | 0x2B1B..=0x2B1C | 0x2B50 | 0x2B55 | 0x3030 | 0x303D | 0x3297 | 0x3299 | 0x1F000..=0x1F0FF | 0x1F10D..=0x1F10F | 0x1F12F
        | 0x1F16C..=0x1F171 | 0x1F17E..=0x1F17F | 0x1F18E | 0x1F191..=0x1F19A | 0x1F1AD..=0x1F1E5 | 0x1F201..=0x1F20F | 0x1F21A | 0x1F22F | 0x1F232..=0x1F23A | 0x1F23C..=0x1F23F
        | 0x1F249..=0x1F3FA | 0x1F400..=0x1F53D | 0x1F546..=0x1F64F | 0x1F680..=0x1F6FF | 0x1F774..=0x1F77F | 0x1F7D5..=0x1F7FF | 0x1F80C..=0x1F80F | 0x1F848..=0x1F84F
        | 0x1F85A..=0x1F85F | 0x1F888..=0x1F88F | 0x1F8AE..=0x1F8FF | 0x1F90C..=0x1F93A | 0x1F93C..=0x1F945 | 0x1F947..=0x1FAFF | 0x1FC00..=0x1FFFD)
}

/// Extended grapheme clusters, approximately (UAX #29 without the rare Prepend rules): marks,
/// joiners, variation selectors and emoji modifiers attach; ZWJ joins two pictographs only; Hangul
/// jamo runs, regional-indicator pairs and CR LF stay together.
pub fn graphemes(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<char> = None;
    let mut regional = 0;
    // The cluster so far is a pictograph and what attaches to it.
    let mut picture = false;
    for (i, c) in text.char_indices() {
        let join = match prev {
            None => false,
            Some(p) => {
                let (hp, hc) = (hangul_kind(p), hangul_kind(c));
                (p == '\r' && c == '\n')
                    || (extends(c) && p != '\r' && p != '\n')
                    || (p == '\u{200D}' && picture && is_pictographic(c))
                    || (hp == 1 && matches!(hc, 1 | 2 | 4 | 5))
                    || (matches!(hp, 2 | 4) && matches!(hc, 2 | 3))
                    || (matches!(hp, 3 | 5) && hc == 3)
                    || ((0x1F1E6..=0x1F1FF).contains(&(c as u32)) && regional % 2 == 1)
            }
        };
        if !join && i > start {
            out.push(&text[start..i]);
            start = i;
        }
        regional = if (0x1F1E6..=0x1F1FF).contains(&(c as u32)) { regional + 1 } else { 0 };
        picture = is_pictographic(c) || (picture && join && extends(c));
        prev = Some(c);
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Nfd,
    Nfc,
    Nfkd,
    Nfkc,
}

pub fn normalize(text: &str, form: Form) -> String {
    let compat = matches!(form, Form::Nfkd | Form::Nfkc);
    let d = decompose(text, compat);
    match form {
        Form::Nfd | Form::Nfkd => d.into_iter().collect(),
        _ => compose(&d).into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A joiner ties pictographs only: letters after one are clusters of their own.
    #[test]
    fn joiners_tie_pictographs_only() {
        assert_eq!(graphemes("\u{200d}B"), ["\u{200d}", "B"]);
        assert_eq!(graphemes("a\u{200d}b"), ["a\u{200d}", "b"]);
        assert_eq!(graphemes("👩\u{200d}👧x"), ["👩\u{200d}👧", "x"]);
        assert_eq!(graphemes("👍🏽\u{200d}B"), ["👍🏽\u{200d}", "B"]);
    }

    #[test]
    fn forms() {
        assert_eq!(normalize("é", Form::Nfd), "e\u{301}");
        assert_eq!(normalize("e\u{301}", Form::Nfc), "é");
        assert_eq!(normalize("ﬁ", Form::Nfkc), "fi");
        assert_eq!(normalize("한", Form::Nfd).chars().count(), 3);
        assert_eq!(normalize(&normalize("한국어", Form::Nfd), Form::Nfc), "한국어");
        assert_eq!(normalize("Å", Form::Nfc), "Å");
        assert_eq!(normalize("ｶﾞ", Form::Nfkc), "ガ");
        assert!(is_punctuation('،') && is_punctuation('。') && !is_punctuation('a'));
        assert!(is_other('\u{200D}') && is_space_separator('\u{3000}'));
    }
}
