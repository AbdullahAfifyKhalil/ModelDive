//! Right-to-left text, Arabic/Persian/Urdu contextual shaping, and script helpers for
//! platforms whose text engine draws glyph by glyph (FreeType on Linux, GDI on Windows) and
//! directional run splitting for OpenType shaping (HarfBuzz on Linux).
//!
//! - **Bidirectional order.** Supports strong LTR/RTL runs, Arabic-Indic and Persian digits
//!   (which always run left-to-right inside RTL text), numeric separators, `LRM`/`RLM` marks,
//!   and Unicode bidirectional isolates (`FSI`/`LRI`/`RLI`…`PDI` used by `lang::trf`).
//! - **Arabic, Persian and Urdu presentation forms.** Replaces letters with their isolated,
//!   initial, medial or final Unicode Presentation Forms-A/B codepoints, applies lam-alef
//!   ligatures, honours ZWNJ (`U+200C`) and ZWJ (`U+200D`), and keeps combining marks attached
//!   to their base letter when reversing right-to-left runs.
//! - **Visual runs (`visual_runs`).** Splits a line into visually ordered directional runs in
//!   logical character order per run so HarfBuzz can apply full OpenType GSUB/GPOS shaping across
//!   Arabic, Hebrew, Persian, Urdu, Devanagari, Bengali, Thai, CJK and Cyrillic.

/// A joining class from Unicode's ArabicShaping.txt, reduced to what the forms need.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Joining {
    /// Joins on both sides (beh, seen, ZWJ, …).
    Dual,
    /// Joins only to the letter before it (alef, dal, waw, …).
    Right,
    /// Never joins (hamza, ZWNJ, non-Arabic).
    None,
    /// Marks that sit on a letter and do not interrupt joining.
    Transparent,
}

/// One letter: its joining class and its (isolated, final, initial, medial) forms.
/// Letters that only join to the right have no initial or medial forms; they reuse the
/// isolated and final ones.
struct Letter {
    code: u32,
    joining: Joining,
    forms: [u32; 4],
}

const fn dual(code: u32, isolated: u32) -> Letter {
    Letter { code, joining: Joining::Dual, forms: [isolated, isolated + 1, isolated + 2, isolated + 3] }
}

const fn right(code: u32, isolated: u32) -> Letter {
    Letter { code, joining: Joining::Right, forms: [isolated, isolated + 1, isolated, isolated + 1] }
}

/// U+0621–U+064A (Arabic), plus the Persian and Urdu letters used across ModelDive's languages.
const LETTERS: &[Letter] = &[
    Letter { code: 0x0621, joining: Joining::None, forms: [0xFE80; 4] },
    right(0x0622, 0xFE81),
    right(0x0623, 0xFE83),
    right(0x0624, 0xFE85),
    right(0x0625, 0xFE87),
    dual(0x0626, 0xFE89),
    right(0x0627, 0xFE8D),
    dual(0x0628, 0xFE8F),
    right(0x0629, 0xFE93),
    dual(0x062A, 0xFE95),
    dual(0x062B, 0xFE99),
    dual(0x062C, 0xFE9D),
    dual(0x062D, 0xFEA1),
    dual(0x062E, 0xFEA5),
    right(0x062F, 0xFEA9),
    right(0x0630, 0xFEAB),
    right(0x0631, 0xFEAD),
    right(0x0632, 0xFEAF),
    dual(0x0633, 0xFEB1),
    dual(0x0634, 0xFEB5),
    dual(0x0635, 0xFEB9),
    dual(0x0636, 0xFEBD),
    dual(0x0637, 0xFEC1),
    dual(0x0638, 0xFEC5),
    dual(0x0639, 0xFEC9),
    dual(0x063A, 0xFECD),
    // Tatweel stretches a joint; it joins on both sides and has only itself as a form.
    Letter { code: 0x0640, joining: Joining::Dual, forms: [0x0640; 4] },
    dual(0x0641, 0xFED1),
    dual(0x0642, 0xFED5),
    dual(0x0643, 0xFED9),
    dual(0x0644, 0xFEDD),
    dual(0x0645, 0xFEE1),
    dual(0x0646, 0xFEE5),
    dual(0x0647, 0xFEE9),
    right(0x0648, 0xFEED),
    right(0x0649, 0xFEEF),
    dual(0x064A, 0xFEF1),
    // Persian / Urdu / Kurdish / Sindhi / Pashto (Presentation Forms-A, verified against Unicode).
    right(0x0671, 0xFB50), // Alef Wasla
    Letter { code: 0x0677, joining: Joining::Right, forms: [0xFBDD; 4] }, // U with Hamza Above
    dual(0x0679, 0xFB66),  // Tteh (Urdu)
    dual(0x067A, 0xFB5E),  // Tteheh (Sindhi)
    dual(0x067B, 0xFB52),  // Beeh (Sindhi)
    Letter { code: 0x067C, joining: Joining::Dual, forms: [0x067C; 4] }, // Teh with Ring (Pashto)
    dual(0x067E, 0xFB56),  // Peh (Persian / Urdu / Kurdish)
    dual(0x067F, 0xFB62),  // Teheh (Sindhi)
    dual(0x0680, 0xFB5A),  // Beheh (Sindhi)
    Letter { code: 0x0681, joining: Joining::Dual, forms: [0x0681; 4] }, // Hah with Hamza Above
    dual(0x0683, 0xFB76),  // Nyeh (Sindhi)
    dual(0x0684, 0xFB72),  // Dyeh (Sindhi)
    Letter { code: 0x0685, joining: Joining::Dual, forms: [0x0685; 4] }, // Hah with Three Dots Above
    dual(0x0686, 0xFB7A),  // Tcheh (Persian / Urdu / Kurdish)
    dual(0x0687, 0xFB7E),  // Tcheheh (Sindhi)
    right(0x0688, 0xFB88), // Ddal (Urdu)
    Letter { code: 0x0689, joining: Joining::Right, forms: [0x0689; 4] }, // Dal with Ring
    Letter { code: 0x068A, joining: Joining::Right, forms: [0x068A; 4] }, // Dal with Dot Below (Sindhi)
    right(0x068C, 0xFB84), // Dahal (Sindhi)
    right(0x068D, 0xFB82), // Ddahal (Sindhi)
    right(0x068E, 0xFB86), // Dul
    Letter { code: 0x068F, joining: Joining::Right, forms: [0x068F; 4] }, // Dal with Three Dots (Sindhi)
    right(0x0691, 0xFB8C), // Rreh (Urdu)
    Letter { code: 0x0693, joining: Joining::Right, forms: [0x0693; 4] }, // Reh with Ring
    Letter { code: 0x0695, joining: Joining::Right, forms: [0x0695; 4] }, // Reh with Small V Below (Kurdish)
    Letter { code: 0x0696, joining: Joining::Right, forms: [0x0696; 4] }, // Reh with Dot Below/Above
    right(0x0698, 0xFB8A), // Jeh (Persian / Urdu / Kurdish)
    Letter { code: 0x0699, joining: Joining::Right, forms: [0x0699; 4] }, // Reh with Four Dots (Sindhi)
    Letter { code: 0x069A, joining: Joining::Dual, forms: [0x069A; 4] }, // Seen with Dot Below/Above
    dual(0x06A4, 0xFB6A),  // Veh
    dual(0x06A6, 0xFB6E),  // Peheh (Sindhi)
    dual(0x06A9, 0xFB8E),  // Keheh (Persian / Urdu / Kurdish)
    Letter { code: 0x06AA, joining: Joining::Dual, forms: [0x06AA; 4] }, // Swash Kaf (Sindhi)
    Letter { code: 0x06AB, joining: Joining::Dual, forms: [0x06AB; 4] }, // Kaf with Ring
    dual(0x06AD, 0xFBD3),  // Ng
    dual(0x06AF, 0xFB92),  // Gaf (Persian / Urdu / Kurdish)
    dual(0x06B1, 0xFB9A),  // Ngoeh (Sindhi)
    dual(0x06B3, 0xFB96),  // Gueh (Sindhi)
    Letter { code: 0x06B5, joining: Joining::Dual, forms: [0x06B5; 4] }, // Lam with Small V (Kurdish)
    right(0x06BA, 0xFB9E), // Noon Ghunna (Urdu)
    dual(0x06BB, 0xFBA0),  // Rnoon (Sindhi)
    Letter { code: 0x06BC, joining: Joining::Dual, forms: [0x06BC; 4] }, // Noon with Ring
    dual(0x06BE, 0xFBAA),  // Heh Doachashmee (Urdu)
    right(0x06C0, 0xFBA4), // Heh with Yeh above
    dual(0x06C1, 0xFBA6),  // Heh Goal (Urdu)
    // Heh Goal with Hamza Above / Teh Marbuta Goal (Urdu): right-joining without PF-A codepoints.
    Letter { code: 0x06C2, joining: Joining::Right, forms: [0x06C2; 4] },
    Letter { code: 0x06C3, joining: Joining::Right, forms: [0x06C3; 4] },
    Letter { code: 0x06C4, joining: Joining::Right, forms: [0x06C4; 4] }, // Waw with Ring
    right(0x06C5, 0xFBE0), // Kirghiz Oe
    right(0x06C6, 0xFBD9), // Oe (Kurdish)
    right(0x06C7, 0xFBD7), // U
    right(0x06C8, 0xFBDB), // Yu
    right(0x06C9, 0xFBE2), // Kirghiz Yu
    right(0x06CB, 0xFBDE), // Ve
    dual(0x06CC, 0xFBFC),  // Farsi Yeh (Persian / Urdu / Kurdish)
    Letter { code: 0x06CD, joining: Joining::Right, forms: [0x06CD; 4] }, // Yeh with Tail
    Letter { code: 0x06CE, joining: Joining::Dual, forms: [0x06CE; 4] }, // Yeh with Small V (Kurdish)
    Letter { code: 0x06CF, joining: Joining::Right, forms: [0x06CF; 4] }, // Waw with Dot Above
    dual(0x06D0, 0xFBE4),  // E
    right(0x06D2, 0xFBAE), // Yeh Barree (Urdu)
    right(0x06D3, 0xFBB0), // Yeh Barree with Hamza Above (Urdu)
    Letter { code: 0x06D5, joining: Joining::Right, forms: [0x06D5; 4] }, // Ae (Kurdish / Uyghur)
];

/// Lam followed by one of these alefs becomes a ligature: (alef, isolated form, final form).
const LAM_ALEF: &[(u32, u32, u32)] = &[(0x0622, 0xFEF5, 0xFEF6), (0x0623, 0xFEF7, 0xFEF8), (0x0625, 0xFEF9, 0xFEFA), (0x0627, 0xFEFB, 0xFEFC)];

fn letter(c: char) -> Option<&'static Letter> {
    LETTERS.iter().find(|l| l.code == c as u32)
}

fn joining(c: char) -> Joining {
    let u = c as u32;
    if u == 0x200D {
        return Joining::Dual;
    }
    if u == 0x200C {
        return Joining::None;
    }
    if (0x0610..=0x061A).contains(&u) || (0x064B..=0x065F).contains(&u) || u == 0x0670 || (0x06D6..=0x06ED).contains(&u) {
        return Joining::Transparent;
    }
    letter(c).map(|l| l.joining).unwrap_or(Joining::None)
}

/// Arabic-Indic (`٠`–`٩`) and Extended Arabic-Indic (`۰`–`۹`) digits; like ASCII digits, they
/// always run left-to-right inside right-to-left text.
pub fn is_arabic_digit(c: char) -> bool {
    matches!(c as u32, 0x0660..=0x0669 | 0x06F0..=0x06F9)
}

/// Combining marks across the scripts ModelDive renders: these attach to their preceding base
/// glyph and stay after it when a right-to-left run is reversed to visual order.
pub fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Invisible bidi directional control marks (stripped once ordering is resolved).
pub fn is_bidi_control(c: char) -> bool {
    matches!(c as u32, 0x200E..=0x200F | 0x202A..=0x202E | 0x2066..=0x2069 | 0xFEFF)
}

/// Invisible formatting characters that must never render as visible glyphs in glyph-by-glyph
/// fallback rendering (bidi controls plus ZWNJ/ZWJ once contextual forms are chosen).
pub fn is_invisible_format(c: char) -> bool {
    is_bidi_control(c) || matches!(c as u32, 0x200C | 0x200D)
}

/// Replace Arabic/Persian/Urdu letters by their contextual forms (logical order in, logical
/// order out). ZWNJ (`U+200C`) breaks joining and ZWJ (`U+200D`) forces joining; both are
/// removed from the shaped output because their effect is already reflected in the chosen forms.
pub fn arabic_forms(chars: &[char]) -> Vec<char> {
    let tagged: Vec<(usize, char)> = chars.iter().copied().enumerate().collect();
    arabic_forms_tagged(&tagged).into_iter().map(|(_, c)| c).collect()
}

/// `arabic_forms` keeping a tag (the source byte index) on each character; a lam-alef ligature
/// takes the lam's tag.
pub fn arabic_forms_tagged(tagged: &[(usize, char)]) -> Vec<(usize, char)> {
    let chars: Vec<char> = tagged.iter().map(|&(_, c)| c).collect();
    let chars = &chars[..];
    let mut out = Vec::with_capacity(chars.len());
    // The nearest non-transparent character on each side, looking past combining marks.
    let before = |i: usize| chars[..i].iter().rev().map(|&c| joining(c)).find(|&j| j != Joining::Transparent);
    let after = |i: usize| chars[i + 1..].iter().map(|&c| joining(c)).find(|&j| j != Joining::Transparent);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\u{200C}' || c == '\u{200D}' {
            i += 1;
            continue;
        }
        let Some(l) = letter(c) else {
            out.push(tagged[i]);
            i += 1;
            continue;
        };
        // The previous letter reaches us only if it joins to its left (Dual); the next letter
        // joins to us if it joins to its right at all (Dual or Right).
        let prev_joins = before(i) == Some(Joining::Dual);
        let next_joins = matches!(after(i), Some(Joining::Dual) | Some(Joining::Right));
        if c as u32 == 0x0644 {
            // Lam-alef: the next non-mark character is an alef that forms a ligature.
            let next = chars[i + 1..].iter().position(|&c| joining(c) != Joining::Transparent).map(|k| i + 1 + k);
            if let Some(n) = next {
                if let Some(&(_, isolated, final_)) = LAM_ALEF.iter().find(|(a, _, _)| *a == chars[n] as u32) {
                    out.push((tagged[i].0, char::from_u32(if prev_joins { final_ } else { isolated }).unwrap_or(c)));
                    out.extend_from_slice(&tagged[i + 1..n]);
                    i = n + 1;
                    continue;
                }
            }
        }
        let form = match (l.joining, prev_joins, next_joins) {
            (Joining::Dual, true, true) => 3,
            (Joining::Dual, true, false) => 1,
            (Joining::Dual, false, true) => 2,
            (Joining::Right, true, _) => 1,
            _ => 0,
        };
        out.push((tagged[i].0, char::from_u32(l.forms[form]).unwrap_or(c)));
        i += 1;
    }
    out
}

/// Strong right-to-left script characters (Arabic, Hebrew, Persian, Urdu), excluding Arabic-Indic
/// and Persian digits (which run left-to-right) and neutral punctuation.
pub fn is_rtl(c: char) -> bool {
    let u = c as u32;
    if is_arabic_digit(c) || matches!(u, 0x060C | 0x061B | 0x061F | 0x066A..=0x066C | 0x06D4) {
        return false;
    }
    (0x0590..=0x05FF).contains(&u) || (0x0600..=0x06FF).contains(&u) || (0x0750..=0x077F).contains(&u) || (0x08A0..=0x08FF).contains(&u) || (0xFB1D..=0xFDFF).contains(&u) || (0xFE70..=0xFEFF).contains(&u)
}

/// True if the text needs right-to-left or invisible-control handling.
pub fn has_rtl(s: &str) -> bool {
    s.chars().any(|c| is_rtl(c) || is_bidi_control(c))
}

/// Fontconfig language tag for a non-Latin character's script, so on-demand fallback finds a
/// matching script font (Arabic, Hebrew, Persian, Urdu, CJK, Hindi, Bengali, Thai, Cyrillic,
/// Greek) even when the default sans-serif list does not cover it.
pub fn script_lang(c: char) -> Option<&'static str> {
    let u = c as u32;
    Some(match u {
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => "he",
        0x0679 | 0x0688 | 0x0691 | 0x06BA | 0x06BE | 0x06C1 | 0x06C2 | 0x06D2 | 0x06D3 | 0x06D4 => "ur",
        0x067E | 0x0686 | 0x0698 | 0x06A9 | 0x06AF | 0x06CC | 0x06F0..=0x06F9 => "fa",
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => "ar",
        0x0900..=0x097F => "hi",
        0x0980..=0x09FF => "bn",
        0x0E00..=0x0E7F => "th",
        0x0400..=0x052F => "ru",
        0x0370..=0x03FF => "el",
        0x3040..=0x30FF | 0x31F0..=0x31FF => "ja",
        0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => "ko",
        0x2E80..=0x2FFF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF => "zh-cn",
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    L,
    R,
    /// European digits (`0-9`) and Extended Arabic-Indic Persian digits (`۰-۹`).
    EN,
    /// Arabic-Indic digits (`٠-٩`).
    AN,
    /// European number terminators (`%`, `$`, `€`, `£`, `¥`, `₹`, `#`, `+`, `-`, `°`, `‰`, `٪`).
    ET,
    /// Spaces, punctuation and symbols: they take the direction of what surrounds them.
    Neutral,
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || is_arabic_digit(c)
}

fn is_num_sep(c: char) -> bool {
    matches!(c, '.' | ',' | '\u{066B}' | '\u{066C}' | '\u{202F}' | ':' | '/')
}

fn is_et(c: char) -> bool {
    matches!(c, '%' | '$' | '€' | '£' | '¥' | '₹' | '#' | '+' | '-' | '−' | '°' | '‰' | '\u{066A}')
}

fn bracket_close(c: char) -> Option<char> {
    match c {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        '«' => Some('»'),
        '‹' => Some('›'),
        _ => None,
    }
}

fn bracket_open(c: char) -> Option<char> {
    match c {
        ')' => Some('('),
        ']' => Some('['),
        '}' => Some('{'),
        '»' => Some('«'),
        '›' => Some('‹'),
        _ => None,
    }
}

fn base_dir(c: char) -> Dir {
    let u = c as u32;
    if c == '\u{200F}' || is_rtl(c) {
        Dir::R
    } else if (0x0660..=0x0669).contains(&u) {
        Dir::AN
    } else if c.is_ascii_digit() || (0x06F0..=0x06F9).contains(&u) {
        Dir::EN
    } else if is_et(c) {
        Dir::ET
    } else if c == '\u{200E}' || c.is_alphanumeric() {
        Dir::L
    } else {
        Dir::Neutral
    }
}

/// Strong direction for UAX #9 N0/N1 resolution (EN/AN behave as R for neutral/bracket resolution).
fn strong_for_neutral(d: Dir) -> Option<Dir> {
    match d {
        Dir::L => Some(Dir::L),
        Dir::R | Dir::EN | Dir::AN => Some(Dir::R),
        Dir::ET | Dir::Neutral => None,
    }
}

/// One visually ordered directional run for an OpenType shaper such as HarfBuzz.
/// Characters inside `chars` stay in **logical** order (with their source byte indices); when
/// `rtl` is true, the shaper lays the run out right-to-left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub rtl: bool,
    pub chars: Vec<(usize, char)>,
}

/// An item in the outer bidi sequence: either a single character or a pre-resolved isolate span
/// (`FSI`/`LRI`/`RLI`…`PDI`) treated as a neutral atom by its surrounding paragraph.
enum Atom {
    Char(usize, char),
    Isolate(Vec<Run>),
}

/// Code and sums inside a right-to-left sentence keep their own order: `print("a")`, `[5, 8, 2]`
/// and `3 + 4` are read from left to right in every language, but the plain rules put their
/// brackets and signs on the wrong side. Returns the text with each of them isolated.
pub fn isolate_code(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 6);
    let mut span = String::new();
    let mut depth = 0usize;
    for c in s.chars() {
        // What is isolated already stays as it is.
        depth = match c {
            '\u{2066}'..='\u{2068}' => depth + 1,
            '\u{2069}' => depth.saturating_sub(1),
            _ => depth,
        };
        if depth > 0 || base_dir(c) == Dir::R || is_bidi_control(c) || matches!(c, '،' | '؛' | '؟' | '\n') {
            settle(&span, &mut out);
            span.clear();
            out.push(c);
        } else {
            span.push(c);
        }
    }
    settle(&span, &mut out);
    out
}

/// Cut a stretch without right-to-left letters at its sentence marks, and isolate the pieces that
/// are code.
fn settle(span: &str, out: &mut String) {
    let text: Vec<char> = span.chars().collect();
    let (mut from, mut depth, mut quoted) = (0, 0usize, false);
    let mut pieces = Vec::new();
    for (i, &c) in text.iter().enumerate() {
        match c {
            '"' => quoted = !quoted,
            '(' | '[' | '{' if !quoted => depth += 1,
            ')' | ']' | '}' if !quoted => depth = depth.saturating_sub(1),
            '.' | ',' | ':' | ';' if depth == 0 && !quoted && text.get(i + 1).is_none_or(|n| *n == ' ') => {
                pieces.push(from..i);
                from = i;
            }
            _ => {}
        }
    }
    pieces.push(from..text.len());
    for piece in pieces {
        let (mut a, mut b) = (piece.start, piece.end);
        // Marks at the edges belong to the sentence, unless their partner is inside.
        loop {
            let inner = &text[a..b];
            let count = |c: char| inner.iter().filter(|q| **q == c).count();
            let alone = |c: char| match c {
                '(' | ')' => count('(') != count(')'),
                '[' | ']' => count('[') != count(']'),
                '{' | '}' => count('{') != count('}'),
                '"' => count('"') % 2 == 1,
                // The hyphen that joins a prefix to a foreign word.
                '-' => inner.get(1).is_some_and(|n| n.is_alphabetic()),
                _ => matches!(c, ' ' | '.' | ',' | ':' | ';' | '«' | '»'),
            };
            match inner {
                [first, ..] if alone(*first) => a += 1,
                [.., last] if alone(*last) => b -= 1,
                _ => break,
            }
        }
        let code = &text[a..b];
        // Of a sum with open places it is known to be one when it has a sign of arithmetic and no words.
        let slots = code.contains(&'{') && (code.iter().any(|c| c.is_alphabetic()) || !code.iter().any(|c| matches!(c, '+' | '−' | '×' | '÷')));
        let list = matches!((code.first(), code.last()), (Some('['), Some(']'))) && code.len() > 2;
        let call = code.windows(2).any(|w| (w[0].is_ascii_alphanumeric() || w[0] == '_') && matches!(w[1], '(' | '['));
        let sum = !slots && code.windows(3).enumerate().any(|(i, w)| i > 0 && i + 3 < code.len() && w[0] == ' ' && w[2] == ' ' && matches!(w[1], '=' | '+' | '-' | '−' | '*' | '×' | '÷' | '/' | '<' | '>'));
        out.extend(&text[piece.start..a]);
        // `3-D`, `5-fold`: a number tied to a word.
        let tied = code.windows(3).any(|w| w[0].is_ascii_digit() && w[1] == '-' && w[2].is_ascii_alphabetic());
        if list || call || sum || tied {
            out.push('\u{2066}');
            out.extend(code);
            out.push('\u{2069}');
        } else {
            out.extend(code);
        }
        out.extend(&text[b..piece.end]);
    }
}

/// Resolve a slice of `(byte_index, char)` into visually ordered directional runs.
fn order_runs(tagged: &[(usize, char)], forced_dir: Option<Dir>) -> Vec<Run> {
    // Split out top-level Unicode bidi isolates (`LRI` 2066, `RLI` 2067, `FSI` 2068 … `PDI` 2069)
    // so each isolate resolves its own runs independently and acts as a neutral atom outside.
    let mut atoms: Vec<Atom> = Vec::with_capacity(tagged.len());
    let mut i = 0;
    while i < tagged.len() {
        let (b, c) = tagged[i];
        if matches!(c, '\u{2066}' | '\u{2067}' | '\u{2068}') {
            let iso_dir = match c {
                '\u{2066}' => Some(Dir::L),
                '\u{2067}' => Some(Dir::R),
                _ => None,
            };
            let start = i + 1;
            let mut depth = 1usize;
            let mut j = start;
            while j < tagged.len() && depth > 0 {
                match tagged[j].1 {
                    '\u{2066}' | '\u{2067}' | '\u{2068}' => depth += 1,
                    '\u{2069}' => depth -= 1,
                    _ => {}
                }
                if depth > 0 {
                    j += 1;
                }
            }
            let inner = order_runs(&tagged[start..j], iso_dir);
            if !inner.is_empty() {
                atoms.push(Atom::Isolate(inner));
            }
            i = if j < tagged.len() { j + 1 } else { j };
        } else if c == '\u{2069}' {
            i += 1;
        } else {
            atoms.push(Atom::Char(b, c));
            i += 1;
        }
    }

    let atom_dir = |a: &Atom| match a {
        Atom::Char(_, c) => base_dir(*c),
        Atom::Isolate(_) => Dir::Neutral,
    };
    let paragraph = forced_dir.unwrap_or_else(|| {
        atoms
            .iter()
            .map(atom_dir)
            .find(|&d| matches!(d, Dir::L | Dir::R))
            .unwrap_or(Dir::L)
    });

    let mut dirs: Vec<Dir> = atoms.iter().map(atom_dir).collect();

    // Combining marks inherit the direction of their base character.
    for k in 0..atoms.len() {
        if let Atom::Char(_, c) = atoms[k] {
            if is_combining_mark(c) && k > 0 {
                dirs[k] = dirs[k - 1];
            }
        }
    }
    // Numeric separators (`.` `,` `٫` `٬` `:` `/`) directly between digits inherit the number's
    // class (`EN` or `AN`) so numbers like `١٢٬٣٤٥٫٦` and `1,024` never split inside RTL text.
    for k in 1..atoms.len().saturating_sub(1) {
        if let Atom::Char(_, c) = atoms[k] {
            if is_num_sep(c) {
                let prev_d = matches!(atoms[k - 1], Atom::Char(_, p) if is_digit(p));
                let next_d = matches!(atoms[k + 1], Atom::Char(_, n) if is_digit(n));
                if prev_d && next_d {
                    dirs[k] = if dirs[k - 1] == Dir::AN || dirs[k + 1] == Dir::AN { Dir::AN } else { Dir::EN };
                }
            }
        }
    }
    // UAX #9 W5/W6: European terminators (`%`, `$`, `€`, `+`, `-`, `٪`, …) adjacent to `EN` or `AN`
    // join that numeric run; remaining terminators become `Neutral`.
    let mut k = 0;
    while k < dirs.len() {
        if dirs[k] != Dir::ET {
            k += 1;
            continue;
        }
        let end = dirs[k..].iter().position(|&d| d != Dir::ET).map(|n| k + n).unwrap_or(dirs.len());
        let before = if k > 0 { Some(dirs[k - 1]) } else { None };
        let after = dirs.get(end).copied();
        let resolved = if before == Some(Dir::EN) || after == Some(Dir::EN) {
            Dir::EN
        } else if before == Some(Dir::AN) || after == Some(Dir::AN) {
            Dir::AN
        } else {
            Dir::Neutral
        };
        for d in &mut dirs[k..end] {
            *d = resolved;
        }
        k = end;
    }

    // UAX #9 W7: a number after left-to-right text (or at the start of a left-to-right line) is
    // part of it, so `[5, 8, 2]` stays in order.
    let mut strong = paragraph;
    for d in &mut dirs {
        match *d {
            Dir::L | Dir::R => strong = *d,
            Dir::EN if strong == Dir::L => *d = Dir::L,
            _ => {}
        }
    }

    // UAX #9 N0: Paired bracket resolution (`()`, `[]`, `{}`, `«»`, `‹›`).
    let mut stack: Vec<(usize, char)> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (idx, atom) in atoms.iter().enumerate() {
        let Atom::Char(_, c) = *atom else { continue };
        if let Some(expected_close) = bracket_close(c) {
            if stack.len() < 63 {
                stack.push((idx, expected_close));
            }
        } else if bracket_open(c).is_some() {
            if let Some(pos) = stack.iter().rposition(|&(_, want)| want == c) {
                let (open_idx, _) = stack[pos];
                stack.truncate(pos);
                pairs.push((open_idx, idx));
            }
        }
    }
    pairs.sort_by_key(|&(open_idx, _)| open_idx);
    let opposite = if paragraph == Dir::R { Dir::L } else { Dir::R };
    for (open_idx, close_idx) in pairs {
        if dirs[open_idx] != Dir::Neutral || dirs[close_idx] != Dir::Neutral {
            continue;
        }
        let mut saw_embed = false;
        let mut saw_opp = false;
        for &d in &dirs[open_idx + 1..close_idx] {
            match strong_for_neutral(d) {
                Some(sd) if sd == paragraph => {
                    saw_embed = true;
                    break;
                }
                Some(sd) if sd == opposite => saw_opp = true,
                _ => {}
            }
        }
        let resolved = if saw_embed {
            Some(paragraph)
        } else if saw_opp {
            let ctx = dirs[..open_idx]
                .iter()
                .rev()
                .find_map(|&d| strong_for_neutral(d))
                .unwrap_or(paragraph);
            Some(if ctx == opposite { opposite } else { paragraph })
        } else {
            None
        };
        if let Some(r) = resolved {
            dirs[open_idx] = r;
            dirs[close_idx] = r;
        }
    }

    // UAX #9 N1/N2: Resolve remaining neutrals; `EN` and `AN` act as `R` against adjacent neutrals.
    let mut k = 0;
    while k < dirs.len() {
        if dirs[k] != Dir::Neutral {
            k += 1;
            continue;
        }
        let end = dirs[k..].iter().position(|&d| d != Dir::Neutral).map(|n| k + n).unwrap_or(dirs.len());
        let before = if k > 0 { strong_for_neutral(dirs[k - 1]) } else { None };
        let after = dirs.get(end).copied().and_then(strong_for_neutral);
        let resolved = match before {
            Some(d) if after == Some(d) => d,
            _ => paragraph,
        };
        for d in &mut dirs[k..end] {
            *d = resolved;
        }
        k = end;
    }

    // Group into contiguous directional runs (`EN` and `AN` always render left-to-right).
    enum Chunk {
        Chars(bool, Vec<(usize, char)>),
        Isolate(Vec<Run>),
    }
    let mut chunks: Vec<Chunk> = Vec::new();
    for (atom, d) in atoms.into_iter().zip(dirs) {
        match atom {
            Atom::Isolate(runs) => chunks.push(Chunk::Isolate(runs)),
            Atom::Char(b, c) => {
                if is_bidi_control(c) {
                    continue;
                }
                let is_r = d == Dir::R;
                match chunks.last_mut() {
                    Some(Chunk::Chars(cd, v)) if *cd == is_r => v.push((b, c)),
                    _ => chunks.push(Chunk::Chars(is_r, vec![(b, c)])),
                }
            }
        }
    }

    let ordered: Vec<Chunk> = if paragraph == Dir::R { chunks.into_iter().rev().collect() } else { chunks };
    let mut out = Vec::new();
    for chunk in ordered {
        match chunk {
            Chunk::Chars(rtl, chars) => {
                if !chars.is_empty() {
                    out.push(Run { rtl, chars });
                }
            }
            Chunk::Isolate(runs) => out.extend(runs),
        }
    }
    out
}

/// Split `s` into visually ordered directional runs, keeping logical character order within each
/// run (for HarfBuzz / OpenType shaping). Pure bidi controls (`LRM`/`RLM`/`FSI`/`LRI`/`RLI`/`PDI`)
/// are stripped; `ZWNJ`/`ZWJ` stay in place so the OpenType shaper honours them.
pub fn visual_runs(s: &str) -> Vec<Run> {
    let tagged: Vec<(usize, char)> = s.char_indices().collect();
    if tagged.is_empty() {
        return Vec::new();
    }
    if !tagged.iter().any(|&(_, c)| is_rtl(c) || is_bidi_control(c)) {
        return vec![Run { rtl: false, chars: tagged }];
    }
    order_runs(&tagged, None)
}

/// Reverse an RTL run to visual left-to-right order while keeping every base glyph together with
/// its immediately following combining marks `(base, mark1, mark2, …)`.
fn reverse_rtl_clusters(run: &[(usize, char)], out: &mut Vec<(usize, char)>) {
    let mut clusters: Vec<(usize, usize)> = Vec::with_capacity(run.len());
    let mut i = 0;
    while i < run.len() {
        let start = i;
        i += 1;
        while i < run.len() && is_combining_mark(run[i].1) {
            i += 1;
        }
        clusters.push((start, i));
    }
    for (start, end) in clusters.into_iter().rev() {
        for &(b, c) in &run[start..end] {
            if !is_invisible_format(c) {
                out.push((b, mirror(c)));
            }
        }
    }
}

/// The characters of `s` in the order they are drawn from left to right, Arabic/Persian/Urdu
/// letters already in their contextual forms. Text with no right-to-left script or invisible
/// format controls comes back unchanged.
pub fn visual(s: &str) -> Vec<char> {
    visual_indexed(s).into_iter().map(|(_, c)| c).collect()
}

/// `visual`, each character with the byte index in `s` of the character it was drawn for.
pub fn visual_indexed(s: &str) -> Vec<(usize, char)> {
    let tagged: Vec<(usize, char)> = s.char_indices().collect();
    if !tagged.iter().any(|&(_, c)| is_rtl(c) || is_invisible_format(c)) {
        return tagged;
    }
    let runs = order_runs(&tagged, None);
    let mut out = Vec::with_capacity(tagged.len());
    for run in runs {
        if run.rtl {
            let shaped = arabic_forms_tagged(&run.chars);
            reverse_rtl_clusters(&shaped, &mut out);
        } else {
            for (b, c) in run.chars {
                if !is_invisible_format(c) {
                    out.push((b, c));
                }
            }
        }
    }
    out
}

/// Brackets and guillemets inside right-to-left text are drawn mirrored.
fn mirror(c: char) -> char {
    match c {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        '‹' => '›',
        '›' => '‹',
        _ => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(v: &[char]) -> Vec<u32> {
        v.iter().map(|&c| c as u32).collect()
    }

    #[test]
    fn forms_of_salam() {
        // seen lam alef meem: seen initial, the final lam-alef ligature, meem isolated (alef
        // does not join to the left).
        let shaped = arabic_forms(&['\u{633}', '\u{644}', '\u{627}', '\u{645}']);
        assert_eq!(codes(&shaped), vec![0xFEB3, 0xFEFC, 0xFEE1]);
        // kaf teh beh: initial, medial, final.
        let shaped = arabic_forms(&['\u{643}', '\u{62A}', '\u{628}']);
        assert_eq!(codes(&shaped), vec![0xFEDB, 0xFE98, 0xFE90]);
    }

    #[test]
    fn lam_alef_ligature() {
        assert_eq!(codes(&arabic_forms(&['\u{644}', '\u{627}'])), vec![0xFEFB]);
        // Lam-alef after a joining letter takes the final ligature; "bla": beh initial, then the
        // final ligature.
        assert_eq!(codes(&arabic_forms(&['\u{628}', '\u{644}', '\u{627}'])), vec![0xFE91, 0xFEFC]);
    }

    #[test]
    fn marks_do_not_break_joining() {
        // beh, fatha, beh: the mark sits between but the two behs still join.
        let shaped = arabic_forms(&['\u{628}', '\u{64E}', '\u{628}']);
        assert_eq!(codes(&shaped), vec![0xFE91, 0x64E, 0xFE90]);
    }

    #[test]
    fn visual_order_mixed() {
        let v: String = visual("abc \u{643}\u{62A}\u{628} def").into_iter().collect();
        let want = format!("abc {}{}{} def", '\u{FE90}', '\u{FE98}', '\u{FEDB}');
        assert_eq!(v, want);
    }

    #[test]
    fn rtl_paragraph_puts_latin_on_the_left() {
        let v: String = visual("\u{643}\u{62A}\u{628} abc").into_iter().collect();
        let want = format!("abc {}{}{}", '\u{FE90}', '\u{FE98}', '\u{FEDB}');
        assert_eq!(v, want);
    }

    #[test]
    fn visual_keeps_source_indices() {
        // "ab " then kaf teh beh: the Arabic word is drawn reversed, each glyph tagged with its
        // character's byte index.
        let v = visual_indexed("ab \u{643}\u{62A}\u{628}");
        let idx: Vec<usize> = v.iter().map(|&(b, _)| b).collect();
        assert_eq!(idx, vec![0, 1, 2, 7, 5, 3]);
        // The lam-alef ligature carries the lam's index.
        let v = visual_indexed("\u{644}\u{627}");
        assert_eq!(v, vec![(0, '\u{FEFB}')]);
    }

    #[test]
    fn plain_text_untouched() {
        assert_eq!(visual("hello"), vec!['h', 'e', 'l', 'l', 'o']);
    }

    #[test]
    fn persian_zwnj_and_urdu_letters_shape_cleanly() {
        // Persian "می‌شود" (meem + farsi yeh + ZWNJ + sheen + waw + dal): ZWNJ breaks the join
        // between yeh and sheen and disappears from the rendered forms.
        let chars: Vec<char> = "می\u{200C}شود".chars().collect();
        let shaped = arabic_forms(&chars);
        assert_eq!(codes(&shaped), vec![0xFEE3, 0xFBFD, 0xFEB7, 0xFEEE, 0xFEA9]);
        // Urdu "ہے" (heh goal + yeh barree): initial heh goal + final yeh barree.
        let urdu: Vec<char> = "ہے".chars().collect();
        assert_eq!(codes(&arabic_forms(&urdu)), vec![0xFBA8, 0xFBAF]);
        // Urdu "ٹڈڑںھ" (tteh dual, ddal right, rreh right, noon ghunna right, heh doachashmee dual).
        let u2: Vec<char> = "بٹب".chars().collect();
        assert_eq!(codes(&arabic_forms(&u2)), vec![0xFE91, 0xFB69, 0xFE90]);
        // ZWJ forces medial/initial joining and is stripped.
        let zwj = arabic_forms(&['\u{200D}', '\u{628}', '\u{200D}']);
        assert_eq!(codes(&zwj), vec![0xFE92]);
    }

    #[test]
    fn arabic_and_persian_digits_stay_left_to_right() {
        // Arabic-Indic digits with decimal/thousands separators stay LTR inside an Arabic label.
        let v: String = visual("عدد ١٢٬٣٤٥٫٦").into_iter().collect();
        assert!(v.starts_with("١٢٬٣٤٥٫٦ "), "got: {v:?}");
        // Persian Extended Arabic-Indic digits stay LTR too.
        let fa: String = visual("مقدار ۱۲۳٫۴۵").into_iter().collect();
        assert!(fa.starts_with("۱۲۳٫۴۵ "), "got: {fa:?}");
    }

    #[test]
    fn code_and_sums_keep_their_order_in_a_right_to_left_sentence() {
        for (text, code) in [
            ("ماذا يعرض print(\"2 + 3\")؟", "print(\"2 + 3\")"),
            ("ماذا يعطي \"red green blue\".split()؟", "\"red green blue\".split()"),
            ("القائمة هي [5, 8, 2]. أي قيمة في الموضع 1؟", "[5, 8, 2]"),
            ("نعم، وfloat() يصنع عددًا", "float()"),
            ("لذا temps[-1] هي الأخيرة", "temps[-1]"),
            ("يُحسب 5 + 2 أولًا (كما في 3 × 4)", "5 + 2"),
            ("يُحسب 5 + 2 أولًا (كما في 3 × 4)", "3 × 4"),
            ("{} × {} × {} = {} تشغيل للتجربة", "{} × {} × {} = {}"),
            ("عالم 3-D", "3-D"),
            ("השורה x = x + 1 מוסיפה", "x = x + 1"),
        ] {
            let v: String = visual(&isolate_code(text)).into_iter().collect();
            assert!(v.contains(code), "{text}: {v}");
            let count = text.chars().filter(|c| *c == ' ' || c.is_ascii()).count();
            assert_eq!(v.chars().filter(|c| *c == ' ' || c.is_ascii()).count(), count, "{text}: {v}");
        }
        // Words and plain numbers are left to the usual rules.
        for plain in ["ملف model.gguf، حجمه 5 GB.", "الخطوة {} من {}", "الفرق {} = {}", "نموذج (GPT-2) و3 - شيء"] {
            assert_eq!(isolate_code(plain), plain);
        }
    }

    #[test]
    fn bidi_isolates_from_trf_resolve_and_strip_controls() {
        // Pattern produced by `lang::trf` in Arabic: isolate around an English filename + status.
        let s = "ملف \u{2068}model.gguf (404)\u{2069}";
        let v: String = visual(s).into_iter().collect();
        assert!(!v.chars().any(is_invisible_format), "control leaked: {v:?}");
        assert!(v.starts_with("model.gguf (404) "), "isolate order wrong: {v:?}");
    }

    #[test]
    fn combining_marks_stay_after_base_when_rtl_reverses() {
        // Arabic: beh + fatha + dal -> shaped [beh_ini, fatha, dal_fin] -> visual [dal_fin, beh_ini, fatha].
        let v = visual("\u{628}\u{64E}\u{62F}");
        assert_eq!(codes(&v), vec![0xFEAA, 0xFE91, 0x064E]);
        // Hebrew: shin + qamats + lamed -> visual [lamed, shin, qamats].
        let he = visual("\u{5E9}\u{5B8}\u{5DC}");
        assert_eq!(codes(&he), vec![0x05DC, 0x05E9, 0x05B8]);
    }

    #[test]
    fn visual_runs_keep_logical_order_per_run_and_preserve_zwnj() {
        let runs = visual_runs("می\u{200C}شود 42");
        assert_eq!(runs.len(), 2);
        // RTL paragraph: the LTR number run comes first visually, then the RTL Persian run.
        assert!(!runs[0].rtl);
        assert_eq!(runs[0].chars.iter().map(|&(_, c)| c).collect::<String>(), "42");
        assert!(runs[1].rtl);
        // Inside the RTL run, characters remain in logical order with ZWNJ intact for HarfBuzz.
        assert_eq!(runs[1].chars.iter().map(|&(_, c)| c).collect::<String>(), "می\u{200C}شود ");
    }

    #[test]
    fn script_lang_covers_all_non_latin_scripts() {
        assert_eq!(script_lang('ع'), Some("ar"));
        assert_eq!(script_lang('پ'), Some("fa"));
        assert_eq!(script_lang('ٹ'), Some("ur"));
        assert_eq!(script_lang('ש'), Some("he"));
        assert_eq!(script_lang('न'), Some("hi"));
        assert_eq!(script_lang('ব'), Some("bn"));
        assert_eq!(script_lang('ก'), Some("th"));
        assert_eq!(script_lang('中'), Some("zh-cn"));
        assert_eq!(script_lang('あ'), Some("ja"));
        assert_eq!(script_lang('한'), Some("ko"));
        assert_eq!(script_lang('Я'), Some("ru"));
        assert_eq!(script_lang('Ω'), Some("el"));
        assert_eq!(script_lang('A'), None);
    }

    #[test]
    fn kurdish_sindhi_et_an_and_brackets_shape_correctly() {
        // Kurdish Oe (06C6) right-joins with preceding Beh; Sindhi Beeh (067B) dual-joins.
        let ku = arabic_forms(&['\u{0628}', '\u{06C6}']);
        assert_eq!(codes(&ku), vec![0xFE91, 0xFBDA]);
        let sd = arabic_forms(&['\u{067B}', '\u{067B}']);
        assert_eq!(codes(&sd), vec![0xFB54, 0xFB53]);

        // ET (`%`, `$`, `٪`) stays attached to adjacent digits in RTL text.
        let pct: String = visual("نسبة 50%").into_iter().collect();
        assert!(pct.starts_with("50% "), "got: {pct:?}");
        let ar_pct: String = visual("نسبة ١٠٠٪").into_iter().collect();
        assert!(ar_pct.starts_with("١٠٠٪ "), "got: {ar_pct:?}");

        // Paired brackets around LTR word inside RTL sentence resolve to RTL and mirror cleanly.
        let br: String = visual("مرحبا (hello) عالم").into_iter().collect();
        assert!(br.contains("(hello)"), "brackets should surround hello visually: {br:?}");
    }
}
