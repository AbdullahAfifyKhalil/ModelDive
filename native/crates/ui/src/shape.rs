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
    // Persian / Urdu (Presentation Forms-A, verified against Unicode decomposition data).
    right(0x0671, 0xFB50), // Alef Wasla
    dual(0x0679, 0xFB66),  // Tteh (Urdu)
    dual(0x067E, 0xFB56),  // Peh (Persian / Urdu)
    dual(0x0686, 0xFB7A),  // Tcheh (Persian / Urdu)
    right(0x0688, 0xFB88), // Ddal (Urdu)
    right(0x0691, 0xFB8C), // Rreh (Urdu)
    right(0x0698, 0xFB8A), // Jeh (Persian / Urdu)
    dual(0x06A4, 0xFB6A),  // Veh
    dual(0x06A9, 0xFB8E),  // Keheh (Persian / Urdu)
    dual(0x06AF, 0xFB92),  // Gaf (Persian / Urdu)
    right(0x06BA, 0xFB9E), // Noon Ghunna (Urdu)
    dual(0x06BE, 0xFBAA),  // Heh Doachashmee (Urdu)
    right(0x06C0, 0xFBA4), // Heh with Yeh above
    dual(0x06C1, 0xFBA6),  // Heh Goal (Urdu)
    // Heh Goal with Hamza Above (Urdu): right-joining without a PF-A codepoint; keeps itself
    // while allowing a preceding dual letter to join into it.
    Letter { code: 0x06C2, joining: Joining::Right, forms: [0x06C2; 4] },
    dual(0x06CC, 0xFBFC),  // Farsi Yeh (Persian / Urdu)
    dual(0x06D0, 0xFBE4),  // E
    right(0x06D2, 0xFBAE), // Yeh Barree (Urdu)
    right(0x06D3, 0xFBB0), // Yeh Barree with Hamza Above (Urdu)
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
    /// Spaces, punctuation and symbols: they take the direction of what surrounds them.
    Neutral,
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || is_arabic_digit(c)
}

fn is_num_sep(c: char) -> bool {
    matches!(c, '.' | ',' | '\u{066B}' | '\u{066C}' | '\u{202F}' | ':' | '/')
}

fn base_dir(c: char) -> Dir {
    if c == '\u{200F}' || is_rtl(c) {
        Dir::R
    } else if c == '\u{200E}' || is_arabic_digit(c) || c.is_alphanumeric() {
        // Letters of other scripts and all digits (numbers read left to right in Arabic too).
        Dir::L
    } else {
        Dir::Neutral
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
    let paragraph = forced_dir.unwrap_or_else(|| atoms.iter().map(atom_dir).find(|&d| d != Dir::Neutral).unwrap_or(Dir::L));

    let mut dirs: Vec<Dir> = atoms.iter().map(atom_dir).collect();

    // Combining marks inherit the direction of their base character.
    for k in 0..atoms.len() {
        if let Atom::Char(_, c) = atoms[k] {
            if is_combining_mark(c) && k > 0 {
                dirs[k] = dirs[k - 1];
            }
        }
    }
    // Numeric separators (`.` `,` `٫` `٬` `:` `/`) directly between digits stay LTR so numbers
    // like `١٢٬٣٤٥٫٦` and `1,024` never split or reverse inside an RTL sentence.
    for k in 1..atoms.len().saturating_sub(1) {
        if let Atom::Char(_, c) = atoms[k] {
            if is_num_sep(c) {
                let prev_d = matches!(atoms[k - 1], Atom::Char(_, p) if is_digit(p));
                let next_d = matches!(atoms[k + 1], Atom::Char(_, n) if is_digit(n));
                if prev_d && next_d {
                    dirs[k] = Dir::L;
                }
            }
        }
    }
    // Leading sign before a digit inside a number (`-5`, `−2`, `+10`) stays with the number when
    // preceded by whitespace or punctuation (or at start of line).
    for k in 0..atoms.len().saturating_sub(1) {
        if let Atom::Char(_, c) = atoms[k] {
            if matches!(c, '-' | '−' | '+') {
                let next_d = matches!(atoms[k + 1], Atom::Char(_, n) if is_digit(n));
                let prev_sep = k == 0 || matches!(atoms[k - 1], Atom::Char(_, p) if !p.is_alphanumeric() && !is_rtl(p));
                if next_d && prev_sep {
                    dirs[k] = Dir::L;
                }
            }
        }
    }

    // Resolve remaining neutrals: between two runs of the same direction they take it; otherwise
    // they take the paragraph direction.
    let mut k = 0;
    while k < dirs.len() {
        if dirs[k] != Dir::Neutral {
            k += 1;
            continue;
        }
        let end = dirs[k..].iter().position(|&d| d != Dir::Neutral).map(|n| k + n).unwrap_or(dirs.len());
        let before = if k > 0 { Some(dirs[k - 1]) } else { None };
        let after = dirs.get(end).copied();
        let resolved = match before {
            Some(d) if after == Some(d) => d,
            _ => paragraph,
        };
        for d in &mut dirs[k..end] {
            *d = resolved;
        }
        k = end;
    }

    // Group into contiguous directional runs (isolates split runs so their pre-resolved visual
    // order stays intact when the outer paragraph reverses).
    enum Chunk {
        Chars(Dir, Vec<(usize, char)>),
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
                match chunks.last_mut() {
                    Some(Chunk::Chars(cd, v)) if *cd == d => v.push((b, c)),
                    _ => chunks.push(Chunk::Chars(d, vec![(b, c)])),
                }
            }
        }
    }

    let ordered: Vec<Chunk> = if paragraph == Dir::R { chunks.into_iter().rev().collect() } else { chunks };
    let mut out = Vec::new();
    for chunk in ordered {
        match chunk {
            Chunk::Chars(d, chars) => {
                if !chars.is_empty() {
                    out.push(Run { rtl: d == Dir::R, chars });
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
}
