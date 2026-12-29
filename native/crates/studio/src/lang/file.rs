//! The format of a language file (`assets/lang/<code>.tsv`, or `<settings>/lang/<code>.tsv`).
//!
//! At the top, lines that describe the language:
//!
//! ```text
//! #! name = العربية
//! #! direction = rtl
//! #! speech = ar-SA
//! ```
//!
//! then one line per string: the English text, a tab, the translation, with `\n` for a line break.
//! Lines that start with `# ` are notes.
//!
//! `build.rs` uses this file too, so it needs nothing but the standard library.

/// Everything the lines at the top can say. What a file leaves out stays `None`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Header {
    /// The language's own name for itself.
    pub name: Option<String>,
    pub rtl: Option<bool>,
    /// BCP-47 tag of the voice that reads aloud.
    pub speech: Option<String>,
    /// The first of the ten digits the language writes; 0 for the ordinary 0–9.
    pub zero: Option<u32>,
    /// Decimal mark, used with the language's own digits.
    pub decimal: Option<char>,
    /// Between groups of three digits.
    pub thousands: Option<char>,
    /// Place in the list of languages.
    pub order: Option<u32>,
    /// `complete`: every string must be there. `started`: gaps are shown in English.
    pub complete: Option<bool>,
}

/// Something wrong on a line (counted from 1).
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    pub line: usize,
    pub text: String,
}

const HEADER_KEYS: &str = "name, direction, speech, digits, decimal, thousands, order, status";

/// Names for `digits` and the first digit of each.
const DIGITS: [(&str, u32); 17] = [
    ("western", 0),
    ("arabic-indic", 0x0660),
    ("persian", 0x06F0),
    ("devanagari", 0x0966),
    ("bengali", 0x09E6),
    ("gurmukhi", 0x0A66),
    ("gujarati", 0x0AE6),
    ("odia", 0x0B66),
    ("tamil", 0x0BE6),
    ("telugu", 0x0C66),
    ("kannada", 0x0CE6),
    ("malayalam", 0x0D66),
    ("thai", 0x0E50),
    ("lao", 0x0ED0),
    ("tibetan", 0x0F20),
    ("myanmar", 0x1040),
    ("khmer", 0x17E0),
];

/// The name `digits` uses for a first digit.
pub fn digits_name(zero: u32) -> &'static str {
    DIGITS.iter().find(|d| d.1 == zero).map_or("western", |d| d.0)
}

/// Is this a language code: `sw`, `fil`, `pt-PT`, `zh-Hant`? (`[a-z]{2,3}(-[A-Za-z0-9]{2,8})?`)
pub fn valid_code(code: &str) -> bool {
    let (base, region) = match code.split_once('-') {
        Some((b, r)) => (b, Some(r)),
        None => (code, None),
    };
    (2..=3).contains(&base.len())
        && base.bytes().all(|b| b.is_ascii_lowercase())
        && region.is_none_or(|r| (2..=8).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn is_header(line: &str) -> bool {
    line.starts_with("#!")
}

/// Read the lines at the top of a file.
pub fn header(text: &str) -> Result<Header, Problem> {
    let mut h = Header::default();
    let mut strings_began = false;
    for (i, line) in lines(text) {
        let fail = |text: String| Err(Problem { line: i, text });
        if !is_header(line) {
            strings_began |= !matches!(row(line), Row::Note);
            continue;
        }
        if strings_began {
            return fail("the lines that start with #! go at the top of the file, before the first string".into());
        }
        let Some((key, value)) = line[2..].split_once('=') else {
            return fail(format!("{:?} should look like: #! name = Kiswahili", clip(line)));
        };
        let (key, value) = (key.trim(), value.trim());
        if value.is_empty() {
            return fail(format!("{:?} has no value", clip(key)));
        }
        let twice = match key {
            "name" => set(&mut h.name, name(value)),
            "direction" => set(&mut h.rtl, match value {
                "rtl" => Ok(true),
                "ltr" => Ok(false),
                _ => Err(format!("direction is ltr (left to right) or rtl (right to left), not {:?}", clip(value))),
            }),
            "speech" => set(&mut h.speech, speech(value)),
            "digits" => set(&mut h.zero, DIGITS.iter().find(|d| d.0 == value).map(|d| d.1).ok_or_else(|| {
                format!("digits is one of {}, not {:?}", DIGITS.map(|d| d.0).join(", "), clip(value))
            })),
            "decimal" => set(&mut h.decimal, mark(key, value)),
            "thousands" => set(&mut h.thousands, mark(key, value)),
            "order" => set(&mut h.order, value.parse().map_err(|_| format!("order is a whole number, not {:?}", clip(value)))),
            "status" => set(&mut h.complete, match value {
                "complete" => Ok(true),
                "started" => Ok(false),
                _ => Err(format!("status is complete or started, not {:?}", clip(value))),
            }),
            _ => Err(format!("{:?} is not known here (known: {HEADER_KEYS})", clip(key))),
        };
        match twice {
            Ok(false) => {}
            Ok(true) => return fail(format!("{key} is given twice")),
            Err(e) => return fail(e),
        }
    }
    Ok(h)
}

/// Put a value in its place; true if there was one already.
fn set<T>(slot: &mut Option<T>, value: Result<T, String>) -> Result<bool, String> {
    value.map(|v| slot.replace(v).is_some())
}

fn name(v: &str) -> Result<String, String> {
    let hidden = |c: char| c.is_control() || matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}');
    if v.chars().count() > 40 || v.chars().any(hidden) {
        return Err("name is the language's own name, 40 letters at most".into());
    }
    Ok(v.to_string())
}

fn speech(v: &str) -> Result<String, String> {
    let ok = v.len() <= 35 && v.split('-').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric()));
    ok.then(|| v.to_string()).ok_or_else(|| format!("speech is a tag such as sw-KE, not {:?}", clip(v)))
}

fn mark(key: &str, v: &str) -> Result<char, String> {
    let mut chars = v.chars();
    match (v, chars.next(), chars.next()) {
        ("space", ..) => Ok('\u{202F}'),
        (_, Some(c), None) if !c.is_alphanumeric() && !c.is_control() => Ok(c),
        _ => Err(format!("{key} is one mark, or the word space, not {:?}", clip(v))),
    }
}

/// One line that is not a header line.
#[derive(Debug, PartialEq)]
pub enum Row<'a> {
    /// A note, a header line or an empty line.
    Note,
    /// English and its translation, as written in the file.
    Text(&'a str, &'a str),
    /// No tab: only the English, or a mistake.
    NoTab(&'a str),
}

pub fn row(line: &str) -> Row<'_> {
    if line.trim().is_empty() || is_header(line) || line.starts_with("# ") {
        return Row::Note;
    }
    match line.split_once('\t') {
        Some((k, v)) => Row::Text(k, v),
        None if line.starts_with('#') => Row::Note,
        None => Row::NoTab(line),
    }
}

/// The lines of a file with their numbers, whatever editor wrote it (BOM, CR LF).
pub fn lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.strip_prefix('\u{FEFF}').unwrap_or(text).lines().enumerate().map(|(i, l)| (i + 1, l.trim_end_matches('\r')))
}

/// The translated strings: (line, English, translation). Empty translations are left out;
/// spaces around a text are kept (" · {} new").
pub fn strings(text: &str) -> impl Iterator<Item = (usize, String, String)> + '_ {
    lines(text).filter_map(|(i, l)| match row(l) {
        Row::Text(k, v) if !v.trim().is_empty() => Some((i, unescape(k), unescape(v))),
        _ => None,
    })
}

/// Turn the file's `\n`, `\t` and `\\` back into the characters they stand for.
pub fn unescape(s: &str) -> String {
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

/// The way back: a text as it is written in a file.
pub fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t")
}

/// How many values a string takes: `{}` and `{1}`-style places alike.
pub fn slots(s: &str) -> usize {
    s.matches("{}").count() + (1..=9).map(|n| s.matches(&format!("{{{n}}}")).count()).sum::<usize>()
}

/// Does the translation take the same values as the English, and no `{3}` where there are two?
pub fn same_slots(english: &str, translation: &str) -> bool {
    let n = slots(english);
    n == slots(translation) && (n + 1..=9).all(|k| !translation.contains(&format!("{{{k}}}")))
}

/// The start of a text, for a message.
pub fn clip(s: &str) -> String {
    match s.char_indices().nth(60) {
        Some((at, _)) => format!("{}…", &s[..at]),
        None => s.to_string(),
    }
}
