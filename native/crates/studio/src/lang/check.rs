//! For translators: the file to fill in, and what is wrong in one (`modeldive lang`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::file::{self, Row};
use super::{known, Language, GROUPS, GROUPS_LZ4};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The lines at the top.
    Header,
    /// Neither a translation nor a note.
    Malformed,
    Doubled,
    /// The English is not a text of the app: mistyped, or from another version.
    Unknown,
    /// `{}` left out, added, or numbered wrongly.
    Placeholders,
    /// No line in the file. An error only in a language that says it is complete.
    Missing,
    /// The line is there, the translation is not. An error in a complete language.
    Empty,
    /// Spaces at the start or the end differ.
    Spaces,
    /// The number of line breaks differs.
    LineBreaks,
    /// The translation is the English text.
    Same,
}

impl Kind {
    pub const ALL: [Kind; 10] = [Kind::Header, Kind::Malformed, Kind::Doubled, Kind::Unknown, Kind::Placeholders, Kind::Missing, Kind::Empty, Kind::Spaces, Kind::LineBreaks, Kind::Same];

    /// Must be repaired; the others are for the translator to judge.
    pub fn is_error(self) -> bool {
        matches!(self, Kind::Header | Kind::Malformed | Kind::Doubled | Kind::Unknown | Kind::Placeholders)
    }

    pub fn title(self) -> &'static str {
        match self {
            Kind::Header => "the lines at the top",
            Kind::Malformed => "lines without a tab between the English and the translation",
            Kind::Doubled => "texts translated twice",
            Kind::Unknown => "texts the app does not have (the English must stay as it is)",
            Kind::Placeholders => "the {} differ from the English",
            Kind::Missing => "missing texts",
            Kind::Empty => "not translated yet",
            Kind::Spaces => "spaces at the start or end differ from the English",
            Kind::LineBreaks => "line breaks (\\n) differ from the English",
            Kind::Same => "the same as the English (right for names, not for sentences)",
        }
    }

    /// A short name, for programs.
    pub fn id(self) -> &'static str {
        match self {
            Kind::Header => "header",
            Kind::Malformed => "malformed",
            Kind::Doubled => "doubled",
            Kind::Unknown => "unknown",
            Kind::Placeholders => "placeholders",
            Kind::Missing => "missing",
            Kind::Empty => "untranslated",
            Kind::Spaces => "spaces",
            Kind::LineBreaks => "line_breaks",
            Kind::Same => "same_as_english",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Finding {
    pub kind: Kind,
    /// Counted from 1; 0 when it is about no line.
    pub line: usize,
    pub text: String,
}

#[derive(Debug)]
pub struct Report {
    pub code: String,
    pub name: Option<String>,
    /// Says it has every text.
    pub complete: bool,
    pub translated: usize,
    pub total: usize,
    pub findings: Vec<Finding>,
}

impl Report {
    pub fn is_error(&self, kind: Kind) -> bool {
        kind.is_error() || (self.complete && matches!(kind, Kind::Missing | Kind::Empty))
    }

    pub fn errors(&self) -> usize {
        self.findings.iter().filter(|f| self.is_error(f.kind)).count()
    }
}

/// Check the text of a language file.
pub fn check(code: &str, text: &str) -> Report {
    let mut findings = Vec::new();
    let mut add = |kind, line, text: &str| findings.push(Finding { kind, line, text: file::clip(text) });
    if !file::valid_code(code) {
        add(Kind::Header, 0, "the file's name is the language's code, such as sw.tsv or pt-PT.tsv");
    }
    let built_in = super::BUILT_IN.iter().any(|l| l.code == code);
    let header = file::header(text).unwrap_or_else(|p| {
        findings.push(Finding { kind: Kind::Header, line: p.line, text: p.text });
        file::Header { name: Some(code.to_string()), ..Default::default() }
    });
    let mut add = |kind, line, text: &str| findings.push(Finding { kind, line, text: file::clip(text) });
    if header.name.is_none() && !built_in {
        add(Kind::Header, 1, "the name is missing; write: #! name = Kiswahili");
    }
    let mut first: HashMap<String, usize> = HashMap::new();
    let mut translated = HashSet::new();
    for (line, l) in file::lines(text) {
        let (english, value) = match file::row(l) {
            Row::Note => continue,
            Row::Text(k, v) => (file::unescape(k), file::unescape(v)),
            // An editor that removes spaces at the end of a line removes the tab too.
            Row::NoTab(k) => match file::unescape(k) {
                k if known().binary_search(&k).is_ok() => (k, String::new()),
                _ => {
                    add(Kind::Malformed, line, k);
                    continue;
                }
            },
        };
        if let Some(before) = first.get(&english) {
            add(Kind::Doubled, line, &format!("as in line {before}: {}", file::clip(&english)));
            continue;
        }
        if known().binary_search(&english).is_err() {
            add(Kind::Unknown, line, &english);
        } else if value.trim().is_empty() {
            add(Kind::Empty, line, &english);
        } else if !file::same_slots(&english, &value) {
            add(Kind::Placeholders, line, &english);
        } else {
            let ends = |s: &str| (s.starts_with(' '), s.ends_with(' '));
            if ends(&english) != ends(&value) {
                add(Kind::Spaces, line, &english);
            }
            if english.matches('\n').count() != value.matches('\n').count() {
                add(Kind::LineBreaks, line, &english);
            }
            if english == value && english.contains(' ') {
                add(Kind::Same, line, &english);
            }
            translated.insert(english.clone());
        }
        first.insert(english, line);
    }
    for k in known().iter().filter(|k| !first.contains_key(*k)) {
        add(Kind::Missing, 0, k);
    }
    Report { code: code.to_string(), name: header.name, complete: header.complete.unwrap_or(false), translated: translated.len(), total: known().len(), findings }
}

/// A file with every English text, the ones people see most first, ready to fill in. With `from`,
/// filled with that language's translations to start from (Portuguese for Portugal from Brazil's).
pub fn template(code: &str, name: &str, rtl: bool, speech: Option<&str>, from: Option<&Language>) -> Result<String, String> {
    let filled = from.map(|l| l.texts().0).unwrap_or_default();
    let mut out = format!("#! name = {name}\n#! direction = {}\n#! speech = {}\n", if rtl { "rtl" } else { "ltr" }, speech.unwrap_or(code));
    if let Some(l) = from {
        if l.zero != 0 {
            let _ = writeln!(out, "#! digits = {}", file::digits_name(l.zero));
        }
        let mark = |c: char| if c == '\u{202F}' { "space".to_string() } else { c.to_string() };
        if l.decimal != '.' {
            let _ = writeln!(out, "#! decimal = {}", mark(l.decimal));
        }
        if l.thousands != ',' {
            let _ = writeln!(out, "#! thousands = {}", mark(l.thousands));
        }
    }
    out.push_str(
        "#! status = started\n\
         # Write your translation after the tab at the end of each line. Keep the English as it is.\n\
         # Keep {} (a value goes there) and \\n (a new line). A line left empty is shown in English.\n\
         # The first lines are the ones people see most: you can stop at any point.\n\
         # See your work: start ModelDive again and choose the language in Settings.\n",
    );
    // What is typed on the command line must be readable again.
    file::header(&out).map_err(|p| p.text)?;
    let groups = super::lz4_decompress(GROUPS_LZ4);
    for (i, title) in GROUPS.iter().enumerate() {
        let mut keys: Vec<&String> = known().iter().zip(&groups).filter(|(_, g)| usize::from(**g) == i + 1).map(|(k, _)| k).collect();
        // Buttons and labels before sentences.
        keys.sort_by_key(|k| k.chars().count() > 40);
        let _ = write!(out, "\n# ---- {title} ({} lines) ----\n", keys.len());
        for k in keys {
            let _ = writeln!(out, "{}\t{}", file::escape(k), filled.get(k).map(|v| file::escape(v)).unwrap_or_default());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines_of(r: &Report, kind: Kind) -> Vec<usize> {
        r.findings.iter().filter(|f| f.kind == kind).map(|f| f.line).collect()
    }

    #[test]
    fn a_template_has_every_text_and_no_errors() {
        let t = template("sw", "Kiswahili", false, None, None).unwrap();
        let r = check("sw", &t);
        assert_eq!((r.errors(), r.translated, r.complete), (0, 0, false));
        assert_eq!(lines_of(&r, Kind::Empty).len(), known().len());
        assert!(lines_of(&r, Kind::Missing).is_empty());
        // What is seen first comes first.
        let at = |s: &str| t.find(&format!("\n{s}\t")).unwrap_or_else(|| panic!("no {s}"));
        assert!(at("Settings") < t.find(GROUPS[1]).unwrap());
        assert!(t.find(GROUPS[1]).unwrap() < t.find(GROUPS[3]).unwrap());
        assert!(template("sw", "a\nb", false, None, None).is_err());
    }

    #[test]
    fn a_template_from_another_language_is_filled_as_its_file_is() {
        let ar = super::super::find("ar").unwrap();
        let r = check("ar", &template("ar", "عربي", true, None, Some(ar)).unwrap());
        assert_eq!((r.errors(), r.translated), (0, known().len()));
    }

    #[test]
    fn every_kind_of_mistake_is_found() {
        let text = "#! name = Kiswahili\nSettings\tMipangilio\nSettings\tMipangilio\nSetings\tMipangilio\nnot a line\n{} of {}\t{}\nCancel\t\nLanguage\n · ETA {}\tETA {}\n";
        let r = check("sw", text);
        assert_eq!(lines_of(&r, Kind::Doubled), [3]);
        assert_eq!(lines_of(&r, Kind::Unknown), [4]);
        assert_eq!(lines_of(&r, Kind::Malformed), [5]);
        assert_eq!(lines_of(&r, Kind::Placeholders), [6]);
        assert_eq!(lines_of(&r, Kind::Empty), [7, 8]);
        assert_eq!(lines_of(&r, Kind::Spaces), [9]);
        assert_eq!((r.errors(), r.translated), (4, 2));
        // The same gaps are errors once the file says it is complete.
        let r = check("sw", &format!("#! status = complete\n{text}"));
        assert!(r.errors() > known().len() - 10);
        assert_eq!(check("sw", "Settings\tMipangilio\n").errors(), 1, "no name");
        assert_eq!(check("Swahili", "#! name = Kiswahili\n").errors(), 1, "no code");
    }
}
