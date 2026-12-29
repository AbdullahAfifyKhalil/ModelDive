//! CLI: `modeldive lang`: the languages of the interface, and the tools to add one.
//! For translators the way is described in `docs/translating.md`.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::lang::{self, check::{self, Kind}, file};

use crate::CliOut;

pub(crate) const USAGE: &str = "\
Usage:
  modeldive lang list [--json]    Every language, and how much of the app it translates
  modeldive lang new CODE --name NAME [--rtl] [--from CODE] [--speech TAG] [--out FILE|FOLDER]
                                  Write a file to fill in, with every English text
                                  (--from: start from another language's translations;
                                  without --out: in the folder where the app looks for it)
  modeldive lang check FILE|CODE [--all] [--json]
                                  Find mistakes and what is missing (exit code 1 if there are errors)
";

/// The arguments that are not flags or their values, and the value of a flag.
struct Args<'a>(&'a [String]);

impl<'a> Args<'a> {
    fn value(&self, flag: &str) -> Result<Option<&'a str>> {
        match self.0.iter().position(|a| a == flag) {
            Some(i) => self.0.get(i + 1).map(|v| Some(v.as_str())).ok_or_else(|| Error::new(format!("{flag} requires a value"))),
            None => Ok(None),
        }
    }

    fn has(&self, flag: &str) -> bool {
        self.0.iter().any(|a| a == flag)
    }

    fn plain(&self) -> Vec<&'a str> {
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(a) = self.0.get(i) {
            match a.as_str() {
                "--name" | "--from" | "--speech" | "--out" => i += 1,
                a if a.starts_with("--") => {}
                a => out.push(a),
            }
            i += 1;
        }
        out
    }
}

pub(crate) fn run(args: &[String]) -> Result<CliOut> {
    let args = Args(&args[1..]);
    match args.plain()[..] {
        [] | ["list"] => Ok(list(args.has("--json"))),
        ["new", code] => new(code, &args),
        ["check", which] => check(which, args.has("--all"), args.has("--json")),
        _ => Err(Error::new(USAGE)),
    }
}

/// The share of texts translated; 100 only when none is missing.
fn percent(translated: usize, total: usize) -> usize {
    translated * 100 / total.max(1)
}

fn list(json: bool) -> CliOut {
    let origin = |l: &lang::Language| match (l.is_built_in(), l.has_own_file()) {
        (true, false) => "built in",
        (true, true) => "built in, with your changes",
        (false, _) => "your file",
    };
    if json {
        let languages = lang::languages().iter().map(|l| {
            let (translated, total) = l.share();
            obj! { "code" => l.code, "name" => l.native, "direction" => if l.rtl { "rtl" } else { "ltr" }, "translated" => translated, "total" => total, "built_in" => l.is_built_in(), "own_file" => l.has_own_file() }
        });
        return CliOut::Json(obj! {
            "languages" => Json::Array(languages.collect()),
            "folder" => lang::own_dir().display().to_string(),
            "refused" => Json::Array(lang::refused().iter().map(|p| p.as_str().into()).collect()),
        });
    }
    let mut out = String::new();
    for l in lang::languages() {
        let (translated, total) = l.share();
        // The name last: its width on the screen is not known.
        let _ = writeln!(out, "{:<9}{:>4}%  {:<28} {}", l.code, percent(translated, total), origin(l), l.native);
    }
    let _ = writeln!(out, "\nYour own language files: {}", lang::own_dir().display());
    for p in lang::refused() {
        let _ = writeln!(out, "Not used: {p}");
    }
    CliOut::Raw(out)
}

fn new(code: &str, args: &Args) -> Result<CliOut> {
    if !file::valid_code(code) {
        return Err(Error::new(format!("{code:?} is not a language code; it should look like sw, fil or pt-PT")));
    }
    let name = args.value("--name")?.ok_or_else(|| Error::new("--name requires a value: the language's own name for itself, such as --name \"Kiswahili\""))?;
    let from = match args.value("--from")? {
        Some("en") | None => None,
        Some(c) => Some(lang::find(c).ok_or_else(|| Error::new(format!("--from: no language called {c} (see: modeldive lang list)")))?),
    };
    let rtl = args.has("--rtl") || from.is_some_and(|l| l.rtl);
    let text = check::template(code, name, rtl, args.value("--speech")?, from).map_err(Error::new)?;
    let path = match args.value("--out")?.map(PathBuf::from) {
        Some(p) if p.is_dir() => p.join(format!("{code}.tsv")),
        Some(p) => p,
        None => {
            if lang::languages().iter().any(|l| l.code == code && l.is_built_in()) {
                return Err(Error::new(format!("ModelDive already speaks {code}. To change some of its lines, write only those in {}", lang::own_dir().join(format!("{code}.tsv")).display())));
            }
            std::fs::create_dir_all(lang::own_dir())?;
            lang::own_dir().join(format!("{code}.tsv"))
        }
    };
    // Never over someone's work.
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => Error::new(format!("{} is there already", path.display())),
        _ => Error::new(format!("{}: {e}", path.display())),
    })?;
    f.write_all(text.as_bytes())?;
    Ok(CliOut::Raw(format!(
        "Written: {}\n\nOpen it in a text editor and write your translations after the tab in each line.\nSee them: start ModelDive again and choose {name} in Settings.\nCheck them: modeldive lang check {}\n",
        path.display(),
        if path.parent() == Some(&lang::own_dir()) { code.to_string() } else { format!("\"{}\"", path.display()) },
    )))
}

/// The file `which` names: a path, or the code of a language with a file of one's own.
fn file_of(which: &str) -> Option<PathBuf> {
    let own = lang::own_dir().join(format!("{which}.tsv"));
    if file::valid_code(which) && own.is_file() {
        return Some(own);
    }
    Some(PathBuf::from(which)).filter(|p| p.exists())
}

fn check(which: &str, all: bool, json: bool) -> Result<CliOut> {
    let (report, place) = match (file_of(which), lang::find(which)) {
        (Some(path), _) => {
            let code = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let text = lang::read_file(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
            (check::check(&code, &text), path.display().to_string())
        }
        (None, Some(l)) if l.code != "en" => {
            // Inside the app there are no lines to point at: the texts are checked as a file.
            let text = check::template(l.code, l.native, l.rtl, Some(l.tag), Some(l)).map_err(Error::new)?;
            let mut r = check::check(l.code, &text);
            r.complete = l.complete;
            r.findings.iter_mut().for_each(|f| f.line = 0);
            (r, "built in".to_string())
        }
        _ => return Err(Error::new(format!("{which}: no such file or language{}", if Path::new(which).extension().is_some() { "" } else { " (see: modeldive lang list)" }))),
    };
    let errors = report.errors();
    if json {
        let findings = report.findings.iter().map(|f| obj! { "kind" => f.kind.id(), "error" => report.is_error(f.kind), "line" => if f.line > 0 { Json::from(f.line) } else { Json::Null }, "text" => f.text.clone() });
        println!("{}", obj! {
            "code" => report.code.clone(), "name" => report.name.clone().map_or(Json::Null, Json::from), "file" => place, "complete" => report.complete,
            "translated" => report.translated, "total" => report.total, "errors" => errors, "findings" => Json::Array(findings.collect()),
        }.to_pretty());
    } else {
        print!("{}", in_words(&report, &place, all));
    }
    if errors > 0 {
        return Err(Error::new(format!("{errors} to repair")));
    }
    Ok(CliOut::Silent)
}

fn in_words(r: &check::Report, place: &str, all: bool) -> String {
    let mut out = format!("{} ({place})\n{} of {} texts translated ({}%)\n", r.name.as_deref().unwrap_or(&r.code), r.translated, r.total, percent(r.translated, r.total));
    let (errors, notes): (Vec<Kind>, Vec<Kind>) = Kind::ALL.into_iter().partition(|k| r.is_error(*k));
    let mut cut = false;
    for (word, kinds, show) in [("ERROR", errors, 20), ("Look at", notes, 5)] {
        for kind in kinds {
            let found: Vec<_> = r.findings.iter().filter(|f| f.kind == kind).collect();
            if found.is_empty() {
                continue;
            }
            let _ = writeln!(out, "\n{word}: {} ({})", kind.title(), found.len());
            let show = if all { found.len() } else { show };
            for f in found.iter().take(show) {
                let line = if f.line > 0 { format!("line {}: ", f.line) } else { String::new() };
                let _ = writeln!(out, "  {line}{}", file::escape(&f.text));
            }
            if found.len() > show {
                cut = true;
                let _ = writeln!(out, "  … and {} more", found.len() - show);
            }
        }
    }
    if cut {
        out.push_str("\n(--all shows every line)\n");
    }
    if r.errors() == 0 {
        out.push_str("\nNo errors.\n");
    }
    out
}
