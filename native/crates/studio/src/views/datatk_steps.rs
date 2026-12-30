//! The steps Data prep offers, in words: what each does, what it asks for, how a recorded step
//! reads, what a step would change in the rows as they are, and which steps a table needs.

use std::collections::HashSet;
use std::path::Path;

use modeldive_core::datatk::{frame::Cell, ops, stats, Data, Frame, Recipe};
use modeldive_core::{obj, Json};

use super::draw::short;
use crate::lang::{mark, tr, trf};

/// Which columns a step wants.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Col {
    No,
    /// One column, or every one it can work on.
    Any,
    One,
    /// One column with labels.
    Label,
    /// One column of file paths (`true`: pictures, `false`: sounds).
    Files(bool),
}

pub struct Step {
    pub group: &'static str,
    pub label: &'static str,
    pub about: &'static str,
    pub op: &'static str,
    pub col: Col,
    /// A parameter chosen from a list: its key and (value, words).
    pub pick: Option<(&'static str, &'static [(&'static str, &'static str)])>,
    /// A typed parameter: its key and an example.
    pub text: Option<(&'static str, &'static str)>,
}

const CLEAN: &str = mark("Clean");
const FIND: &str = mark("Find problems");
const CHANGE: &str = mark("Change columns");
const ROWS: &str = mark("Choose rows");

pub const STEPS: [Step; 22] = [
    Step { group: CLEAN, label: mark("Remove repeated rows"), about: mark("A row that appears twice counts twice in training, and may sit in both the training and the test part."), op: "dedup", col: Col::No, pick: Some(("keep", &[("first", mark("Keep the first")), ("last", mark("Keep the last"))])), text: None },
    Step { group: CLEAN, label: mark("Values far from the rest"), about: mark("Numbers far outside the usual range of their column are often typing or measuring mistakes."), op: "outliers", col: Col::Any, pick: Some(("action", &[("remove", mark("Remove their rows")), ("clip", mark("Pull them back into range")), ("flag", mark("Only mark them"))])), text: None },
    Step { group: CLEAN, label: mark("Fill empty cells"), about: mark("Most models cannot read an empty cell. Fill it with a value that changes the column as little as possible."), op: "fill_missing", col: Col::Any, pick: Some(("strategy", &[("median", mark("The middle value")), ("mean", mark("The average")), ("mode", mark("The most common value")), ("knn", mark("From the most similar rows")), ("iterative", mark("Predicted from the other columns"))])), text: None },
    Step { group: CLEAN, label: mark("Drop rows with empty cells"), about: mark("Simple and honest when few rows have empty cells. With many, fill them instead."), op: "drop_missing", col: Col::Any, pick: None, text: None },
    Step { group: CLEAN, label: mark("Tidy text"), about: mark("Removes extra spaces, web page tags and invisible characters."), op: "normalize_text", col: Col::Any, pick: None, text: None },
    Step { group: CLEAN, label: mark("Hide personal details"), about: mark("Finds e-mail addresses, phone and card numbers, and web addresses in text."), op: "pii", col: Col::Any, pick: Some(("action", &[("redact", mark("Replace them")), ("flag", mark("Only mark them")), ("drop_rows", mark("Remove their rows"))])), text: None },
    Step { group: CLEAN, label: mark("Read numbers and dates"), about: mark("Turns columns of text that hold numbers or dates into real numbers and dates."), op: "infer_types", col: Col::No, pick: None, text: None },
    Step { group: FIND, label: mark("Find wrong labels"), about: mark("A label that disagrees with the ten most similar rows is probably wrong."), op: "label_noise", col: Col::Label, pick: Some(("action", &[("flag", mark("Only mark them")), ("remove", mark("Remove their rows"))])), text: None },
    Step { group: FIND, label: mark("Find unusual rows"), about: mark("Rows whose numbers together look unlike the others, even when each number alone looks fine."), op: "anomalies", col: Col::No, pick: Some(("action", &[("flag", mark("Only mark them")), ("remove", mark("Remove their rows"))])), text: None },
    Step { group: FIND, label: mark("Check pictures"), about: mark("Opens every picture and measures its size, sharpness and light."), op: "image_quality", col: Col::Files(true), pick: None, text: None },
    Step { group: FIND, label: mark("Check sounds"), about: mark("Opens every sound and measures its length, noise and loudness."), op: "audio_quality", col: Col::Files(false), pick: None, text: None },
    Step { group: CHANGE, label: mark("Put numbers on one scale"), about: mark("A column of thousands should not drown a column of tenths."), op: "scale", col: Col::Any, pick: Some(("method", &[("standard", mark("Average 0, spread 1")), ("minmax", mark("From 0 to 1")), ("robust", mark("By the middle half")), ("log1p", mark("Logarithm"))])), text: None },
    Step { group: CHANGE, label: mark("Turn words into numbers"), about: mark("A network reads only numbers, so each word becomes one or more of them."), op: "encode", col: Col::One, pick: Some(("method", &[("onehot", mark("A column of 0 and 1 for each word")), ("ordinal", mark("A number for each word")), ("frequency", mark("How common the word is"))])), text: None },
    Step { group: CHANGE, label: mark("New column from a formula"), about: mark("For example a ratio of two columns. Functions such as log1p(x) and year(date) work too."), op: "derive", col: Col::No, pick: None, text: Some(("expr", "ratio = length / width")) },
    Step { group: CHANGE, label: mark("Drop a column"), about: mark("For a column that says nothing, or that gives the answer away."), op: "drop", col: Col::One, pick: None, text: None },
    Step { group: ROWS, label: mark("Keep some rows"), about: mark("Keeps the rows for which the rule is true."), op: "filter", col: Col::No, pick: None, text: Some(("expr", "leaves >= 3 and flower == 'tulip'")) },
    Step { group: ROWS, label: mark("Sort"), about: mark("Puts the rows in the order of one column."), op: "sort", col: Col::One, pick: Some(("descending", &[("false", mark("Smallest first")), ("true", mark("Largest first"))])), text: None },
    Step { group: ROWS, label: mark("Group and sum up"), about: mark("One row for each value of the column, with its other numbers summed up."), op: "group", col: Col::Label, pick: Some(("fn", &[("mean", mark("The average")), ("median", mark("The middle value")), ("sum", mark("The sum")), ("max", mark("The largest"))])), text: None },
    Step { group: ROWS, label: mark("Same number of every label"), about: mark("When one label is much more common, a model learns to say it always."), op: "balance", col: Col::Label, pick: Some(("method", &[("undersample", mark("Remove rows of the common ones")), ("oversample", mark("Repeat rows of the rare ones")), ("smote", mark("Make new rows between the rare ones"))])), text: None },
    Step { group: ROWS, label: mark("Take a part"), about: mark("A number of rows picked by chance, to try things quickly."), op: "sample", col: Col::No, pick: None, text: Some(("n", "50")) },
    Step { group: ROWS, label: mark("Split for training and testing"), about: mark("Adds a column that puts 80% of the rows in train, 10% in val and 10% in test. Judge a model only on rows it never saw."), op: "split", col: Col::No, pick: None, text: None },
    Step { group: ROWS, label: mark("Any other step"), about: mark("Write the step as JSON. The list of steps and what each takes is in the tip."), op: "", col: Col::No, pick: None, text: Some(("json", "{\"op\": \"rename\", \"map\": {\"old\": \"new\"}}")) },
];

fn is_num(d: &Data) -> bool {
    matches!(d, Data::Num(_))
}

/// Number columns that measure something (a step's own marks are left out).
pub fn numbers_of(f: &Frame) -> Vec<String> {
    f.cols.iter().filter(|c| is_num(&c.data)).map(|c| c.name.clone()).collect()
}

/// The column that looks like the label: one called so, else the text column with the fewest
/// different values (2 to 20, each used more than once on average).
pub fn label_of(f: &Frame) -> Option<String> {
    if let Some(l) = modeldive_core::datatk::profile::guess_label(f) {
        return Some(l);
    }
    f.cols
        .iter()
        .filter(|c| matches!(c.data, Data::Str(_)) && c.name != "split" && c.name != "suggested_label")
        .filter_map(|c| {
            let seen: HashSet<String> = (0..c.data.len().min(5000)).filter(|&i| !c.data.is_null(i)).map(|i| c.data.cell(i).text()).collect();
            (2..=20).contains(&seen.len()).then_some(()).filter(|_| c.data.len() >= 2 * seen.len()).map(|_| (seen.len(), c.name.clone()))
        })
        .min_by_key(|x| x.0)
        .map(|x| x.1)
}

/// The step as it would be recorded, from the choices on the form.
pub fn build(step: &Step, column: Option<&str>, pick: usize, text: &str, f: &Frame) -> Result<Json, String> {
    if step.op.is_empty() {
        return Json::parse(text).map_err(|e| trf("This is not a step yet: {}", &[&e]));
    }
    let mut j = obj! {"op" => step.op};
    let one = |c: &str| Json::Array(vec![Json::Str(c.to_string())]);
    match (step.col, column) {
        (Col::No, _) | (Col::Any, None) => {}
        (Col::Any, Some(c)) => j.insert("columns", one(c)),
        (Col::Files(_), Some(c)) => j.insert("column", c),
        (Col::Files(true), None) => return Err(tr("This table has no column of picture files.")),
        (Col::Files(false), None) => return Err(tr("This table has no column of sound files.")),
        (_, None) => return Err(tr("Choose a column.")),
        (_, Some(c)) => match step.op {
            "label_noise" | "balance" => j.insert("label", c),
            "sort" | "group" => j.insert("by", one(c)),
            _ => j.insert("columns", one(c)),
        },
    }
    let value = step.pick.and_then(|(k, all)| all.get(pick).map(|v| (k, v.0)));
    match (step.op, value) {
        ("sort", Some((k, v))) => j.insert(k, v == "true"),
        ("group", Some((_, v))) => {
            let aggs: Vec<Json> = numbers_of(f).into_iter().filter(|c| Some(c.as_str()) != column).map(|c| obj! {"column" => c, "fn" => v}).collect();
            if aggs.is_empty() {
                return Err(tr("There is no column of numbers to sum up."));
            }
            j.insert("aggs", Json::Array(aggs));
        }
        ("outliers", Some((k, v))) => {
            j.insert("method", "iqr");
            j.insert("threshold", 3.0);
            j.insert(k, v);
        }
        ("anomalies", Some((k, v))) => {
            j.insert("method", "isolation_forest");
            j.insert(k, v);
        }
        (_, Some((k, v))) => j.insert(k, v),
        _ => {}
    }
    let t = text.trim();
    match step.op {
        "derive" => {
            // "name = formula", where the formula may hold comparisons of its own.
            let (name, expr) = t.split_once('=').filter(|(n, e)| !n.trim().is_empty() && !e.trim().is_empty() && !e.starts_with('=')).ok_or_else(|| tr("Write a name, = and a formula."))?;
            j.insert("name", name.trim());
            j.insert("expr", expr.trim());
        }
        "filter" if t.is_empty() => return Err(tr("Write a rule about the columns.")),
        "filter" => j.insert("expr", t),
        "sample" => j.insert("n", t.parse::<i64>().ok().filter(|n| *n > 0).ok_or_else(|| tr("Write how many rows to keep."))?),
        "split" => {
            j.insert("method", "random");
            j.insert("ratios", Json::Array(vec![0.8.into(), 0.1.into(), 0.1.into()]));
            j.insert("seed", 0);
        }
        _ => {}
    }
    Ok(j)
}

/// A recorded step in words: "Fill empty cells: the middle value (leaves)".
pub fn words(st: &Json) -> String {
    let op = ops::s(st, "op");
    let Some(step) = STEPS.iter().find(|s| s.op == op && !op.is_empty()) else {
        return match op.as_str() {
            "relabel" => trf("Correct {} labels", &[&st.get("fixes").and_then(Json::as_array).map_or(0, |a| a.len())]),
            "rename" => tr("Rename columns"),
            "validate" => tr("Check the rows against rules"),
            _ => op,
        };
    };
    let mut s = tr(step.label);
    if let Some((k, all)) = step.pick {
        let v = match st.get(k) {
            Some(Json::Bool(b)) => b.to_string(),
            _ => if op == "group" { st.get("aggs").and_then(Json::as_array).and_then(|a| a.first()).map(|a| ops::s(a, "fn")).unwrap_or_default() } else { ops::s(st, k) },
        };
        if let Some((_, w)) = all.iter().find(|x| x.0 == v) {
            s = format!("{s}: {}", tr(w));
        }
    }
    let cols: Vec<String> = match st.get("columns").or(st.get("by")).or(st.get("label")).or(st.get("column")) {
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_str).map(String::from).collect(),
        Some(Json::Str(c)) => vec![c.clone()],
        _ => match op.as_str() {
            "derive" => vec![format!("{} = {}", ops::s(st, "name"), ops::s(st, "expr"))],
            "filter" => vec![ops::s(st, "expr")],
            _ => Vec::new(),
        },
    };
    if !cols.is_empty() {
        s = format!("{s} ({})", cols.join(", "));
    }
    s
}

/// What changed between two frames.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Effect {
    pub before: usize,
    pub after: usize,
    pub added: Vec<String>,
    pub gone: Vec<String>,
    /// Cells with another value, when the rows are the same ones.
    pub cells: usize,
    /// Rows a new yes / no column marks.
    pub marked: Option<usize>,
}

pub fn compare(a: &Frame, b: &Frame) -> Effect {
    let (na, nb) = (a.names(), b.names());
    let mut e = Effect { before: a.rows(), after: b.rows(), ..Default::default() };
    e.added = nb.iter().filter(|c| !na.contains(c)).cloned().collect();
    e.gone = na.iter().filter(|c| !nb.contains(c)).cloned().collect();
    if e.before == e.after {
        for c in na.iter().filter(|c| nb.contains(c)) {
            if let (Ok(x), Ok(y)) = (a.col(c), b.col(c)) {
                e.cells += (0..e.before).filter(|&i| x.data.cell(i).text() != y.data.cell(i).text()).count();
            }
        }
    }
    e.marked = e.added.iter().find_map(|c| match &b.col(c).ok()?.data {
        Data::Bool(v) => Some(v.iter().filter(|x| **x == Some(true)).count()),
        _ => None,
    });
    e
}

impl Effect {
    pub fn sentence(&self) -> String {
        let mut s = Vec::new();
        if self.after < self.before {
            s.push(trf("Removes {} of {} rows; {} stay.", &[&(self.before - self.after), &self.before, &self.after]));
        } else if self.after > self.before {
            s.push(trf("Adds {} rows; there are then {}.", &[&(self.after - self.before), &self.after]));
        }
        if let Some(m) = self.marked {
            s.push(trf("Marks {} of {} rows.", &[&m, &self.after]));
        }
        match self.added.len() {
            0 => {}
            1 => s.push(trf("Adds the column {}.", &[&self.added[0]])),
            n if n <= 4 => s.push(trf("Adds the columns {}.", &[&self.added.join(", ")])),
            n => s.push(trf("Adds {} columns.", &[&n])),
        }
        if !self.gone.is_empty() && self.after >= self.before {
            s.push(trf("Takes away {}.", &[&self.gone.join(", ")]));
        }
        if self.cells > 0 {
            s.push(trf("Changes {} cells.", &[&self.cells]));
        }
        if s.is_empty() {
            return tr("Changes nothing in this table.");
        }
        s.join(" ")
    }
}

/// What `step` would do to `f` (without recording it).
pub fn effect(f: &Frame, step: &Json, base: Option<&Path>) -> Result<Effect, String> {
    let (g, _) = Recipe { source: String::new(), steps: vec![step.clone()] }.apply(f.clone(), base).map_err(|e| e.to_string())?;
    Ok(compare(f, &g))
}

/// Trying the step at once is quick enough to do while the form is filled in.
pub fn quick(step: &Json, rows: usize) -> bool {
    let op = ops::s(step, "op");
    let heavy = matches!(op.as_str(), "label_noise" | "anomalies" | "near_dedup") || matches!(ops::s(step, "strategy").as_str(), "knn" | "iterative") || ops::s(step, "method") == "smote";
    let files = matches!(op.as_str(), "image" | "image_quality" | "image_dedup" | "audio" | "audio_quality" | "audio_features" | "embed_dedup" | "join");
    !files && rows <= if heavy { 2000 } else { 50_000 }
}

/// What is wrong with a table: empty cells, repeated rows, numbers far outside their column.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Faults {
    pub empty: usize,
    pub empty_numbers: usize,
    pub repeated: usize,
    /// (column, how many values) beyond three times the middle half's width.
    pub far: Vec<(String, usize)>,
    /// Columns of numbers that were read as text because of a few words among them.
    pub as_text: Vec<String>,
    /// Columns where one word is written in more than one way ("Tulip", " tulip").
    pub mixed: Vec<String>,
}

pub fn faults(f: &Frame) -> Faults {
    let mut o = Faults { repeated: modeldive_core::datatk::profile::duplicate_rows(f), ..Default::default() };
    for c in &f.cols {
        let n = (0..c.data.len()).filter(|&i| c.data.is_null(i)).count();
        o.empty += n;
        let mut read = None;
        if let Data::Str(v) = &c.data {
            let cells: Vec<&str> = v.iter().flatten().map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
            let nums: Vec<f64> = cells.iter().filter_map(|x| x.parse::<f64>().ok()).collect();
            // The same share that "Read numbers and dates" asks for.
            if !cells.is_empty() && nums.len() as f64 >= 0.95 * cells.len() as f64 {
                o.as_text.push(c.name.clone());
                read = Some(nums);
            } else {
                let raw: std::collections::HashSet<&str> = v.iter().flatten().map(String::as_str).collect();
                let one: std::collections::HashSet<String> = raw.iter().map(|x| x.trim().to_lowercase()).collect();
                if one.len() < raw.len() && one.len() <= 50 {
                    o.mixed.push(c.name.clone());
                }
            }
        }
        if let Data::Num(v) = &c.data {
            o.empty_numbers += n;
            read = Some(v.clone());
        }
        if let Some(v) = read {
            let mut s = stats::finite(&v);
            s.sort_by(f64::total_cmp);
            if s.len() < 8 {
                continue;
            }
            let (a, b) = (stats::quantile(&s, 0.25), stats::quantile(&s, 0.75));
            let k = 3.0 * (b - a);
            let far = s.iter().filter(|x| **x < a - k || **x > b + k).count();
            if far > 0 && b > a {
                o.far.push((c.name.clone(), far));
            }
        }
    }
    o
}

/// What is wrong with one cell of the table, for its picture.
pub const FINE: u8 = 0;
pub const EMPTY: u8 = 1;
pub const REPEATED: u8 = 2;
pub const FAR: u8 = 3;
pub const WORD: u8 = 4;
pub const WAYS: u8 = 5;

/// The table as a field of cells: the rows shown (all of them, or an even sample of a large
/// table) and what is wrong with each of their cells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Field {
    /// The rows shown, by their place in the table.
    pub rows: Vec<usize>,
    /// How many rows the table has.
    pub total: usize,
    pub cols: usize,
    /// One mark for each cell shown, row after row.
    pub marks: Vec<u8>,
    /// What each cell shown holds, as text.
    pub text: Vec<String>,
}

impl Field {
    pub fn mark(&self, row: usize, col: usize) -> u8 {
        self.marks.get(row * self.cols + col).copied().unwrap_or(FINE)
    }
}

/// The cells of at most `most` rows of the table, marked with the same rules `faults` counts by.
pub fn field(f: &Frame, most: usize) -> Field {
    let total = f.rows();
    let most = most.max(1);
    let rows: Vec<usize> = if total <= most { (0..total).collect() } else { (0..most).map(|k| k * total / most).collect() };
    let nc = f.cols.len();
    let mut o = Field { marks: vec![FINE; rows.len() * nc], text: Vec::with_capacity(rows.len() * nc), rows, total, cols: nc };
    // A row is repeated when the same row stands earlier in the table.
    let mut seen = HashSet::new();
    let mut again = vec![false; total];
    for (i, a) in again.iter_mut().enumerate() {
        *a = !seen.insert(f.row_hash(i, &[]));
    }
    for (k, &i) in o.rows.iter().enumerate() {
        for (c, col) in f.cols.iter().enumerate() {
            o.text.push(col.data.cell(i).text());
            if again[i] {
                o.marks[k * nc + c] = REPEATED;
            }
        }
    }
    for (c, col) in f.cols.iter().enumerate() {
        let mut read: Option<Vec<f64>> = None;
        let mut words = false;
        let mut best: std::collections::HashMap<String, String> = Default::default();
        if let Data::Str(v) = &col.data {
            let cells: Vec<&str> = v.iter().flatten().map(|x| x.trim()).filter(|x| !x.is_empty()).collect();
            let nums = cells.iter().filter(|x| x.parse::<f64>().is_ok()).count();
            if !cells.is_empty() && nums as f64 >= 0.95 * cells.len() as f64 {
                words = true;
                read = Some(v.iter().map(|x| x.as_deref().and_then(|x| x.trim().parse::<f64>().ok()).unwrap_or(f64::NAN)).collect());
            } else {
                // The commonest way a word is written is the right one; the others are marked.
                let mut count: std::collections::HashMap<&str, usize> = Default::default();
                for x in v.iter().flatten() {
                    *count.entry(x.as_str()).or_default() += 1;
                }
                let one: HashSet<String> = count.keys().map(|x| x.trim().to_lowercase()).collect();
                if one.len() < count.len() && one.len() <= 50 {
                    let mut by: Vec<(&str, usize)> = count.into_iter().collect();
                    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
                    for (raw, _) in by {
                        best.entry(raw.trim().to_lowercase()).or_insert_with(|| raw.to_string());
                    }
                }
            }
        }
        if let Data::Num(v) = &col.data {
            read = Some(v.clone());
        }
        let mut bounds = None;
        if let Some(v) = &read {
            let mut s = stats::finite(v);
            s.sort_by(f64::total_cmp);
            if s.len() >= 8 {
                let (a, b) = (stats::quantile(&s, 0.25), stats::quantile(&s, 0.75));
                if b > a {
                    bounds = Some((a - 3.0 * (b - a), b + 3.0 * (b - a)));
                }
            }
        }
        for (k, &i) in o.rows.iter().enumerate() {
            let m = &mut o.marks[k * nc + c];
            if col.data.is_null(i) {
                *m = EMPTY;
                continue;
            }
            let x = read.as_ref().map_or(f64::NAN, |v| v[i]);
            if let Data::Str(v) = &col.data {
                let raw = v[i].as_deref().unwrap_or("");
                if words && !raw.trim().is_empty() && x.is_nan() {
                    *m = WORD;
                } else if best.get(&raw.trim().to_lowercase()).is_some_and(|b| b != raw) {
                    *m = WAYS;
                }
            }
            if bounds.is_some_and(|(lo, hi)| x < lo || x > hi) {
                *m = FAR;
            }
        }
    }
    o
}

impl Faults {
    pub fn none(&self) -> bool {
        self.empty == 0 && self.repeated == 0 && self.far.is_empty() && self.as_text.is_empty() && self.mixed.is_empty()
    }
    pub fn sentence(&self, rows: usize, cols: usize) -> String {
        let mut s = trf("{} rows and {} columns.", &[&rows, &cols]);
        if self.none() {
            return format!("{s} {}", tr("No empty cells, no repeated rows and no number far from the rest."));
        }
        let mut bad = Vec::new();
        if self.repeated > 0 {
            bad.push(trf("Repeated rows: {}.", &[&self.repeated]));
        }
        if self.empty > 0 {
            bad.push(trf("Empty cells: {}.", &[&self.empty]));
        }
        if !self.far.is_empty() {
            bad.push(trf("Numbers far from the rest: {} (in {}).", &[&self.far.iter().map(|x| x.1).sum::<usize>(), &self.far.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")]));
        }
        if !self.as_text.is_empty() {
            bad.push(trf("Numbers mixed with words: {}.", &[&self.as_text.join(", ")]));
        }
        if !self.mixed.is_empty() {
            bad.push(trf("One word written in several ways: {}.", &[&self.mixed.join(", ")]));
        }
        s.push(' ');
        s.push_str(&bad.join(" "));
        s
    }
    /// The steps that mend these faults, in the order that works: numbers read as numbers and
    /// words written one way, so that repeats are seen, then repeats, then wrong numbers, then the empty cells (so that a wrong number does not decide what fills them).
    pub fn mend(&self) -> Vec<Json> {
        let mut s = Vec::new();
        if !self.as_text.is_empty() {
            s.push(obj! {"op" => "infer_types"});
        }
        if !self.mixed.is_empty() {
            s.push(obj! {"op" => "normalize_text", "ops" => Json::Array(vec!["trim".into(), "lower".into()]), "columns" => Json::Array(self.mixed.iter().map(|x| Json::Str(x.clone())).collect())});
        }
        if self.repeated > 0 {
            s.push(obj! {"op" => "dedup", "keep" => "first"});
        }
        if !self.far.is_empty() {
            s.push(obj! {"op" => "outliers", "method" => "iqr", "threshold" => 3.0, "action" => "remove", "columns" => Json::Array(self.far.iter().map(|x| Json::Str(x.0.clone())).collect())});
        }
        if self.empty_numbers > 0 || !self.as_text.is_empty() {
            s.push(obj! {"op" => "fill_missing", "strategy" => "median"});
        }
        if self.empty > self.empty_numbers {
            s.push(obj! {"op" => "drop_missing"});
        }
        s
    }
}

/// The number of a row that is furthest from its column's middle half: (column, value, middle).
pub fn stands_out(f: &Frame, row: usize) -> Option<(String, f64, f64)> {
    f.cols
        .iter()
        .filter_map(|c| {
            let Data::Num(v) = &c.data else { return None };
            let x = *v.get(row)?;
            let mut s = stats::finite(v);
            s.sort_by(f64::total_cmp);
            if !x.is_finite() || s.len() < 4 {
                return None;
            }
            let (a, m, b) = (stats::quantile(&s, 0.25), stats::quantile(&s, 0.5), stats::quantile(&s, 0.75));
            Some(((x - m).abs() / (b - a).max(1e-9), c.name.clone(), x, m))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|x| (x.1, x.2, x.3))
}

/// A cell as the tables show it.
pub fn shown(c: Cell, most: usize) -> String {
    match c {
        Cell::Num(v) => modeldive_core::datatk::frame::fmt_num((v * 1e6).round() / 1e6),
        Cell::Null => tr("empty"),
        other => super::super::depth_parts::short(&other.text(), most),
    }
}

/// One sentence about a drawn chart, from the rows it shows.
pub fn chart_words(kind: &str, x: Option<&[f64]>, y: Option<&[f64]>, names: (&str, &str), empty: usize) -> String {
    let middle = |v: &[f64], name: &str| {
        let mut s = stats::finite(v);
        s.sort_by(f64::total_cmp);
        if s.is_empty() {
            return trf("{} holds no numbers.", &[&name]);
        }
        trf("{}: half of the values lie between {} and {}, and the middle one is {}.", &[&name, &short(stats::quantile(&s, 0.25)), &short(stats::quantile(&s, 0.75)), &short(stats::quantile(&s, 0.5))])
    };
    match (kind, x, y) {
        ("histogram" | "kde" | "ecdf" | "qq", Some(x), _) => middle(x, names.0),
        ("box" | "violin", _, Some(y)) => middle(y, names.1),
        ("scatter", Some(x), Some(y)) => {
            let r = pearson(x, y);
            if !r.is_finite() {
                return tr("Choose two columns of numbers.");
            }
            let how = match r.abs() {
                a if a < 0.2 => tr("They hardly move together."),
                a if a < 0.6 => tr("They move together a little."),
                _ => tr("They move together closely."),
            };
            trf("{} Correlation {} (0 is no link, 1 or -1 is a straight line).", &[&how, &format!("{r:.2}")])
        }
        ("missingness", ..) => trf("Empty cells: {}. Each row is a line; a gap is an empty cell.", &[&empty]),
        ("heatmap", ..) => tr("How closely each pair of columns moves together: 0 is no link, 1 or -1 is a straight line."),
        ("pair", ..) => tr("Every pair of number columns against each other."),
        ("bar", ..) => tr("How many rows have each value."),
        ("timeseries", ..) => tr("The values in the order of the rows, or of the dates."),
        ("parallel", ..) => tr("Each row is a line across every number column. Drag along an axis to choose rows."),
        ("sankey", ..) => tr("How the rows flow from the values of one column to those of the next."),
        _ => String::new(),
    }
}

pub fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let p: Vec<(f64, f64)> = x.iter().zip(y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (*a, *b)).collect();
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for (u, v) in p {
        a += (u - mx) * (v - my);
        b += (u - mx).powi(2);
        c += (v - my).powi(2);
    }
    a / (b * c).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messy() -> Frame {
        modeldive_core::datatk::frame::read(&crate::practice_data::path("messy.csv").unwrap(), 1000, &|_, _| true).unwrap()
    }

    #[test]
    fn a_table_is_read_and_mended() {
        let rows: Vec<Json> = (0..12).map(|i| obj! {"a" => if i == 5 { 900.0 } else { i as f64 }, "b" => if i % 2 == 0 { "x" } else { "y" }}).chain([obj! {"a" => 3.0, "b" => "y"}, obj! {"a" => Json::Null, "b" => "y"}]).collect();
        let f = Frame::from_rows(&rows);
        let bad = faults(&f);
        assert_eq!((bad.empty, bad.repeated, bad.far.clone()), (1, 1, vec![("a".to_string(), 1)]));
        let (g, _) = Recipe { source: String::new(), steps: bad.mend() }.apply(f.clone(), None).unwrap();
        // One repeat and one wrong number gone; the empty cell holds the middle of the 11 left.
        assert_eq!(g.rows(), 12);
        assert!(faults(&g).none());
        let mut left: Vec<f64> = (0..12).filter(|i| *i != 5).map(f64::from).collect();
        left.sort_by(f64::total_cmp);
        assert_eq!(g.col("a").unwrap().data.to_f64()[11], left[5]);
        assert_eq!(stands_out(&f, 5).unwrap().0, "a");
    }

    #[test]
    fn the_practice_table_has_every_fault_and_the_suggested_steps_mend_them() {
        let f = messy();
        let bad = faults(&f);
        assert!(bad.empty > 0 && bad.repeated > 0 && !bad.far.is_empty(), "{bad:?}");
        let (g, _) = Recipe { source: String::new(), steps: bad.mend() }.apply(f.clone(), None).unwrap();
        assert_eq!((faults(&g).empty, faults(&g).repeated), (0, 0));
        // "five" among the leaves and "n/a" among the widths; " Tulip" beside "tulip".
        assert_eq!((bad.as_text.clone(), bad.mixed.clone()), (vec!["petal_width_cm".to_string(), "leaves".to_string()], vec!["flower".to_string()]));
        assert!(["petal_width_cm", "leaves"].iter().all(|c| matches!(g.col(c).unwrap().data, Data::Num(_))));
        let Data::Str(v) = &g.col("flower").unwrap().data else { panic!("the label is words") };
        let kinds: std::collections::BTreeSet<&str> = v.iter().flatten().map(String::as_str).collect();
        assert_eq!(kinds.into_iter().collect::<Vec<_>>(), ["daisy", "poppy", "tulip"]);
        assert_eq!(label_of(&f).as_deref(), Some("flower"));
    }

    #[test]
    fn every_step_builds_runs_and_says_what_it_does() {
        let f = messy();
        for s in &STEPS {
            let text = match s.op {
                "derive" => "ratio = petal_length_cm / petal_width_cm",
                "" => "{\"op\":\"rename\",\"map\":{\"leaves\":\"leaf_count\"}}",
                _ => s.text.map_or("", |t| t.1),
            };
            if let Col::Files(_) = s.col {
                assert!(build(s, None, 0, text, &f).is_err());
                continue;
            }
            let column = match s.col {
                Col::One | Col::Label => Some("flower"),
                _ => None,
            };
            for k in 0..s.pick.map_or(1, |p| p.1.len()) {
                let j = build(s, column, k, text, &f).unwrap();
                let e = effect(&f, &j, None).unwrap_or_else(|e| panic!("{} {k}: {e}", s.label));
                assert_eq!(e.before, f.rows());
                assert!(!words(&j).is_empty() && !e.sentence().is_empty());
            }
        }
    }

    #[test]
    fn an_effect_counts_rows_columns_and_cells() {
        let a = Frame::from_rows(&[obj! {"x" => 1.0, "y" => "p"}, obj! {"x" => 2.0, "y" => "q"}]);
        let b = Frame::from_rows(&[obj! {"x" => 1.0, "y" => "p", "z" => true}, obj! {"x" => 5.0, "y" => "q", "z" => false}]);
        let e = compare(&a, &b);
        assert_eq!((e.cells, e.added.clone(), e.marked), (1, vec!["z".to_string()], Some(1)));
        assert_eq!(compare(&a, &a.head(1)).after, 1);
        assert!((pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-12);
        // By hand: cov 1, var 2 and 2.
        assert!((pearson(&[1.0, 2.0, 3.0], &[1.0, 3.0, 2.0]) - 0.5).abs() < 1e-12);
    }
}
