//! A column-oriented table for the data toolkit: numbers as `f64` (NaN = missing), text,
//! booleans and times (seconds since 1970-01-01 UTC, NaN = missing). Read from CSV / TSV /
//! JSONL / JSON / Parquet / Arrow, whole or in chunks, and written back as CSV or JSONL.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use crate::datasets::{self, csv};
use crate::{bail, Error, Json, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    Num(Vec<f64>),
    Str(Vec<Option<String>>),
    Bool(Vec<Option<bool>>),
    /// Seconds since 1970-01-01 00:00:00 UTC.
    Time(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    pub name: String,
    pub data: Data,
}

/// One cell, borrowed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cell<'a> {
    Null,
    Num(f64),
    Str(&'a str),
    Bool(bool),
    Time(f64),
}

impl Cell<'_> {
    pub fn num(&self) -> Option<f64> {
        match *self {
            Cell::Num(v) | Cell::Time(v) => Some(v),
            Cell::Bool(b) => Some(b as u8 as f64),
            Cell::Str(s) => s.trim().parse().ok(),
            Cell::Null => None,
        }
    }
    pub fn text(&self) -> String {
        match *self {
            Cell::Null => String::new(),
            Cell::Num(v) => fmt_num(v),
            Cell::Str(s) => s.to_string(),
            Cell::Bool(b) => if b { "True".into() } else { "False".into() },
            Cell::Time(t) => fmt_time(t),
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Cell::Null)
    }
}

/// Numbers as pandas prints them in a CSV: whole numbers without ".0" when the column is whole.
pub fn fmt_num(v: f64) -> String {
    if v.is_nan() {
        return String::new();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    format!("{v}")
}

impl Data {
    pub fn len(&self) -> usize {
        match self {
            Data::Num(v) | Data::Time(v) => v.len(),
            Data::Str(v) => v.len(),
            Data::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn kind(&self) -> &'static str {
        match self {
            Data::Num(v) => {
                if v.iter().all(|x| x.is_nan() || (x.fract() == 0.0 && x.abs() < 9.0e15)) {
                    "integer"
                } else {
                    "float"
                }
            }
            Data::Str(_) => "text",
            Data::Bool(_) => "boolean",
            Data::Time(_) => "datetime",
        }
    }
    pub fn cell(&self, i: usize) -> Cell<'_> {
        match self {
            Data::Num(v) => {
                let x = v[i];
                if x.is_nan() { Cell::Null } else { Cell::Num(x) }
            }
            Data::Time(v) => {
                let x = v[i];
                if x.is_nan() { Cell::Null } else { Cell::Time(x) }
            }
            Data::Str(v) => v[i].as_deref().map_or(Cell::Null, Cell::Str),
            Data::Bool(v) => v[i].map_or(Cell::Null, Cell::Bool),
        }
    }
    pub fn is_null(&self, i: usize) -> bool {
        match self {
            Data::Num(v) | Data::Time(v) => v[i].is_nan(),
            Data::Str(v) => v[i].is_none(),
            Data::Bool(v) => v[i].is_none(),
        }
    }
    /// The rows at these indices, in this order.
    pub fn take(&self, idx: &[usize]) -> Data {
        match self {
            Data::Num(v) => Data::Num(idx.iter().map(|&i| v[i]).collect()),
            Data::Time(v) => Data::Time(idx.iter().map(|&i| v[i]).collect()),
            Data::Str(v) => Data::Str(idx.iter().map(|&i| v[i].clone()).collect()),
            Data::Bool(v) => Data::Bool(idx.iter().map(|&i| v[i]).collect()),
        }
    }
    /// The same type with n missing values.
    pub fn nulls_like(&self, n: usize) -> Data {
        match self {
            Data::Num(_) => Data::Num(vec![f64::NAN; n]),
            Data::Time(_) => Data::Time(vec![f64::NAN; n]),
            Data::Str(_) => Data::Str(vec![None; n]),
            Data::Bool(_) => Data::Bool(vec![None; n]),
        }
    }
    /// Rows by index where `None` means a missing value.
    pub fn take_opt(&self, idx: &[Option<usize>]) -> Data {
        match self {
            Data::Num(v) => Data::Num(idx.iter().map(|i| i.map_or(f64::NAN, |i| v[i])).collect()),
            Data::Time(v) => Data::Time(idx.iter().map(|i| i.map_or(f64::NAN, |i| v[i])).collect()),
            Data::Str(v) => Data::Str(idx.iter().map(|i| i.and_then(|i| v[i].clone())).collect()),
            Data::Bool(v) => Data::Bool(idx.iter().map(|i| i.and_then(|i| v[i])).collect()),
        }
    }
    pub fn append(&mut self, other: Data) {
        match (self, other) {
            (Data::Num(a), Data::Num(b)) | (Data::Time(a), Data::Time(b)) => a.extend(b),
            (Data::Str(a), Data::Str(b)) => a.extend(b),
            (Data::Bool(a), Data::Bool(b)) => a.extend(b),
            (me, other) => {
                // Different types in two chunks: fall back to text.
                let mut a = me.to_text();
                a.extend(other.to_text());
                *me = Data::Str(a);
            }
        }
    }
    pub fn to_text(&self) -> Vec<Option<String>> {
        (0..self.len()).map(|i| { let c = self.cell(i); (!c.is_null()).then(|| c.text()) }).collect()
    }
    /// Values as numbers (text parsed; NaN where missing or not a number).
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            Data::Num(v) | Data::Time(v) => v.clone(),
            _ => (0..self.len()).map(|i| self.cell(i).num().unwrap_or(f64::NAN)).collect(),
        }
    }
    pub fn as_num(&self) -> Option<&[f64]> {
        match self {
            Data::Num(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Frame {
    pub cols: Vec<Column>,
}

impl Frame {
    pub fn new(cols: Vec<Column>) -> Frame {
        Frame { cols }
    }
    pub fn rows(&self) -> usize {
        self.cols.first().map_or(0, |c| c.data.len())
    }
    pub fn names(&self) -> Vec<String> {
        self.cols.iter().map(|c| c.name.clone()).collect()
    }
    pub fn index(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|c| c.name == name)
    }
    pub fn col(&self, name: &str) -> Result<&Column> {
        self.cols.iter().find(|c| c.name == name).ok_or_else(|| Error::new(format!("No column named \"{name}\" (columns: {})", self.names().join(", "))))
    }
    pub fn col_mut(&mut self, name: &str) -> Result<&mut Column> {
        let names = self.names().join(", ");
        self.cols.iter_mut().find(|c| c.name == name).ok_or_else(|| Error::new(format!("No column named \"{name}\" (columns: {names})")))
    }
    /// Put a column in, replacing one of the same name in place.
    pub fn set(&mut self, name: &str, data: Data) {
        match self.cols.iter_mut().find(|c| c.name == name) {
            Some(c) => c.data = data,
            None => self.cols.push(Column { name: name.to_string(), data }),
        }
    }
    pub fn take(&self, idx: &[usize]) -> Frame {
        Frame { cols: self.cols.iter().map(|c| Column { name: c.name.clone(), data: c.data.take(idx) }).collect() }
    }
    /// Keep rows where `keep` is true.
    pub fn filter(&self, keep: &[bool]) -> Frame {
        let idx: Vec<usize> = keep.iter().enumerate().filter(|(_, &k)| k).map(|(i, _)| i).collect();
        self.take(&idx)
    }
    pub fn head(&self, n: usize) -> Frame {
        let idx: Vec<usize> = (0..n.min(self.rows())).collect();
        self.take(&idx)
    }
    /// Stack another frame's rows under this one (columns matched by name; missing ones empty).
    pub fn append(&mut self, other: Frame) {
        let n = self.rows();
        if self.cols.is_empty() {
            *self = other;
            return;
        }
        let m = other.rows();
        let mut other = other;
        for c in &mut self.cols {
            match other.cols.iter().position(|o| o.name == c.name) {
                Some(j) => {
                    let o = other.cols.remove(j);
                    c.data.append(o.data);
                }
                None => {
                    let pad = c.data.nulls_like(m);
                    c.data.append(pad);
                }
            }
        }
        for o in other.cols {
            let mut d = o.data.nulls_like(n);
            d.append(o.data);
            self.cols.push(Column { name: o.name, data: d });
        }
    }
    /// A 64-bit hash of a row over some columns (all when empty), for duplicates and groups.
    pub fn row_hash(&self, i: usize, cols: &[usize]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h ^= x as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let all: Vec<usize>;
        let cols = if cols.is_empty() {
            all = (0..self.cols.len()).collect();
            &all
        } else {
            cols
        };
        for &c in cols {
            match self.cols[c].data.cell(i) {
                Cell::Null => eat(&[0]),
                Cell::Num(v) | Cell::Time(v) => {
                    eat(&[1]);
                    eat(&v.to_bits().to_le_bytes())
                }
                Cell::Str(s) => {
                    eat(&[2]);
                    eat(s.as_bytes());
                    eat(&[0xff])
                }
                Cell::Bool(b) => eat(&[3, b as u8]),
            }
        }
        h
    }
    /// Rows as JSON objects.
    pub fn to_rows(&self, limit: usize) -> Vec<Json> {
        (0..self.rows().min(limit))
            .map(|i| {
                let mut o = Json::object();
                for c in &self.cols {
                    o.insert(c.name.clone(), cell_json(c.data.cell(i)));
                }
                o
            })
            .collect()
    }
    /// From JSON rows (objects); nested values become their JSON text.
    pub fn from_rows(rows: &[Json]) -> Frame {
        let mut b = Builder::default();
        for r in rows {
            b.push_json(r);
        }
        b.finish()
    }
    pub fn to_csv(&self) -> String {
        let mut out = String::new();
        self.write_csv(&mut out, true);
        out
    }
    pub fn write_csv(&self, out: &mut String, header: bool) {
        if header {
            csv::write_record(out, &self.names());
        }
        let mut fields = vec![String::new(); self.cols.len()];
        for i in 0..self.rows() {
            for (f, c) in fields.iter_mut().zip(&self.cols) {
                *f = c.data.cell(i).text();
            }
            csv::write_record(out, &fields);
        }
    }
    pub fn write_jsonl(&self, out: &mut String) {
        for r in self.to_rows(usize::MAX) {
            out.push_str(&r.to_compact());
            out.push('\n');
        }
    }
    /// Write to a file by its extension (.csv, .tsv, .jsonl / .json).
    pub fn save(&self, path: &Path) -> Result<()> {
        let e = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let mut out = String::new();
        match e.as_str() {
            "jsonl" | "ndjson" | "json" => self.write_jsonl(&mut out),
            "csv" | "txt" | "" => self.write_csv(&mut out, true),
            "tsv" => {
                self.write_csv(&mut out, true);
                out = out.lines().map(|l| l.replace(',', "\t")).collect::<Vec<_>>().join("\n") + "\n";
            }
            "parquet" | "pq" | "arrow" | "feather" | "ipc" | "tar" => return super::export::save(self, path, &[], 1000).map(|_| ()),
            other => bail!("Cannot write .{other} files from the toolkit (use .csv, .jsonl, .parquet, .arrow or .tar)"),
        }
        std::fs::write(path, out).map_err(|e| Error::new(format!("Could not write {}: {e}", path.display())))
    }
}

pub fn cell_json(c: Cell) -> Json {
    match c {
        Cell::Null => Json::Null,
        Cell::Num(v) => {
            if v.fract() == 0.0 && v.abs() < 9.0e15 { Json::Int(v as i64) } else { Json::Float(v) }
        }
        Cell::Str(s) => Json::Str(s.to_string()),
        Cell::Bool(b) => Json::Bool(b),
        Cell::Time(t) => Json::Str(fmt_time(t)),
    }
}

// ---------------------------------------------------------------------------------------------
// Building columns from values of unknown type

#[derive(Debug, Clone)]
enum Acc {
    Empty(usize),
    Num(Vec<f64>),
    Bool(Vec<Option<bool>>),
    Str(Vec<Option<String>>),
}

impl Acc {
    fn len(&self) -> usize {
        match self {
            Acc::Empty(n) => *n,
            Acc::Num(v) => v.len(),
            Acc::Bool(v) => v.len(),
            Acc::Str(v) => v.len(),
        }
    }
    fn as_str_vec(&mut self) -> &mut Vec<Option<String>> {
        let s: Vec<Option<String>> = match self {
            Acc::Empty(n) => vec![None; *n],
            Acc::Num(v) => v.iter().map(|&x| (!x.is_nan()).then(|| fmt_num(x))).collect(),
            Acc::Bool(v) => v.iter().map(|b| b.map(|b| if b { "True".to_string() } else { "False".to_string() })).collect(),
            Acc::Str(_) => {
                let Acc::Str(v) = self else { unreachable!() };
                return v;
            }
        };
        *self = Acc::Str(s);
        let Acc::Str(v) = self else { unreachable!() };
        v
    }
    fn push_null(&mut self) {
        match self {
            Acc::Empty(n) => *n += 1,
            Acc::Num(v) => v.push(f64::NAN),
            Acc::Bool(v) => v.push(None),
            Acc::Str(v) => v.push(None),
        }
    }
    fn push_num(&mut self, x: f64) {
        match self {
            Acc::Empty(n) => {
                let mut v = vec![f64::NAN; *n];
                v.push(x);
                *self = Acc::Num(v);
            }
            Acc::Num(v) => v.push(x),
            _ => self.as_str_vec().push(Some(fmt_num(x))),
        }
    }
    fn push_bool(&mut self, b: bool) {
        match self {
            Acc::Empty(n) => {
                let mut v = vec![None; *n];
                v.push(Some(b));
                *self = Acc::Bool(v);
            }
            Acc::Bool(v) => v.push(Some(b)),
            _ => self.as_str_vec().push(Some(if b { "True".into() } else { "False".into() })),
        }
    }
    fn push_str(&mut self, s: String) {
        self.as_str_vec().push(Some(s));
    }
    fn finish(self) -> Data {
        match self {
            Acc::Empty(n) => Data::Num(vec![f64::NAN; n]),
            Acc::Num(v) => Data::Num(v),
            Acc::Bool(v) => Data::Bool(v),
            Acc::Str(v) => Data::Str(v),
        }
    }
}

/// Builds a frame row by row from typed values; a column holding numbers then text becomes text.
#[derive(Default)]
pub struct Builder {
    names: Vec<String>,
    index: HashMap<String, usize>,
    accs: Vec<Acc>,
    rows: usize,
}

impl Builder {
    fn slot(&mut self, name: &str) -> usize {
        if let Some(&i) = self.index.get(name) {
            return i;
        }
        let i = self.names.len();
        self.names.push(name.to_string());
        self.index.insert(name.to_string(), i);
        self.accs.push(Acc::Empty(self.rows));
        i
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    fn end_row(&mut self) {
        self.rows += 1;
        for a in &mut self.accs {
            if a.len() < self.rows {
                a.push_null();
            }
        }
    }
    pub fn push_json(&mut self, row: &Json) {
        match row {
            Json::Object(entries) => {
                for (k, v) in entries {
                    let i = self.slot(k);
                    push_value(&mut self.accs[i], v);
                }
            }
            other => {
                let i = self.slot("value");
                push_value(&mut self.accs[i], other);
            }
        }
        self.end_row();
    }
    /// A CSV record against a header: numbers and booleans typed as pandas' reader does.
    pub fn push_fields(&mut self, header: &[String], fields: &[String]) {
        if self.accs.len() < header.len() {
            for h in header {
                self.slot(h);
            }
        }
        for (i, f) in fields.iter().enumerate().take(header.len()) {
            let a = &mut self.accs[i];
            let t = f.trim();
            if t.is_empty() || matches!(t, "NA" | "N/A" | "NaN" | "nan" | "null" | "NULL" | "None" | "#N/A" | "<NA>") {
                a.push_null();
                continue;
            }
            if !matches!(a, Acc::Str(_)) {
                if let Some(x) = parse_number(t) {
                    if !matches!(a, Acc::Bool(_)) {
                        a.push_num(x);
                        continue;
                    }
                }
                match t {
                    "true" | "True" | "TRUE" if !matches!(a, Acc::Num(_)) => {
                        a.push_bool(true);
                        continue;
                    }
                    "false" | "False" | "FALSE" if !matches!(a, Acc::Num(_)) => {
                        a.push_bool(false);
                        continue;
                    }
                    _ => {}
                }
            }
            a.push_str(f.clone());
        }
        self.end_row();
    }
    pub fn finish(self) -> Frame {
        Frame { cols: self.names.into_iter().zip(self.accs).map(|(name, a)| Column { name, data: a.finish() }).collect() }
    }
}

fn push_value(a: &mut Acc, v: &Json) {
    match v {
        Json::Null => a.push_null(),
        Json::Int(i) => a.push_num(*i as f64),
        Json::Float(f) => a.push_num(*f),
        Json::Bool(b) => a.push_bool(*b),
        Json::Str(s) => a.push_str(s.clone()),
        other => a.push_str(other.to_compact()),
    }
}

/// A number as pandas' CSV reader would read it (decimal, exponent, inf, leading +/-).
pub fn parse_number(t: &str) -> Option<f64> {
    let b = t.as_bytes();
    let first = *b.first()?;
    if !(first.is_ascii_digit() || matches!(first, b'-' | b'+' | b'.')) && !matches!(t, "inf" | "-inf" | "Infinity" | "-Infinity") {
        return None;
    }
    if b.len() > 40 {
        return None;
    }
    t.parse::<f64>().ok()
}

// ---------------------------------------------------------------------------------------------
// Times

pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// "2024-03-05", "2024-03-05 14:30[:15[.25]]", "2024-03-05T14:30:15Z", "2024/03/05",
/// "05/03/2024" (day first only when `dayfirst`), "20240305". Offsets like +02:00 are applied.
pub fn parse_time(s: &str, dayfirst: bool) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (date, rest) = match s.find(['T', ' ']) {
        Some(i) => (&s[..i], s[i + 1..].trim()),
        None => (s, ""),
    };
    let parts: Vec<&str> = date.split(['-', '/', '.']).collect();
    let num = |p: &str| -> Option<i64> { (!p.is_empty() && p.len() <= 4 && p.bytes().all(|b| b.is_ascii_digit())).then(|| p.parse().ok()).flatten() };
    let (y, m, d) = match parts.len() {
        1 if date.len() == 8 && date.bytes().all(|b| b.is_ascii_digit()) => (date[..4].parse().ok()?, date[4..6].parse().ok()?, date[6..].parse().ok()?),
        3 if parts[0].len() == 4 => (num(parts[0])?, num(parts[1])?, num(parts[2])?),
        3 if parts[2].len() == 4 => {
            let (a, b) = (num(parts[0])?, num(parts[1])?);
            if dayfirst || a > 12 { (num(parts[2])?, b, a) } else { (num(parts[2])?, a, b) }
        }
        _ => return None,
    };
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let mut secs = days_from_civil(y, m, d) as f64 * 86_400.0;
    if !rest.is_empty() {
        let (clock, offset) = split_offset(rest);
        let c: Vec<&str> = clock.split(':').collect();
        let h: f64 = c.first()?.parse().ok()?;
        let mi: f64 = c.get(1).map_or(Some(0.0), |x| x.parse().ok())?;
        let se: f64 = c.get(2).map_or(Some(0.0), |x| x.parse().ok())?;
        if !(0.0..24.0).contains(&h) || !(0.0..60.0).contains(&mi) || !(0.0..61.0).contains(&se) {
            return None;
        }
        secs += h * 3600.0 + mi * 60.0 + se - offset;
    }
    Some(secs)
}

fn split_offset(s: &str) -> (&str, f64) {
    if let Some(c) = s.strip_suffix('Z') {
        return (c, 0.0);
    }
    if let Some(i) = s.rfind(['+', '-']) {
        if i > 0 {
            let off = &s[i + 1..];
            let sign = if s.as_bytes()[i] == b'-' { -1.0 } else { 1.0 };
            let parts: Vec<&str> = off.split(':').collect();
            let (h, m) = if parts.len() == 2 {
                (parts[0].parse::<f64>().unwrap_or(0.0), parts[1].parse::<f64>().unwrap_or(0.0))
            } else if off.len() == 4 {
                (off[..2].parse::<f64>().unwrap_or(0.0), off[2..].parse::<f64>().unwrap_or(0.0))
            } else {
                (off.parse::<f64>().unwrap_or(0.0), 0.0)
            };
            return (&s[..i], sign * (h * 3600.0 + m * 60.0));
        }
    }
    (s, 0.0)
}

/// ISO text for a time; the clock part only when it is not midnight.
pub fn fmt_time(t: f64) -> String {
    if t.is_nan() {
        return String::new();
    }
    let days = (t / 86_400.0).floor() as i64;
    let (y, m, d) = civil_from_days(days);
    let rem = t - days as f64 * 86_400.0;
    if rem.abs() < 1e-9 {
        return format!("{y:04}-{m:02}-{d:02}");
    }
    let h = (rem / 3600.0).floor();
    let mi = ((rem - h * 3600.0) / 60.0).floor();
    let s = rem - h * 3600.0 - mi * 60.0;
    if s.fract().abs() < 1e-6 {
        format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", h as i64, mi as i64, s.round() as i64)
    } else {
        format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:09.6}", h as i64, mi as i64, s)
    }
}

// ---------------------------------------------------------------------------------------------
// Reading

/// Progress: fraction done and a message; return false to stop.
pub type Progress<'a> = &'a dyn Fn(f32, &str) -> bool;

/// Read a whole file into a frame (at most `limit` rows from the start).
pub fn read(path: &Path, limit: usize, progress: Progress) -> Result<Frame> {
    let mut all = Frame::default();
    let mut left = limit;
    chunks(path, 65_536, progress, &mut |f| {
        let n = f.rows();
        if n >= left {
            all.append(f.head(left));
            left = 0;
            return false;
        }
        left -= n;
        all.append(f);
        true
    })?;
    Ok(all)
}

/// Read a file in chunks of about `chunk` rows; `each` returns false to stop early. Memory stays
/// at one chunk (Parquet: one row group; Arrow: one batch).
pub fn chunks(path: &Path, chunk: usize, progress: Progress, each: &mut dyn FnMut(Frame) -> bool) -> Result<()> {
    let format = datasets::format_of(path)?;
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(1).max(1);
    match format.as_str() {
        "csv" | "tsv" => {
            let f = std::fs::File::open(path)?;
            let mut head = [0u8; 4096];
            let n = std::io::Read::read(&mut std::fs::File::open(path)?, &mut head).unwrap_or(0);
            let sep = if format == "tsv" { b'\t' } else { csv::sniff(&head[..n]) };
            let counter = Counter { inner: f, read: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)) };
            let read = counter.read.clone();
            let mut r = csv::CsvReader::new(counter, sep);
            let Some(mut header) = r.record() else { return Ok(()) };
            if let Some(h) = header.first_mut() {
                *h = h.trim_start_matches('\u{feff}').to_string();
            }
            dedupe_names(&mut header);
            let mut b = Builder::default();
            while let Some(rec) = r.record() {
                b.push_fields(&header, &rec);
                if b.rows() >= chunk {
                    let done = std::mem::take(&mut b).finish();
                    let frac = read.load(std::sync::atomic::Ordering::Relaxed) as f32 / bytes as f32;
                    if !progress(frac.min(1.0), "reading") || !each(done) {
                        return Ok(());
                    }
                }
            }
            if b.rows() > 0 {
                each(b.finish());
            }
        }
        "jsonl" => {
            let mut lines = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
            let mut b = Builder::default();
            let mut line = String::new();
            let mut read = 0u64;
            loop {
                line.clear();
                let n = lines.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                read += n as u64;
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                match Json::parse(t) {
                    Ok(j) => b.push_json(&j),
                    Err(e) => bail!("Line {} is not JSON: {e}", b.rows() + 1),
                }
                if b.rows() >= chunk {
                    let done = std::mem::take(&mut b).finish();
                    if !progress((read as f32 / bytes as f32).min(1.0), "reading") || !each(done) {
                        return Ok(());
                    }
                }
            }
            if b.rows() > 0 {
                each(b.finish());
            }
        }
        "parquet" => {
            let mut p = datasets::parquet::ParquetFile::open(path)?;
            let groups = p.row_groups.len();
            for g in 0..groups {
                let rows = p.read_row_group(g)?;
                if !progress(g as f32 / groups.max(1) as f32, "reading") || !each(Frame::from_rows(&rows)) {
                    return Ok(());
                }
            }
        }
        "arrow" => {
            let mut a = datasets::arrow::ArrowFile::open(path)?;
            let n = a.batches.len();
            for i in 0..n {
                let rows = a.read_batch(i)?;
                if !progress(i as f32 / n.max(1) as f32, "reading") || !each(Frame::from_rows(&rows)) {
                    return Ok(());
                }
            }
        }
        _ => {
            // JSON documents, text, folders: through the Datasets readers (whole).
            let ds = datasets::open(path, usize::MAX)?;
            for part in ds.rows.chunks(chunk.max(1)) {
                if !each(Frame::from_rows(part)) {
                    break;
                }
            }
        }
    }
    progress(1.0, "read");
    Ok(())
}

fn dedupe_names(h: &mut [String]) {
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (i, name) in h.iter_mut().enumerate() {
        if name.trim().is_empty() {
            *name = format!("Unnamed: {i}");
        }
        let n = seen.entry(name.clone()).or_insert(0);
        if *n > 0 {
            *name = format!("{name}.{n}");
        }
        *n += 1;
    }
}

struct Counter<R> {
    inner: R,
    read: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl<R: std::io::Read> std::io::Read for Counter<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }
}

/// Appends chunks to a CSV, JSONL, Parquet, Arrow or WebDataset file as they are made.
pub struct Sink {
    kind: SinkKind,
    header: Option<Vec<String>>,
    pub rows: u64,
}

enum SinkKind {
    Text { file: std::io::BufWriter<std::fs::File>, jsonl: bool },
    Parquet(super::export::ParquetSink),
    Arrow(super::export::ArrowSink),
    Wds(super::export::WdsSink),
}

impl Sink {
    pub fn create(path: &Path) -> Result<Sink> {
        Sink::create_with(path, &[], 1000)
    }
    /// `files`: path columns packed into WebDataset shards of `per_shard` samples.
    pub fn create_with(path: &Path, files: &[String], per_shard: usize) -> Result<Sink> {
        use super::export::{ArrowSink, ParquetSink, WdsSink};
        let e = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let kind = match e.as_str() {
            "parquet" | "pq" => SinkKind::Parquet(ParquetSink::create(path)?),
            "arrow" | "feather" | "ipc" => SinkKind::Arrow(ArrowSink::create(path)?),
            "tar" => SinkKind::Wds(WdsSink::create(path, per_shard, files.to_vec(), path.parent().map(Path::to_path_buf))?),
            "jsonl" | "ndjson" | "json" | "csv" | "txt" => {
                let file = std::fs::File::create(path).map_err(|e| Error::new(format!("Could not create {}: {e}", path.display())))?;
                SinkKind::Text { file: std::io::BufWriter::with_capacity(1 << 20, file), jsonl: matches!(e.as_str(), "jsonl" | "ndjson" | "json") }
            }
            _ => bail!("Streaming output is written as .csv, .jsonl, .parquet, .arrow or .tar, not .{e}"),
        };
        Ok(Sink { kind, header: None, rows: 0 })
    }
    pub fn write(&mut self, f: &Frame) -> Result<()> {
        let names = f.names();
        let first = self.header.is_none();
        match &self.header {
            None => self.header = Some(names.clone()),
            Some(h) if *h != names && !matches!(self.kind, SinkKind::Text { jsonl: true, .. } | SinkKind::Wds(_)) => bail!("The columns changed between chunks ({} → {}); this recipe cannot be streamed", h.join(","), names.join(",")),
            _ => {}
        }
        match &mut self.kind {
            SinkKind::Text { file, jsonl } => {
                let mut out = String::new();
                if *jsonl {
                    f.write_jsonl(&mut out);
                } else {
                    if first {
                        csv::write_record(&mut out, &names);
                    }
                    f.write_csv(&mut out, false);
                }
                file.write_all(out.as_bytes())?;
            }
            SinkKind::Parquet(p) => p.write(f)?,
            SinkKind::Arrow(a) => a.write(f)?,
            SinkKind::Wds(w) => w.write(f)?,
        }
        self.rows += f.rows() as u64;
        Ok(())
    }
    pub fn finish(self) -> Result<u64> {
        match self.kind {
            SinkKind::Text { mut file, .. } => {
                file.flush()?;
            }
            SinkKind::Parquet(p) => {
                p.finish()?;
            }
            SinkKind::Arrow(a) => {
                a.finish()?;
            }
            SinkKind::Wds(w) => {
                w.finish()?;
            }
        }
        Ok(self.rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_round_trip() {
        let t = parse_time("2024-03-05 14:30:15", false).unwrap();
        assert_eq!(fmt_time(t), "2024-03-05 14:30:15");
        assert_eq!(parse_time("2024-03-05T14:30:15+02:00", false).unwrap(), t - 7200.0);
        assert_eq!(fmt_time(parse_time("05/03/2024", true).unwrap()), "2024-03-05");
        assert_eq!(fmt_time(parse_time("03/05/2024", false).unwrap()), "2024-03-05");
        assert_eq!(parse_time("1970-01-02", false), Some(86_400.0));
        assert!(parse_time("hello", false).is_none());
    }

    #[test]
    fn mixed_columns_become_text() {
        let mut b = Builder::default();
        let h = vec!["a".to_string(), "b".to_string()];
        b.push_fields(&h, &["1".into(), "x".into()]);
        b.push_fields(&h, &["2.5".into(), "".into()]);
        b.push_fields(&h, &["z".into(), "true".into()]);
        let f = b.finish();
        assert_eq!(f.cols[0].data, Data::Str(vec![Some("1".into()), Some("2.5".into()), Some("z".into())]));
        assert_eq!(f.cols[1].data, Data::Str(vec![Some("x".into()), None, Some("true".into())]));
    }

    #[test]
    fn append_pads_missing_columns() {
        let mut a = Frame::from_rows(&[crate::obj! {"x" => 1}]);
        a.append(Frame::from_rows(&[crate::obj! {"y" => "q"}]));
        assert_eq!(a.rows(), 2);
        assert!(a.col("x").unwrap().data.is_null(1));
        assert!(a.col("y").unwrap().data.is_null(0));
    }
}
