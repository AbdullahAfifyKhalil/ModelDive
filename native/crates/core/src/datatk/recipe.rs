//! Recipes: an ordered list of steps, replayable on the same or another file, with undo / redo,
//! saved as JSON (`format: modeldive-data-recipe`) and exported as a Python / pandas script.

use std::path::Path;

use super::frame::Frame;
use super::ops::{self, cols, s, Env};
use crate::{bail, obj, Json, Result};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recipe {
    pub source: String,
    pub steps: Vec<Json>,
}

impl Recipe {
    pub fn to_json(&self) -> Json {
        obj! {"format" => "modeldive-data-recipe", "version" => 1, "source" => self.source.clone(), "steps" => Json::Array(self.steps.iter().map(strip_fitted).collect())}
    }
    pub fn from_json(j: &Json) -> Result<Recipe> {
        if let Some(f) = j.get("format").and_then(Json::as_str) {
            if f != "modeldive-data-recipe" {
                bail!("Not a data recipe (format {f})");
            }
        }
        if j.get("version").and_then(Json::as_i64).unwrap_or(1) > 1 {
            bail!("This recipe was written by a newer ModelDive (version {})", j.get("version").and_then(Json::as_i64).unwrap_or(0));
        }
        let steps = match j {
            Json::Array(a) => a.clone(),
            _ => j.get("steps").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default(),
        };
        for st in &steps {
            check(st)?;
        }
        Ok(Recipe { source: j.get("source").and_then(Json::as_str).unwrap_or("").to_string(), steps })
    }
    /// Run every step on a frame; one report per step.
    pub fn apply(&self, mut f: Frame, base: Option<&Path>) -> Result<(Frame, Vec<Json>)> {
        let mut reports = Vec::new();
        for (i, st) in self.steps.iter().enumerate() {
            let mut env = Env { base, ..Default::default() };
            let (g, r) = ops::apply(st, f, &mut env).map_err(|e| crate::Error::new(format!("Step {} ({}): {e}", i + 1, s(st, "op"))))?;
            f = g;
            reports.push(r);
        }
        Ok((f, reports))
    }
    pub fn python(&self) -> String {
        python(self)
    }
}

fn strip_fitted(st: &Json) -> Json {
    let mut s = st.clone();
    s.remove("fitted");
    s
}

/// A step is an object with a known op and a few required fields.
pub fn check(st: &Json) -> Result<()> {
    let op = st.get("op").and_then(Json::as_str).unwrap_or("");
    if !ops::OPS.iter().any(|o| o.0 == op) {
        bail!("Unknown step \"{op}\" (known: {})", ops::OPS.iter().map(|o| o.0).collect::<Vec<_>>().join(", "));
    }
    let need: &[&str] = match op {
        "filter" => &["expr"],
        "derive" => &["name", "expr"],
        "group" => &["by"],
        "join" => &["path", "on"],
        "pivot" => &["index", "columns", "values"],
        "window" => &["column", "fn"],
        "cast" => &["to"],
        "chunk_text" | "near_dedup" => &["column"],
        "label_noise" | "balance" => &["label"],
        "rename" => &["map"],
        _ => &[],
    };
    for k in need {
        if st.get(k).is_none() {
            bail!("Step {op} needs \"{k}\"");
        }
    }
    if op == "filter" {
        super::expr::parse(&s(st, "expr"))?;
    }
    if op == "derive" {
        super::expr::parse(&s(st, "expr"))?;
    }
    Ok(())
}

/// Recipe + cursor + cached frames: undo and redo without recomputing from the start.
pub struct History {
    pub recipe: Recipe,
    /// Steps in effect (≤ recipe.steps.len(); the rest can be redone).
    pub cursor: usize,
    /// frames[i] = the data after i steps (frames[0] is the input).
    frames: Vec<Frame>,
    pub reports: Vec<Json>,
    base: Option<std::path::PathBuf>,
}

impl History {
    pub fn new(input: Frame, source: &str) -> History {
        let base = Path::new(source).parent().map(Path::to_path_buf);
        History { recipe: Recipe { source: source.to_string(), steps: Vec::new() }, cursor: 0, frames: vec![input], reports: Vec::new(), base }
    }
    pub fn current(&self) -> &Frame {
        &self.frames[self.cursor]
    }
    pub fn input(&self) -> &Frame {
        &self.frames[0]
    }
    /// Add a step after the cursor (dropping anything that could have been redone).
    pub fn push(&mut self, step: Json) -> Result<Json> {
        check(&step)?;
        let mut env = Env { base: self.base.as_deref(), ..Default::default() };
        let (f, r) = ops::apply(&step, self.current().clone(), &mut env)?;
        self.recipe.steps.truncate(self.cursor);
        self.frames.truncate(self.cursor + 1);
        self.reports.truncate(self.cursor);
        self.recipe.steps.push(step);
        self.frames.push(f);
        self.reports.push(r.clone());
        self.cursor += 1;
        Ok(r)
    }
    pub fn undo(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        true
    }
    pub fn redo(&mut self) -> Result<bool> {
        if self.cursor >= self.recipe.steps.len() {
            return Ok(false);
        }
        if self.frames.len() <= self.cursor + 1 {
            let st = self.recipe.steps[self.cursor].clone();
            let mut env = Env { base: self.base.as_deref(), ..Default::default() };
            let (f, r) = ops::apply(&st, self.current().clone(), &mut env)?;
            self.frames.push(f);
            self.reports.push(r);
        }
        self.cursor += 1;
        Ok(true)
    }
    /// Remove one step and replay the ones after it.
    pub fn remove(&mut self, i: usize) -> Result<()> {
        if i >= self.recipe.steps.len() {
            bail!("No step {}", i + 1);
        }
        let mut steps = self.recipe.steps.clone();
        steps.remove(i);
        self.replace(steps)
    }
    /// Replace all steps and replay them from the input.
    pub fn replace(&mut self, steps: Vec<Json>) -> Result<()> {
        let input = self.frames[0].clone();
        let mut frames = vec![input];
        let mut reports = Vec::new();
        for (i, st) in steps.iter().enumerate() {
            check(st)?;
            let mut env = Env { base: self.base.as_deref(), ..Default::default() };
            let (f, r) = ops::apply(st, frames[i].clone(), &mut env).map_err(|e| crate::Error::new(format!("Step {} ({}): {e}", i + 1, s(st, "op"))))?;
            frames.push(f);
            reports.push(r);
        }
        self.cursor = steps.len();
        self.recipe.steps = steps;
        self.frames = frames;
        self.reports = reports;
        Ok(())
    }
    /// The recipe as far as the cursor.
    pub fn applied(&self) -> Recipe {
        Recipe { source: self.recipe.source.clone(), steps: self.recipe.steps[..self.cursor].to_vec() }
    }
}

// ---------------------------------------------------------------------------------------------
// Python export

pub fn py_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

pub fn py_num(x: f64) -> String {
    if x.is_nan() {
        "np.nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "np.inf".into() } else { "-np.inf".into() }
    } else if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

fn py_list(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|x| py_str(x)).collect::<Vec<_>>().join(", "))
}

pub fn py_json(j: &Json) -> String {
    match j {
        Json::Null => "None".into(),
        Json::Bool(b) => if *b { "True".into() } else { "False".into() },
        Json::Int(i) => i.to_string(),
        Json::Float(f) => py_num(*f),
        Json::Str(s) => py_str(s),
        Json::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Json::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", py_str(k), py_json(v))).collect::<Vec<_>>().join(", ")),
    }
}

fn reader(src: &str) -> String {
    let lower = src.to_ascii_lowercase();
    let p = py_str(src);
    if lower.ends_with(".parquet") {
        format!("pd.read_parquet({p})")
    } else if lower.ends_with(".jsonl") || lower.ends_with(".ndjson") {
        format!("pd.read_json({p}, lines=True)")
    } else if lower.ends_with(".json") {
        format!("pd.read_json({p})")
    } else if lower.ends_with(".arrow") || lower.ends_with(".feather") {
        format!("pd.read_feather({p})")
    } else if lower.ends_with(".tsv") {
        format!("pd.read_csv({p}, sep=\"\\t\")")
    } else {
        format!("pd.read_csv({p})")
    }
}

/// A runnable script that does what the recipe does, step by step, with pandas / NumPy.
pub fn python(r: &Recipe) -> String {
    let mut o = String::new();
    o.push_str("#!/usr/bin/env python3\n\"\"\"Data recipe exported from ModelDive (Datasets → Data prep).\n\nEach block is one recipe step. Steps that draw random numbers (split, sample, balance)\nuse NumPy's generator, so the rows they pick differ from ModelDive's own run; every other\nstep gives the same values.\n\"\"\"\nimport sys\nimport unicodedata\nimport re\n\nimport numpy as np\nimport pandas as pd\n\n");
    o.push_str(&format!("SOURCE = sys.argv[1] if len(sys.argv) > 1 else {}\n", py_str(&r.source)));
    o.push_str(&format!("df = {}\n\n", reader(&r.source).replace(&py_str(&r.source), "SOURCE")));
    for (i, st) in r.steps.iter().enumerate() {
        o.push_str(&format!("# {}. {}\n", i + 1, st.to_compact()));
        o.push_str(&step_py(st));
        o.push('\n');
    }
    o.push_str("if len(sys.argv) > 2:\n    out = sys.argv[2]\n    if out.endswith(\".parquet\"):\n        df.to_parquet(out, index=False)\n    elif out.endswith(\".jsonl\"):\n        df.to_json(out, orient=\"records\", lines=True)\n    else:\n        df.to_csv(out, index=False)\nelse:\n    print(df.head(20).to_string())\n    print(f\"{len(df)} rows × {len(df.columns)} columns\")\n");
    o
}

fn step_py(st: &Json) -> String {
    let op = s(st, "op");
    let c = cols(st, None);
    let cl = py_list(&c);
    let all_num = "df.select_dtypes(\"number\").columns.tolist()";
    let target = if c.is_empty() { all_num.to_string() } else { cl.clone() };
    let num = |k: &str, d: f64| st.get(k).and_then(Json::as_f64).unwrap_or(d);
    let list = |k: &str| -> Vec<String> {
        match st.get(k) {
            Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
            Some(Json::Str(t)) => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
            _ => Vec::new(),
        }
    };
    match op.as_str() {
        "drop_missing" => format!("df = df.dropna(subset={}, how={})\n", if c.is_empty() { "None".into() } else { cl }, py_str(if s(st, "how") == "all" { "all" } else { "any" })),
        "fill_missing" => {
            let strat = s(st, "strategy");
            let tc = if c.is_empty() { "df.columns.tolist()".to_string() } else { cl.clone() };
            match strat.as_str() {
                "mean" | "median" => format!("for c in {tc}:\n    df[c] = df[c].fillna(df[c].{strat}())\n"),
                "mode" => format!("for c in {tc}:\n    if df[c].notna().any():\n        df[c] = df[c].fillna(df[c].mode().iloc[0])\n"),
                "ffill" | "bfill" => format!("df[{tc}] = df[{tc}].{strat}()\n"),
                "interpolate" => format!("df[{tc}] = df[{tc}].interpolate()\n"),
                "knn" => format!("from sklearn.impute import KNNImputer\ndf[{tc}] = KNNImputer(n_neighbors={}).fit_transform(df[{tc}])\n", num("k", 5.0) as i64),
                _ => format!("df[{tc}] = df[{tc}].fillna({})\n", py_json(st.get("value").unwrap_or(&Json::Null))),
            }
        }
        "cast" => {
            let to = s(st, "to");
            let mut out = String::new();
            for col in &c {
                let q = py_str(col);
                out.push_str(&match to.as_str() {
                    "number" | "float" => format!("df[{q}] = pd.to_numeric(df[{q}].astype(\"string\").str.strip().str.lstrip(\"$€£¥\").str.rstrip(\"%\").str.replace(r\"[,_ ]\", \"\", regex=True), errors=\"coerce\")\n"),
                    "integer" | "int" => format!("df[{q}] = np.trunc(pd.to_numeric(df[{q}].astype(\"string\").str.replace(r\"[,_ ]\", \"\", regex=True), errors=\"coerce\"))\n"),
                    "datetime" | "date" => format!("df[{q}] = pd.to_datetime(df[{q}], errors=\"coerce\", dayfirst={}, format=\"mixed\")\n", if st.get("dayfirst").and_then(Json::as_bool).unwrap_or(false) { "True" } else { "False" }),
                    "boolean" | "bool" => format!("df[{q}] = df[{q}].astype(\"string\").str.strip().str.lower().map({{\"true\": True, \"yes\": True, \"y\": True, \"1\": True, \"t\": True, \"false\": False, \"no\": False, \"n\": False, \"0\": False, \"f\": False}})\n"),
                    _ => format!("df[{q}] = df[{q}].astype(\"string\")\n"),
                });
            }
            out
        }
        "infer_types" => format!("for c in df.select_dtypes(\"object\").columns:\n    v = df[c].dropna().astype(str).str.strip()\n    num = pd.to_numeric(v.str.lstrip(\"$€£¥\").str.rstrip(\"%\").str.replace(r\"[,_ ]\", \"\", regex=True), errors=\"coerce\")\n    if len(v) and num.notna().mean() >= {}:\n        df[c] = pd.to_numeric(df[c].astype(\"string\").str.strip().str.lstrip(\"$€£¥\").str.rstrip(\"%\").str.replace(r\"[,_ ]\", \"\", regex=True), errors=\"coerce\")\n        continue\n    dt = pd.to_datetime(v, errors=\"coerce\", format=\"mixed\")\n    if len(v) and dt.notna().mean() >= {}:\n        df[c] = pd.to_datetime(df[c], errors=\"coerce\", format=\"mixed\")\n", num("share", 0.95), num("share", 0.95)),
        "outliers" => {
            let method = s(st, "method");
            let k = num("threshold", if method == "iqr" || method.is_empty() { 1.5 } else { 3.0 });
            let fence = match method.as_str() {
                "zscore" => format!("    m, sd = df[c].mean(), df[c].std(ddof=0)\n    lo, hi = m - {k} * sd, m + {k} * sd\n"),
                "robust_z" => format!("    med = df[c].median(); mad = (df[c] - med).abs().median()\n    lo, hi = med - {k} * mad / 0.6745, med + {k} * mad / 0.6745\n"),
                _ => format!("    q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)\n    lo, hi = q1 - {k} * (q3 - q1), q3 + {k} * (q3 - q1)\n"),
            };
            let action = s(st, "action");
            let mut o = format!("mask = pd.Series(False, index=df.index)\nbounds = {{}}\nfor c in {target}:\n{fence}    bounds[c] = (lo, hi)\n    mask |= (df[c] < lo) | (df[c] > hi)\n");
            o.push_str(&match action.as_str() {
                "clip" => "for c, (lo, hi) in bounds.items():\n    df[c] = df[c].clip(lo, hi)\n".to_string(),
                "flag" => format!("df[{}] = mask\n", py_str(&format!("{}_outlier", st.get("as").and_then(Json::as_str).unwrap_or("is")))),
                _ => "df = df[~mask]\n".to_string(),
            });
            o
        }
        "dedup" => format!("df = df.drop_duplicates(subset={}, keep={})\n", if c.is_empty() { "None".into() } else { cl }, py_str(if s(st, "keep") == "last" { "last" } else { "first" })),
        "near_dedup" => format!("# MinHash near-duplicates ({}-word shingles, Jaccard ≥ {}): ModelDive's own LSH; approximated here with exact Jaccard on word shingles.\ndef _sh(t, k={}):\n    w = re.findall(r\"\\w+\", str(t).lower())\n    return {{\" \".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}}\n_s = [_sh(t) for t in df[{}]]\n_keep = []\nfor i, a in enumerate(_s):\n    _keep.append(not any(len(a & _s[j]) / max(1, len(a | _s[j])) >= {} for j in range(i) if _keep[j]))\ndf = df[_keep]\n", num("shingle", 3.0) as i64, num("threshold", 0.8), num("shingle", 3.0) as i64, py_str(&s(st, "column")), num("threshold", 0.8)),
        "normalize_text" => {
            let ops = { let l = list("ops"); if l.is_empty() { vec!["nfkc".to_string(), "strip_control".into(), "collapse_spaces".into(), "trim".into()] } else { l } };
            let mut body = String::from("def _norm(t):\n    if not isinstance(t, str):\n        return t\n");
            for o in &ops {
                body.push_str(match o.as_str() {
                    "nfkc" => "    t = unicodedata.normalize(\"NFKC\", t)\n",
                    "strip_html" => "    t = re.sub(r\"(?is)<(script|style).*?</\\1>|<!--.*?-->|<[a-z/!][^>]*>\", \" \", t)\n    import html; t = \" \".join(html.unescape(t).split())\n",
                    "strip_control" => "    t = \"\".join(ch for ch in t if ch in \"\\n\\t\" or not unicodedata.category(ch).startswith(\"C\"))\n",
                    "trim" => "    t = t.strip()\n",
                    "collapse_spaces" => "    t = \" \".join(t.split())\n",
                    "lower" => "    t = t.lower()\n",
                    "upper" => "    t = t.upper()\n",
                    "strip_accents" => "    t = \"\".join(ch for ch in unicodedata.normalize(\"NFD\", t) if not unicodedata.combining(ch))\n",
                    "strip_punct" => "    t = t.translate(str.maketrans(\"\", \"\", __import__(\"string\").punctuation))\n",
                    _ => "",
                });
            }
            body.push_str("    return t\n");
            format!("{body}for c in {}:\n    df[c] = df[c].map(_norm)\n", if c.is_empty() { "df.select_dtypes(\"object\").columns".into() } else { cl })
        }
        "pii" => {
            let action = s(st, "action");
            let tc = if c.is_empty() { "df.select_dtypes(\"object\").columns".to_string() } else { cl };
            let mut o = String::from("PII = [\n    (\"URL\", r\"\\b(?:https?://|www\\.)[^\\s\\\"<>)]+[^\\s\\\"<>).,;:!?]\"),\n    (\"EMAIL\", r\"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\"),\n    (\"IBAN\", r\"\\b[A-Z]{2}\\d{2}(?: ?[A-Z0-9]){11,30}\\b\"),\n    (\"IP\", r\"\\b(?:(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\.){3}(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\b\"),\n    (\"SSN\", r\"\\b\\d{3}-\\d{2}-\\d{4}\\b\"),\n    (\"CARD\", r\"\\b(?:\\d[ -]?){12,18}\\d\\b\"),\n    (\"PHONE\", r\"(?<![\\w.])\\+?\\(?\\d[\\d ().-]{5,}\\d\\b\"),\n]\n# Approximation of ModelDive's scanners (which also check Luhn and IBAN checksums).\n");
            o.push_str(&format!("_hits = pd.Series(0, index=df.index)\nfor c in {tc}:\n    for kind, pat in PII:\n        _hits += df[c].astype(\"string\").str.count(pat).fillna(0).astype(int)\n"));
            if action == "redact" || action.is_empty() {
                o.push_str("        df[c] = df[c].astype(\"string\").str.replace(pat, f\"[{kind}]\", regex=True)\n");
            }
            match action.as_str() {
                "flag" => o.push_str("df[\"has_pii\"] = _hits > 0\n"),
                "drop_rows" => o.push_str("df = df[_hits == 0]\n"),
                _ => {}
            }
            o
        }
        "label_noise" => format!("# Confident learning with leave-one-out k-NN probabilities on standardised numeric features.\nfrom sklearn.neighbors import NearestNeighbors\n_lab = df[{lab}].astype(str).to_numpy()\n_feat = {feats}\n_X = df[_feat].astype(float)\n_X = ((_X - _X.mean()) / _X.std(ddof=0).replace(0, 1e-12)).fillna(0).to_numpy()\n_cls = np.array(sorted(set(_lab)))\n_k = min({k}, len(df) - 1)\n_, _nb = NearestNeighbors(n_neighbors=_k + 1).fit(_X).kneighbors(_X)\n_P = np.zeros((len(df), len(_cls)))\nfor i in range(len(df)):\n    for j in [j for j in _nb[i] if j != i][:_k]:\n        _P[i, np.searchsorted(_cls, _lab[j])] += 1\n_P = (_P + 1 / len(_cls)) / (_k + 1)\n_y = np.searchsorted(_cls, _lab)\n_t = np.array([_P[_y == c, c].mean() for c in range(len(_cls))])\n_ok = _P >= _t\n_best = np.where(_ok.any(1), np.where(_ok, _P, -1).argmax(1), _y)\n_issue = (_best != _y) & (_P[np.arange(len(df)), _best] > _P[np.arange(len(df)), _y])\n{tail}", lab = py_str(&s(st, "label")), feats = { let f = list("features"); if f.is_empty() { format!("[c for c in df.select_dtypes(\"number\").columns if c != {}]", py_str(&s(st, "label"))) } else { py_list(&f) } }, k = num("k", 10.0) as i64, tail = if s(st, "action") == "remove" { "df = df[~_issue]\n".to_string() } else { "df[\"label_issue\"] = _issue\ndf[\"suggested_label\"] = np.where(_issue, _cls[_best], None)\n".to_string() }),
        "replace" => format!("df[{target}] = df[{target}].replace({}, {})\n", py_json(st.get("from").unwrap_or(&Json::Null)), py_json(st.get("to").unwrap_or(&Json::Null))),
        "clip" => format!("df[{target}] = df[{target}].clip({}, {})\n", st.get("lower").and_then(Json::as_f64).map_or("None".into(), py_num), st.get("upper").and_then(Json::as_f64).map_or("None".into(), py_num)),
        "filter" => match super::expr::parse(&s(st, "expr")) {
            Ok(e) => format!("df = df[({}).fillna(False).astype(bool)]\n", super::expr::to_pandas(&e)),
            Err(e) => format!("# could not translate: {e}\n"),
        },
        "select" => format!("df = df[{cl}]\n"),
        "drop" => format!("df = df.drop(columns={cl})\n"),
        "rename" => format!("df = df.rename(columns={})\n", py_json(st.get("map").unwrap_or(&Json::Null))),
        "sort" => {
            let by = list("by");
            let asc = match st.get("descending") {
                Some(Json::Array(a)) => format!("[{}]", a.iter().map(|x| if x.as_bool().unwrap_or(false) { "False" } else { "True" }).collect::<Vec<_>>().join(", ")),
                Some(Json::Bool(true)) => "False".into(),
                _ => "True".into(),
            };
            format!("df = df.sort_values({}, ascending={asc}, kind=\"stable\", na_position=\"last\")\n", py_list(&by))
        }
        "derive" => match super::expr::parse(&s(st, "expr")) {
            Ok(e) => format!("df[{}] = {}\n", py_str(&s(st, "name")), super::expr::to_pandas(&e)),
            Err(e) => format!("# could not translate: {e}\n"),
        },
        "group" => {
            let by = list("by");
            let aggs = st.get("aggs").and_then(Json::as_array).unwrap_or(&[]);
            if aggs.is_empty() {
                return format!("df = df.groupby({}).size().reset_index(name=\"size\")\n", py_list(&by));
            }
            let parts: Vec<String> = aggs
                .iter()
                .map(|a| {
                    let col = s(a, "column");
                    let f = { let x = s(a, "fn"); if x.is_empty() { "mean".to_string() } else { x } };
                    let name = a.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{col}_{f}"));
                    format!("{}=({}, {})", if name.chars().all(|c| c.is_alphanumeric() || c == '_') && !name.starts_with(|c: char| c.is_ascii_digit()) { name.clone() } else { format!("**{{{}: None}}", py_str(&name)) }, py_str(&col), py_str(&f))
                })
                .collect();
            format!("df = df.groupby({}, sort=True).agg({}).reset_index()\n", py_list(&by), parts.join(", "))
        }
        "join" => format!("_right = {}\ndf = df.merge(_right, on={}, how={}, sort=False)\n", reader(&s(st, "path")), py_list(&list("on")), py_str(&Some(s(st, "how")).filter(|h| !h.is_empty()).unwrap_or("inner".into()))),
        "pivot" => format!("df = df.pivot_table(index={}, columns={}, values={}, aggfunc={}).reset_index()\ndf.columns = [str(c) for c in df.columns]\n", py_str(&s(st, "index")), py_str(&s(st, "columns")), py_str(&s(st, "values")), py_str(&Some(s(st, "fn")).filter(|h| !h.is_empty()).unwrap_or("mean".into()))),
        "melt" => format!("df = df.melt(id_vars={}, value_vars={}, var_name={}, value_name={})\n", py_list(&list("id_vars")), { let v = list("value_vars"); if v.is_empty() { "None".into() } else { py_list(&v) } }, py_str(st.get("var_name").and_then(Json::as_str).unwrap_or("variable")), py_str(st.get("value_name").and_then(Json::as_str).unwrap_or("value"))),
        "window" => {
            let col = s(st, "column");
            let f = s(st, "fn");
            let w = num("window", 3.0) as i64;
            let name = st.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{col}_{f}"));
            let by = list("by");
            let src = if by.is_empty() { format!("df[{}]", py_str(&col)) } else { format!("df.groupby({}, sort=False)[{}]", py_list(&by), py_str(&col)) };
            let expr = match f.as_str() {
                "rolling_mean" | "rolling_sum" | "rolling_min" | "rolling_max" | "rolling_std" => {
                    let g = &f[8..];
                    if by.is_empty() { format!("{src}.rolling({w}).{g}()") } else { format!("{src}.transform(lambda s: s.rolling({w}).{g}())") }
                }
                "lag" => format!("{src}.shift({w})"),
                "lead" => format!("{src}.shift(-{w})"),
                "diff" => format!("{src}.diff({w})"),
                "pct_change" => format!("{src}.pct_change({w}, fill_method=None)"),
                "cumsum" => format!("{src}.cumsum()"),
                _ => format!("{src}.rank()"),
            };
            format!("df[{}] = {expr}\n", py_str(&name))
        }
        "scale" => match s(st, "method").as_str() {
            "minmax" => format!("for c in {target}:\n    lo, hi = df[c].min(), df[c].max()\n    df[c] = (df[c] - lo) / ((hi - lo) or 1)\n"),
            "robust" => format!("for c in {target}:\n    iqr = df[c].quantile(0.75) - df[c].quantile(0.25)\n    df[c] = (df[c] - df[c].median()) / (iqr or 1)\n"),
            "maxabs" => format!("for c in {target}:\n    df[c] = df[c] / (df[c].abs().max() or 1)\n"),
            "log1p" => format!("df[{target}] = np.log1p(df[{target}])\n"),
            _ => format!("for c in {target}:\n    df[c] = (df[c] - df[c].mean()) / (df[c].std(ddof=0) or 1)\n"),
        },
        "encode" => {
            let tc = if c.is_empty() { "df.select_dtypes(\"object\").columns.tolist()".to_string() } else { cl };
            match s(st, "method").as_str() {
                "ordinal" => format!("for c in {tc}:\n    cats = sorted(df[c].dropna().unique())\n    df[c] = df[c].map({{k: float(i) for i, k in enumerate(cats)}})\n"),
                "frequency" => format!("for c in {tc}:\n    df[c + \"_freq\"] = df[c].map(df[c].value_counts() / len(df))\n"),
                "target" => format!("for c in {tc}:\n    g = df[{t}].mean(); m = {m}\n    st = df.groupby(c)[{t}].agg([\"sum\", \"count\"])\n    df[c + \"_target\"] = df[c].map((st[\"sum\"] + m * g) / (st[\"count\"] + m)).fillna(g)\n", t = py_str(&s(st, "target")), m = num("smoothing", 10.0)),
                "hash" => format!("def _fnv(s):\n    h = 0xcbf29ce484222325\n    for b in s.encode():\n        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF\n    return h\nfor c in {tc}:\n    df[c + \"_hash\"] = df[c].map(lambda v: float(_fnv(str(v)) % {}) if pd.notna(v) else np.nan)\n", num("n", 16.0) as i64),
                _ => format!("df = pd.get_dummies(df, columns={tc})\n"),
            }
        }
        "bin" => {
            let mut o = String::new();
            for col in &c {
                let q = py_str(col);
                let name = py_str(&st.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{col}_bin")));
                let bins = num("bins", 5.0) as i64;
                o.push_str(&match s(st, "method").as_str() {
                    "quantile" => format!("df[{name}] = pd.qcut(df[{q}], q={bins}, labels=False, duplicates=\"drop\")\n"),
                    "edges" => format!("df[{name}] = pd.cut(df[{q}], bins={}, labels=False)\n", py_json(st.get("edges").unwrap_or(&Json::Null))),
                    _ => format!("df[{name}] = pd.cut(df[{q}], bins={bins}, labels=False)\n"),
                });
            }
            o
        }
        "datetime_parts" => {
            let parts = { let p = list("parts"); if p.is_empty() { vec!["year".to_string(), "month".into(), "day".into(), "weekday".into(), "hour".into()] } else { p } };
            let mut o = String::new();
            for col in &c {
                for p in &parts {
                    let attr = if p == "weekday" { "dayofweek" } else { p.as_str() };
                    o.push_str(&format!("df[{}] = pd.to_datetime(df[{}], errors=\"coerce\", format=\"mixed\").dt.{attr}\n", py_str(&format!("{col}_{p}")), py_str(col)));
                }
            }
            o
        }
        "text_features" => c.iter().map(|col| format!("df[{a}] = df[{q}].str.len()\ndf[{b}] = df[{q}].str.split().str.len()\n", a = py_str(&format!("{col}_chars")), b = py_str(&format!("{col}_words")), q = py_str(col))).collect(),
        "chunk_text" => {
            let col = s(st, "column");
            format!("def _chunks(t, size={}, overlap={}):\n    w = str(t).split() if pd.notna(t) else []\n    if not w:\n        return [\"\"]\n    step = max(1, size - overlap); out = []; i = 0\n    while True:\n        out.append(\" \".join(w[i:i + size]))\n        if i + size >= len(w):\n            return out\n        i += step\ndf[{q}] = df[{q}].map(_chunks)\ndf = df.explode({q})\ndf[{qc}] = df.groupby(level=0).cumcount()\ndf = df.reset_index(drop=True)\n", num("size", 200.0) as i64, num("overlap", 0.0) as i64, q = py_str(&col), qc = py_str(&format!("{col}_chunk")))
        }
        "split" => {
            let r = st.get("ratios").map(py_json).unwrap_or("[0.8, 0.1, 0.1]".into());
            let seed = num("seed", 42.0) as i64;
            let name = py_str(st.get("as").and_then(Json::as_str).unwrap_or("split"));
            match s(st, "method").as_str() {
                "stratified" => format!("from sklearn.model_selection import train_test_split\n_r = np.array({r}, float); _r /= _r.sum()\n_tr, _rest = train_test_split(df.index, train_size=_r[0], stratify=df[{by}], random_state={seed})\n_va, _te = train_test_split(_rest, train_size=_r[1] / (_r[1] + _r[2]), stratify=df.loc[_rest, {by}], random_state={seed}) if len(_r) > 2 else (_rest, [])\ndf[{name}] = \"train\"; df.loc[_va, {name}] = \"validation\"; df.loc[_te, {name}] = \"test\"\n", by = py_str(&s(st, "by"))),
                "group" => format!("_g = df[{by}].astype(str)\n_ug = np.array(sorted(_g.unique())); np.random.default_rng({seed}).shuffle(_ug)\n_r = np.array({r}, float); _r /= _r.sum(); _have = np.zeros(len(_r)); _names = [\"train\", \"validation\", \"test\"]\n_part = {{}}\nfor g in _ug:\n    k = int(np.argmax(_r * len(df) - _have)); _have[k] += (_g == g).sum(); _part[g] = _names[k]\ndf[{name}] = _g.map(_part)\n", by = py_str(&s(st, "by"))),
                "time" => format!("_r = np.array({r}, float); _r /= _r.sum()\n_o = pd.to_datetime(df[{by}], errors=\"coerce\", format=\"mixed\").sort_values(kind=\"stable\").index\n_c = np.floor(_r * len(df)).astype(int); _c[: len(df) - _c.sum()] += 1\n_names = np.repeat([\"train\", \"validation\", \"test\"][: len(_r)], _c)\ndf.loc[_o, {name}] = _names\n", by = py_str(&s(st, "by"))),
                _ => format!("_r = np.array({r}, float); _r /= _r.sum()\n_u = np.random.default_rng({seed}).random(len(df))\ndf[{name}] = np.select([_u < _r[:i + 1].sum() for i in range(len(_r))], [\"train\", \"validation\", \"test\"][: len(_r)], \"test\")\n"),
            }
        }
        "sample" => {
            let seed = num("seed", 42.0) as i64;
            let size = match (st.get("n").and_then(Json::as_f64), st.get("frac").and_then(Json::as_f64)) {
                (Some(n), _) => format!("n=min({}, len(df))", n as i64),
                (None, Some(f)) => format!("frac={f}"),
                _ => "n=min(1000, len(df))".into(),
            };
            match s(st, "method").as_str() {
                "stratified" => format!("df = df.groupby({}, group_keys=False).sample({}, random_state={seed}).sort_index()\n", py_str(&s(st, "by")), if size.starts_with("frac") { size } else { format!("frac={} / len(df)", size.trim_start_matches("n=")) }),
                "weighted" => format!("df = df.sample({size}, weights={}, random_state={seed}).sort_index()\n", py_str(&s(st, "weights"))),
                _ => format!("df = df.sample({size}, random_state={seed}).sort_index()\n"),
            }
        }
        "balance" => {
            let lab = py_str(&s(st, "label"));
            let seed = num("seed", 42.0) as i64;
            match s(st, "method").as_str() {
                "oversample" => format!("_m = df[{lab}].value_counts().max()\ndf = pd.concat([df] + [g.sample(_m - len(g), replace=True, random_state={seed}) for _, g in df.groupby({lab}) if len(g) < _m])\n"),
                "smote" => format!("from imblearn.over_sampling import SMOTE  # pip install imbalanced-learn\n_num = [c for c in df.select_dtypes(\"number\").columns if c != {lab}]\n_X, _y = SMOTE(k_neighbors={}, random_state={seed}).fit_resample(df[_num], df[{lab}])\ndf = pd.concat([_X, _y], axis=1)\n", num("k", 5.0) as i64),
                _ => format!("_m = df[{lab}].value_counts().min()\ndf = df.groupby({lab}, group_keys=False).sample(_m, random_state={seed}).sort_index()\n"),
            }
        }
        _ => format!("# unknown step {op}\n"),
    }
}
