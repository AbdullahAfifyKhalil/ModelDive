//! The algorithm registry for the app (ROADMAP 6u): `modeldive_analysis::algo` built-ins plus
//! the user's `<settings>/algorithms/*.json`, loaded once and reloaded on demand. The Algorithms
//! view, the CLI (`modeldive algo …`), the API and MCP (through the view's typed actions) all go
//! through the functions here, so they answer the same way.

use modeldive_analysis::algo::{self, Entry, Input, Registry};
use modeldive_core::{obj, Json};
use std::sync::{Arc, Mutex};

/// Where user and community algorithm files live.
pub fn user_dir() -> std::path::PathBuf {
    crate::settings::dir().join("algorithms")
}

static REG: Mutex<Option<Arc<Registry>>> = Mutex::new(None);

/// The registry (loaded on first use).
pub fn registry() -> Arc<Registry> {
    let mut g = REG.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(|| Arc::new(Registry::load(Some(&user_dir())))).clone()
}

/// Read the user folder again (after a file was added or changed).
pub fn reload() -> Arc<Registry> {
    let r = Arc::new(Registry::load(Some(&user_dir())));
    if let Ok(mut g) = REG.lock() {
        *g = Some(r.clone());
    }
    r
}

static CAT: Mutex<Option<Arc<algo::catalog::Catalog>>> = Mutex::new(None);

/// The bulk catalogue: every `<settings>/algorithms/*.algocat` file (loaded on first use).
pub fn catalog() -> Arc<algo::catalog::Catalog> {
    let mut g = CAT.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(|| Arc::new(algo::catalog::Catalog::load(&user_dir()))).clone()
}

/// Read the `.algocat` files again.
pub fn reload_catalog() -> Arc<algo::catalog::Catalog> {
    let c = Arc::new(algo::catalog::Catalog::load(&user_dir()));
    if let Ok(mut g) = CAT.lock() {
        *g = Some(c.clone());
    }
    c
}

/// An entry by id, name or alias: the registry first, then the bulk catalogue.
pub fn lookup(id: &str) -> Option<Entry> {
    if let Some(x) = registry().get(id) {
        return Some(x.clone());
    }
    let c = catalog();
    c.find(id).map(|r| c.entry(r))
}

/// One page of catalogue matches.
pub fn catalog_json(query: &str, page: usize, per: usize) -> Json {
    let c = catalog();
    let per = per.clamp(1, 500);
    let t0 = std::time::Instant::now();
    let (total, rows) = c.search(query, page * per, per);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    obj! {
        "total" => total, "page" => page, "pages" => total.div_ceil(per), "per_page" => per, "catalogued" => c.len(), "search_ms" => ms,
        "algorithms" => Json::Array(rows.iter().map(|&r| obj! { "id" => c.id(r), "name" => c.name(r), "family" => c.family(r), "problem" => c.problem(r), "status" => c.status(r) }).collect()),
        "files" => Json::Array(c.sources.iter().map(|s| Json::from(s.as_str())).collect()),
        "errors" => Json::Array(c.errors.iter().map(|s| Json::from(s.as_str())).collect()),
    }
}

/// Copy an `.algocat` file into the user folder and reload the catalogue.
pub fn import_catalog(path: &std::path::Path) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let probe = algo::catalog::Catalog::parse(&text, &path.display().to_string());
    if probe.is_empty() {
        return Err(probe.errors.first().cloned().unwrap_or_else(|| "no algorithms in the file".into()));
    }
    let dir = user_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "imported".into());
    modeldive_core::map::atomic_write(&dir.join(format!("{name}.algocat")), text.as_bytes()).map_err(|e| e.to_string())?;
    let c = reload_catalog();
    Ok(format!("{} entries imported ({} skipped lines); {} catalogued in all", probe.len(), probe.errors.len(), c.len()))
}

/// The Algorithms rooms for the connected 3-D world (one door per data-structure kind).
pub fn rooms() -> Vec<algo::Room> {
    algo::rooms(&registry().entries)
}

pub fn rooms_json() -> Json {
    Json::Array(rooms().into_iter().map(|r| obj! { "id" => r.id, "title" => r.title, "kind" => r.kind.name(), "algorithms" => r.algorithms, "implemented" => r.implemented, "featured" => Json::Array(r.featured.iter().map(|s| Json::from(s.as_str())).collect()) }).collect())
}

pub fn summary(x: &Entry) -> Json {
    obj! { "id" => x.id.as_str(), "name" => x.name.as_str(), "family" => x.family.as_str(), "problem" => x.problem.as_str(), "time" => x.time.as_str(), "implementation" => x.how() }
}

/// The per-family table: implemented / listed.
pub fn table_json(r: &Registry) -> Json {
    Json::Array(r.table().into_iter().map(|(f, i, n)| obj! { "family" => f, "implemented" => i, "listed" => n }).collect())
}

pub fn list_json(r: &Registry, query: &str, family: &str, limit: usize) -> Json {
    let hits: Vec<&Entry> = if query.trim().is_empty() { r.entries.iter().collect() } else { r.search(query) };
    let hits: Vec<&Entry> = hits.into_iter().filter(|x| family.is_empty() || x.family == family).collect();
    obj! {
        "count" => hits.len(),
        "implemented" => r.implemented(),
        "total" => r.entries.len(),
        "catalogued" => catalog().len(),
        "algorithms" => Json::Array(hits.iter().take(limit).map(|x| summary(x)).collect()),
        "errors" => Json::Array(r.errors.iter().map(|(f, e)| obj! { "file" => f.as_str(), "error" => e.as_str() }).collect()),
    }
}

/// An input from action / CLI arguments: an explicit `input` object, or a generator.
pub fn input_from(x: &Entry, args: &Json) -> Input {
    let gen = args.get("generator").and_then(Json::as_str).unwrap_or("random");
    let n = args.get("size").and_then(Json::as_f64).unwrap_or(0.0) as usize;
    let seed = args.get("seed").and_then(Json::as_f64).unwrap_or(7.0) as u64;
    let mut i = if n > 0 || args.get("generator").is_some() { algo::generate(x, gen, if n > 0 { n } else { 16 }, seed) } else { algo::sample(x) };
    if let Some(j) = args.get("input") {
        let given = Input::from_json(j);
        // Fields given replace the generated ones; parameters merge.
        let has = |k: &str| j.get(k).is_some();
        if has("nums") {
            i.nums = given.nums;
        }
        if has("text") {
            i.text = given.text;
        }
        if has("pattern") {
            i.pat = given.pat;
        }
        if has("words") {
            i.words = given.words;
        }
        if has("graph") {
            i.graph = given.graph;
        }
        if has("points") {
            i.pts = given.pts;
        }
        if has("labels") {
            i.labels = given.labels;
        }
        if has("matrix") {
            i.mat = given.mat;
        }
        if has("rhs") {
            i.rhs = given.rhs;
        }
        if has("target") {
            i.target = given.target;
        }
        if has("k") {
            i.k = given.k;
        }
        for (k, v) in given.params {
            i = i.with(&k, v);
        }
    }
    if let Some(Json::Object(p)) = args.get("params") {
        for (k, v) in p {
            if let Some(v) = v.as_f64() {
                i = i.with(k, v);
            }
        }
    }
    i
}

/// Parse a line the user typed into the input of an entry's shape: numbers, text (`text | pattern`),
/// edges (`0-1:4, 1-2:3`), points (`x,y; x,y`) or a matrix (`1 2; 3 4`). Errors name the problem.
pub fn parse_typed(x: &Entry, line: &str, base: &Input) -> Result<Input, String> {
    let mut i = base.clone();
    let line = line.trim();
    if line.is_empty() {
        return Ok(i);
    }
    use algo::Shape::*;
    match x.shape {
        Nums | Params => {
            let v: Result<Vec<f64>, _> = line.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse::<f64>()).collect();
            i.nums = v.map_err(|_| "type numbers separated by spaces or commas".to_string())?;
            if i.nums.len() > 100_000 {
                return Err("at most 100000 numbers".into());
            }
        }
        Text => {
            let (a, b) = line.split_once(" | ").unwrap_or((line, ""));
            i.text = a.to_string();
            if !b.is_empty() {
                i.pat = b.to_string();
                i.words = b.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
            }
        }
        Graph => {
            let mut edges = Vec::new();
            for part in line.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let (uv, w) = part.split_once(':').unwrap_or((part, "1"));
                let (u, v) = uv.split_once('-').ok_or("edges look like 0-1:4, 1-2:3")?;
                let p = |s: &str| s.trim().parse::<usize>().map_err(|_| "edges look like 0-1:4, 1-2:3".to_string());
                edges.push((p(u)?, p(v)?, w.trim().parse::<f64>().map_err(|_| "edge weights are numbers".to_string())?));
            }
            let n = edges.iter().map(|e| e.0.max(e.1) + 1).max().unwrap_or(0);
            if n > 5000 {
                return Err("at most 5000 nodes".into());
            }
            i.graph = algo::Graph { n, edges, directed: base.graph.directed };
        }
        Points => {
            let mut pts = Vec::new();
            for part in line.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let v: Vec<f64> = part.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
                if v.len() < 2 {
                    return Err("points look like 1,2; 3,4".into());
                }
                pts.push([v[0], v[1]]);
            }
            i.pts = pts;
            i.labels = i.pts.iter().map(|p| if p[0] + p[1] > 100.0 { 1.0 } else { 0.0 }).collect();
        }
        Matrix => {
            let rows: Vec<Vec<f64>> = line.split(';').map(|r| r.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect()).filter(|r: &Vec<f64>| !r.is_empty()).collect();
            let n = rows.len();
            if n == 0 || rows.iter().any(|r| r.len() != n) {
                return Err("a square matrix looks like 4 1; 1 3".into());
            }
            i.mat = algo::Mat { r: n, c: n, v: rows.concat() };
            i.rhs.resize(n, 1.0);
        }
    }
    Ok(i)
}

/// Run one entry; `steps` keeps that many trace steps in the answer.
pub fn run_json(x: &Entry, i: &Input, steps: usize) -> Json {
    let r = algo::run(x, i, steps.max(1));
    let mut o = r.to_json(steps > 0);
    o.insert("algorithm", summary(x));
    o
}

pub fn race_json(r: &Registry, x: &Entry, i: &Input) -> Json {
    let rivals = r.problem(&x.problem);
    let runs = algo::race(&rivals, i, 0);
    obj! { "problem" => x.problem.as_str(), "ranking" => Json::Array(runs.iter().map(|r| obj! { "id" => r.id.as_str(), "ok" => r.out.is_ok(), "total" => r.counters.total(), "counters" => r.counters.to_json(), "ms" => r.ms }).collect()) }
}

/// Sizes the complexity chart measures for an entry (smaller for the expensive ones).
pub fn sizes(x: &Entry) -> Vec<usize> {
    let heavy = ["n^3", "2^n", "n!", "3^(n/3)", "n^2 2^n", "n^2.71"].iter().any(|h| x.time.contains(h)) || x.shape == algo::Shape::Matrix;
    if heavy {
        vec![4, 6, 8, 10, 12, 14]
    } else if x.time.contains("n^2") || x.time.contains("n m") || x.time.contains("V E") {
        vec![8, 16, 32, 48, 64, 96, 128]
    } else {
        vec![16, 32, 64, 128, 256, 512, 1024]
    }
}

pub fn scaling_json(x: &Entry, gen: &str) -> Json {
    let pts = algo::scaling(x, gen, &sizes(x));
    let fit = algo::fit(&pts, |n| algo::curve(&x.time, n));
    obj! {
        "time" => x.time.as_str(),
        "points" => Json::Array(pts.iter().map(|&(n, c)| Json::Array(vec![n.into(), c.into()])).collect()),
        "constant" => fit.map(|f| Json::from(f.0)).unwrap_or(Json::Null),
        "r2" => fit.map(|f| Json::from(f.1)).unwrap_or(Json::Null),
    }
}

/// Save a user entry (JSON object with id, name, …, dsl) into `<settings>/algorithms/user.json`
/// (a later entry with the same id replaces the earlier one), check it, and reload.
pub fn add_user(entry: &Json) -> Result<String, String> {
    let text = entry.to_compact();
    let parsed = algo::dsl::entries_from_json(&text, "check")?;
    let x = parsed.first().ok_or("no algorithm in the JSON")?;
    algo::dsl::check_example(x)?;
    put_user(&user_dir().join("user.json"), &x.id, entry)?;
    reload();
    Ok(x.id.clone())
}

/// Put one entry into the user's file. A damaged file is copied aside first, or nothing is saved.
fn put_user(path: &std::path::Path, id: &str, entry: &Json) -> Result<(), String> {
    let list = |j: &Json| j.get("algorithms").and_then(Json::as_array).map(|a| a.to_vec());
    let mut all: Vec<Json> = crate::util::read_or_keep(path, |j| list(j).is_some())?.as_ref().and_then(list).unwrap_or_default();
    all.retain(|j| j.get("id").and_then(Json::as_str) != Some(id));
    all.push(entry.clone());
    modeldive_core::map::atomic_write(path, obj! { "algorithms" => Json::Array(all) }.to_pretty().as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_user_file_is_kept() {
        let dir = std::env::temp_dir().join(format!("modeldive-algos-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = dir.join("user.json");
        put_user(&p, "a", &obj! { "id" => "a" }).unwrap();
        put_user(&p, "b", &obj! { "id" => "b" }).unwrap();
        let count = || Json::parse(&std::fs::read_to_string(&p).unwrap()).unwrap().get("algorithms").and_then(Json::as_array).unwrap().len();
        assert_eq!(count(), 2);
        let cut = r#"{"algorithms":[{"id":"a"},"#;
        std::fs::write(&p, cut).unwrap();
        put_user(&p, "c", &obj! { "id" => "c" }).unwrap();
        assert_eq!(count(), 1);
        let bad: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("user.json.bad-")).collect();
        assert_eq!((bad.len(), std::fs::read_to_string(bad[0].path()).unwrap().as_str()), (1, cut));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn typed_inputs_parse() {
        let r = Registry::load(None);
        let x = r.get("bubble-sort").unwrap();
        let i = parse_typed(x, "3, 1 2", &Input::default()).unwrap();
        assert_eq!(i.nums, vec![3.0, 1.0, 2.0]);
        assert!(parse_typed(x, "3 x", &Input::default()).is_err());
        let g = r.get("dijkstra").unwrap();
        let i = parse_typed(g, "0-1:4, 1-2:3", &Input::default()).unwrap();
        assert_eq!(i.graph.n, 3);
        let p = r.get("graham-scan").unwrap();
        assert_eq!(parse_typed(p, "0,0; 1,0; 0,1", &Input::default()).unwrap().pts.len(), 3);
        let m = r.get("cholesky").unwrap();
        assert_eq!(parse_typed(m, "4 1; 1 3", &Input::default()).unwrap().mat.r, 2);
        let s = r.get("kmp").unwrap();
        let i = parse_typed(s, "abcabc | bc", &Input::default()).unwrap();
        assert_eq!((i.text.as_str(), i.pat.as_str()), ("abcabc", "bc"));
        let o = run_json(x, &input_from(x, &obj! { "input" => obj! { "nums" => Json::Array(vec![2.0.into(), 1.0.into()]) } }), 5);
        assert_eq!(o.get("output").and_then(|o| o.get("sorted")).map(Json::to_compact).as_deref(), Some("[1.0,2.0]"));
    }
}
