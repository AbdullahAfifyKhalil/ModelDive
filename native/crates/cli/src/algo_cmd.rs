//! CLI for ROADMAP 6u: `modeldive algo [list [QUERY] [family=] | table | show ID | run ID [generator=] [size=] [seed=] [input=JSON] [trace] | race ID … | scaling ID [generator=] | add FILE.json | catalog [QUERY] [page=] [per=] | import FILE.algocat | rooms | catalog-bench [N]]`.

use modeldive_core::{Error, Json, Result};
use modeldive_studio::algos;

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().skip(1).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from))
}

pub fn run(args: &[String]) -> Option<Result<Json>> {
    if args.first().map(String::as_str) != Some("algo") {
        return None;
    }
    const KNOWN_KEYS: &[&str] = &["family=", "generator=", "size=", "seed=", "input=", "page=", "per="];
    let p: Vec<&str> = args
        .iter()
        .skip(1)
        .filter(|a| !KNOWN_KEYS.iter().any(|k| a.starts_with(k)))
        .map(String::as_str)
        .collect();
    let usage = "usage: modeldive algo [list [QUERY] [family=] | table | show ID | run ID [generator=] [size=] [seed=] [input=JSON] [trace] | race ID [RIVAL …] | scaling ID [generator=] | add FILE.json | catalog [QUERY] [page=] [per=] | import FILE.algocat | rooms | catalog-bench [N]]";
    let reg = algos::registry();
    let entry = |i: usize| -> Result<modeldive_analysis::algo::Entry> {
        let id = p.get(i).ok_or_else(|| Error::new(usage))?;
        algos::lookup(id).ok_or_else(|| Error::new(format!("no algorithm called {id}")))
    };
    let mut a = Json::object();
    for k in ["generator", "size", "seed"] {
        if let Some(v) = opt(args, k) {
            a.insert(k, v.parse::<f64>().map(Json::from).unwrap_or(Json::from(v)));
        }
    }
    if let Some(j) = opt(args, "input") {
        match Json::parse(&j) {
            Ok(j) => a.insert("input", j),
            Err(e) => return Some(Err(Error::new(format!("input= is not JSON: {e}")))),
        }
    }
    Some((|| match p.first().copied().unwrap_or("list") {
        "list" => Ok(algos::list_json(&reg, &p[1.min(p.len())..].join(" "), &opt(args, "family").unwrap_or_default(), 10_000)),
        "table" => Ok(algos::table_json(&reg)),
        "show" => {
            let x = entry(1)?;
            let b = x.probe_behavior();
            let mut j = x.to_json();
            j.insert(
                "behavior",
                modeldive_core::obj! {
                    "frames" => b.frames as i64,
                    "is_animated" => b.is_animated,
                    "scales_with_n" => b.scales_with_n,
                },
            );
            Ok(j)
        }
        "run" => {
            let x = entry(1)?;
            let i = algos::input_from(&x, &a);
            Ok(algos::run_json(&x, &i, if p.contains(&"trace") { 4000 } else { 0 }))
        }
        "race" => {
            let x = entry(1)?;
            let mut j = algos::race_json(&reg, &x, &algos::input_from(&x, &a));
            // Named rivals: only those run against it.
            if p.len() > 2 {
                let mut ids = Vec::new();
                for i in 1..p.len() {
                    let y = entry(i)?;
                    if y.problem != x.problem {
                        return Err(Error::new(format!("{} and {} do not solve the same problem", x.id, y.id)));
                    }
                    ids.push(y.id.clone());
                }
                let kept: Vec<Json> = j.get("ranking").and_then(Json::as_array).map(|r| r.iter().filter(|e| ids.iter().any(|i| e.get("id").and_then(Json::as_str) == Some(i.as_str()))).cloned().collect()).unwrap_or_default();
                j.insert("ranking", Json::Array(kept));
            }
            Ok(j)
        }
        "scaling" => Ok(algos::scaling_json(&entry(1)?, &opt(args, "generator").unwrap_or_else(|| "random".into()))),
        "add" => {
            let f = p.get(1).ok_or_else(|| Error::new(usage))?;
            let t = std::fs::read_to_string(f).map_err(|e| Error::new(e.to_string()))?;
            let j = Json::parse(&t).map_err(|e| Error::new(e.to_string()))?;
            algos::add_user(&j).map(Json::from).map_err(Error::new)
        }
        "catalog" => {
            let page = opt(args, "page").and_then(|v| v.parse().ok()).unwrap_or(0);
            let per = opt(args, "per").and_then(|v| v.parse().ok()).unwrap_or(50);
            Ok(algos::catalog_json(&p[1.min(p.len())..].join(" "), page, per))
        }
        "import" => {
            let f = p.get(1).ok_or_else(|| Error::new(usage))?;
            algos::import_catalog(std::path::Path::new(f)).map(Json::from).map_err(Error::new)
        }
        "rooms" => Ok(algos::rooms_json()),
        "catalog-bench" => {
            // Build a synthetic catalogue in memory and time the index and some queries.
            let n: usize = p.get(1).and_then(|v| v.parse().ok()).unwrap_or(1_000_000);
            if n == 0 {
                return Err(Error::new("catalog-bench needs N >= 1"));
            }
            let text = modeldive_analysis::algo::catalog::synthetic(n);
            let t0 = std::time::Instant::now();
            let c = modeldive_analysis::algo::catalog::Catalog::parse(&text, "synthetic");
            let build = t0.elapsed().as_secs_f64() * 1e3;
            let mut qs = Vec::new();
            for q in ["parallel heap", "sort", "quantum walk 77", &format!("cat {}", n - 1), "zzz", "s"] {
                let t = std::time::Instant::now();
                let (total, _) = c.search(q, 0, 50);
                qs.push(modeldive_core::obj! { "query" => q, "matches" => total, "ms" => t.elapsed().as_secs_f64() * 1e3 });
            }
            Ok(modeldive_core::obj! { "entries" => c.len(), "text_mb" => text.len() as f64 / 1e6, "build_ms" => build, "memory_mb" => c.memory_bytes() as f64 / 1e6, "tokens" => c.tokens(), "queries" => Json::Array(qs) })
        }
        _ => Err(Error::new(usage)),
    })())
}
