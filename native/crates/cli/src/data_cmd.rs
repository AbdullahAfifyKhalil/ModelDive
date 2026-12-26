//! `modeldive data …`: the data toolkit from the command line (`modeldive_core::datatk`).

use std::path::Path;

use modeldive_core::datatk::{self, chart, profile, stream, Recipe};
use modeldive_core::{obj, Error, Json, Result};

pub const HELP: &str = "\
Data toolkit (Datasets → Data prep):
  modeldive data profile FILE [stream] [corr=pearson|spearman|kendall|cramers_v|mutual_info]
        Types, missing, distinct, distributions, correlations, duplicates (stream: whole file, chunked)
  modeldive data apply FILE RECIPE.json|'{json}'|'[steps]' [out=OUT.csv|.jsonl] [rows=N]
        Run a recipe in memory (prints a report and the first rows, or writes OUT)
  modeldive data stream FILE RECIPE out=OUT.csv|.jsonl [chunk=65536]
        Run a recipe out of core: fitting passes, then chunk by chunk
  modeldive data python RECIPE [source=FILE]   The recipe as a pandas script
  modeldive data chart FILE KIND [x=COL] [y=COL] [by=COL]   Chart data (histogram, box, violin, scatter, pair,
        heatmap, timeseries, bar, ecdf, qq, missingness)
  modeldive data check FILE splits|schema|anomalies [split=COL] [target=COL] [group=COL]
        Drift (PSI, KS, chi-square) and leakage between splits, inferred schema + validation, anomaly scores
  modeldive data export FILE OUT.parquet|.arrow|.tar [recipe=R.json] [files=COL,COL] [shard=1000]
        Write the (prepared) data as Parquet, Arrow IPC or WebDataset shards
  modeldive data ops                           Every step and its parameters
  Chart kinds also include kde, parallel and sankey; output files of apply/stream may be .parquet/.arrow/.tar.
";

fn progress(f: f32, m: &str) -> bool {
    if std::env::var_os("MODELDIVE_QUIET").is_none() {
        eprint!("\r{:5.1}%  {:<70}", f * 100.0, m.chars().take(70).collect::<String>());
    }
    true
}

fn kv<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().find_map(|a| a.strip_prefix(k).and_then(|r| r.strip_prefix('=')))
}

fn recipe_arg(s: &str) -> Result<Recipe> {
    let text = if Path::new(s).is_file() { std::fs::read_to_string(s)? } else { s.to_string() };
    Recipe::from_json(&Json::parse(&text)?)
}

pub fn run(args: &[String]) -> Result<Json> {
    modeldive_studio::views::datatk::register_hooks();
    let a = |i: usize| args.get(i).map(String::as_str).ok_or_else(|| Error::new(HELP));
    match args.first().map(String::as_str) {
        Some("check") => {
            let f = datatk::frame::read(Path::new(a(1)?), usize::MAX, &progress)?;
            eprintln!();
            let split = kv(args, "split").unwrap_or("split");
            Ok(match a(2)? {
                "schema" => {
                    let schema = datatk::checks::infer_schema(&f);
                    let (ok, found) = datatk::checks::validate(&f, &schema)?;
                    obj! {"schema" => schema, "invalid_rows" => ok.iter().filter(|b| !**b).count(), "violations" => found}
                }
                "anomalies" => {
                    let cols: Vec<String> = f.cols.iter().filter(|c| matches!(c.data, datatk::Data::Num(_))).map(|c| c.name.clone()).collect();
                    let (x, p) = datatk::checks::matrix(&f, &cols, false)?;
                    let s = datatk::checks::isolation_forest(&x, p, 100, 0);
                    obj! {"columns" => Json::Array(cols.into_iter().map(Json::Str).collect()), "scores" => Json::Array(s.into_iter().map(Json::Float).collect())}
                }
                _ => obj! {"drift" => datatk::checks::drift(&f, split, &[])?, "leakage" => datatk::checks::leakage(&f, split, &[], kv(args, "group").unwrap_or(""), kv(args, "target").unwrap_or(""))?},
            })
        }
        Some("export") => {
            let input = Path::new(a(1)?);
            let mut f = datatk::frame::read(input, usize::MAX, &progress)?;
            eprintln!();
            if let Some(r) = kv(args, "recipe") {
                f = recipe_arg(r)?.apply(f, input.parent())?.0;
            }
            let files: Vec<String> = kv(args, "files").map(|x| x.split(',').map(String::from).collect()).unwrap_or_default();
            let out = datatk::export::save(&f, Path::new(a(2)?), &files, kv(args, "shard").and_then(|x| x.parse().ok()).unwrap_or(1000))?;
            Ok(obj! {"rows" => f.rows(), "files" => Json::Array(out.into_iter().map(|p| Json::Str(p.display().to_string())).collect())})
        }
        Some("profile") => {
            let path = Path::new(a(1)?);
            let mut p = if args.iter().any(|x| x == "stream") {
                stream::profile(path, 65_536, &progress, &mut |_| {})?
            } else {
                let t = std::time::Instant::now();
                let f = datatk::frame::read(path, usize::MAX, &progress)?;
                let read = t.elapsed().as_secs_f64();
                let mut p = profile::profile(&f);
                p.insert("read_seconds", read);
                p.insert("seconds", t.elapsed().as_secs_f64());
                if let Some(m) = kv(args, "corr") {
                    p.insert("correlations", profile::correlations(&f, m));
                }
                p
            };
            p.insert("source", path.display().to_string());
            eprintln!();
            Ok(p)
        }
        Some("apply") => {
            let path = Path::new(a(1)?);
            let r = recipe_arg(a(2)?)?;
            let t = std::time::Instant::now();
            let f = datatk::frame::read(path, usize::MAX, &progress)?;
            let read = t.elapsed().as_secs_f64();
            let (g, reports) = r.apply(f, path.parent())?;
            let mut out = obj! {"rows" => g.rows(), "columns" => g.names().into_iter().map(Json::Str).collect::<Vec<_>>(), "reports" => Json::Array(reports), "read_seconds" => read, "seconds" => t.elapsed().as_secs_f64()};
            if let Some(o) = kv(args, "out") {
                g.save(Path::new(o))?;
                modeldive_studio::journal::cleaned(&path.to_string_lossy(), o, g.rows());
                out.insert("output", o);
            } else {
                out.insert("head", Json::Array(g.to_rows(kv(args, "rows").and_then(|x| x.parse().ok()).unwrap_or(10))));
            }
            eprintln!();
            Ok(out)
        }
        Some("stream") => {
            let path = Path::new(a(1)?);
            let r = recipe_arg(a(2)?)?;
            let o = kv(args, "out").ok_or_else(|| Error::new("stream needs out=FILE.csv|.jsonl"))?;
            let chunk = kv(args, "chunk").and_then(|x| x.parse().ok()).unwrap_or(65_536);
            let rep = stream::run(&r, path, Path::new(o), chunk, &progress)?;
            modeldive_studio::journal::cleaned(&path.to_string_lossy(), o, rep.get("rows_out").and_then(Json::as_i64).unwrap_or(0).max(0) as usize);
            eprintln!();
            Ok(rep)
        }
        Some("python") => {
            let mut r = recipe_arg(a(1)?)?;
            if let Some(s) = kv(args, "source") {
                r.source = s.to_string();
            }
            print!("{}", r.python());
            std::process::exit(0)
        }
        Some("chart") => {
            let path = Path::new(a(1)?);
            let f = datatk::frame::read(path, usize::MAX, &progress)?;
            let mut spec = obj! {"kind" => a(2)?};
            for k in ["x", "y", "by", "every", "method"] {
                if let Some(v) = kv(args, k) {
                    spec.insert(k, v);
                }
            }
            eprintln!();
            chart::chart(&f, &spec)
        }
        Some("ops") => Ok(datatk::ops_help()),
        _ => Err(Error::new(HELP)),
    }
}
