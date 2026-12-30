//! CLI for ROADMAP E22/E24/E25/E28: `parity`, `runs`, `dataset-loss`, `contamination`, `plugins`.

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::pro::{datalink, plugins, runs};
use std::path::Path;

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().skip(1).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from))
}
fn pos(args: &[String]) -> Vec<&str> {
    args.iter().skip(1).filter(|a| !a.contains('=')).map(String::as_str).collect()
}

pub fn run(args: &[String]) -> Option<Result<Json>> {
    let p = pos(args);
    let need = |i: usize, usage: &str| p.get(i).copied().ok_or_else(|| Error::new(format!("usage: modeldive {usage}")));
    Some(match args.first().map(String::as_str)? {
        // modeldive parity BASE CONVERTED [kl_tol=0.1] [top1_min=0.85] [chunks=2] [ctx=256] [text_file=]
        "parity" => (|| {
            let usage = "parity BASE CONVERTED [kl_tol=] [top1_min=] [chunks=] [ctx=] [text_file=] [images=DIR|clips=DIR]";
            let mut a = obj! { "base" => need(0, usage)?, "converted" => need(1, usage)? };
            for k in ["kl_tol", "top1_min", "chunks", "ctx"] {
                if let Some(v) = opt(args, k) {
                    a.insert(k, v.parse::<f64>().map_err(|_| Error::new(format!("{k} is a number, not {v:?}")))?);
                }
            }
            if let Some(f) = opt(args, "text_file") {
                a.insert("text_file", f);
            }
            for k in ["images", "clips"] {
                if let Some(v) = opt(args, k) {
                    a.insert(k, Json::Array(v.split(',').map(Json::from).collect()));
                }
            }
            let r = modeldive_engine::weights::ops::run("parity", &a, &|k, m| {
                if std::env::var_os("MODELDIVE_QUIET").is_none() {
                    eprint!("\r{:>3.0}% {m}   ", k * 100.0);
                }
            });
            if std::env::var_os("MODELDIVE_QUIET").is_none() {
                eprintln!();
            }
            // A conversion that misses the tolerances ends with an error, so a script can stop on it.
            let j = r?;
            if j.get("pass").and_then(Json::as_bool) == Some(false) {
                println!("{}", j.to_pretty());
                return Err(Error::new("parity: the converted model does not pass"));
            }
            Ok(j)
        })(),
        // modeldive runs PATH [tag=loss] [points]
        "runs" => (|| {
            let list = runs::load(Path::new(need(0, "runs PATH [tag=TAG] [points]")?)).map_err(Error::new)?;
            let points = args.iter().any(|a| a == "points");
            let tag = opt(args, "tag");
            let mut out: Vec<Json> = Vec::new();
            for r in &list {
                let mut j = r.to_json(points);
                if let Some(t) = &tag {
                    j.insert("tag", t.as_str());
                    j.insert("last", r.last(t).map(Json::from).unwrap_or(Json::Null));
                    j.insert("best", r.best(t).map(Json::from).unwrap_or(Json::Null));
                }
                out.push(j);
            }
            let shown: Vec<&runs::Run> = list.iter().collect();
            let (diff, _) = runs::hparam_table(&shown);
            Ok(obj! { "runs" => Json::Array(out), "differing_hparams" => Json::Array(diff.into_iter().map(|(k, v)| obj! { "key" => k, "values" => Json::Array(v.into_iter().map(Json::from).collect()) }).collect()) })
        })(),
        // modeldive dataset-loss MODEL DATA [limit=200]
        "dataset-loss" => (|| {
            let usage = "dataset-loss MODEL DATA [limit=N]";
            let m = modeldive_studio::pro::eval::open_engine(need(0, usage)?).map_err(Error::new)?;
            let rows = datalink::read(need(1, usage)?).map_err(Error::new)?;
            let limit = opt(args, "limit").and_then(|v| v.parse().ok()).unwrap_or(200usize);
            let mut out = Vec::new();
            for (i, row) in rows.iter().take(limit).enumerate() {
                let text = datalink::row_text(row);
                if let Ok((nll, ppl, min_k, tokens)) = datalink::row_loss(&m.engine, &text, 512) {
                    out.push(obj! { "row" => i as i64, "nll" => nll, "perplexity" => ppl, "min_k" => min_k, "tokens" => tokens as i64 });
                }
            }
            let mean = out.iter().filter_map(|r| r.get("nll").and_then(Json::as_f64)).sum::<f64>() / out.len().max(1) as f64;
            Ok(obj! { "model" => m.name, "rows" => out.len() as i64, "mean_nll" => mean, "per_row" => Json::Array(out) })
        })(),
        // modeldive contamination TRAIN EVAL [n=13] [model=PATH] [limit=]
        "contamination" => (|| {
            let usage = "contamination TRAIN EVAL [n=13] [model=PATH] [limit=N]";
            let train = datalink::read(need(0, usage)?).map_err(Error::new)?;
            let eval = datalink::read(need(1, usage)?).map_err(Error::new)?;
            let n = opt(args, "n").and_then(|v| v.parse().ok()).unwrap_or(13usize);
            let limit = opt(args, "limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
            let engine = opt(args, "model").map(|m| modeldive_studio::pro::eval::open_engine(&m)).transpose().map_err(Error::new)?;
            let texts: Vec<String> = train.iter().map(datalink::row_text).collect();
            let ix = datalink::Index::build(texts.iter().map(String::as_str), n);
            let rows: Vec<Json> = eval
                .iter()
                .take(limit)
                .enumerate()
                .map(|(i, r)| {
                    let text = datalink::row_text(r);
                    let (ov, seen, total) = ix.overlap(&text);
                    let mk = engine.as_ref().and_then(|e| datalink::row_loss(&e.engine, &text, 256).ok()).map(|x| x.2);
                    obj! { "row" => i as i64, "overlap" => ov, "ngrams_seen" => seen as i64, "ngrams" => total as i64, "min_k" => mk.map(Json::from).unwrap_or(Json::Null), "verdict" => datalink::row_verdict(ov, mk) }
                })
                .collect();
            Ok(obj! { "n" => n as i64, "train_rows" => ix.rows as i64, "summary" => datalink::summary(&rows), "rows" => Json::Array(rows) })
        })(),
        // modeldive plugins [list] | plugins run ID [ACTION] [args=JSON]
        "plugins" => (|| match p.first().copied() {
            None | Some("list") => Ok(obj! { "folder" => plugins::folder().display().to_string(), "plugins" => Json::Array(plugins::list().iter().map(plugins::Plugin::to_json).collect()) }),
            Some("run") => {
                let id = need(1, "plugins run ID [ACTION] [args=JSON]")?;
                let pl = plugins::list().into_iter().find(|x| x.id == id).ok_or_else(|| Error::new(format!("no plugin {id} in {}", plugins::folder().display())))?;
                let action = p.get(2).copied().unwrap_or("");
                let a = opt(args, "args").map(|s| Json::parse(&s)).transpose()?.unwrap_or_else(Json::object);
                let log = std::sync::Arc::new(std::sync::Mutex::new(plugins::RunLog::default()));
                // Without the app there is no catalog: the plugin's calls answer "unavailable".
                plugins::run(&pl, action, &a, None, log.clone());
                let l = log.lock().map(|l| l.clone()).unwrap_or_default();
                match l.done {
                    Some(Ok(j)) => Ok(obj! { "result" => j, "log" => Json::Array(l.lines.into_iter().map(Json::from).collect()) }),
                    Some(Err(e)) => Err(Error::new(e)),
                    None => Err(Error::new("no answer")),
                }
            }
            Some(o) => Err(Error::new(format!("plugins {o}: use list or run"))),
        })(),
        _ => return None,
    })
}
