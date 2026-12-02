//! CLI for ROADMAP 6v (Bioinformatics): `bio open FILE`, `bio algo [ID] [text=] [pattern=] [k=v…]`,
//! `bio esm DIR SEQ [mode=logits|contacts|scan|embed|pll]`.

use modeldive_analysis::{algo, bio};
use modeldive_core::{obj, Error, Json, Result};
use std::path::Path;

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().skip(1).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from))
}

fn mat(m: &[Vec<f32>]) -> Json {
    Json::Array(m.iter().map(|r| Json::Array(r.iter().map(|&x| Json::from(x as f64)).collect())).collect())
}

pub fn run(args: &[String]) -> Option<Result<Json>> {
    if args.first().map(String::as_str)? != "bio" {
        return None;
    }
    let p: Vec<&str> = args.iter().skip(1).filter(|a| !a.contains('=')).map(String::as_str).collect();
    let usage = "usage: modeldive bio [open FILE | algo [ID] [text=] [pattern=] [words=a,b] [param=value…] | esm DIR SEQUENCE [mode=logits|contacts|scan|embed|pll]]";
    Some((|| match p.first().copied().unwrap_or("") {
        "open" => {
            let f = p.get(1).ok_or_else(|| Error::new(usage))?;
            let data = std::fs::read(f).map_err(|e| Error::new(format!("{f}: {e}")))?;
            modeldive_core::bio::summarize(f, &data).map_err(Error::new)
        }
        "algo" => {
            let es = bio::entries();
            let Some(id) = p.get(1) else { return Ok(Json::Array(es.iter().map(|e| obj! { "id" => e.id.as_str(), "name" => e.name.as_str(), "problem" => e.problem.as_str() }).collect())) };
            let e = es.iter().find(|e| e.id == *id || e.id == format!("bio.{id}")).ok_or_else(|| Error::new(format!("no bio algorithm '{id}'")))?;
            let mut inp = algo::Input { text: opt(args, "text").unwrap_or_default(), pat: opt(args, "pattern").unwrap_or_default(), ..Default::default() };
            inp.words = opt(args, "words").map(|w| w.split(',').map(String::from).collect()).unwrap_or_default();
            for a in args.iter().skip(1) {
                if let Some((k, v)) = a.split_once('=') {
                    if let Ok(x) = v.parse::<f64>() {
                        inp = inp.with(k, x);
                    }
                }
            }
            let r = algo::run(e, &inp, opt(args, "steps").and_then(|s| s.parse().ok()).unwrap_or(0));
            Ok(obj! { "id" => r.id.as_str(), "result" => r.out.map_err(Error::new)?, "steps" => r.steps.len(), "counters" => r.counters.to_json(), "ms" => r.ms })
        }
        "esm" => {
            let (d, s) = (p.get(1).ok_or_else(|| Error::new(usage))?, p.get(2).ok_or_else(|| Error::new(usage))?);
            let m = modeldive_engine::bio_esm::Esm::open(Path::new(d)).map_err(Error::new)?;
            Ok(match opt(args, "mode").as_deref().unwrap_or("logits") {
                "contacts" => mat(&m.contacts(&m.forward(&m.encode(s)))),
                "scan" => obj! { "amino" => modeldive_engine::bio_esm::AMINO, "scores" => mat(&m.mutation_scan(s)) },
                "embed" => Json::Array(modeldive_engine::bio_esm::embed(&m, s).iter().map(|&x| Json::from(x as f64)).collect()),
                "pll" => Json::from(m.pseudo_ll(s) as f64),
                _ => {
                    let o = m.forward(&m.encode(s));
                    obj! { "tokens" => Json::Array(o.tokens.iter().map(|&t| t.into()).collect()), "logits" => mat(&o.logits) }
                }
            })
        }
        _ => Err(Error::new(usage)),
    })())
}
