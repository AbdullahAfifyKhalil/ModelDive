//! `modeldive kaggle …`: Kaggle datasets, models and competitions from a terminal.
//! Credentials: `KAGGLE_USERNAME` + `KAGGLE_KEY` or `kaggle.json` (read only); public datasets
//! and models need none.
//!
//! - `kaggle search [datasets|models|competitions] WORDS [sort=] [type=] [license=] [framework=] [owner=]`
//! - `kaggle info REF` (dataset / model / variation / competition page as JSON)
//! - `kaggle open REF` (a model: header-only open of the stub folder; a dataset: download, then profile)
//! - `kaggle download REF` (keep a copy in kagglehub's cache layout)
//! - `kaggle whoami` (where credentials come from; never prints the key)

use modeldive_core::remote::{self, kaggle};
use modeldive_core::{obj, Json, Result};

fn err(e: remote::RemoteError) -> modeldive_core::Error {
    modeldive_core::Error::new(e.to_string())
}

fn files(f: &[kaggle::KFile]) -> Json {
    Json::Array(f.iter().map(|f| obj! { "path" => f.path.clone(), "size" => f.size }).collect())
}

fn spec(text: &str) -> Result<kaggle::Spec> {
    kaggle::parse(text).or_else(|| kaggle::parse(&format!("kaggle:{text}"))).ok_or_else(|| modeldive_core::Error::new("not a Kaggle reference: kaggle://datasets/o/s, kaggle://models/o/m/framework/variation[/version], kaggle://competitions/slug or a kaggle.com link"))
}

pub fn kaggle_cmd(args: &[String]) -> Result<Json> {
    if std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        remote::set_offline(true);
    }
    let opt = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}="))).map(str::to_string);
    let words: Vec<&str> = args.iter().skip(1).map(String::as_str).filter(|a| !a.contains('=')).collect();
    match args.first().map(String::as_str) {
        Some("search") => {
            let (kind, q) = match words.first() {
                Some(&k) if ["datasets", "models", "competitions"].contains(&k) => (k, words[1..].join(" ")),
                _ => ("datasets", words.join(" ")),
            };
            Ok(match kind {
                "models" => {
                    let h = kaggle::search_models(&q, &opt("sort").unwrap_or_else(|| "hotness".into()), &opt("owner").unwrap_or_default(), &opt("framework").unwrap_or_default(), 20).map_err(err)?;
                    Json::Array(h.iter().map(|m| obj! { "ref" => format!("kaggle://models/{}", m.handle), "title" => m.title.clone(), "frameworks" => m.frameworks.clone(), "variations" => m.variations, "votes" => m.votes }).collect())
                }
                "competitions" => {
                    let h = kaggle::search_competitions(&q).map_err(err)?;
                    Json::Array(h.iter().map(|c| obj! { "ref" => format!("kaggle://competitions/{}", c.slug), "title" => c.title.clone(), "deadline" => c.deadline.clone(), "entered" => c.entered }).collect())
                }
                _ => {
                    let h = kaggle::search_datasets(&q, &opt("sort").unwrap_or_else(|| "hottest".into()), &opt("type").unwrap_or_else(|| "all".into()), &opt("license").unwrap_or_else(|| "all".into()), None, opt("max_size").and_then(|v| v.parse().ok()), 1).map_err(err)?;
                    Json::Array(h.iter().map(|d| obj! { "ref" => format!("kaggle://datasets/{}", d.handle), "title" => d.title.clone(), "size" => d.size, "license" => d.license.clone(), "updated" => d.updated.clone(), "votes" => d.votes }).collect())
                }
            })
        }
        Some("info") => {
            let r = words.first().copied().unwrap_or("");
            let bare = r.trim_start_matches("kaggle://models/");
            if r.starts_with("kaggle://models/") && bare.split('/').count() == 2 {
                let m = kaggle::model_info(bare).map_err(err)?;
                return Ok(obj! { "ref" => r, "title" => m.title, "author" => m.author, "variations" => Json::Array(m.instances.iter().map(|i| obj! { "ref" => format!("kaggle://models/{}/{}/{}/{}", m.handle, i.framework, i.variation, i.version), "license" => i.license.clone(), "size" => i.size }).collect()) });
            }
            let s = spec(r)?;
            Ok(match s.kind {
                kaggle::Kind::Dataset => {
                    let d = kaggle::dataset_info(&s.handle, s.version).map_err(err)?;
                    obj! { "ref" => s.uri(), "title" => d.title, "license" => d.license, "size" => d.size, "version" => d.version, "versions" => Json::Array(d.versions.iter().map(|v| Json::from(v.0 as i64)).collect()), "files" => files(&d.files), "from_cache" => d.from_cache }
                }
                kaggle::Kind::Model => {
                    let m = kaggle::model_info(&s.handle).map_err(err)?;
                    let i = m.instances.iter().find(|i| i.framework.eq_ignore_ascii_case(&s.framework) && i.variation == s.variation).ok_or_else(|| modeldive_core::Error::new("no such framework / variation"))?;
                    let v = s.version.unwrap_or(i.version).max(1);
                    let f = kaggle::instance_files(&s.handle, &i.framework, &i.variation, v).map_err(err)?;
                    obj! { "ref" => s.uri(), "title" => m.title, "framework" => i.framework.clone(), "variation" => i.variation.clone(), "version" => v, "license" => i.license.clone(), "files" => files(&f) }
                }
                kaggle::Kind::Competition => obj! { "ref" => s.uri(), "files" => files(&kaggle::competition_files(&s.handle).map_err(err)?) },
            })
        }
        Some("open") => {
            let s = spec(words.first().copied().unwrap_or(""))?;
            let path = kaggle::open_spec(&s, &|_, _| {}).map_err(err)?;
            if s.kind == kaggle::Kind::Model {
                let total = remote::manifest_of(&path).and_then(|m| m.get("total").and_then(Json::as_f64)).unwrap_or(0.0) as u64;
                remote::reset_stats(total);
                let src = modeldive_core::open(&path)?;
                let (fetched, cached, _, requests) = remote::stats();
                Ok(obj! { "path" => path.display().to_string(), "format" => src.format(), "tensors" => src.tensors().len(), "fetched" => fetched, "from_cache" => cached, "requests" => requests, "remote_bytes" => total })
            } else {
                let ds = modeldive_core::datasets::open(&path, 1000)?;
                Ok(obj! { "path" => path.display().to_string(), "format" => ds.format, "rows_read" => ds.rows.len(), "total_rows" => ds.total_rows, "bytes" => ds.bytes })
            }
        }
        Some("download") => {
            let s = kaggle::Spec { path: None, ..spec(words.first().copied().unwrap_or(""))? };
            let (version, f) = match s.kind {
                kaggle::Kind::Dataset => {
                    let d = kaggle::dataset_info(&s.handle, s.version).map_err(err)?;
                    (d.version, d.files)
                }
                kaggle::Kind::Model => {
                    let m = kaggle::model_info(&s.handle).map_err(err)?;
                    let i = m.instances.iter().find(|i| i.framework.eq_ignore_ascii_case(&s.framework) && i.variation == s.variation).ok_or_else(|| modeldive_core::Error::new("no such framework / variation"))?;
                    let v = s.version.unwrap_or(i.version).max(1);
                    (v, kaggle::instance_files(&s.handle, &i.framework, &i.variation, v).map_err(err)?)
                }
                kaggle::Kind::Competition => (0, kaggle::competition_files(&s.handle).map_err(err)?),
            };
            let s = kaggle::Spec { framework: if s.kind == kaggle::Kind::Model { kaggle::model_info(&s.handle).ok().and_then(|m| m.instances.into_iter().find(|i| i.framework.eq_ignore_ascii_case(&s.framework)).map(|i| i.framework)).unwrap_or(s.framework.clone()) } else { s.framework.clone() }, ..s };
            let dir = kaggle::keep(&s, version, &f, &|d, t, name| eprintln!("{name} {d}/{t}")).map_err(err)?;
            Ok(obj! { "folder" => dir.display().to_string(), "files" => f.len(), "bytes" => f.iter().map(|x| x.size).sum::<u64>() })
        }
        Some("whoami") => Ok(obj! { "credentials" => kaggle::credentials_source(), "username" => kaggle::credentials().map(|c| c.0.username), "endpoint" => kaggle::endpoint() }),
        _ => Err(modeldive_core::Error::new("usage: modeldive kaggle search|info|open|download|whoami …")),
    }
}
