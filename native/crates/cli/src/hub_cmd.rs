//! `modeldive hub …`: the Hugging Face source from a terminal (search, info, header-only open,
//! one tensor's bytes, comparing with a local copy).

use modeldive_core::remote::{self, hub};
use modeldive_core::{obj, Json, Result, Source};

fn err(e: remote::RemoteError) -> modeldive_core::Error {
    modeldive_core::Error::new(e.to_string())
}

/// FNV-1a 64 of bytes, for comparing a fetched tensor with the local file.
fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn stats() -> Json {
    let (fetched, cached, total, requests) = remote::stats();
    obj! { "fetched" => fetched, "from_cache" => cached, "model_bytes" => total, "requests" => requests }
}

fn open(spec: &str) -> Result<Box<dyn Source>> {
    if std::env::var_os("MODELDIVE_OFFLINE").is_some() {
        remote::set_offline(true);
    }
    let path = hub::resolve(spec, &|_, _| {}).ok_or_else(|| modeldive_core::Error::new("not a remote spec"))?.map_err(err)?;
    let total = remote::manifest_of(&path).and_then(|m| m.get("total").and_then(Json::as_f64)).unwrap_or(0.0) as u64;
    remote::reset_stats(total);
    modeldive_core::open(&path)
}

pub fn hub_cmd(args: &[String]) -> Result<Json> {
    let arg = |i: usize| args.get(i).cloned().unwrap_or_default();
    match args.first().map(String::as_str) {
        Some("search") => {
            let hits = hub::search(&arg(1), args.get(2).map(String::as_str), args.get(3).map(String::as_str), "downloads", 10).map_err(err)?;
            Ok(Json::Array(hits.iter().map(|h| obj! { "id" => h.id.clone(), "task" => h.pipeline_tag.clone(), "library" => h.library.clone(), "downloads" => h.downloads, "likes" => h.likes }).collect()))
        }
        Some("info") => {
            let spec = hub::parse(&arg(1)).ok_or_else(|| modeldive_core::Error::new("not a repo id"))?;
            let info = hub::repo_info(&spec.repo, &spec.revision).map_err(err)?;
            let chosen = hub::choose_files(&info, None);
            Ok(obj! {
                "id" => info.id.clone(), "sha" => info.sha.clone(), "task" => info.pipeline_tag.clone(), "library" => info.library.clone(),
                "license" => info.license.clone(), "gated" => info.gated, "files" => info.files.len(), "size" => info.total_size(),
                "chosen" => chosen, "gguf_variants" => Json::Array(hub::gguf_variants(&info).iter().map(|v| obj! { "label" => v.0.clone(), "size" => v.2 }).collect()),
            })
        }
        Some("open") => {
            let s = open(&arg(1))?;
            let summary = modeldive_core::summary::summarize(s.as_ref());
            Ok(obj! { "format" => s.format(), "tensors" => s.tensors().len(), "params" => summary.get("parameters").cloned(), "bytes" => stats() })
        }
        Some("tensor") => {
            let s = open(&arg(1))?;
            let name = arg(2);
            let info = s.info(&name)?.clone();
            let bytes = s.read_bytes(&name, 0, info.numel())?;
            Ok(obj! { "name" => name, "nbytes" => bytes.len(), "fnv64" => fnv(&bytes), "bytes" => stats() })
        }
        Some("compare") => {
            // hub compare SPEC LOCAL_PATH [TENSOR]: same tensor table, and the same bytes for one tensor.
            let remote_src = open(&arg(1))?;
            let local = modeldive_core::open(std::path::Path::new(&arg(2)))?;
            let table = |s: &dyn Source| s.tensors().iter().map(|t| format!("{}|{:?}|{}|{}", t.name, t.shape, t.dtype, t.nbytes)).collect::<Vec<_>>();
            let (a, b) = (table(remote_src.as_ref()), table(local.as_ref()));
            let name = args.get(3).cloned().unwrap_or_else(|| remote_src.tensors().iter().min_by_key(|t| t.nbytes).map(|t| t.name.clone()).unwrap_or_default());
            let n = remote_src.info(&name)?.numel();
            let rb = remote_src.read_bytes(&name, 0, n)?;
            let lb = local.read_bytes(&name, 0, n)?;
            Ok(obj! { "tensors_remote" => a.len(), "tensors_local" => b.len(), "tables_equal" => a == b, "tensor" => name, "nbytes" => rb.len(), "fnv_remote" => fnv(&rb), "fnv_local" => fnv(&lb), "bytes_equal" => rb == lb, "bytes" => stats() })
        }
        Some("fetch") => {
            // hub fetch SPEC: stream the largest weights file into memory (speed test), not kept.
            let path = hub::resolve(&arg(1), &|_, _| {}).ok_or_else(|| modeldive_core::Error::new("not a remote spec"))?.map_err(err)?;
            let stub = remote::stub_folder(&path).ok_or_else(|| modeldive_core::Error::new("not a stub"))?;
            let f = remote::files_of(&stub).into_iter().max_by_key(|f| f.size).ok_or_else(|| modeldive_core::Error::new("no weights file"))?;
            remote::reset_stats(f.size);
            let t = std::time::Instant::now();
            let bytes = f.read_all(&|_, _| {})?;
            let secs = t.elapsed().as_secs_f64();
            Ok(obj! { "file" => f.name.clone(), "size" => bytes.len(), "seconds" => secs, "mb_per_s" => bytes.len() as f64 / 1e6 / secs.max(1e-9), "fnv64" => fnv(&bytes), "bytes" => stats(),
                "native_requests" => remote::http::NATIVE_REQUESTS.load(std::sync::atomic::Ordering::Relaxed), "curl_requests" => remote::http::CURL_REQUESTS.load(std::sync::atomic::Ordering::Relaxed) })
        }
        Some("family") => {
            // hub family REPO: the registry's verdict from the Hub API and the small JSON files
            // only (config.json, model_index.json, modules.json) — no weights.
            let spec = hub::parse(&arg(1)).ok_or_else(|| modeldive_core::Error::new("not a repo id"))?;
            let info = hub::repo_info(&spec.repo, &spec.revision).map_err(err)?;
            let small = |name: &str| -> Json {
                if info.file(name).is_none_or(|f| f.size > 4 << 20) {
                    return Json::Null;
                }
                let mut g = remote::http::Get::new(&hub::resolve_url(&info.id, &info.sha, name));
                g.token = remote::token();
                remote::http::get(&g).ok().and_then(|r| Json::parse(&String::from_utf8_lossy(&r.body)).ok()).unwrap_or(Json::Null)
            };
            let e = modeldive_engine::family::Evidence {
                config: small("config.json"),
                model_index: small("model_index.json"),
                modules: small("modules.json"),
                adapter: small("adapter_config.json"),
                pipeline_tag: info.pipeline_tag.clone(),
                library: info.library.clone(),
                tags: info.tags.clone(),
                files: info.files.iter().map(|f| f.path.clone()).collect(),
                ..Default::default()
            };
            let m = modeldive_engine::family::detect_from(&e);
            Ok(obj! { "id" => info.id.clone(), "family" => m.family.id, "confidence" => m.confidence as f64, "task" => info.pipeline_tag.clone(), "library" => info.library.clone(),
                "model_type" => e.config.get("model_type").cloned().unwrap_or(Json::Null) })
        }
        Some("keep") => {
            let path = hub::resolve(&arg(1), &|_, _| {}).ok_or_else(|| modeldive_core::Error::new("not a remote spec"))?.map_err(err)?;
            let stub = remote::stub_folder(&path).ok_or_else(|| modeldive_core::Error::new("not a stub"))?;
            let snap = remote::local_copy::keep(&stub, &|d, t, f| eprintln!("{d}/{t} {f}")).map_err(err)?;
            Ok(obj! { "snapshot" => snap.display().to_string() })
        }
        _ => Err(modeldive_core::Error::new("modeldive hub search Q [task] [library] | info REPO | open SPEC | tensor SPEC NAME | compare SPEC LOCAL [NAME] | keep SPEC | fetch SPEC")),
    }
}
