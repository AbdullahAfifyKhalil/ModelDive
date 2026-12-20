//! CLI for Bioinformatics: `bio open FILE`, `bio algo [ID] [text=] [pattern=] [k=v…]`,
//! `bio esm DIR SEQ [mode=logits|contacts|scan|embed|pll]`,
//! `bio alphafold UNIPROT_ID [compare=PDB_ID] [cache=DIR]`,
//! `bio uniprot QUERY [limit=10] [entry=true]`,
//! `bio pdb PDB_ID [cache=DIR]`,
//! `bio cellgemma MODEL_DIR [context=...] [kind=...] [perturbation=...] [decoder=NAME] [h5ad=FILE] [cell=0] [max_tokens=48]`.

use modeldive_analysis::{algo, bio, bio4};
use modeldive_core::{bio_db, obj, Error, Json, Result};
use std::path::{Path, PathBuf};

fn opt(args: &[String], k: &str) -> Option<String> {
    args.iter().skip(1).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from))
}

fn mat(m: &[Vec<f32>]) -> Json {
    Json::Array(m.iter().map(|r| Json::Array(r.iter().map(|&x| Json::from(x as f64)).collect())).collect())
}

fn dssp_json(ss: &[char]) -> Json {
    let n = ss.len().max(1) as f64;
    let h = ss.iter().filter(|&&c| c == 'H').count();
    let e = ss.iter().filter(|&&c| c == 'E').count();
    let c = ss.len().saturating_sub(h + e);
    let seq: String = ss.iter().collect();
    obj! {
        "ss" => seq.as_str(),
        "helix_pct" => h as f64 / n * 100.0,
        "strand_pct" => e as f64 / n * 100.0,
        "coil_pct" => c as f64 / n * 100.0,
    }
}

fn co_json((rco, rg, contacts, end_to_end): (f64, f64, usize, f64)) -> Json {
    obj! {
        "rco" => rco,
        "rg_angstrom" => rg,
        "contacts" => contacts,
        "end_to_end_angstrom" => end_to_end,
    }
}

fn cache_dir(args: &[String]) -> PathBuf {
    opt(args, "cache")
        .map(PathBuf::from)
        .unwrap_or_else(|| modeldive_studio::settings::dir().join("bio_cache"))
}

pub fn run(args: &[String]) -> Option<Result<Json>> {
    if args.first().map(String::as_str)? != "bio" {
        return None;
    }
    const KNOWN_KEYS: &[&str] = &["text=", "pattern=", "words=", "mode=", "compare=", "limit=", "context=", "kind=", "perturbation=", "decoder=", "h5ad=", "cell=", "max_tokens="];
    let is_kv = |a: &str| {
        KNOWN_KEYS.iter().any(|k| a.starts_with(k))
            || a.split_once('=').is_some_and(|(k, v)| !k.is_empty() && !k.contains('/') && !k.contains('\\') && v.parse::<f64>().is_ok())
    };
    let p: Vec<&str> = args.iter().skip(1).filter(|a| !is_kv(a)).map(String::as_str).collect();
    let usage = "usage: modeldive bio [open FILE | algo [ID] [text=] [pattern=] [words=a,b] [param=value…] | esm DIR SEQUENCE [mode=logits|contacts|scan|embed|pll] | alphafold UNIPROT_ID [compare=PDB_ID] | uniprot QUERY [limit=10] | pdb PDB_ID | cellgemma MODEL_DIR [context=] [kind=] [perturbation=] [decoder=] [h5ad=] [cell=0] [max_tokens=48]]";
    Some((|| match p.first().copied().unwrap_or("") {
        "open" => {
            let f = p.get(1).ok_or_else(|| Error::new(usage))?;
            let data = std::fs::read(f).map_err(|e| Error::new(format!("{f}: {e}")))?;
            modeldive_core::bio::summarize(f, &data).map_err(Error::new)
        }
        "algo" => {
            let es = bio::entries();
            let Some(id) = p.get(1) else {
                return Ok(Json::Array(es.iter().map(|e| obj! { "id" => e.id.as_str(), "name" => e.name.as_str(), "problem" => e.problem.as_str() }).collect()));
            };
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
        "alphafold" => {
            let acc = p.get(1).ok_or_else(|| Error::new(usage))?;
            let cache = cache_dir(args);
            let offline = opt(args, "offline").as_deref() == Some("true");
            let bundle = bio_db::fetch_alphafold(acc, &cache, offline).map_err(Error::new)?;
            let plddt_vals = bundle.structure.ca_plddt();
            let plddt = bio4::analyze_plddt(&plddt_vals);
            let pae_report = bundle.pae.as_ref().map(|m| bio4::analyze_pae(&m.values));
            let (dssp_ss, _) = bio4::dssp_backbone(&bundle.structure.backbone(), &mut algo::Tracer::quiet());
            let ca_xyz: Vec<[f64; 3]> = bundle.structure.ca().iter().map(|c| c.3).collect();
            let co = bio4::contact_order(&ca_xyz, 8.0, 4, &mut algo::Tracer::quiet());
            let seq_3di = bio4::foldseek_3di_encode(&ca_xyz, &mut algo::Tracer::quiet());
            let seq = if bundle.entry.sequence.is_empty() { bundle.structure.sequence() } else { bundle.entry.sequence.clone() };
            let physicochem = bio4::protein_physicochem(&seq, 9, &mut algo::Tracer::quiet());
            let interpro = bio_db::fetch_interpro_domains(&bundle.entry.uniprot_accession, &cache, offline).unwrap_or_default();
            let comparison = if let Some(pdb_id) = opt(args, "compare") {
                let exp = bio_db::fetch_pdb(&pdb_id, &cache, offline).map_err(Error::new)?;
                Some(obj! {
                    "pdb_id" => exp.pdb_id.as_str(),
                    "title" => exp.title.as_str(),
                    "method" => exp.method.as_str(),
                    "resolution" => exp.resolution.map(Json::from).unwrap_or(Json::Null),
                    "metrics" => bio4::compare_structures(&bundle.structure, &exp.structure).to_json(),
                })
            } else {
                None
            };
            Ok(obj! {
                "entry" => bundle.entry.to_json(),
                "from_cache" => bundle.from_cache,
                "residues" => bundle.structure.ca().len(),
                "atoms" => bundle.structure.atoms.len(),
                "plddt" => plddt.to_json(),
                "pae" => pae_report.map(|r| r.to_json()).unwrap_or(Json::Null),
                "dssp" => dssp_json(&dssp_ss),
                "contact_order" => co_json(co),
                "foldseek_3di" => seq_3di,
                "physicochem" => physicochem,
                "interpro" => Json::Array(interpro.iter().map(|d| d.to_json()).collect()),
                "comparison" => comparison.unwrap_or(Json::Null),
            })
        }
        "uniprot" => {
            let q = p.get(1).ok_or_else(|| Error::new(usage))?;
            let offline = opt(args, "offline").as_deref() == Some("true");
            if opt(args, "entry").as_deref() == Some("true") {
                let cache = cache_dir(args);
                let e = bio_db::fetch_uniprot_entry(q, &cache, offline).map_err(Error::new)?;
                Ok(e.to_json())
            } else {
                let limit = opt(args, "limit").and_then(|s| s.parse().ok()).unwrap_or(10);
                let hits = bio_db::search_uniprot(q, limit, offline).map_err(Error::new)?;
                Ok(obj! {
                    "query" => *q,
                    "count" => hits.len(),
                    "results" => Json::Array(hits.iter().map(|h| h.to_json()).collect()),
                })
            }
        }
        "pdb" => {
            let pdb_id = p.get(1).ok_or_else(|| Error::new(usage))?;
            let cache = cache_dir(args);
            let offline = opt(args, "offline").as_deref() == Some("true");
            let bundle = bio_db::fetch_pdb(pdb_id, &cache, offline).map_err(Error::new)?;
            let (dssp_ss, _) = bio4::dssp_backbone(&bundle.structure.backbone(), &mut algo::Tracer::quiet());
            let ca_xyz: Vec<[f64; 3]> = bundle.structure.ca().iter().map(|c| c.3).collect();
            let co = bio4::contact_order(&ca_xyz, 8.0, 4, &mut algo::Tracer::quiet());
            let seq_3di = bio4::foldseek_3di_encode(&ca_xyz, &mut algo::Tracer::quiet());
            Ok(obj! {
                "pdb" => bundle.to_json(),
                "dssp" => dssp_json(&dssp_ss),
                "contact_order" => co_json(co),
                "foldseek_3di" => seq_3di,
            })
        }
        "cellgemma" => {
            use modeldive_engine::bio_cellgemma::{self, CellContext, CellQuery, ExpressionDecoder, PerturbKind};
            use modeldive_engine::inspect::{Flow, Sampling, Session};
            let model_path = Path::new(p.get(1).ok_or_else(|| Error::new(usage))?);
            let context = opt(args, "context").and_then(|s| CellContext::parse(&s)).unwrap_or_default();
            let kind = opt(args, "kind").and_then(|s| PerturbKind::parse(&s)).unwrap_or_default();
            let mut query = if let Some(h5_path) = opt(args, "h5ad") {
                let bytes = std::fs::read(&h5_path).map_err(|e| Error::new(format!("{h5_path}: {e}")))?;
                let adata = modeldive_core::bio_h5ad::read_h5ad(&bytes).map_err(Error::new)?;
                let cell_idx = opt(args, "cell").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                let row = adata.x.get(cell_idx).ok_or_else(|| Error::new(format!("cell index {cell_idx} out of range ({})", adata.x.len())))?;
                let pert = opt(args, "perturbation").unwrap_or_else(|| kind.example().to_string());
                CellQuery::from_anndata(&adata.var_names, row, context, kind, &pert)
            } else {
                let mut q = CellQuery::preset(context, kind);
                if let Some(pert) = opt(args, "perturbation") {
                    q.perturbation = pert;
                }
                if let Some(smiles) = opt(args, "smiles") {
                    q.smiles_or_target = smiles;
                }
                q
            };
            if let Some(detail) = opt(args, "detail") {
                query.context_detail = detail;
            }
            let prompt = query.format_prompt();

            let src = modeldive_engine::gguf::open(model_path)?;
            let detected = bio_cellgemma::detect(model_path, &src.config());
            let max_tokens = opt(args, "max_tokens").and_then(|s| s.parse::<usize>().ok()).unwrap_or(48).min(512);
            let model = modeldive_engine::model::Model::load(src.as_ref(), &|_, _| {})?;
            let tok = modeldive_engine::gguf::tokenizer(src.as_ref())?;
            let ids = tok.with_start(tok.encode(&prompt));
            let mut session = Session::new(&model);
            let sampling = Sampling { temperature: opt(args, "temperature").and_then(|s| s.parse().ok()).unwrap_or(0.0), ..Sampling::default() };
            let mut streamed: Vec<(String, f32)> = Vec::new();
            let mut raw_text = String::new();
            session.generate(&ids, &sampling, max_tokens, &[], |step| {
                let t = tok.decode(&[step.token], false);
                raw_text.push_str(&t);
                streamed.push((t, step.probability));
                Flow::Continue
            })?;
            let stage1 = bio_cellgemma::parse_residual_stream(&streamed, &query);
            let folder = if model_path.is_dir() { model_path } else { model_path.parent().unwrap_or(model_path) };
            let decoders = bio_cellgemma::discover_decoders(folder);
            let stage2 = if let Some(dec_name) = opt(args, "decoder") {
                let dec = ExpressionDecoder::open(&folder.join("decoders").join(&dec_name)).map_err(Error::new)?;
                Some(dec.decode(&stage1, &query))
            } else {
                None
            };
            Ok(obj! {
                "model" => model.model_type.as_str(),
                "cellgemma_detected" => detected.is_some(),
                "decoders_available" => Json::Array(decoders.iter().map(|d| Json::from(d.as_str())).collect()),
                "context" => query.context.key(),
                "perturb_kind" => query.perturb_kind.key(),
                "perturbation" => query.perturbation.as_str(),
                "prompt" => prompt.as_str(),
                "raw_output" => raw_text.as_str(),
                "stage1" => stage1.to_json(),
                "stage2" => stage2.map(|p| p.to_json()).unwrap_or(Json::Null),
            })
        }
        _ => Err(Error::new(usage)),
    })())
}
