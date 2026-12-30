//! `modeldive`: look inside a model from the command line.

mod api_cmd;
mod pipeline_cmd;
mod clip_cmd;
mod sd_cmd;
mod flow;
mod hub_cmd;
mod kaggle_cmd;
use hub_cmd::hub_cmd;
mod audio_cmd;
mod rl_cmd;
mod train_cmd;
mod gen_cmd;
mod gnn_cmd;
mod rec_cmd;
mod forecast_cmd;
mod inspect_cmd;
mod interp_cmd;
mod weights_cmd;
mod edit_cmd;
mod data_cmd;
mod upstream_cmd;
mod creative_cmd;
mod creative6_cmd;
mod pro4_cmd;
mod notes_cmd;
mod algo_cmd;
mod bio_cmd;
mod film_cmd;
mod lang_cmd;
use std::path::PathBuf;
use std::process::ExitCode;

use modeldive_analysis::{self as analysis, Progress};
use modeldive_core::{obj, summary, tokens, Json, Result};

pub(crate) enum CliOut {
    Json(Json),
    Raw(String),
    Silent,
}

fn arg(args: &[String], i: usize) -> Result<&str> {
    args.get(i).map(String::as_str).ok_or_else(|| modeldive_core::Error::new(USAGE))
}

fn help_text() -> String {
    format!("{USAGE}{}{}\n{}\n{}", inspect_cmd::HELP, interp_cmd::HELP, weights_cmd::USAGE, edit_cmd::HELP)
}

const USAGE: &str = "\
ModelDive: look inside machine-learning models.

Usage:
  modeldive [--x11] [PATH]        Open the desktop app (--x11 forces X11/XWayland on Linux)
  modeldive --version             Version, build stamp and target
  modeldive summary PATH          Totals, number types and what kind of model it is (JSON)
  modeldive tensors PATH          Every tensor with its shape and type (JSON)
  modeldive values PATH NAME [START] [COUNT]
                                  Values of one tensor, decoded (JSON)
  modeldive analyze PATH stats|preview|spectral NAME
  modeldive health PATH [thumbnails]
  modeldive diff PATH_A PATH_B
  modeldive trust PATH [scan|card|fingerprints|report OUT.html [fingerprints]]
                                  Safety scan, provenance/licence card, SHA-256, HTML report
  modeldive calibrate PREDICTIONS [BINS]
                                  ECE/MCE/Brier/NLL, temperature, slices, confident mistakes
  modeldive deploy PATH [CONTEXT] Precision, memory, speed ceiling and runtime per machine class
  modeldive eval SET MODEL [MODEL…] [task=auto|classify|choice|match|perplexity] [limit=N] [max_tokens=N]
                                  Your eval set over one or more models (results history + rows)
  modeldive failures [RUN_ID|ROWS.jsonl] [clusters=N]
                                  Failure clusters, slices and worst examples of an eval run
  modeldive arena ratings [VOTES.jsonl] | arena battle PROMPT MODEL_A MODEL_B
                                  Elo / Bradley-Terry ratings with 95% intervals; two answers
  modeldive profile MODEL [PROMPT_TOKENS] [NEW_TOKENS] [nobench]
                                  Per-layer time and memory, checked against the speed bench
  modeldive parity BASE CONVERTED [kl_tol=0.1] [top1_min=0.85]
                                  Same text through both: KL, top-1, max logit diff, pass/fail
  modeldive runs PATH [tag=TAG] [points]
                                  TensorBoard / W&B / MLflow / trainer_state.json runs
  modeldive dataset-loss MODEL DATA [limit=N]
                                  The model's loss on every dataset row
  modeldive contamination TRAIN EVAL [n=13] [model=PATH]
                                  Eval rows found in the training set (n-grams + Min-K%)
  modeldive plugins [list | run ID [ACTION] [args=JSON]]
                                  Plugins in <settings>/plugins
  modeldive notes [list [MODEL] | add MODEL TARGET KEY text= | search Q | edit ID | remove ID | export MODEL]
                                  Notes, highlights and pins on tensors, layers, heads, tokens…
  modeldive session [list | show NAME]
                                  Saved working sessions (restore them in the app)
  modeldive project PATH NAME
  modeldive row PATH NAME ROW
  modeldive neighbours PATH NAME ROW
  modeldive experts PATH          Where the experts are
  modeldive compare-experts PATH  How the experts differ
  modeldive architecture PATH
  modeldive logits PATH TEXT [STEPS]   Next-token logits and a greedy continuation
  modeldive predict PATH ROWS.csv  Run a tabular model (trees, linear, ONNX-ML) on CSV rows
  modeldive identify PATH         What the file's bytes say it is
  modeldive upstream [status|check|regen] [--text] [--write [PATH]] [--roadmap [PATH]]
                                  Upstream tracker: new GGUF types/architectures, dtypes, model
                                  types, pipelines, ONNX ops/opsets vs what ModelDive supports
                                  (check/regen read public GitHub/PyPI metadata; status: offline)
  modeldive fingerprint PATH [OTHER...]
                                  Weight fingerprint; with others: identical / same weights /
                                  derived (fine-tune, merge) / same architecture / unrelated
  modeldive zoo [DIR...]          Every model on this computer (HF cache, Ollama, LM Studio,
                                  ~/models, ~/Downloads, DIRs) with duplicates
  modeldive cost PATH [tps=N] [watts=W] [price=P] [grams=G] [tflops=T] [train_tokens=D]
                                  Energy, money and CO2 per million tokens and for training
  modeldive timeline RUN_DIR|CHECKPOINT [tensors=N]
                                  Time machine over a fine-tuning run: per-checkpoint drift
                                  from the first and step from the previous, loss history
  modeldive franken OUT PATH:START-END [PATH:START-END...]
                                  Stack layer slices into a new model (mergekit passthrough)
  modeldive sonify MODEL OUT.wav  The sound of a model: one note per tensor
  modeldive memorise MODEL [TEXT…]  Memorisation probe: perplexity, Min-K%, lowercase ratio, extraction
  modeldive privacy MODEL [PROMPT…]  What the model writes from prompts that invite personal data
  modeldive probe MODEL YES.txt NO.txt [folds=5 lambda=1 perm=99 dump=FILE]  Linear probe per layer, held-out accuracy, permutation test
  modeldive card MODEL [OUT.md]   Honest model card: measured / from the files / claimed / missing
  modeldive what-if MODEL A B [tokens=24]  Next-token shift (KL, total variation, top-8) and greedy continuations of a prompt and its edit
  modeldive red-team MODEL [suites=over_refusal,consistency,injection,secret]  Harmless behaviour probes, scored
  modeldive watch PATH VIEW ACTION [ARGS_JSON] [every=2] [runs=N] [--model M]  Run a view's action now and on every change of PATH
  modeldive replay [ID|FILE.json] [OUT.html] [lang=xx]  A recording as one self-contained HTML page (chart + 3-D player, offline)
  modeldive map PATH|template:ID [REGIONS]
                                  The architecture map: files, regions with byte offsets, tensors,
                                  layers and quantised block layouts (JSON; templates: gguf,
                                  safetensors, hf_gptq, mlx, pytorch, onnx, npy, written to a temp folder)
  modeldive classify PATH IMAGE [PIXELS_OUT.f32]
                                  Run an image classifier/encoder (ViT, DeiT, DINOv2, BEiT, timm)
  modeldive classify PATH --pixels FILE.f32 HEIGHT WIDTH
                                  The same on a prepared 3 x H x W float32 tensor
  modeldive look PATH IMAGE[,IMAGE] QUESTION [MAX_NEW] [DUMP_DIR]
                                  A vision-language model (SmolVLM, LLaVA, Qwen2-VL, PaliGemma) answers about pictures
  modeldive clip PATH [--image FILE] [--pixels FILE.f32 H W] [--text TEXT] [--ids 1,2]
                                  CLIP / SigLIP: image and text embeddings, pair scores
  modeldive data profile|apply|stream|python|chart|ops …   Data toolkit: profile, clean, transform, chart (see `modeldive data`)
  modeldive bio open|algo|esm|alphafold|uniprot|pdb|cellgemma …
                                  Bioinformatics: AlphaFold DB, UniProtKB, RCSB PDB, 33 bio algorithms, ESM-2, DeepMind CellGemma
  modeldive train mlp|cnn|lstm|gru|decoder|MODEL_FOLDER DATASET ['{recipe}'] [label=COLUMN] [tokenizer=FILE] [out=DIR] [log=FILE] [dump] [estimate]
  modeldive finetune MODEL DATASET ['{recipe: method lora/qlora/dpo/simpo/orpo, lora: {r, lora_alpha, target_modules}, ..}'] [out=DIR] [log=FILE] [estimate] [tokens] [prompts=a|b] [resume=DIR]
  modeldive finetune MODEL logits ADAPTER|none ids=1,2,3     Logits of every position with a PEFT adapter applied
  modeldive finetune MODEL generate ADAPTER|none PROMPT [n=64]   Greedy answer through the chat template
                                  Train a network or fully fine-tune a Llama-family model (JSON summary)
  modeldive gnn PATH [DATA] [split=test|all] [values] [pairs=a-b,..] [layout=N seed=S]
                                  A graph neural network (PyG GCN/SAGE/GAT/GIN) on karate, cora, mutag,
                                  an edge-list CSV/TSV (features=FILE) or a JSON graph
  modeldive recommend PATH [user=N] [history=a,b] [seen=a,b] [k=N] [data=FILE|ml-100k] [explain=ITEM] [near=ITEM] [values] [all]
                                  A recommender (MF, two-tower, NeuMF, Wide & Deep, DeepFM, DCN-v2, SASRec,
                                  BERT4Rec): top-k items, a score taken apart, nearest items, leave-one-out
  modeldive gen PATH [seed=S] [z=SPEC] [psi=P] [x=SPEC] [eps=SPEC] [values] [time=N]
                                  A GAN (DCGAN, StyleGAN2) or flow (Glow, RealNVP): sample, encode, log-likelihood
  modeldive clip-tokens FOLDER TEXTS.txt   Token ids of each line (CLIP / SigLIP tokenizers)
  modeldive audio PATH INPUT [timestamps] [lang=xx] [translate] [out=FILE.wav] [dump=DIR]
                                  Speech & audio models (Whisper, Wav2Vec2, AST, VITS, MusicGen, CLAP)
  modeldive sd PATH OUT.png ['{json}']                     Diffusion / flow image generation (SD, SD3, Flux)
  modeldive rl PATH …                                      Reinforcement-learning policy inspection
  modeldive forecast PATH SERIES …                         Time-series forecasting (Chronos, PatchTST, …)
  modeldive encode PATH TEXT [PAIR]                        Text encoder embeddings & pair scoring (BERT, RoBERTa, …)
  modeldive score HYP.txt REF.txt                          BLEU, chrF and ROUGE of line-aligned hypothesis/reference files
  modeldive t2t PATH TEXT ['{json}']                       Seq2seq / encoder-decoder generation (T5, BART)
  modeldive hub search|info|open|tensor|compare|fetch|family|keep …
                                  Hugging Face Hub browser, remote streaming and cache tools
  modeldive kaggle search|info|open|download|whoami …      Kaggle datasets, models and competitions
  modeldive algo list|table|show|run|race|scaling|add|catalog|import|rooms …
                                  Built-in algorithm catalog and empirical complexity fitting
  modeldive pipeline run|validate|export|script|templates …
                                  Visual & scripted capability pipelines (.mdpipe)
  modeldive snapshot [MODEL|-] [VIEW] [OUT.png] [--theme light|dark|system] [WxH]
                                  Render a Studio view off-screen to a PNG file
  modeldive film --out FILE.mp4 [--size 1920x1080] [--lang en] [--theme dark|light] [--fps 60] [--no-captions] [--no-voice]
                                  Write the introduction film as a video
  modeldive lang list|new CODE --name NAME|check FILE|CODE …
                                  The interface's languages: add your own, check a translation
  modeldive bench PATH SUITE [N] [hf|FILE]                 Run a built-in benchmark suite on a model
  modeldive ask BASE_URL MODEL QUESTION [anthropic] [tools]
                                  Send one assistant test prompt (API key from $MODELDIVE_KEY)
  modeldive capabilities [--json|--markdown] [--model PATH]
                                  Every capability of the app (API, MCP tools, assistant)
  modeldive call CAPABILITY [--json '{...}'|-|@FILE] [--model PATH] [--out FILE.png] [--events]
                                  Call one capability (e.g. model.current, view.attention.select)
  modeldive mcp [--model PATH] [--allow SCOPES]
                                  An MCP server on stdin/stdout (for Claude Desktop/Code and others)
  modeldive serve [MODEL] [PORT] [--show-token] [--allow SCOPES] [--open-model-routes]
                                  OpenAI routes + the HTTP API (/v1) + MCP (/mcp) on 127.0.0.1
  modeldive xr [MODEL] [--port N] [--local-port N] [--no-network] [--http]
                                  Headless WebXR headset server (LAN HTTPS + localhost/USB HTTP)
  modeldive token [--new] [--json]
  modeldive token list|create|rename|scopes|revoke|forget …
                                  Manage the app bearer token and scoped client tokens
  modeldive inspect|interp|edit …
                                  Interpretability, probing, circuits and weight editing (see below)
  modeldive quantize|mlx|hfquant|imatrix|kld|merge|lora|cast|meta|spectra|estimate …
                                  Weights tools (see below)
";

fn run(args: &[String]) -> Result<Json> {
    let path = |i: usize| -> Result<PathBuf> {
        let a = args.get(i).ok_or_else(|| modeldive_core::Error::new(USAGE))?;
        // A Hugging Face spec or URL opens as a stub folder (weights stay remote).
        match modeldive_core::remote::hub::resolve(a, &|_, _| {}) {
            Some(r) => r.map_err(|e| modeldive_core::Error::new(e.to_string())),
            None => Ok(PathBuf::from(a)),
        }
    };
    if let Some(r) = pro4_cmd::run(args) {
        return r;
    }
    if let Some(r) = algo_cmd::run(args) {
        return r;
    }
    if let Some(r) = notes_cmd::run(args) {
        return r;
    }
    if let Some(r) = bio_cmd::run(args) {
        return r;
    }
    match args.first().map(String::as_str) {
        Some("map") => {
            let a = arg(args, 1)?;
            let p = match a.strip_prefix("template:") {
                Some(id) => {
                    if !modeldive_core::layout::templates::TEMPLATES.iter().any(|(k, _)| *k == id)
                        || id.contains('/')
                        || id.contains('\\')
                        || id.contains("..")
                    {
                        let valid = modeldive_core::layout::templates::TEMPLATES.iter().map(|(k, _)| *k).collect::<Vec<_>>().join(", ");
                        return Err(modeldive_core::Error::new(format!("unknown template {id:?} (one of: {valid})")));
                    }
                    let base = modeldive_studio::settings::dir().join("tmp").join("map-templates");
                    std::fs::create_dir_all(&base)?;
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700));
                    }
                    modeldive_core::layout::templates::write(id, &base.join(id))?
                }
                None => path(1)?,
            };
            let max = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(200);
            let l = modeldive_core::layout::build(&p)?;
            let mut j = l.to_json(max);
            j.insert("tensor_list", Json::Array((0..l.tensors.len().min(max)).map(|i| l.tensor_json(i)).collect()));
            Ok(j)
        }
        Some("summary") => Ok(summary::summarize(modeldive_core::open(&path(1)?)?.as_ref())),
        Some("hub") => hub_cmd(&args[1..]),
        Some("kaggle") => kaggle_cmd::kaggle_cmd(&args[1..]),
        // The lowered ONNX-style graph a reader produced (for debugging readers).
        Some("graph") => Ok(modeldive_core::open(&path(1)?)?.graph().unwrap_or(Json::Null)),
        Some("tensors") => {
            let source = modeldive_core::open(&path(1)?)?;
            Ok(Json::Array(source.tensors().iter().map(|t| t.to_json()).collect()))
        }
        Some("values") => {
            let source = modeldive_core::open(&path(1)?)?;
            let name = args.get(2).ok_or_else(|| modeldive_core::Error::new(USAGE))?;
            let numel = source.info(name)?.numel();
            let start: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
            let count: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(numel.min(64)).min(numel - start.min(numel));
            let values = source.read_range(name, start, count)?;
            Ok(obj! { "name" => name.clone(), "start" => start, "values" => values })
        }
        Some("analyze") => {
            let source = modeldive_core::open(&path(1)?)?;
            let name = args.get(3).ok_or_else(|| modeldive_core::Error::new(USAGE))?;
            match args.get(2).map(String::as_str) {
                Some("stats") => analysis::stats::analyze(source.as_ref(), name),
                Some("preview") => analysis::preview::analyze(source.as_ref(), name),
                Some("spectral") => analysis::spectral::analyze(source.as_ref(), name),
                _ => Err(modeldive_core::Error::new(USAGE)),
            }
        }
        Some("health") => {
            let source = modeldive_core::open(&path(1)?)?;
            analysis::scan::health(source.as_ref(), args.get(2).is_some_and(|a| a == "thumbnails"), &Progress::new())
        }
        Some("diff") => {
            let (a, b) = (modeldive_core::open(&path(1)?)?, modeldive_core::open(&path(2)?)?);
            analysis::scan::diff(a.as_ref(), b.as_ref(), &Progress::new())
        }
        Some("trust") => {
            use modeldive_studio::trust;
            let p = path(1)?;
            // The scan does not need the model to open (a hostile pickle may not).
            let opened = modeldive_core::open(&p).ok();
            let meta = opened.as_ref().map(|o| o.metadata()).unwrap_or_else(Json::object);
            let card = || opened.as_ref().map(|o| trust::provenance::card(&p, &meta, &o.config(), &o.format())).unwrap_or_else(|| trust::provenance::card(&p, &meta, &Json::object(), ""));
            let hashes = || {
                let (root, files) = trust::safety::files_of(&p);
                files.iter().filter_map(|f| trust::hash::file(f, &mut |_| true).ok().flatten().map(|h| (f.strip_prefix(&root).unwrap_or(f).display().to_string(), h))).collect::<Vec<_>>()
            };
            match args.get(2).map(String::as_str).unwrap_or("scan") {
                "scan" => Ok(trust::safety::scan(&p, Some(&meta), &|| false)),
                "card" => Ok(card()),
                "fingerprints" => Ok(Json::Array(hashes().into_iter().map(|(f, h)| obj! { "file" => f, "sha256" => h }).collect())),
                "report" => {
                    let out = arg(args, 3)?;
                    let summary = opened.as_ref().map(|o| summary::summarize(o.as_ref())).unwrap_or_else(|| obj! { "name" => p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() });
                    let h = if args.get(4).is_some_and(|a| a == "fingerprints") { hashes() } else { Vec::new() };
                    let html = trust::report::html(&summary, &card(), &trust::safety::scan(&p, Some(&meta), &|| false), &h, &trust::today());
                    std::fs::write(out, html)?;
                    Ok(obj! { "saved" => out.to_string() })
                }
                other => Err(modeldive_core::Error::new(format!("trust: unknown part {other} (scan, card, fingerprints, report)"))),
            }
        }
        Some("calibrate") => {
            let bins = args.get(2).and_then(|b| b.parse().ok()).unwrap_or(15);
            modeldive_studio::pro::calibration::analyse_file(arg(args, 1)?, bins, 400, &mut |_| true).map_err(modeldive_core::Error::new)
        }
        Some("eval") => {
            use modeldive_studio::pro::eval;
            let set_path = arg(args, 1)?;
            let opt = |k: &str| args.iter().skip(2).find_map(|a| a.strip_prefix(&format!("{k}=")).map(String::from));
            let models: Vec<eval::Contender> = args.iter().skip(2).filter(|a| !a.contains('=')).map(|m| eval::open_engine(m)).collect::<std::result::Result<_, _>>().map_err(modeldive_core::Error::new)?;
            if models.is_empty() {
                return Err(modeldive_core::Error::new(USAGE));
            }
            let task = opt("task").and_then(|t| eval::Task::from_id(&t));
            let set = eval::load(set_path, task, opt("limit").and_then(|v| v.parse().ok()).unwrap_or(0)).map_err(modeldive_core::Error::new)?;
            let live = std::sync::Mutex::new(eval::LiveRun::default());
            let p = modeldive_studio::jobs::Progress::default();
            let mut last = String::new();
            let watcher_p = p.clone();
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let d2 = done.clone();
            let w = std::thread::spawn(move || {
                while !d2.load(std::sync::atomic::Ordering::Relaxed) {
                    let (_, m) = watcher_p.get();
                    if m != last {
                        eprintln!("{m}");
                        last = m;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            });
            let r = eval::run(&set, &models, opt("max_tokens").and_then(|v| v.parse().ok()).unwrap_or(32), &live, &p);
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = w.join();
            r.map_err(modeldive_core::Error::new)
        }
        Some("failures") => {
            use modeldive_studio::pro::{eval, failures};
            let run = args.get(1).filter(|a| !a.starts_with("clusters=")).cloned().unwrap_or_default();
            let k = args.iter().find_map(|a| a.strip_prefix("clusters=").and_then(|v| v.parse().ok())).unwrap_or(0);
            let (detail, rows) = eval::load_rows(&run).map_err(modeldive_core::Error::new)?;
            let mut j = failures::analyse(&detail, &rows, k);
            j.remove("map");
            Ok(j)
        }
        Some("arena") => {
            use modeldive_studio::pro::{arena, eval};
            match args.get(1).map(String::as_str) {
                Some("battle") => {
                    let prompt = arg(args, 2)?.to_string();
                    let (a, b) = (eval::open_engine(arg(args, 3)?).map_err(modeldive_core::Error::new)?, eval::open_engine(arg(args, 4)?).map_err(modeldive_core::Error::new)?);
                    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let outs = [std::sync::Arc::new(std::sync::Mutex::new(arena::Answer::default())), std::sync::Arc::new(std::sync::Mutex::new(arena::Answer::default()))];
                    for (k, m) in [&a, &b].iter().enumerate() {
                        arena::answer(m.engine.clone(), prompt.clone(), 192, 0.0, 1, outs[k].clone(), stop.clone());
                    }
                    while outs.iter().any(|o| o.lock().map(|o| !o.done).unwrap_or(false)) {
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    let side = |k: usize, name: &str| {
                        let o = outs[k].lock().map(|o| o.clone()).unwrap_or_default();
                        obj! { "model" => name, "text" => o.text, "tokens" => o.tokens, "seconds" => o.seconds, "error" => o.error }
                    };
                    Ok(obj! { "prompt" => prompt.clone(), "a" => side(0, &a.name), "b" => side(1, &b.name) })
                }
                Some("ratings") | None => Ok(arena::ratings(&arena::load_votes(args.get(2).map(String::as_str)), 200)),
                _ => Err(modeldive_core::Error::new(USAGE)),
            }
        }
        Some("profile") => {
            use modeldive_studio::pro::{eval, profile};
            let m = eval::open_engine(arg(args, 1)?).map_err(modeldive_core::Error::new)?;
            let cfg = profile::Config { prompt: args.get(2).and_then(|v| v.parse().ok()).unwrap_or(128), generate: args.get(3).and_then(|v| v.parse().ok()).unwrap_or(16), bench: !args.iter().any(|a| a == "nobench") };
            let mut j = profile::run(&m.engine, cfg, &modeldive_studio::jobs::Progress::default()).map_err(modeldive_core::Error::new)?;
            j.insert("name", m.name);
            Ok(j)
        }
        Some("deploy") => {
            let p = path(1)?;
            let source = modeldive_core::open(&p)?;
            let sm = summary::summarize(source.as_ref());
            let kind = modeldive_engine::kind::detect(&p).kind;
            let ctx = args.get(2).and_then(|c| c.parse().ok()).unwrap_or(4096.0);
            let n = |k: &str| sm.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            Ok(modeldive_studio::pro::deploy::advise(n("params"), n("bytes"), kind, &source.format(), &source.config(), ctx))
        }
        Some("project") => {
            let source = modeldive_core::open(&path(1)?)?;
            let tokens = tokens::tokens(source.as_ref());
            analysis::projection::project(source.as_ref(), tokens.as_deref(), arg(args, 2)?, &Progress::new())
        }
        Some("row") => {
            let source = modeldive_core::open(&path(1)?)?;
            let tokens = tokens::tokens(source.as_ref());
            analysis::projection::row_detail(source.as_ref(), tokens.as_deref(), arg(args, 2)?, arg(args, 3)?.parse().unwrap_or(0))
        }
        Some("neighbours") => {
            let source = modeldive_core::open(&path(1)?)?;
            let found = analysis::projection::nearest_rows(source.as_ref(), arg(args, 2)?, arg(args, 3)?.parse().unwrap_or(0), 12)?;
            Ok(Json::Array(found.into_iter().map(|(r, s)| obj! { "row" => r, "similarity" => s }).collect()))
        }
        Some("experts") => Ok(analysis::experts::find(modeldive_core::open(&path(1)?)?.as_ref())),
        Some("compare-experts") => analysis::experts::compare(modeldive_core::open(&path(1)?)?.as_ref(), &Progress::new()),
        Some("code") => analysis::codegen::generate(modeldive_core::open(&path(1)?)?.as_ref()),
        Some("check-code") => analysis::codegen::check(modeldive_core::open(&path(1)?)?.as_ref()),
        Some("logic") => {
            let source = modeldive_core::open(&path(1)?)?;
            let has = tokens::tokens(source.as_ref()).is_some();
            analysis::logic::explain(source.as_ref(), has)
        }
        Some("tokenize") => {
            let tokenizer = modeldive_engine::gguf::tokenizer(modeldive_core::open(&path(1)?)?.as_ref())?;
            let text = std::fs::read_to_string(arg(args, 2)?)?;
            let ids = tokenizer.encode(&text);
            let decoded = tokenizer.decode(&ids, false);
            Ok(obj! { "ids" => ids, "decoded" => decoded })
        }
        Some("gptq-raw") => {
            // Test hook: modeldive gptq-raw W.f32 H.f32|none ROWS COLS BITS GROUP SYM ACT DAMP OUT
            // → OUT = codes u8[rows·cols] ‖ scales f32[groups·rows] ‖ zeros f32[groups·rows] ‖ g_idx i32[cols].
            use modeldive_engine::weights::hfquant;
            let f32s = |p: &str| -> modeldive_core::Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            let n = |i: usize| -> modeldive_core::Result<f64> { arg(args, i)?.parse::<f64>().map_err(|_| modeldive_core::Error::new("number")) };
            let w = f32s(arg(args, 1)?)?;
            let h = if arg(args, 2)? == "none" { None } else { Some(f32s(arg(args, 2)?)?) };
            let (rows, cols) = (n(3)? as usize, n(4)? as usize);
            let q = hfquant::gptq(&w, rows, cols, h.as_deref(), n(5)? as u32, n(6)? as usize, n(7)? != 0.0, n(8)? != 0.0, n(9)?)?;
            let mut out = q.q.clone();
            q.scales.iter().for_each(|v| out.extend(v.to_le_bytes()));
            q.zeros.iter().for_each(|v| out.extend((*v as f32).to_le_bytes()));
            q.g_idx.iter().for_each(|v| out.extend(v.to_le_bytes()));
            std::fs::write(arg(args, 10)?, out)?;
            Ok(obj! { "groups" => q.groups as i64 })
        }
        Some("exl2-raw") => {
            // Test hook: modeldive exl2-raw W.f32 H.f32|none OUT_FEATURES IN_FEATURES QPARAMS_JSON OUT
            // → OUT = perm i32[in] ‖ codes u16[in·out] (act order) ‖ qscale u16[groups·out] ‖
            //   qscale_max f32[groups] ‖ dequantised f32[in·out] (act order); JSON: groups, error.
            use modeldive_engine::weights::exl2;
            let f32s = |p: &str| -> modeldive_core::Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            let n = |i: usize| -> modeldive_core::Result<usize> { arg(args, i)?.parse::<usize>().map_err(|_| modeldive_core::Error::new("number")) };
            let w = f32s(arg(args, 1)?)?;
            let h = if arg(args, 2)? == "none" { None } else { Some(f32s(arg(args, 2)?)?) };
            let qp = exl2::QParams::from_json(&modeldive_core::Json::parse(arg(args, 5)?)?).ok_or_else(|| modeldive_core::Error::new("qparams"))?;
            let p = exl2::prepare(&w, n(3)?, n(4)?, h.as_deref())?;
            let m = exl2::quantize(&p, &qp);
            let (e, base) = exl2::output_error(&p, &m);
            let mut out = Vec::new();
            p.perm.iter().for_each(|v| out.extend((*v as i32).to_le_bytes()));
            m.codes.iter().for_each(|v| out.extend(v.to_le_bytes()));
            m.qscale.iter().for_each(|v| out.extend(v.to_le_bytes()));
            m.qscale_max.iter().for_each(|v| out.extend(v.to_le_bytes()));
            m.quant.iter().for_each(|v| out.extend(v.to_le_bytes()));
            std::fs::write(arg(args, 6)?, out)?;
            let groups: Vec<modeldive_core::Json> = m.groups.iter().map(|g| modeldive_core::Json::Array(vec![modeldive_core::Json::Int(g.0 as i64), modeldive_core::Json::Int(g.1 as i64)])).collect();
            Ok(obj! { "groups" => modeldive_core::Json::Array(groups), "rel_err" => (e / base.max(1e-30)).sqrt(), "total_bits" => qp.total_bits(n(4)?, n(3)?, false) as i64 })
        }
        Some("design-export") => {
            // modeldive design-export TEMPLATE_ID OUT_DIR [steps=N] [batch=N]: Build → Design's PyTorch
            // project for a built-in template, plus the design's own estimate of its parameters.
            use modeldive_studio::design;
            let reg = design::Registry::builtin();
            let id = arg(args, 1)?;
            let out_dir = arg(args, 2)?;
            let t = reg.template(id).ok_or_else(|| modeldive_core::Error::new(format!("No template {id}")))?;
            let d = t.design.clone();
            let mut recipe = design::estimate::recipe_defaults(&d);
            for a in &args[3..] {
                if let Some((k, v)) = a.split_once('=') {
                    recipe.insert(k, v.parse::<i64>().map(modeldive_core::Json::Int).or_else(|_| v.parse::<f64>().map(modeldive_core::Json::Float)).unwrap_or_else(|_| modeldive_core::Json::from(v)));
                }
            }
            let out = design::export::write_project(std::path::Path::new(out_dir), &d, &reg, &recipe, "data.jsonl").map_err(modeldive_core::Error::new)?;
            let r = design::evaluate(&d, &reg);
            Ok(obj! { "export" => out, "params" => r.params, "active_params" => r.active_params, "input" => d.to_json().get("input").cloned().unwrap_or_default() })
        }
        Some("quip-raw") => {
            // Test hook: modeldive quip-raw W.f32 H.f32|none OUT_FEATURES IN_FEATURES SU.f32 SV.f32 TUNE_ITERS OUT
            // → OUT = codes u16[out·in/8] ‖ SV f32[out] (f16 values, Wscale and RMS fused).
            // modeldive quip-raw e8p X.f32 N OUT → OUT = codes u16[n] ‖ values f32[n·8].
            let f32s = |p: &str| -> modeldive_core::Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            let n = |i: usize| -> modeldive_core::Result<usize> { arg(args, i)?.parse::<usize>().map_err(|_| modeldive_core::Error::new("number")) };
            let mut out = Vec::new();
            if arg(args, 1)? == "e8p" {
                let x = f32s(arg(args, 2)?)?;
                let res: Vec<([f32; 8], u16)> = x.chunks_exact(8).take(n(3)?).map(|c| modeldive_engine::weights::quip::quantize8(&c.try_into().unwrap())).collect();
                res.iter().for_each(|r| out.extend(r.1.to_le_bytes()));
                res.iter().for_each(|r| r.0.iter().for_each(|v| out.extend(v.to_le_bytes())));
                std::fs::write(arg(args, 4)?, out)?;
                return Ok(obj! { "n" => res.len() as i64 });
            }
            let w = f32s(arg(args, 1)?)?;
            let h = if arg(args, 2)? == "none" { None } else { Some(f32s(arg(args, 2)?)?) };
            let q = modeldive_engine::weights::quip::quantize(&w, n(3)?, n(4)?, h.as_deref(), &f32s(arg(args, 5)?)?, &f32s(arg(args, 6)?)?, n(7)?, 0.01)?;
            q.idx.iter().for_each(|v| out.extend(v.to_le_bytes()));
            q.sv.iter().for_each(|v| out.extend(v.to_le_bytes()));
            std::fs::write(arg(args, 8)?, out)?;
            Ok(obj! { "codes" => q.idx.len() as i64 })
        }
        Some("awq-raw") => {
            // Test hook: modeldive awq-raw search|clip X.f32 TOKENS COLS GROUP OUT W.f32:ROWS..
            // search → OUT = scales f32[cols]; clip → OUT = each W clipped, f32.
            use modeldive_engine::weights::hfquant;
            let f32s = |p: &str| -> modeldive_core::Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            let n = |i: usize| -> modeldive_core::Result<usize> { arg(args, i)?.parse::<usize>().map_err(|_| modeldive_core::Error::new("number")) };
            let mode = arg(args, 1)?;
            let x = f32s(arg(args, 2)?)?;
            let (tokens, cols, group) = (n(3)?, n(4)?, n(5)?);
            let out_path = arg(args, 6)?;
            let mut ws = Vec::new();
            for spec in &args[7..] {
                let (p, r) = spec.rsplit_once(':').ok_or_else(|| modeldive_core::Error::new("W.f32:ROWS"))?;
                ws.push((f32s(p)?, r.parse::<usize>().map_err(|_| modeldive_core::Error::new("rows"))?));
            }
            let mut out = Vec::new();
            if mode == "search" {
                let lin: Vec<(&[f32], usize)> = ws.iter().map(|(w, r)| (w.as_slice(), *r)).collect();
                hfquant::awq_search(&x, tokens, cols, &lin, group).iter().for_each(|v| out.extend(v.to_le_bytes()));
            } else {
                for (w, r) in ws.iter_mut() {
                    hfquant::awq_clip(w, *r, cols, &x, tokens, group);
                    w.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
            }
            std::fs::write(out_path, out)?;
            Ok(obj! { "ok" => true })
        }
        Some("mlx-raw") => {
            // Testing hook: MODE BITS GROUP DTYPE IN.f32 OUT.bin → words (LE u32), then scales,
            // then biases as f32 (inputs are rounded to DTYPE first).
            use modeldive_engine::weights::{mlx_out, st_write::Dtype};
            let mode = mlx_out::Mode::from_name(arg(args, 1)?).ok_or_else(|| modeldive_core::Error::new("mode"))?;
            let num = |i: usize| -> Result<usize> { arg(args, i)?.parse().map_err(|_| modeldive_core::Error::new("number")) };
            let p = mlx_out::Params { mode, bits: num(2)? as u32, group: num(3)? };
            let d = Dtype::from_name(arg(args, 4)?).ok_or_else(|| modeldive_core::Error::new("dtype"))?;
            let x: Vec<f32> = std::fs::read(arg(args, 5)?)?.chunks_exact(4).map(|c| mlx_out::round_to(d, f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
            let kernel = if std::env::var("MODELDIVE_MLX_KERNEL").as_deref() == Ok("cpu") { mlx_out::Kernel::Cpu } else { mlx_out::Kernel::Metal };
            let q = mlx_out::quantize_on(&x, p, d, kernel);
            let mut out = Vec::new();
            q.words.iter().for_each(|w| out.extend(w.to_le_bytes()));
            q.scales.iter().chain(&q.biases).for_each(|w| out.extend(w.to_le_bytes()));
            std::fs::write(arg(args, 6)?, &out)?;
            Ok(obj! { "words" => q.words.len() as i64, "scales" => q.scales.len() as i64 })
        }
        Some("quantize-raw") => {
            // Testing hook: TYPE IN.f32 COLS OUT.bin [IMATRIX.f32] (raw little-endian rows).
            let t = modeldive_engine::weights::quants::QType::from_name(arg(args, 1)?).ok_or_else(|| modeldive_core::Error::new("unknown type"))?;
            let read = |p: &str| -> Result<Vec<f32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            let x = read(arg(args, 2)?)?;
            let cols: usize = arg(args, 3)?.parse().map_err(|_| modeldive_core::Error::new("cols"))?;
            let im = match args.get(5) { Some(p) => Some(read(p)?), None => None };
            let out = modeldive_engine::weights::quants::quantize(t, &x, cols, im.as_deref());
            std::fs::write(arg(args, 4)?, &out)?;
            Ok(obj! { "bytes" => out.len() as i64 })
        }
        Some("logits") => {
            // The logits of the last token for a text, and a greedy continuation.
            let source = modeldive_engine::gguf::open(&path(1)?)?;
            let started = std::time::Instant::now();
            let model = modeldive_engine::model::Model::load(source.as_ref(), &|_, _| {})?;
            let loaded = started.elapsed().as_secs_f64();
            let tokenizer = modeldive_engine::gguf::tokenizer(source.as_ref())?;
            let ids = tokenizer.with_start(tokenizer.encode(arg(args, 2)?));
            if ids.is_empty() {
                return Err(modeldive_core::Error::new("input produced no tokens"));
            }
            let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
            let mut cache = model.new_cache();
            let mut trace = modeldive_engine::model::Trace::default();
            let controls = modeldive_engine::model::Controls::default();
            let started = std::time::Instant::now();
            let logits = model.forward(&ids, &mut cache, &controls, Default::default(), &mut trace)?;
            let prefill = started.elapsed().as_secs_f64();
            let vocab = logits.len() / ids.len();
            if vocab == 0 {
                return Err(modeldive_core::Error::new("model returned empty logits"));
            }
            let last = logits[(ids.len() - 1) * vocab..].to_vec();
            let argmax = |v: &[f32]| -> Result<u32> {
                v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).ok_or_else(|| modeldive_core::Error::new("model returned empty logits"))
            };
            let mut next = argmax(&last)?;
            let mut written = Vec::new();
            let started = std::time::Instant::now();
            for _ in 0..steps {
                written.push(next);
                let l = model.forward(&[next], &mut cache, &controls, Default::default(), &mut trace)?;
                next = argmax(&l)?;
            }
            let per_token = if steps > 0 { started.elapsed().as_secs_f64() / steps as f64 } else { 0.0 };
            Ok(obj! {
                "ids" => ids, "logits" => last, "written" => tokenizer.decode(&written, true),
                "seconds_loading" => loaded, "seconds_prefill" => prefill, "seconds_per_token" => per_token,
                "bytes_in_memory" => model.bytes,
            })
        }
        Some("run-ids") => {
            // Logits for every position of a prompt, then for tokens fed one at a time through the cache.
            let source = modeldive_engine::gguf::open(&path(1)?)?;
            let model = modeldive_engine::model::Model::load(source.as_ref(), &|_, _| {})?;
            let parse = |s: &str| -> Vec<u32> { s.split(',').filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect() };
            let prompt = parse(arg(args, 2)?);
            let more = parse(args.get(3).map(String::as_str).unwrap_or(""));
            let mut cache = model.new_cache();
            let mut trace = modeldive_engine::model::Trace::default();
            let controls = modeldive_engine::model::Controls::default();
            let mut all = model.forward(&prompt, &mut cache, &controls, Default::default(), &mut trace)?;
            for id in more {
                all.extend(model.forward(&[id], &mut cache, &controls, Default::default(), &mut trace)?);
            }
            Ok(obj! { "vocab" => model.vocab, "logits" => all })
        }
        Some("states") => {
            // The last token's vector after each layer, for finding where two implementations part.
            let source = modeldive_engine::gguf::open(&path(1)?)?;
            let model = modeldive_engine::model::Model::load(source.as_ref(), &|_, _| {})?;
            let ids: Vec<u32> = arg(args, 2)?.split(',').filter_map(|x| x.parse().ok()).collect();
            if ids.is_empty() {
                return Err(modeldive_core::Error::new("give at least one comma-separated token id"));
            }
            let mut cache = model.new_cache();
            let mut trace = modeldive_engine::model::Trace::default();
            let record = modeldive_engine::model::Record { states: true, ..Default::default() };
            model.forward(&ids, &mut cache, &Default::default(), record, &mut trace)?;
            let d = model.hidden;
            let take = d.min(8);
            let last: Vec<Json> = trace
                .states
                .iter()
                .map(|s| {
                    if s.len() >= d {
                        let start = s.len() - d;
                        Json::from(s[start..start + take].to_vec())
                    } else {
                        Json::Array(Vec::new())
                    }
                })
                .collect();
            Ok(obj! { "first8_of_last_token" => Json::Array(last) })
        }
        Some("predict") => {
            // Tabular models: every CSV row is one example; a header picks the columns by name.
            let net = modeldive_engine::graph::Network::open(&path(1)?)?;
            modeldive_studio::catalog::runners::predict_table(&net, &std::fs::read_to_string(arg(args, 2)?)?).map_err(modeldive_core::Error::new)
        }
        Some("enc-tokenize") => {
            // An encoder tokenizer folder over a file of lines: modeldive enc-tokenize FOLDER LINES.txt
            let tok = modeldive_engine::enc_tok::EncoderTokenizer::open(&path(1)?)?;
            let text = std::fs::read_to_string(arg(args, 2)?)?;
            let rows = text.split('\n').filter(|l| !l.is_empty()).map(|l| Json::Array(tok.encode(&l.replace("\\n", "\n").replace("\\t", "\t"), None).ids.iter().map(|&i| Json::from(i as i64)).collect())).collect();
            Ok(obj! { "rows" => Json::Array(rows) })
        }
        Some("classify") => classify_cmd(&path(1)?, &args[2..]),
        Some("look") => look_cmd(&path(1)?, &args[2..]),
        Some("audio") => audio_cmd::audio_cmd(&path(1)?, &args[2..]),
        Some("rl") => rl_cmd::rl_cmd(&path(1)?, &args[2..]),
        Some("train") => train_cmd::train_cmd(&args[1..]),
        Some("finetune") => train_cmd::finetune_cmd(&args[1..]),
        Some("gnn") => gnn_cmd::gnn_cmd(&path(1)?, &args[2..]),
        Some("recommend") => rec_cmd::rec_cmd(&path(1)?, &args[2..]),
        Some("gen") => gen_cmd::gen_cmd(&path(1)?, &args[2..]),
        Some("forecast") => forecast_cmd::forecast_cmd(&path(1)?, arg(args, 2)?, &args[3..]),
        Some("clip") => clip_cmd::clip_cmd(&path(1)?, &args[2..]),
        Some("sd") => sd_cmd::sd_cmd(&path(1)?, arg(args, 2)?, &args[3..]),
        Some("clip-tokens") => clip_cmd::clip_tokens_cmd(&path(1)?, &args[2..]),
        Some("encode") => {
            // Run an encoder-only model: modeldive encode MODEL TEXT [PAIR] (same JSON as runner.encode)
            let enc = modeldive_engine::encoder::open(&path(1)?)?;
            modeldive_studio::catalog::runners::encode_json(&enc, arg(args, 2)?, args.get(3).map(String::as_str)).map_err(modeldive_core::Error::new)
        }
        Some("score") => {
            // modeldive score HYP.txt REF.txt: BLEU, chrF and ROUGE of line-aligned files ("\\n" in a
            // line is a sentence break for ROUGE-Lsum).
            let read = |i: usize| -> modeldive_core::Result<Vec<String>> { Ok(std::fs::read_to_string(arg(args, i)?)?.split('\n').map(|l| l.replace("\\n", "\n")).collect()) };
            let (h, r) = (read(1)?, read(2)?);
            let flat = |v: &[String]| v.iter().map(|l| l.replace('\n', " ")).collect::<Vec<_>>();
            let b = modeldive_studio::text_metrics::bleu(&flat(&h), &flat(&r));
            let rg = modeldive_studio::text_metrics::rouge(&h, &r);
            Ok(obj! { "bleu" => b.score, "bp" => b.bp, "sys_len" => b.sys_len, "ref_len" => b.ref_len, "chrf" => modeldive_studio::text_metrics::chrf(&flat(&h), &flat(&r)), "rouge1" => rg.r1, "rouge2" => rg.r2, "rougeL" => rg.l, "rougeLsum" => rg.lsum, "signature" => modeldive_studio::text_metrics::BLEU_SIGNATURE })
        }
        Some("t2t") => {
            // Run an encoder-decoder model: modeldive t2t MODEL TEXT ['{"num_beams":4,...}']
            // (transformers' generate kwargs: num_beams, max_new_tokens, length_penalty,
            // early_stopping, no_repeat_ngram_size, repetition_penalty, min_length, do_sample,
            // temperature, top_k, top_p, seed, src_lang, tgt_lang; decoder_ids = teacher forcing).
            // Same JSON as runner.text_to_text.
            let m = modeldive_engine::seq2seq::open(&path(1)?)?;
            let o = args.get(3).map(|a| Json::parse(a)).transpose()?.unwrap_or(Json::Null);
            modeldive_studio::catalog::runners::t2t_json(&m, arg(args, 2)?, &o).map_err(modeldive_core::Error::new)
        }
        Some("identify") => {
            let p = path(1)?;
            let mut head = Vec::new();
            use std::io::Read;
            std::fs::File::open(&p)?.take(4096).read_to_end(&mut head)?;
            let verdict = modeldive_core::readers::identify(&head, &p.to_string_lossy());
            Ok(obj! { "identified" => format!("{verdict:?}"), "format" => modeldive_core::readers::file_format(&p) })
        }
        Some("net") => {
            // Run a network (ONNX graph or recognised state dict): modeldive net MODEL INPUT [RUNS]
            // Options for graph-less PyTorch files: act=gelu pool=avg layout=N.
            use modeldive_engine::graph::torch::{Act, Choices, PoolKind};
            let opt = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
            let choices = Choices {
                activation: opt("act").and_then(|a| Act::parse(&a)),
                pool: opt("pool").map(|p| if p.starts_with("avg") { PoolKind::Avg } else { PoolKind::Max }),
                layout: opt("layout").and_then(|v| v.parse().ok()),
                chain: opt("chain").is_some_and(|v| v == "1"),
            };
            let net = modeldive_engine::graph::Network::open_with(&path(1)?, &choices)?;
            if net.torch.as_ref().is_some_and(|t| t.unverified_chain) && !choices.chain {
                return Err(modeldive_core::Error::new("this pickled model's forward() is not in the file and its layers sit in custom classes: the wiring is unknown (pass chain=1 to run them in registration order anyway)"));
            }
            let input = arg(args, 2)?.to_string();
            let feeds = if std::path::Path::new(&input).exists() { net.feed_file(std::path::Path::new(&input))? } else { net.fit_tokens(net.feed_text(&input)?) };
            let runs: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
            let mut best = f64::MAX;
            let mut outputs = Vec::new();
            let mut steps = 0;
            for _ in 0..runs.max(1) {
                let started = std::time::Instant::now();
                steps = 0;
                let out = net.run(feeds.clone(), &mut |_| {
                    steps += 1;
                    modeldive_engine::graph::Flow::Continue
                })?;
                best = best.min(started.elapsed().as_secs_f64());
                if std::env::var_os("MODELDIVE_OPPROF").is_some() {
                    for (op, secs, calls) in modeldive_engine::graph::op_profile().iter().take(12) {
                        eprintln!("{op:24} {:8.2} ms  {calls} calls", secs * 1e3);
                    }
                }
                outputs = net.outputs.iter().filter_map(|o| out.get(&o.name).map(|t| obj! { "name" => o.name.clone(), "shape" => t.shape.clone(), "values" => t.data.clone() })).collect();
            }
            Ok(obj! {
                "family" => net.family.title(),
                "origin" => net.origin.clone(),
                "params" => net.params,
                "nodes" => steps,
                "labels" => net.labels.len(),
                "inputs" => Json::Array(feeds.iter().map(|(n, t)| obj! { "name" => n.clone(), "shape" => t.shape.clone(), "values" => t.data.clone() }).collect()),
                "outputs" => Json::Array(outputs),
                "best_ms" => best * 1000.0,
            })
        }
        #[cfg(target_os = "macos")]
        Some("post-events") => {
            // Hidden: post real OS events to a running app (see modeldive_ui::mac::post_events).
            // modeldive post-events INFO_FILE PID "SCRIPT" [GESTURE_FILE]
            let pid: i32 = arg(args, 2)?.parse().map_err(|_| modeldive_core::Error::new("bad pid"))?;
            let log = modeldive_ui::mac::post_events(arg(args, 1)?, pid, arg(args, 3)?, args.get(4).map(String::as_str));
            Ok(Json::Array(log.into_iter().map(Json::from).collect()))
        }
        Some("steps") => {
            // A prediction per time step of a recurrent network: modeldive steps MODEL INPUT
            let net = modeldive_engine::graph::Network::open(&path(1)?)?;
            let input = arg(args, 2)?.to_string();
            let feeds = if std::path::Path::new(&input).exists() { net.feed_file(std::path::Path::new(&input))? } else { net.fit_tokens(net.feed_text(&input)?) };
            let s = net.per_step(feeds)?.ok_or_else(|| modeldive_core::Error::new("no recurrent layer"))?;
            Ok(obj! { "how" => format!("{:?}", s.how), "rows" => Json::Array(s.rows.into_iter().map(Json::from).collect()) })
        }
        Some("inspect") => inspect_cmd::run(args),
        Some("interp") => interp_cmd::run(args),
        Some("edit") => edit_cmd::run(args),
        Some("data") => data_cmd::run(&args[1..]),
        Some("film") => film_cmd::run(args),
        Some("snapshot") => {
            // Draw one view of the app off screen:
            //   modeldive snapshot PATH VIEW OUT.png [--theme light|dark|system] [dark|light] [WxH]
            // No theme: the saved appearance setting (System draws light off screen).
            // PATH "-": nothing open (the Architecture map's examples, the welcome).
            let model_arg = arg(args, 1)?;
            let model = if model_arg == "-" || model_arg.is_empty() { None } else { Some(path(1)?) };
            let view = arg(args, 2)?.to_string();
            let out = arg(args, 3)?.to_string();
            let theme = args.iter().position(|a| a == "--theme").and_then(|i| args.get(i + 1)).map(|s| s.as_str()).or_else(|| args.iter().map(|s| s.as_str()).find(|a| *a == "dark" || *a == "light"));
            let forced = match theme {
                Some("dark") => Some(true),
                Some("light") => Some(false),
                Some("system") | None => None,
                Some(other) => return Err(modeldive_core::Error::new(format!("--theme is light, dark or system, not {other}"))),
            };
            let dark = forced.unwrap_or(false);
            let (w, h) = args.iter().find_map(|a| a.split_once('x').and_then(|(w, h)| Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?)))).unwrap_or((1440.0, 900.0));
            if !(200.0..=8000.0).contains(&w) || !(150.0..=8000.0).contains(&h) {
                return Err(modeldive_core::Error::new("the size is WIDTHxHEIGHT, from 200x150 to 8000x8000"));
            }
            // Off-screen pictures keep the assistant's first-run welcome closed unless asked
            // (MODELDIVE_FIRST_RUN=1), so every other snapshot stays as it was.
            if std::env::var_os("MODELDIVE_FIRST_RUN").is_none() {
                std::env::set_var("MODELDIVE_FIRST_RUN", "0");
            }
            // The same for its panel, which is open by default in the window.
            if std::env::var_os("MODELDIVE_ASSISTANT").is_none() {
                std::env::set_var("MODELDIVE_ASSISTANT", "0");
            }
            let mut studio = modeldive_studio::Studio::new(model);
            studio.force_theme(forced);
            if !["welcome", "home"].contains(&view.to_ascii_lowercase().as_str()) && !studio.view_names().iter().any(|v| v.eq_ignore_ascii_case(&view)) {
                return Err(modeldive_core::Error::new(format!("there is no view called {view}; the views are {}", studio.view_names().join(", "))));
            }
            studio.select(&view);
            // Keep drawing until background work settles (opening, the engine, the view's job).
            let started = std::time::Instant::now();
            let mut canvas = modeldive_ui::render_offscreen(&mut studio, w, h, 2.0, dark, &[]);
            let mut quiet = 0;
            while started.elapsed().as_secs() < 600 {
                std::thread::sleep(std::time::Duration::from_millis(150));
                canvas = modeldive_ui::render_offscreen(&mut studio, w, h, 2.0, dark, &[]);
                if modeldive_ui::App::busy(&studio) {
                    quiet = 0;
                } else {
                    quiet += 1;
                    if quiet > 6 {
                        break;
                    }
                }
            }
            // MODELDIVE_STEPS: a scripted walk through several views (see flow.rs); its record
            // of what each step showed is returned under "steps".
            let steps = match std::env::var("MODELDIVE_STEPS") {
                Ok(script) => flow::run(&mut studio, &script, w, h, dark),
                Err(_) => Json::Null,
            };
            // MODELDIVE_INPUT: synthetic pointer events played after the view settles, then the view
            // settles again and is drawn with the pointer where the script left it (so hover states
            // and tooltips show). Steps, separated by ';' (coordinates in points):
            //   move X,Y · down · up · click X,Y · dblclick X,Y · drag X0,Y0 X1,Y1 [N] · scroll X,Y,DY · wait N
            if let Ok(script) = std::env::var("MODELDIVE_INPUT") {
                let frames = input_script(&script);
                let last = frames.last().map(|f| f.mouse).unwrap_or_default();
                if !frames.is_empty() {
                    let c = modeldive_ui::render_offscreen(&mut studio, w, h, 2.0, dark, &frames);
                    // MODELDIVE_INPUT_FRAME=file.png keeps the script's own last frame (focus and
                    // selection belong to that frame's state).
                    if let Ok(path) = std::env::var("MODELDIVE_INPUT_FRAME") {
                        std::fs::write(path, modeldive_ui::png::encode(&c.px, c.w, c.h))?;
                    }
                }
                let mut quiet = 0;
                let hover = modeldive_ui::Input { mouse: last, ..Default::default() };
                let again = std::time::Instant::now();
                while again.elapsed().as_secs() < 300 {
                    std::thread::sleep(std::time::Duration::from_millis(150));
                    canvas = modeldive_ui::render_offscreen(&mut studio, w, h, 2.0, dark, std::slice::from_ref(&hover));
                    if modeldive_ui::App::busy(&studio) {
                        quiet = 0;
                    } else {
                        quiet += 1;
                        if quiet > 4 {
                            break;
                        }
                    }
                }
            }
            // MODELDIVE_BENCH=N: also time N more frames (text cache warm) to measure drawing cost.
            let bench = std::env::var("MODELDIVE_BENCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let mut frame_ms = 0.0;
            let mut costs = Json::Null;
            if bench > 0 {
                // With MODELDIVE_INPUT the pointer stays where the script left it (a hover frame).
                let at = std::env::var("MODELDIVE_INPUT").ok().and_then(|s| input_script(&s).last().map(|f| f.mouse)).unwrap_or_default();
                let frames = vec![modeldive_ui::Input { mouse: at, ..Default::default() }; bench + 1];
                let (c, view) = modeldive_ui::render_offscreen_timed(&mut studio, w, h, 2.0, dark, &frames);
                canvas = c;
                frame_ms = view.iter().map(|f| f.wall_ms).sum::<f64>() / view.len().max(1) as f64;
                // The Overview in the same process right after, as a baseline for the machine's load.
                studio.select("Overview");
                modeldive_ui::render_offscreen(&mut studio, w, h, 2.0, dark, &[]);
                let (_, base) = modeldive_ui::render_offscreen_timed(&mut studio, w, h, 2.0, dark, &frames);
                costs = obj! { "view" => frame_stats(&view[1..]), "overview" => frame_stats(&base[1..]) };
            }
            std::fs::write(&out, modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h))?;
            Ok(obj! { "written" => out, "frame_ms" => frame_ms, "frames" => costs, "steps" => steps, "views" => Json::Array(studio.view_names().into_iter().map(Json::from).collect()) })
        }
        Some("bench") => {
            // modeldive bench PATH SUITE [N] [hf|FILE]: run a benchmark from the Benchmark view.
            let path = path(1)?;
            let suite = arg(args, 2)?.to_string();
            let n: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(20);
            let from = args.get(4).cloned().unwrap_or_default();
            let bench_json = |run: &modeldive_studio::bench::Run| {
                obj! {
                    "suite" => run.suite.clone(),
                    "task" => run.task.clone(),
                    "config" => run.config.clone(),
                    "seconds" => run.seconds,
                    "metrics" => Json::Array(run.metrics.iter().map(|m| Json::from(format!("{}: {}", m.name, m.show()))).collect()),
                    "metrics_numeric" => Json::Array(run.metrics.iter().map(|m| obj! { "name" => m.name.clone(), "value" => m.value, "display" => m.show() }).collect()),
                }
            };
            if modeldive_studio::bench_gen::SUITES.contains(&suite.as_str()) {
                let g = std::sync::Arc::new(modeldive_engine::gen::Gen::open(&path)?);
                let p = modeldive_studio::jobs::Progress::default();
                let each = |_: &modeldive_studio::bench::Sample| {};
                let run = modeldive_studio::bench_gen::run(&g, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                modeldive_studio::bench::append_history(&run);
                return Ok(bench_json(&run));
            }
            if modeldive_studio::bench_rec::SUITES.contains(&suite.as_str()) {
                let r = std::sync::Arc::new(modeldive_studio::views::rec_run::open(&path).map_err(modeldive_core::Error::new)?);
                let p = modeldive_studio::jobs::Progress::default();
                let each = |_: &modeldive_studio::bench::Sample| {};
                let run = modeldive_studio::bench_rec::run(&r, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                modeldive_studio::bench::append_history(&run);
                return Ok(bench_json(&run));
            }
            if modeldive_studio::bench_gnn::SUITES.contains(&suite.as_str()) {
                let g = std::sync::Arc::new(modeldive_engine::gnn_load::open(&path)?);
                let p = modeldive_studio::jobs::Progress::default();
                let each = |s: &modeldive_studio::bench::Sample| if !s.correct { eprintln!("✗ {} | expected {} got {}", s.prompt, s.expected, s.got) };
                let run = modeldive_studio::bench_gnn::run(&g, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                modeldive_studio::bench::append_history(&run);
                return Ok(bench_json(&run));
            }
            if let Ok(src) = modeldive_core::open(&path) {
                let config = src.config();
                let folder = src.folder();
                let image_suite = modeldive_studio::bench_image::CLIP_SUITES.contains(&suite.as_str()) || modeldive_studio::bench_image::VIT_SUITES.contains(&suite.as_str());
                let p = modeldive_studio::jobs::Progress::default();
                let each = |s: &modeldive_studio::bench::Sample| eprintln!("{} {} | expected {} got {} ({:.2})", if s.correct { "✓" } else { "✗" }, s.prompt, s.expected, s.got, s.score);
                let report = |run: modeldive_studio::bench::Run| bench_json(&run);
                if modeldive_studio::bench_vqa::SUITES.contains(&suite.as_str()) && modeldive_engine::vlm::supports(&config) {
                    let vlm = std::sync::Arc::new(modeldive_engine::vlm::open(&path)?);
                    let each = |s: &modeldive_studio::bench::Sample| eprintln!("{:.2} | {} | got {} | ref {}", s.score, s.prompt.chars().take(60).collect::<String>(), s.got, s.expected);
                    let run = modeldive_studio::bench_vqa::run(&vlm, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                    // Kept like a run from the Benchmark view: history and the shared results store.
                    modeldive_studio::bench::append_history(&run);
                    let mut rec = modeldive_studio::results::Record::new("benchmark", &run.model, &format!("{} · {}", run.suite, run.task), run.metrics.iter().map(|m| (m.name.clone(), m.value)).collect());
                    rec.detail = run.to_json();
                    modeldive_studio::results::append(&rec);
                    return Ok(report(run));
                }
                if modeldive_studio::bench_ts::NAMES.contains(&suite.as_str()) && modeldive_engine::ts::supports(&config) {
                    let fc = std::sync::Arc::new(modeldive_engine::ts::Forecaster::open(&path)?);
                    let run = modeldive_studio::bench_ts::run(&fc, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                    modeldive_studio::bench::append_history(&run);
                    return Ok(report(run));
                }
                if image_suite && modeldive_engine::clip::supports(&folder, &config) {
                    let clip = std::sync::Arc::new(modeldive_engine::clip::open(&path)?);
                    return Ok(report(modeldive_studio::bench_image::run_clip(&clip, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?));
                }
                if image_suite && modeldive_engine::vit::supports(&config) {
                    let vit = std::sync::Arc::new(modeldive_engine::vit::open(&path)?);
                    return Ok(report(modeldive_studio::bench_image::run_vit(&vit, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?));
                }
            }
            if modeldive_core::open(&path).is_ok_and(|s| modeldive_engine::seq2seq::supports(&s.config())) {
                let m = std::sync::Arc::new(modeldive_engine::seq2seq::open(&path)?);
                let p = modeldive_studio::jobs::Progress::default();
                let each = |s: &modeldive_studio::bench::Sample| eprintln!("{:.1} | {} | got {} | ref {}", s.score, s.prompt.chars().take(50).collect::<String>().replace('\n', " "), s.got.chars().take(80).collect::<String>(), s.expected.chars().take(80).collect::<String>());
                let run = modeldive_studio::bench_t2t::run(&m, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                if !from.is_empty() && from != "hf" {
                    // Write hypotheses and references (one per line) only when an explicit dump prefix is given.
                    let line = |t: &str| t.replace('\n', " ");
                    std::fs::write(format!("{from}.hyp"), run.samples.iter().map(|s| line(&s.got)).collect::<Vec<_>>().join("\n"))?;
                    std::fs::write(format!("{from}.ref"), run.samples.iter().map(|s| line(&s.expected)).collect::<Vec<_>>().join("\n"))?;
                }
                return Ok(obj! { "suite" => run.suite.clone(), "task" => run.task.clone(), "config" => run.config.clone(), "seconds" => run.seconds, "metrics" => Json::Array(run.metrics.iter().map(|m| Json::from(format!("{}: {}", m.name, m.show()))).collect()) });
            }
            if modeldive_engine::encoder::supports_path(&path) {
                let enc = std::sync::Arc::new(modeldive_engine::encoder::open(&path)?);
                let p = modeldive_studio::jobs::Progress::default();
                let each = |s: &modeldive_studio::bench::Sample| eprintln!("{} | expected {} got {}", s.prompt.chars().take(60).collect::<String>(), s.expected, s.got);
                let run = modeldive_studio::bench_encoder::run(&enc, &suite, n, &p, &each).map_err(modeldive_core::Error::new)?;
                return Ok(obj! { "suite" => run.suite.clone(), "task" => run.task.clone(), "config" => run.config.clone(), "seconds" => run.seconds, "metrics" => Json::Array(run.metrics.iter().map(|m| Json::from(format!("{}: {}", m.name, m.show()))).collect()) });
            }
            let runnable: std::sync::Arc<dyn modeldive_core::Source> = if path.extension().is_some_and(|e| e == "gguf") { std::sync::Arc::from(modeldive_engine::gguf::open(&path)?) } else { std::sync::Arc::from(modeldive_core::open(&path)?) };
            let p = modeldive_studio::jobs::Progress::default();
            let engine = std::sync::Arc::new(modeldive_studio::load_engine(runnable.as_ref(), &p).map_err(modeldive_core::Error::new)?);
            use modeldive_studio::bench;
            let each = |s: &bench::Sample| eprintln!("{} {} | expected {} got {}", if s.correct { "✓" } else { "✗" }, s.prompt.chars().take(60).collect::<String>().replace('\n', " "), s.expected, s.got);
            let run = match suite.as_str() {
                "speed" => bench::speed(&engine, &bench::SpeedConfig { prompt: 512, generate: 64, repetitions: 3, depth: 0 }, &p),
                "perplexity" => bench::perplexity(&engine, bench::SAMPLE_TEXT, 512, &p),
                _ => {
                    let task = bench::task(&suite);
                    let rows = if from == "hf" {
                        let t = task.ok_or_else(|| modeldive_core::Error::new("unknown task"))?;
                        Some(bench::fetch_rows(t.dataset, t.config, t.split, n, &p).map_err(modeldive_core::Error::new)?)
                    } else if !from.is_empty() {
                        Some(bench::read_rows(&from).map_err(modeldive_core::Error::new)?)
                    } else {
                        None
                    };
                    if task.is_some_and(|t| t.generative) {
                        let items = rows.map(|r| r.iter().filter_map(bench::read_gen_item).collect()).unwrap_or_else(bench::builtin_gen_items);
                        bench::exact_match(&engine, &suite, &items, 256, &p, &each)
                    } else {
                        let items: Vec<bench::Item> = rows.map(|r| r.iter().filter_map(|x| bench::read_item(&suite, x)).collect()).unwrap_or_else(bench::builtin_items);
                        bench::multiple_choice(&engine, &suite, &items, &p, &each)
                    }
                }
            }
            .map_err(modeldive_core::Error::new)?;
            Ok(obj! { "suite" => run.suite.clone(), "task" => run.task.clone(), "config" => run.config.clone(), "seconds" => run.seconds, "metrics" => Json::Array(run.metrics.iter().map(|m| Json::from(format!("{}: {}", m.name, m.show()))).collect()) })
        }
        Some("fingerprint") => creative_cmd::fingerprint(args),
        Some("zoo") => creative_cmd::zoo(args),
        Some("cost") => creative_cmd::cost(args),
        Some("timeline") => creative_cmd::timeline(args),
        Some("franken") => creative_cmd::franken(args),
        Some("sonify") => creative_cmd::sonify(args),
        Some("memorise") | Some("memorize") => creative_cmd::memorise(args),
        Some("privacy") => creative_cmd::privacy(args),
        Some("probe") => creative_cmd::probe(args),
        Some("card") => creative_cmd::card(args),
        Some("what-if") | Some("whatif") => creative6_cmd::what_if(args),
        Some("red-team") | Some("redteam") => creative6_cmd::red_team(args),
        Some("replay") => creative6_cmd::replay(args),
        Some("ask") => {
            // modeldive ask BASE_URL MODEL QUESTION [anthropic] [tools]: test an assistant provider (key from $MODELDIVE_KEY).
            let kind = if args.iter().any(|a| a == "anthropic") { modeldive_studio::settings::ApiKind::Anthropic } else { modeldive_studio::settings::ApiKind::OpenAi };
            let p = modeldive_studio::settings::Provider { name: "test".into(), kind, base_url: arg(args, 1)?.into(), model: arg(args, 2)?.into(), needs_key: false };
            let key = std::env::var("MODELDIVE_KEY").unwrap_or_default();
            let answer = modeldive_studio::assistant::ask_once(&p, &key, arg(args, 3)?, args.iter().any(|a| a == "tools")).map_err(modeldive_core::Error::new)?;
            Ok(Json::from(answer))
        }
        Some("icon") => {
            // modeldive icon OUT_DIR: the app icon as PNGs (an .iconset) and, on macOS, an .icns.
            let out = PathBuf::from(arg(args, 1)?);
            let set = out.join("ModelDive.iconset");
            std::fs::create_dir_all(&set)?;
            for base in [16usize, 32, 128, 256, 512] {
                std::fs::write(set.join(format!("icon_{base}x{base}.png")), modeldive_studio::icon::png(base))?;
                std::fs::write(set.join(format!("icon_{base}x{base}@2x.png")), modeldive_studio::icon::png(base * 2))?;
            }
            let ico = out.join("ModelDive.ico");
            std::fs::write(&ico, modeldive_studio::icon::ico())?;
            let icns = out.join("ModelDive.icns");
            let made = std::process::Command::new("iconutil").args(["-c", "icns"]).arg(&set).arg("-o").arg(&icns).status().map(|s| s.success()).unwrap_or(false);
            Ok(obj! { "iconset" => set.display().to_string(), "ico" => ico.display().to_string(), "icns" => if made { Json::from(icns.display().to_string()) } else { Json::Null } })
        }
        Some(c @ ("quantize" | "mlx" | "hfquant" | "vision-fidelity" | "audio-fidelity" | "imatrix" | "kld" | "merge" | "lora" | "cast" | "meta" | "spectra" | "estimate")) => weights_cmd::run(c, args),
        Some("architecture") => Ok(analysis::anatomy::describe(modeldive_core::open(&path(1)?)?.as_ref())),
        _ => Err(modeldive_core::Error::new(USAGE)),
    }
}

fn looks_like_flag(s: &str) -> bool {
    if s.starts_with("--") {
        return true;
    }
    let mut chars = s.chars();
    matches!((chars.next(), chars.next()), (Some('-'), Some(c)) if c.is_ascii_alphabetic() || c == '?')
}

/// Extract help lines relevant to `cmd` (falling back to full `help_text()`).
fn subcommand_help(cmd: &str) -> String {
    match cmd {
        "serve" => return api_cmd::SERVE_USAGE.into(),
        "mcp" => return api_cmd::MCP_USAGE.into(),
        "xr" => return api_cmd::XR_USAGE.into(),
        "call" => return api_cmd::CALL_USAGE.into(),
        "capabilities" => return api_cmd::CAPS_USAGE.into(),
        "token" => return api_cmd::TOKEN_USAGE.into(),
        "inspect" => return inspect_cmd::HELP.into(),
        "interp" => return interp_cmd::HELP.into(),
        "edit" => return edit_cmd::HELP.into(),
        "data" => return data_cmd::HELP.into(),
        "lang" => return lang_cmd::USAGE.into(),
        "quantize" | "mlx" | "hfquant" | "vision-fidelity" | "audio-fidelity" | "imatrix" | "kld" | "merge" | "lora" | "cast" | "meta" | "spectra" | "estimate" => {
            return format!("{}\n", weights_cmd::USAGE);
        }
        _ => {}
    }
    let full = help_text();
    let needle = format!("  modeldive {cmd}");
    let lines: Vec<&str> = full.lines().collect();
    let mut matched = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.starts_with(&needle) && matches!(l.as_bytes().get(needle.len()), None | Some(b' ' | b'|')) {
            matched.push(l);
            i += 1;
            while i < lines.len() && lines[i].starts_with("      ") {
                matched.push(lines[i]);
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    if matched.is_empty() {
        full
    } else {
        format!("Usage:\n{}\n", matched.join("\n"))
    }
}

/// Validate `-h`/`--help` and unknown flags for subcommands outside `api_cmd`.
/// Returns `Ok(Some(help))` when help was requested, `Ok(None)` to continue executing,
/// or `Err` on unknown flags.
fn check_subcommand_flags(args: &[String]) -> Result<Option<String>> {
    let cmd = args.first().map(String::as_str).unwrap_or("");
    let (val_flags, bool_flags): (&[&str], &[&str]) = match cmd {
        "upstream" => (&["--write", "--roadmap"], &["--text"]),
        "snapshot" => (&["--theme"], &[]),
        "film" => (&["--out", "--size", "--lang", "--theme", "--fps", "--from", "--to", "--sheet", "--every", "--across", "--voice-in", "--voice-out"], &["--no-captions", "--no-voice", "--script", "--bare"]),
        "lang" => (&["--name", "--from", "--speech", "--out"], &["--rtl", "--all", "--json"]),
        "classify" => (&["--pixels"], &[]),
        "watch" => (&["--model"], &[]),
        "pipeline" => (&["--template", "--out", "--set", "--target", "--node", "--script"], &["--no-store"]),
        "clip" => (&["--image", "--pixels", "--text", "--ids", "--tokens"], &[]),
        _ => (&[], &[]),
    };
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "-h" || a == "--help" {
            return Ok(Some(subcommand_help(cmd)));
        }
        if val_flags.contains(&a) {
            if a == "--pixels" {
                i += 4;
            } else if matches!(a, "--write" | "--roadmap") {
                // Optional path value: advance past value only if next arg is not a flag.
                i += if args.get(i + 1).is_some_and(|v| !looks_like_flag(v)) { 2 } else { 1 };
            } else {
                i += 2;
            }
            continue;
        }
        if bool_flags.contains(&a) {
            i += 1;
            continue;
        }
        if looks_like_flag(a) {
            return Err(modeldive_core::Error::new(format!("unknown flag: {a}")));
        }
        i += 1;
    }
    Ok(None)
}

fn dispatch(args: &[String]) -> Result<CliOut> {
    match args.first().map(String::as_str) {
        Some("serve") => api_cmd::serve(args),
        Some("call") => api_cmd::call(args),
        Some("xr") => api_cmd::xr(args),
        Some("mcp") => api_cmd::mcp(args),
        Some("capabilities") => api_cmd::capabilities(args),
        Some("token") => api_cmd::token(args),
        Some(_) => {
            if let Some(help) = check_subcommand_flags(args)? {
                return Ok(CliOut::Raw(help));
            }
            match args.first().map(String::as_str) {
                Some("upstream") => upstream_cmd::run(args),
                Some("watch") => creative6_cmd::watch(args),
                Some("pipeline") => pipeline_cmd::run(args),
                Some("lang") => lang_cmd::run(args),
                _ => run(args).map(CliOut::Json),
            }
        }
        None => Err(modeldive_core::Error::new(USAGE)),
    }
}

fn is_usage_error(msg: &str) -> bool {
    let m = msg.trim_start();
    m == USAGE.trim_start()
        || m.starts_with("usage:")
        || m.starts_with("Usage:")
        || m.starts_with("unknown flag:")
        || m.starts_with("unknown command:")
        || m.starts_with("unknown: ")
        || m.starts_with("invalid port")
        || m.contains(" requires a value")
        || m.contains(" takes a number")
        || m.contains(" takes calls per minute")
}

fn is_subcommand(s: &str) -> bool {
    matches!(
        s,
        "--version"
            | "-V"
            | "version"
            | "--help"
            | "-h"
            | "help"
            | "parity"
            | "runs"
            | "dataset-loss"
            | "contamination"
            | "plugins"
            | "algo"
            | "notes"
            | "session"
            | "bio"
            | "map"
            | "summary"
            | "hub"
            | "kaggle"
            | "graph"
            | "tensors"
            | "values"
            | "analyze"
            | "health"
            | "diff"
            | "trust"
            | "calibrate"
            | "eval"
            | "failures"
            | "arena"
            | "profile"
            | "deploy"
            | "project"
            | "row"
            | "neighbours"
            | "experts"
            | "compare-experts"
            | "code"
            | "check-code"
            | "logic"
            | "tokenize"
            | "gptq-raw"
            | "exl2-raw"
            | "design-export"
            | "quip-raw"
            | "awq-raw"
            | "mlx-raw"
            | "quantize-raw"
            | "logits"
            | "run-ids"
            | "states"
            | "predict"
            | "enc-tokenize"
            | "classify"
            | "look"
            | "audio"
            | "rl"
            | "train"
            | "finetune"
            | "gnn"
            | "recommend"
            | "gen"
            | "forecast"
            | "clip"
            | "sd"
            | "clip-tokens"
            | "encode"
            | "score"
            | "t2t"
            | "identify"
            | "net"
            | "post-events"
            | "steps"
            | "inspect"
            | "interp"
            | "edit"
            | "data"
            | "film"
            | "lang"
            | "snapshot"
            | "bench"
            | "serve"
            | "call"
            | "xr"
            | "upstream"
            | "fingerprint"
            | "zoo"
            | "cost"
            | "timeline"
            | "franken"
            | "sonify"
            | "memorise"
            | "memorize"
            | "privacy"
            | "probe"
            | "card"
            | "what-if"
            | "whatif"
            | "red-team"
            | "redteam"
            | "watch"
            | "replay"
            | "pipeline"
            | "capabilities"
            | "mcp"
            | "token"
            | "ask"
            | "icon"
            | "quantize"
            | "mlx"
            | "hfquant"
            | "vision-fidelity"
            | "audio-fidelity"
            | "imatrix"
            | "kld"
            | "merge"
            | "lora"
            | "cast"
            | "meta"
            | "spectra"
            | "estimate"
            | "architecture"
    )
}

/// Frames for a MODELDIVE_INPUT script (see the snapshot command).
/// Minimum, median and mean of frame costs (wall clock and thread CPU), in milliseconds.
fn frame_stats(costs: &[modeldive_ui::FrameCost]) -> Json {
    let stat = |mut v: Vec<f64>| {
        v.retain(|x| x.is_finite());
        v.sort_by(f64::total_cmp);
        let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
        obj! { "min" => v.first().copied().unwrap_or(0.0), "median" => v.get(v.len() / 2).copied().unwrap_or(0.0), "mean" => mean }
    };
    obj! { "frames" => costs.len(), "cpu_ms" => stat(costs.iter().map(|c| c.cpu_ms).collect()), "wall_ms" => stat(costs.iter().map(|c| c.wall_ms).collect()) }
}

pub(crate) fn input_script(script: &str) -> Vec<modeldive_ui::Input> {
    use modeldive_ui::Input;
    let pt = |s: &str| -> (f32, f32) {
        let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0))
    };
    let mut frames: Vec<Input> = Vec::new();
    let mut mouse = (0.0, 0.0);
    let mut down = false;
    let mut time = 1.0;
    let mut push = |frames: &mut Vec<Input>, f: Input| {
        time += 1.0 / 60.0;
        frames.push(Input { time, ..f });
    };
    for step in script.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let mut parts = step.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let args: Vec<&str> = parts.collect();
        match cmd {
            "move" => {
                mouse = pt(args.first().unwrap_or(&"0,0"));
                push(&mut frames, Input { mouse, down, ..Default::default() });
            }
            "down" => {
                down = true;
                push(&mut frames, Input { mouse, down, pressed: true, ..Default::default() });
            }
            "up" => {
                down = false;
                push(&mut frames, Input { mouse, released: true, ..Default::default() });
            }
            "click" | "dblclick" => {
                mouse = pt(args.first().unwrap_or(&"0,0"));
                push(&mut frames, Input { mouse, ..Default::default() });
                push(&mut frames, Input { mouse, down: true, pressed: true, double: cmd == "dblclick", ..Default::default() });
                push(&mut frames, Input { mouse, released: true, ..Default::default() });
            }
            // `drag A B [n]`; `shiftdrag` / `altdrag` hold that modifier throughout.
            "drag" | "shiftdrag" | "altdrag" => {
                let (a, b) = (pt(args.first().unwrap_or(&"0,0")), pt(args.get(1).unwrap_or(&"0,0")));
                let n: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(12).max(1);
                let (shift, option) = (cmd == "shiftdrag", cmd == "altdrag");
                push(&mut frames, Input { mouse: a, shift, option, ..Default::default() });
                push(&mut frames, Input { mouse: a, down: true, pressed: true, shift, option, ..Default::default() });
                for i in 1..=n {
                    let t = i as f32 / n as f32;
                    mouse = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                    push(&mut frames, Input { mouse, down: true, shift, option, ..Default::default() });
                }
                push(&mut frames, Input { mouse, released: true, shift, option, ..Default::default() });
            }
            "scroll" => {
                let v: Vec<f32> = args.first().unwrap_or(&"0,0,0").split(',').filter_map(|x| x.trim().parse().ok()).collect();
                mouse = (v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0));
                push(&mut frames, Input { mouse, scroll: (0.0, v.get(2).copied().unwrap_or(0.0)), ..Default::default() });
            }
            "key" => {
                // key cmd+k · key down · key enter · key escape
                use modeldive_ui::Key;
                let k = args.first().copied().unwrap_or("");
                let (shift, k) = match k.strip_prefix("shift+") {
                    Some(rest) => (true, rest),
                    None => (false, k),
                };
                let (command, name) = match k.strip_prefix("cmd+") {
                    Some(rest) => (true, rest),
                    None => (false, k),
                };
                let named = match name {
                    "down" => Some(Key::Down),
                    "up" => Some(Key::Up),
                    "enter" => Some(Key::Enter),
                    "escape" => Some(Key::Escape),
                    "tab" => Some(Key::Tab),
                    "left" => Some(Key::Left),
                    "right" => Some(Key::Right),
                    "home" => Some(Key::Home),
                    "end" => Some(Key::End),
                    "backspace" => Some(Key::Backspace),
                    _ => None,
                };
                let text = if named.is_none() { name.to_string() } else { String::new() };
                push(&mut frames, Input { mouse, command, shift, text, keys: named.into_iter().collect(), ..Default::default() });
            }
            "type" => {
                let text = args.join(" ");
                push(&mut frames, Input { mouse, text, ..Default::default() });
            }
            "wait" => {
                for _ in 0..args.first().and_then(|v| v.parse().ok()).unwrap_or(1usize) {
                    push(&mut frames, Input { mouse, down, ..Default::default() });
                }
            }
            _ => eprintln!("MODELDIVE_INPUT: unknown step {step:?}"),
        }
    }
    frames
}

/// `modeldive --version`: the crate version, the build stamp the packaging scripts set
/// (`MODELDIVE_BUILD`, e.g. a date and source revision; "dev" for a plain cargo build) and the
/// target it was built for.
fn version_line() -> String {
    format!("modeldive {} (build {}, {}-{})", env!("CARGO_PKG_VERSION"), option_env!("MODELDIVE_BUILD").filter(|s| !s.is_empty()).unwrap_or("dev"), std::env::consts::OS, std::env::consts::ARCH)
}

/// On Windows, double-clicking `modeldive.exe` from Explorer or Start Menu spawns a console owned
/// solely by this process; detach it before opening the native desktop window while leaving
/// terminal-launched invocations (`PowerShell` / `cmd`) attached.
#[cfg(target_os = "windows")]
fn detach_own_console() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    let mut pids = [0u32; 2];
    unsafe {
        if GetConsoleProcessList(pids.as_mut_ptr(), 2) <= 1 {
            FreeConsole();
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn detach_own_console() {}

fn main() -> ExitCode {
    // Panics anywhere (window, server threads, CLI) leave a local crash report in <settings>/logs.
    modeldive_ui::mark_process_start();
    modeldive_studio::crash::install();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // Explicit Linux backend escape hatch: ONLY consume `--x11` as a leading top-level flag
    // (never strip `--x11` from inside subcommand arguments or JSON values).
    if args.first().map(String::as_str) == Some("--x11") {
        args.remove(0);
        std::env::set_var("MODELDIVE_X11", "1");
    }
    if matches!(args.first().map(String::as_str), Some("--version" | "-V" | "version")) {
        println!("{}", version_line());
        return ExitCode::SUCCESS;
    }
    if matches!(args.first().map(String::as_str), Some("--help" | "-h" | "help")) {
        if let Some(sub) = args.get(1).filter(|s| is_subcommand(s)) {
            print!("{}", subcommand_help(sub));
        } else {
            print!("{}", help_text());
        }
        return ExitCode::SUCCESS;
    }
    // With no command (or a path/remote spec that is not a known subcommand), open the app window.
    let remote_spec = |a: &str| {
        a.starts_with("hf://")
            || a.contains("://huggingface.co/")
            || a.contains("://hf.co/")
            || a.starts_with("kaggle://")
            || a.contains("://kaggle.com/")
            || a.contains("://www.kaggle.com/")
    };
    if args.is_empty() || (args.len() == 1 && !is_subcommand(&args[0]) && (std::path::Path::new(&args[0]).exists() || remote_spec(&args[0]))) {
        detach_own_console();
        let mut studio = modeldive_studio::Studio::new(args.first().map(PathBuf::from));
        // MODELDIVE_VIEW: open on a view (for checking the live window).
        if let Ok(view) = std::env::var("MODELDIVE_VIEW") {
            studio.select(&view);
        }
        studio.prepare_desktop_launch();
        modeldive_ui::run(Box::new(studio), "ModelDive", 1440.0, 900.0);
        return ExitCode::SUCCESS;
    }
    if let Some(first) = args.first() {
        if looks_like_flag(first) {
            eprintln!("unknown flag: {first}\nRun 'modeldive --help' for usage.");
            return ExitCode::from(2);
        }
        if !is_subcommand(first) {
            eprintln!("unknown command: {first}\nRun 'modeldive --help' for usage.");
            return ExitCode::from(2);
        }
    }
    match dispatch(&args) {
        Ok(CliOut::Json(value)) => {
            println!("{}", value.to_pretty());
            ExitCode::SUCCESS
        }
        Ok(CliOut::Raw(text)) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Ok(CliOut::Silent) => ExitCode::SUCCESS,
        Err(e) => {
            let msg = e.to_string();
            eprintln!("{msg}");
            if is_usage_error(&msg) {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

/// `look MODEL IMAGE[,IMAGE…] QUESTION [MAX_NEW] [DUMP_DIR]`: a vision-language model answers a
/// question about pictures (greedy). DUMP_DIR receives ids.json, pixels.f32, features.f32 and
/// logits.f32 (every position) for parity checks.
fn look_cmd(model: &std::path::Path, rest: &[String]) -> Result<Json> {
    let need = |i: usize| rest.get(i).map(String::as_str).ok_or_else(|| modeldive_core::Error::new("usage: look MODEL IMAGE[,IMAGE…] QUESTION [MAX_NEW] [DUMP_DIR]"));
    let t0 = std::time::Instant::now();
    let vlm = modeldive_engine::vlm::open(model)?;
    let loaded = t0.elapsed().as_secs_f64();
    let images = need(0)?.split(',').filter(|p| !p.is_empty()).map(|p| modeldive_engine::image::open(std::path::Path::new(p))).collect::<Result<Vec<_>>>()?;
    let question = need(1)?;
    let max_new: usize = rest.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    // MODELDIVE_LOOK_PROMPT: a rendered prompt to use instead of the chat template (parity runs).
    let text = match std::env::var("MODELDIVE_LOOK_PROMPT") {
        Ok(t) if !t.is_empty() => t,
        _ => vlm.chat_text(&[("user".into(), images.len(), question.to_string())])?,
    };
    let prompt = vlm.prepare(&text, &images)?;
    if let Some(dir) = rest.get(3) {
        let dir = std::path::Path::new(dir);
        std::fs::create_dir_all(dir)?;
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let features = vlm.features(&prompt)?;
        let logits = vlm.logits(&prompt, &features, &mut vlm.llm.new_cache())?;
        std::fs::write(dir.join("pixels.f32"), bytes(&prompt.pixels.concat()))?;
        std::fs::write(dir.join("features.f32"), bytes(&features))?;
        std::fs::write(dir.join("logits.f32"), bytes(&logits))?;
        std::fs::write(dir.join("ids.json"), Json::from(prompt.ids.clone()).to_compact())?;
    }
    let answer = vlm.generate(&prompt, max_new, |_| true)?;
    let layout: Vec<Json> = prompt.layout.iter().map(|&(r, c, f)| obj! { "rows" => r, "cols" => c, "first_tile" => f }).collect();
    Ok(obj! {
        "model_type" => vlm.model_type.clone(), "family" => vlm.family(), "prompt" => prompt.text.clone(), "places" => prompt.places.clone(), "eos" => vlm.eos.clone(), "tokens" => prompt.ids.len(), "tiles" => prompt.tiles.len(),
        "layout" => Json::Array(layout), "greedy" => answer.ids.clone(), "answer" => answer.text.clone(),
        "seconds_loading" => loaded, "seconds_image_encode" => answer.encode_seconds, "seconds_prefill" => answer.prefill_seconds,
        "tokens_per_second" => answer.tokens_per_second,
    })
}

/// `classify MODEL IMAGE [PIXELS_OUT]` or `classify MODEL --pixels FILE H W`.
fn classify_cmd(model: &std::path::Path, rest: &[String]) -> Result<Json> {
    let vit = modeldive_engine::vit::open(model)?;
    let usage = || modeldive_core::Error::new(USAGE);
    let (values, height, width) = if rest.first().map(String::as_str) == Some("--pixels") {
        let bytes = std::fs::read(rest.get(1).ok_or_else(usage)?)?;
        let h: usize = rest.get(2).and_then(|v| v.parse().ok()).ok_or_else(usage)?;
        let w: usize = rest.get(3).and_then(|v| v.parse().ok()).ok_or_else(usage)?;
        let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let expected = 3usize.checked_mul(h).and_then(|n| n.checked_mul(w)).ok_or_else(|| modeldive_core::Error::new(format!("image dimensions {h} x {w} overflow")))?;
        if v.len() != expected {
            return Err(modeldive_core::Error::new(format!("{} values, expected 3 x {h} x {w}", v.len())));
        }
        (v, h, w)
    } else {
        let image = modeldive_engine::image::open(std::path::Path::new(rest.first().ok_or_else(usage)?))?;
        let px = vit.prepare(&image);
        if let Some(out) = rest.get(1) {
            let bytes: Vec<u8> = px.values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out, bytes)?;
        }
        (px.values, px.height, px.width)
    };
    modeldive_studio::catalog::runners::classify_json(&vit, &values, height, width).map_err(modeldive_core::Error::new)
}
