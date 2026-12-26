//! `modeldive quantize|mlx|hfquant|imatrix|kld|merge|lora|cast|meta|spectra|estimate`: the weights tools
//! (the Convert tab) from the command line. Every command maps onto
//! `modeldive_engine::weights::ops::run` with JSON arguments; `key=value` words become fields.

use modeldive_core::{Error, Json, Result};
use modeldive_engine::weights::ops;

pub const USAGE: &str = "\
Weights tools (Convert):
  modeldive quantize IN OUT.gguf PRESET [imatrix=F] [recipe=F.json] [override=PAT:TYPE,..]
                     [output_type=T] [embedding_type=T] [pure] [chunk_bytes=64M] [plan]
                                  Quantise safetensors (Llama/Mistral/Qwen2/Qwen3) or a GGUF to GGUF
                                  (Q8_0 Q6_K Q5_K_M/S Q4_K_M/S Q3_K_L/M/S Q2_K IQ4_NL IQ4_XS F16 BF16 …)
  modeldive mlx IN OUT_DIR [bits=4] [group_size=64] [mode=affine|mxfp4|mxfp8|nvfp4]
                 [mixed=mixed_2_6|mixed_3_4|mixed_3_6|mixed_4_6] [override=GLOB:BITS[/GROUP][/MODE]|GLOB:float,..]
                 [dtype=bf16|f16|f32] [shard_size=5G] [plan]
                                  Write an mlx-lm folder (safetensors, GGUF or any model we read)
  modeldive hfquant IN OUT_DIR METHOD [bits=4] [group_size=128|-1] [sym=true] [desc_act=true]
                 [damp_percent=0.01] [fp8_scheme=tensor|channel|block] [fp8_format=e4m3|e5m2]
                 [layout=compressed-tensors|hf] [bnb_blocksize=64] [text_file=F] [chunk_size=512]
                 [chunks=4] [skip=GLOB,..] [rotate=true seed=N] [smoothing_strength=0.5]
                 [sequential=true] [true_sequential=true] [double_quant=true] [images=DIR] [audio=DIR] [plan]
                 exl2: [bits=4.0 (target bits per weight)] [measurement=measurement.json]
                 quip#: [tune_iters=10] [sigma_reg=0.01]
                                  METHOD: gptq awq rtn fp8 nf4 fp4 int8 hqq smoothquant w4a16 exl2 quip# — a Hugging Face quantised
                                  folder (GPTQModel/AutoGPTQ, AutoAWQ, compressed-tensors / transformers
                                  fp8, bitsandbytes) for any family we read; gptq/awq calibrate on text
  modeldive audio-fidelity BASE QUANT CLIPS..
                                  KL / frame agreement / WER of two CTC speech models
  modeldive vision-fidelity BASE QUANT IMAGES.. [limit=N]
                                  KL / top-1 agreement of two image classifiers
  modeldive imatrix MODEL OUT(.dat|.gguf) [text_file=F] [chunk_size=512] [chunks=N]
  modeldive kld BASE QUANT [text_file=F] [ctx=512] [chunks=N] [tensors] [imatrix=F]
  modeldive merge OUT METHOD MODEL[:WEIGHT] MODEL[:WEIGHT].. [base=B] [t=0.5] [density=0.5] [seed=0]
                                  METHOD: linear slerp task_arithmetic ties dare_ties dare_linear
  modeldive lora merge BASE ADAPTER OUT | lora extract BASE TUNED OUT [rank=16] [targets=q_proj,..]
                 | lora resize ADAPTER OUT rank=R
  modeldive cast IN OUT [dtype=bf16|f16|f32] [shard_size=2G] [rename=a:b,..] [strip=glob,..]
  modeldive meta IN [OUT] [set=key=value,..] [remove=key,..] [rename=a:b,..] [strip=glob,..] [shard_size=N]
  modeldive spectra MODEL [filter=glob]
  modeldive estimate OP key=value..";

fn kv(words: &[String], into: &mut Json) {
    for w in words {
        match w.split_once('=') {
            Some((k, v)) => {
                // Lists stay strings; the engine splits them on commas.
                let key = if k == "override" { "overrides" } else { k };
                into.insert(key, v);
            }
            None => into.insert(w.as_str(), true),
        }
    }
}

fn progress(f: f64, m: &str) {
    if std::env::var_os("MODELDIVE_QUIET").is_none() {
        eprint!("\r{:5.1}%  {:<60}", f * 100.0, m.chars().take(60).collect::<String>());
    }
}

fn need<'a>(args: &'a [String], i: usize, what: &str) -> Result<&'a str> {
    args.get(i).map(String::as_str).ok_or_else(|| Error::new(format!("missing {what}\n\n{USAGE}")))
}

/// The operation, and a line in the journal when it wrote a model.
fn run_op(op: &str, a: &Json, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let r = ops::run(op, a, progress)?;
    modeldive_studio::journal::wrote(op, a);
    Ok(r)
}

pub fn run(cmd: &str, args: &[String]) -> Result<Json> {
    let mut a = Json::object();
    let r = match cmd {
        "quantize" => {
            a.insert("input", need(args, 1, "IN")?);
            a.insert("output", need(args, 2, "OUT")?);
            a.insert("preset", need(args, 3, "PRESET")?);
            kv(&args[4..], &mut a);
            let op = if a.get("plan").is_some() { "plan" } else { "quantize" };
            run_op(op, &a, &progress)
        }
        "mlx" => {
            a.insert("input", need(args, 1, "IN")?);
            a.insert("output", need(args, 2, "OUT_DIR")?);
            kv(&args[3..], &mut a);
            let op = if a.get("plan").is_some() { "mlx_plan" } else { "mlx" };
            run_op(op, &a, &progress)
        }
        "hfquant" => {
            a.insert("input", need(args, 1, "IN")?);
            a.insert("output", need(args, 2, "OUT_DIR")?);
            a.insert("method", need(args, 3, "METHOD")?);
            kv(&args[4..], &mut a);
            let op = if a.get("plan").is_some() { "hfquant_plan" } else { "hfquant" };
            run_op(op, &a, &progress)
        }
        "audio-fidelity" => {
            a.insert("base", need(args, 1, "BASE")?);
            a.insert("quant", need(args, 2, "QUANT")?);
            let (clips, rest): (Vec<String>, Vec<String>) = args[3..].iter().cloned().partition(|w| !w.contains('='));
            a.insert("clips", Json::Array(clips.into_iter().map(Json::Str).collect()));
            kv(&rest, &mut a);
            run_op("audio_fidelity", &a, &progress)
        }
        "vision-fidelity" => {
            a.insert("base", need(args, 1, "BASE")?);
            a.insert("quant", need(args, 2, "QUANT")?);
            let (imgs, rest): (Vec<String>, Vec<String>) = args[3..].iter().cloned().partition(|w| !w.contains('='));
            a.insert("images", Json::Array(imgs.into_iter().map(Json::Str).collect()));
            kv(&rest, &mut a);
            run_op("vision_fidelity", &a, &progress)
        }
        "imatrix" => {
            a.insert("model", need(args, 1, "MODEL")?);
            a.insert("output", need(args, 2, "OUT")?);
            kv(&args[3..], &mut a);
            run_op("imatrix", &a, &progress)
        }
        "kld" => {
            a.insert("base", need(args, 1, "BASE")?);
            a.insert("quant", need(args, 2, "QUANT")?);
            kv(&args[3..], &mut a);
            run_op("kld", &a, &progress)
        }
        "merge" => {
            a.insert("output", need(args, 1, "OUT")?);
            a.insert("method", need(args, 2, "METHOD")?);
            let mut models = Vec::new();
            let mut rest = Vec::new();
            for w in &args[3..] {
                if w.contains('=') {
                    rest.push(w.clone());
                } else {
                    let (p, wt) = match w.rsplit_once(':') {
                        Some((p, x)) if x.parse::<f64>().is_ok() => (p.to_string(), x.parse::<f64>().unwrap()),
                        _ => (w.clone(), 1.0),
                    };
                    let mut m = Json::object();
                    m.insert("path", p);
                    m.insert("weight", wt);
                    models.push(m);
                }
            }
            a.insert("models", Json::Array(models));
            kv(&rest, &mut a);
            run_op("merge", &a, &progress)
        }
        "lora" => match need(args, 1, "merge|extract|resize")? {
            "merge" => {
                a.insert("base", need(args, 2, "BASE")?);
                a.insert("adapter", need(args, 3, "ADAPTER")?);
                a.insert("output", need(args, 4, "OUT")?);
                run_op("lora_merge", &a, &progress)
            }
            "extract" => {
                a.insert("base", need(args, 2, "BASE")?);
                a.insert("tuned", need(args, 3, "TUNED")?);
                a.insert("output", need(args, 4, "OUT")?);
                kv(&args[5..], &mut a);
                run_op("lora_extract", &a, &progress)
            }
            "resize" => {
                a.insert("adapter", need(args, 2, "ADAPTER")?);
                a.insert("output", need(args, 3, "OUT")?);
                kv(&args[4..], &mut a);
                run_op("lora_resize", &a, &progress)
            }
            other => Err(Error::new(format!("unknown lora command {other}\n\n{USAGE}"))),
        },
        "cast" => {
            a.insert("input", need(args, 1, "IN")?);
            a.insert("output", need(args, 2, "OUT")?);
            kv(&args[3..], &mut a);
            run_op("cast", &a, &progress)
        }
        "meta" => {
            a.insert("input", need(args, 1, "IN")?);
            match args.get(2) {
                Some(o) if !o.contains('=') => {
                    a.insert("output", o.as_str());
                    kv(&args[3..], &mut a);
                    run_op("meta_edit", &a, &progress)
                }
                Some(o) => Err(Error::new(format!("meta edit requires an OUT path before options (got {o})\n\n{USAGE}"))),
                None => run_op("meta_read", &a, &progress),
            }
        }
        "spectra" => {
            a.insert("model", need(args, 1, "MODEL")?);
            kv(&args[2..], &mut a);
            run_op("spectra", &a, &progress)
        }
        "estimate" => {
            let op = need(args, 1, "OP")?;
            kv(&args[2..], &mut a);
            ops::estimate(op, &a)
        }
        other => Err(Error::new(format!("unknown command {other}"))),
    };
    if std::env::var_os("MODELDIVE_QUIET").is_none() {
        eprintln!();
    }
    r
}
