//! The model runners' core calls as capabilities: generate, next token, logit lens and
//! attention for language models; the tokenizer; encode (encoders), classify (image
//! classifiers), text to text (encoder–decoders), look (vision–language), predict (networks).
//! Each waits for its runner to load, then runs on the model queue as a job. The functions that
//! turn a run into JSON are shared with the command line (`modeldive encode`, `classify`, `t2t`,
//! `predict`), so both print the same thing.

use std::sync::Arc;
use std::time::Instant;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{self, Flow, Sampling, Session};
use modeldive_engine::template::Message;

use super::owner::Outcome;
use super::pending::{JobWait, Pending, WaitThen};
use super::spec::{array_of, object, t, ActionSpec};
use super::{CallError, Capability, Value, VERSION};
use crate::{Engine, Opened, Runner, Studio};

const TG: &[&str] = &["text-generation"];
/// Kinds with a tokenizer (`catalog::tokenize`).
const TOKS: &[&str] = &["text-generation", "text-encoder", "text-to-text", "speech-to-text", "vision", "not-runnable"];

fn specs() -> Vec<ActionSpec> {
    vec![
        ActionSpec::new("runner.generate", "Generate text", "Run the open language model on a prompt and return what it writes (greedy unless a temperature is given), with how sure it was of each token. Tokens stream as events.")
            .str("prompt", "The prompt.").req().int("max_tokens", "Most tokens to write (default 60).").range(1.0, 4096.0).bool("chat", "Wrap the prompt in the model's chat template (default true).").num("temperature", "Sampling temperature (0 = greedy, the default).").range(0.0, 5.0).int("seed", "Random seed for sampling.").range(0.0, 9.0e15)
            .long().kinds(TG).returns("text", t("string", "What the model wrote.")).returns("tokens", array_of(object(&[("text", t("string", "")), ("p", t("number", "probability"))]), "Each token with its probability.")),
        ActionSpec::new("runner.next_token", "Next-token guesses", "The open language model's most likely next tokens after a text, with probabilities.").str("text", "The text so far.").req().int("top", "How many (default 10).").range(1.0, 100.0).long().read_only().kinds(TG)
            .returns("top", array_of(object(&[("token", t("string", "")), ("id", t("integer", "")), ("p", t("number", ""))]), "Most likely next tokens.")),
        ActionSpec::new("runner.logit_lens", "Logit lens", "What each layer would predict as the next token after a text (the logit lens), to see where the answer forms.").str("text", "The text so far.").req().int("top", "Guesses per layer (default 3).").range(1.0, 20.0).long().read_only().kinds(TG)
            .returns("layers", array_of(object(&[("layer", t("string", "")), ("top", t("array", ""))]), "Guesses by layer.")),
        ActionSpec::new("runner.attention", "Attention summary", "For the last token of a text, which earlier tokens each layer attends to most (averaged over heads).").str("text", "The text.").req().str("layers", "'all', a list such as '0,5,10', or empty for every few layers.").long().read_only().kinds(TG)
            .returns("layers", t("array", "Per layer: the most attended tokens with weights.")),
        ActionSpec::new("tokenizer.encode", "Tokenize", "Split a text into the open model's tokens: language models, encoders, encoder–decoders, CLIP/SigLIP text towers, vision–language models and Whisper.").str("text", "The text.").req().bool("special", "Include the start/end tokens the model adds (default false).").long().read_only().kinds(TOKS)
            .returns("ids", t("array", "Token ids.")).returns("pieces", t("array", "Each token's text.")),
        ActionSpec::new("tokenizer.decode", "Detokenize", "Turn token ids back into text with the open model's tokenizer (any kind that has one).").any("ids", "Token ids (a list of integers).").long().read_only().kinds(TOKS).returns("text", t("string", "The text.")),
        ActionSpec::new("runner.encode", "Encode text", "Run the open encoder model (BERT family) on a text, or a pair: embeddings, fill-mask guesses, class probabilities, tagged spans or an answer span, by the model's task.").str("text", "The text.").req().str("pair", "A second text (pair tasks).").long().read_only().kinds(&["text-encoder"])
            .returns("task", t("string", "What the model does.")).returns("output", t("array", "The head's output values.")),
        ActionSpec::new("runner.classify", "Classify a picture", "Classify a picture with the open image classifier (ViT, DeiT, DINOv2, BEiT): the top labels with probabilities.").path("file", "The picture.").req().long().read_only().kinds(&["vision"])
            .returns("top", array_of(object(&[("index", t("integer", "")), ("label", t("string", "")), ("p", t("number", ""))]), "Top labels.")),
        ActionSpec::new("runner.text_to_text", "Text to text", "Run the open encoder–decoder model (Marian, T5, BART, mBART, Pegasus, NLLB…) on a text: translate, summarise or answer. Options are transformers' generate arguments (num_beams, max_new_tokens, src_lang, tgt_lang, …).").str("text", "The input text.").req().any("options", "Generate options as a JSON object.").long().read_only().kinds(&["text-to-text"])
            .returns("text", t("string", "The output text.")),
        ActionSpec::new("runner.look", "Ask about a picture", "Ask the open vision–language model (SmolVLM, LLaVA, Qwen2-VL, PaliGemma) a question about a picture; greedy unless a temperature is given. Tokens stream as events.").path("file", "The picture.").req().str("question", "The question.").req().int("max_tokens", "Most tokens to write (default 64).").range(1.0, 1024.0).num("temperature", "Sampling temperature (0 = greedy, the default).").range(0.0, 5.0).int("top_k", "Keep the k most likely tokens (0 = off).").range(0.0, 1000.0).num("top_p", "Nucleus probability (default 1).").range(0.01, 1.0).int("seed", "Random seed for sampling.").range(0.0, 9.0e15).long().read_only().kinds(&["vision"])
            .returns("answer", t("string", "The answer.")),
        ActionSpec::new("runner.predict", "Predict on rows", "Run the open network (tabular models: scikit-learn, XGBoost, LightGBM, CatBoost, ONNX-ML, small MLPs) on rows of numbers. Each row is one example.").any("rows", "Rows: a list of lists of numbers.").path("file", "Or a CSV file of rows (a header line is skipped).").long().read_only().kinds(&["network"])
            .returns("outputs", t("array", "Each output: name, shape, values (and strings for labels).")),
    ]
}

pub fn capabilities() -> Vec<Capability> {
    specs()
        .into_iter()
        .chain(crate::xr::query::specs().into_iter().map(|a| if a.name == "spaces.tokenize" { a } else { a.kinds(TG) }))
        .map(|a| Capability { name: a.name.to_string(), version: VERSION, title: a.label.to_string(), description: a.description.to_string(), output: object(&a.result), params: a.params, long: a.long, read_only: a.read_only, open_world: false, writes: false, needs_model: true, model_optional: false, kinds: a.kinds.to_vec(), view: None })
        .collect()
}

/// Wait for a runner, then run `job` with it.
fn with_runner<T: Send + Sync + 'static>(what: &'static str, get: fn(&mut Opened) -> Runner<T>, job: impl FnOnce(Arc<T>) -> JobWait + 'static) -> Result<Outcome, CallError> {
    let mut job = Some(job);
    let ready = move |s: &mut Studio| -> Option<Result<Box<dyn Pending>, CallError>> {
        let m = match s.ctx.model.as_mut() {
            Some(m) => m,
            None => return Some(Err(CallError::new("no_model", "the model was closed"))),
        };
        match get(m) {
            Runner::Loading(..) => None,
            Runner::Failed(e) => Some(Err(CallError::new("unavailable", e))),
            Runner::Ready(r) => job.take().map(|j| Ok(Box::new(j(r)) as Box<dyn Pending>)),
        }
    };
    Ok(Outcome::Pending(Box::new(WaitThen { ready, started: Instant::now(), what })))
}

pub fn engine_runner(m: &mut Opened) -> Runner<Engine> {
    engine(m)
}

fn engine(m: &mut Opened) -> Runner<Engine> {
    match m.engine() {
        Some(e) => Runner::Ready(e),
        None => match m.engine_state() {
            crate::EngineState::Failed(e) => Runner::Failed(e),
            _ => match m.remote_gate() {
                Some(g) => Runner::Failed(g),
                None => Runner::Loading(0.0, String::new()),
            },
        },
    }
}

fn s(args: &Json, k: &str) -> String {
    args.get(k).and_then(Json::as_str).unwrap_or("").to_string()
}
fn n(args: &Json, k: &str, d: usize) -> usize {
    args.get(k).and_then(Json::as_f64).map(|v| v.max(0.0) as usize).unwrap_or(d)
}

pub fn call(_studio: &mut Studio, name: &str, args: &Json) -> Option<Result<Outcome, CallError>> {
    let args = args.clone();
    Some(match name {
        "runner.generate" => with_runner("the engine", engine, move |e| JobWait::model("API: generate", move |p, sink| generate(&e, &args, p, sink))),
        "runner.next_token" => with_runner("the engine", engine, move |e| {
            JobWait::model("API: next token", move |_, _| {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&s(&args, "text")));
                let mut session = Session::new(&e.model);
                let logits = session.feed(&ids).map_err(|x| x.to_string())?;
                let probs = softmax(&logits[logits.len().saturating_sub(e.model.vocab)..]);
                let top = inspect::top_k(&probs, n(&args, "top", 10).clamp(1, 100));
                Ok(Value::json(obj! { "top" => Json::Array(top.iter().map(|(t, p)| obj! { "token" => e.tokenizer.decode(&[*t], false), "id" => *t, "p" => *p as f64 }).collect()) }))
            })
        }),
        "runner.logit_lens" => with_runner("the engine", engine, move |e| JobWait::model("API: logit lens", move |_, _| logit_lens(&e, &s(&args, "text"), n(&args, "top", 3).clamp(1, 20)))),
        "runner.attention" => with_runner("the engine", engine, move |e| JobWait::model("API: attention", move |_, _| attention(&e, &s(&args, "text"), &s(&args, "layers")))),
        // Round eight (headset spaces): tokenization and embedding questions, on a worker.
        // Any model with a tokenizer answers the tokenization question (round nine): a language
        // model with its merges and lattice, the others with their own pieces.
        "spaces.tokenize" if _studio.ctx.model.as_ref().is_some_and(|m| matches!(m.kind, crate::ModelKind::Encoder | crate::ModelKind::Translation | crate::ModelKind::SpeechToText | crate::ModelKind::VisionEncoder)) => {
            with_runner("the tokenizer", super::tokenize::runner, move |t| JobWait::plain("API: spaces", move |_, _| Ok(Value::json(crate::xr::query::tokenize_any(&t, &s(&args, "text"))))))
        }
        n if n.starts_with("spaces.") => {
            let name = n.to_string();
            // Not a model job: these read the tokenizer and the embedding table only, so they answer
            // while the model is writing.
            with_runner("the engine", engine, move |e| JobWait::plain("API: spaces", move |_, _| crate::xr::query::run(&e, &name, &args).map(Value::json)))
        }
        "tokenizer.encode" => with_runner("the tokenizer", super::tokenize::runner, move |t| {
            JobWait::plain("API: tokenize", move |_, _| Ok(Value::json(t.encode_json(&s(&args, "text"), args.get("special").and_then(Json::as_bool) == Some(true)))))
        }),
        "tokenizer.decode" => with_runner("the tokenizer", super::tokenize::runner, move |t| {
            JobWait::plain("API: detokenize", move |_, _| {
                let ids: Vec<u32> = args.get("ids").and_then(Json::as_array).ok_or("\"ids\" must be a list of integers")?.iter().filter_map(Json::as_i64).filter(|v| *v >= 0 && *v < u32::MAX as i64).map(|v| v as u32).collect();
                Ok(Value::json(obj! { "text" => t.decode(&ids) }))
            })
        }),
        "runner.encode" => with_runner("the encoder", Opened::encoder, move |enc| JobWait::model("API: encode", move |_, _| encode_json(&enc, &s(&args, "text"), args.get("pair").and_then(Json::as_str)).map(Value::json))),
        "runner.classify" => with_runner("the image classifier", Opened::vit, move |vit| {
            JobWait::model("API: classify", move |_, _| {
                let image = modeldive_engine::image::open(std::path::Path::new(&s(&args, "file"))).map_err(|e| e.to_string())?;
                let px = vit.prepare(&image);
                classify_json(&vit, &px.values, px.height, px.width).map(Value::json)
            })
        }),
        "runner.text_to_text" => with_runner("the encoder–decoder", Opened::translator, move |m| JobWait::model("API: text to text", move |_, _| t2t_json(&m, &s(&args, "text"), &args.get("options").cloned().unwrap_or(Json::Null)).map(Value::json))),
        "runner.look" => with_runner("the vision–language model", Opened::vlm, move |vlm| {
            JobWait::model("API: look", move |p, sink| {
                let image = modeldive_engine::image::open(std::path::Path::new(&s(&args, "file"))).map_err(|e| e.to_string())?;
                let text = vlm.chat_text(&[("user".into(), 1, s(&args, "question"))]).map_err(|e| e.to_string())?;
                let prompt = vlm.prepare(&text, &[image]).map_err(|e| e.to_string())?;
                let f = |k: &str| args.get(k).and_then(Json::as_f64);
                let sampling = Sampling { temperature: f("temperature").unwrap_or(0.0) as f32, top_k: f("top_k").unwrap_or(0.0) as usize, top_p: f("top_p").unwrap_or(1.0) as f32, min_p: 0.0, seed: f("seed").unwrap_or(1.0) as u64, ..Sampling::default() };
                let answer = vlm
                    .generate_with(&prompt, n(&args, "max_tokens", 64).clamp(1, 1024), &sampling, |piece| {
                        if let Ok(mut s) = sink.lock() {
                            s.push(obj! { "type" => "token", "text" => piece });
                        }
                        !p.cancelled()
                    })
                    .map_err(|e| e.to_string())?;
                Ok(Value::json(obj! { "answer" => answer.text.clone(), "ids" => answer.ids.clone(), "tokens_per_second" => answer.tokens_per_second }))
            })
        }),
        "runner.predict" => with_runner("the network", Opened::network, move |net| {
            JobWait::model("API: predict", move |_, _| {
                let rows: Vec<Vec<f32>> = match (args.get("rows"), args.get("file").and_then(Json::as_str)) {
                    (Some(Json::Array(r)), _) => r.iter().map(|row| row.as_array().map(|v| v.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect()).ok_or("each row must be a list of numbers")).collect::<Result<_, _>>()?,
                    (_, Some(f)) => return predict_table(&net, &std::fs::read_to_string(f).map_err(|e| e.to_string())?).map(Value::json),
                    _ => return Err("give \"rows\" or \"file\"".into()),
                };
                predict_json(&net, rows).map(Value::json)
            })
        }),
        _ => return None,
    })
}

fn generate(e: &Engine, args: &Json, p: &crate::jobs::Progress, sink: &super::pending::Sink) -> Result<Value, String> {
    let max = n(args, "max_tokens", 60).clamp(1, 4096);
    let chat = args.get("chat").and_then(Json::as_bool).unwrap_or(true);
    let prompt = s(args, "prompt");
    let ids = if chat && e.template.is_some() { crate::views::run::prompt(e, &[Message { role: "user".into(), content: prompt }], false) } else { e.tokenizer.with_start(e.tokenizer.encode(&prompt)) };
    let stop = crate::views::run::stop_tokens(e);
    let temperature = args.get("temperature").and_then(Json::as_f64).unwrap_or(0.0) as f32;
    let sampling = if temperature <= 0.0 { Sampling::greedy() } else { Sampling { temperature, seed: args.get("seed").and_then(Json::as_f64).unwrap_or(0.0) as u64, ..Sampling::default() } };
    let mut session = Session::new(&e.model);
    let mut written: Vec<u32> = Vec::new();
    let mut shown = 0usize;
    let steps = session
        .generate(&ids, &sampling, max, &stop, |st| {
            if stop.contains(&st.token) {
                return Flow::Stop;
            }
            written.push(st.token);
            let text = e.tokenizer.decode(&written, true);
            if !text.ends_with('\u{fffd}') && text.len() > shown {
                if let Ok(mut s) = sink.lock() {
                    s.push(obj! { "type" => "token", "text" => text[shown..].to_string(), "p" => st.probability as f64 });
                }
                shown = text.len();
            }
            p.set(written.len() as f32 / max as f32, format!("{} of {max} tokens", written.len()));
            if p.cancelled() {
                Flow::Stop
            } else {
                Flow::Continue
            }
        })
        .map_err(|x| x.to_string())?;
    if p.cancelled() {
        return Err("cancelled".into());
    }
    let kept: Vec<&inspect::Step> = steps.iter().filter(|st| !stop.contains(&st.token)).collect();
    let ids_out: Vec<u32> = kept.iter().map(|st| st.token).collect();
    let mean = kept.iter().map(|st| st.probability).sum::<f32>() / kept.len().max(1) as f32;
    let tokens: Vec<Json> = kept.iter().map(|st| obj! { "text" => e.tokenizer.decode(&[st.token], false), "id" => st.token, "p" => st.probability as f64 }).collect();
    Ok(Value::json(obj! { "text" => e.tokenizer.decode(&ids_out, true), "prompt_tokens" => ids.len(), "tokens" => Json::Array(tokens), "mean_probability" => mean as f64, "greedy" => temperature <= 0.0 }))
}

fn logit_lens(e: &Engine, text: &str, top: usize) -> Result<Value, String> {
    let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
    let p = inspect::probe(&e.model, &ids, &Default::default(), inspect::record_all()).map_err(|x| x.to_string())?;
    let lens = inspect::logit_lens(&e.model, &p, top);
    let last = ids.len().saturating_sub(1);
    let layers: Vec<Json> = lens
        .iter()
        .enumerate()
        .filter_map(|(layer, per_pos)| {
            let guesses: Vec<Json> = per_pos.get(last)?.iter().map(|(t, pr)| obj! { "token" => e.tokenizer.decode(&[*t], false), "p" => *pr as f64 }).collect();
            Some(obj! { "layer" => if layer == 0 { "embedding".to_string() } else { format!("after layer {}", layer - 1) }, "top" => Json::Array(guesses) })
        })
        .collect();
    Ok(Value::json(obj! { "tokens" => ids.len(), "layers" => Json::Array(layers) }))
}

fn attention(e: &Engine, text: &str, spec: &str) -> Result<Value, String> {
    let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
    let p = inspect::probe(&e.model, &ids, &Default::default(), inspect::record_all()).map_err(|x| x.to_string())?;
    let layers = e.model.layers();
    let chosen: Vec<usize> = if spec == "all" { (0..layers).collect() } else if spec.trim().is_empty() { (0..layers).step_by((layers / 8).max(1)).collect() } else { spec.split(',').filter_map(|v| v.trim().parse().ok()).filter(|&l| l < layers).collect() };
    let q = ids.len().saturating_sub(1);
    let mut out = Vec::new();
    for l in chosen {
        let mut avg = vec![0f32; ids.len()];
        let mut heads = 0;
        for h in 0..e.model.heads() {
            if let Some(row) = p.attention_row(l, h, q) {
                for (a, v) in avg.iter_mut().zip(row) {
                    *a += v;
                }
                heads += 1;
            }
        }
        if heads == 0 {
            out.push(obj! { "layer" => l, "top" => Json::Array(Vec::new()) });
            continue;
        }
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by(|a, b| avg[*b].total_cmp(&avg[*a]));
        let top: Vec<Json> = order.iter().take(4).map(|&k| obj! { "token" => e.tokenizer.decode(&[ids[k]], false), "position" => k, "weight" => (avg[k] / heads as f32) as f64 }).collect();
        out.push(obj! { "layer" => l, "top" => Json::Array(top) });
    }
    Ok(Value::json(obj! { "tokens" => ids.len(), "layers" => Json::Array(out) }))
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum::<f32>().max(1e-30);
    e.iter().map(|x| x / s).collect()
}

fn floats(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|&x| Json::from(x as f64)).collect())
}

/// An encoder run as JSON (also `modeldive encode`).
pub fn encode_json(enc: &modeldive_engine::encoder::Encoder, text: &str, pair: Option<&str>) -> Result<Json, String> {
    use modeldive_engine::encoder::Task;
    let started = Instant::now();
    let pass = enc.forward(text, pair, true).map_err(|e| e.to_string())?;
    let out = enc.head_output(&pass).map_err(|e| e.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let mut o = obj! { "task" => enc.task.name(), "model_type" => enc.model_type.clone(), "ids" => Json::Array(pass.encoding.ids.iter().map(|&i| Json::from(i as i64)).collect()), "pieces" => Json::Array(pass.encoding.pieces.iter().map(|p| Json::from(p.as_str())).collect()), "output" => floats(&out), "seconds" => seconds };
    match enc.task {
        Task::FillMask => {
            let guesses = enc.fill_mask(&pass, 5).into_iter().map(|(t, g)| obj! { "position" => t, "top" => Json::Array(g.into_iter().map(|g| obj! { "token" => g.text, "p" => g.p as f64 }).collect()) }).collect();
            o.insert("masks", Json::Array(guesses));
        }
        Task::Classify => {
            let p = modeldive_engine::encoder::softmax(&out);
            o.insert("labels", Json::Array(p.iter().enumerate().map(|(i, &v)| obj! { "label" => enc.label(i), "p" => v as f64 }).collect()));
        }
        Task::Tag => {
            o.insert("spans", Json::Array(enc.spans(&pass, &out).into_iter().map(|s| obj! { "label" => s.label, "text" => s.text, "score" => s.score as f64 }).collect()));
        }
        Task::Answer => {
            if let Some((_, _, score, answer)) = enc.answer(&pass, &out) {
                o.insert("answer", obj! { "text" => answer, "score" => score as f64 });
            }
        }
        Task::Embed => {}
    }
    Ok(o)
}

/// An image classifier run on prepared pixels as JSON (also `modeldive classify`).
pub fn classify_json(vit: &modeldive_engine::vit::Vit, values: &[f32], height: usize, width: usize) -> Result<Json, String> {
    let started = Instant::now();
    let out = vit.forward(values, height, width, modeldive_engine::vit::Focus::Class, |_| {}).map_err(|e| e.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let top = out.top(&vit.labels, 5).into_iter().map(|(i, l, p)| obj! { "index" => i, "label" => l, "p" => p as f64 }).collect();
    Ok(obj! {
        "model" => vit.describe(), "height" => height, "width" => width, "grid" => vec![out.grid_h, out.grid_w], "tokens" => out.tokens,
        "logits" => floats(&out.logits), "pooled" => floats(&out.pooled), "embeds" => floats(&out.embeds), "top" => Json::Array(top),
        "hidden" => floats(&out.hidden), "seconds" => seconds,
    })
}

/// An encoder–decoder run as JSON (also `modeldive t2t`): generate options as transformers'.
pub fn t2t_json(m: &modeldive_engine::seq2seq::Seq2Seq, text: &str, o: &Json) -> Result<Json, String> {
    let g = modeldive_engine::s2s_gen::with_options(m.config_for(m.gen.clone(), o.get("tgt_lang").and_then(Json::as_str)), o);
    if let Some(dec) = o.get("decoder_ids").and_then(Json::as_array) {
        // Teacher forcing: the top 5 next tokens after a given decoder input.
        let dec: Vec<u32> = dec.iter().filter_map(Json::as_i64).map(|i| i as u32).collect();
        let src = m.tokenize_lang(text, o.get("src_lang").and_then(Json::as_str)).1;
        let l = m.forced_logits(&src, &dec).map_err(|e| e.to_string())?;
        let last = &l[l.len().saturating_sub(m.vocab)..];
        let top = inspect::top_k(last, 5);
        return Ok(obj! { "top" => Json::Array(top.iter().map(|&(i, v)| Json::Array(vec![Json::from(i as i64), Json::from(v as f64)])).collect()) });
    }
    let started = Instant::now();
    let (enc, out) = m.generate_live(text, o.get("src_lang").and_then(Json::as_str), &g, |_| Flow::Continue).map_err(|e| e.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let ids = |v: &[u32]| Json::Array(v.iter().map(|&i| Json::from(i as i64)).collect());
    Ok(obj! {
        "model_type" => m.model_type.clone(),
        "src_ids" => ids(&enc.ids),
        "ids" => ids(&out.ids),
        "text" => m.detokenize(&out.ids),
        "score" => out.score as f64,
        "beams" => Json::Array(out.beams.iter().map(|b| obj! { "text" => m.detokenize(&b.ids), "score" => b.score as f64 }).collect()),
        "encoder_seconds" => enc.seconds,
        "seconds" => seconds,
        "tokens_per_second" => out.ids.len() as f64 / (seconds - enc.seconds).max(1e-9)
    })
}

/// CSV rows of numbers (a header line is skipped; `nan` is a missing value).
pub fn csv_rows(text: &str) -> Vec<Vec<f32>> {
    text.lines()
        .map(|l| l.split(',').map(|v| v.trim()).filter(|v| !v.is_empty()).map(|v| if v.eq_ignore_ascii_case("nan") { Some(f32::NAN) } else { v.parse::<f32>().ok() }).collect::<Option<Vec<f32>>>())
        .filter_map(|r| r.filter(|r| !r.is_empty()))
        .collect()
}

/// Rows of a table for a network, with what was left out.
#[derive(Debug, Default)]
pub struct TableRows {
    pub rows: Vec<Vec<f32>>,
    /// Row number (from 1, without the header) and why it was left out.
    pub skipped: Vec<(usize, String)>,
}

/// CSV text for `net`. With a header that names the network's columns, those are taken by name in
/// any order and others (the answer, an id) are ignored; without one the numbers are in order.
/// A network trained here never saw a missing value, so such rows are left out, not guessed.
pub fn table_rows(net: &modeldive_engine::graph::Network, text: &str) -> Result<TableRows, String> {
    use modeldive_core::datasets::csv;
    let names = &net.feature_names;
    let sep = csv::sniff(text.as_bytes());
    let head = csv::CsvReader::new(text.as_bytes(), sep).record().unwrap_or_default();
    let head: Vec<&str> = head.iter().map(|h| h.trim().trim_start_matches('\u{feff}')).collect();
    let known = names.iter().filter(|n| head.contains(&n.as_str())).count();
    if names.is_empty() || known == 0 {
        return Ok(TableRows { rows: csv_rows(text), skipped: Vec::new() });
    }
    if let Some(n) = names.iter().find(|n| !head.contains(&n.as_str())) {
        return Err(format!("the table has no column \"{n}\", which this network needs; its columns are: {}", head.join(", ")));
    }
    let at: Vec<usize> = names.iter().filter_map(|n| head.iter().position(|h| h == n)).collect();
    let strict = net.origin == modeldive_engine::graph::trained::ORIGIN;
    let mut r = csv::CsvReader::new(text.as_bytes(), sep);
    r.record();
    let mut out = TableRows::default();
    let mut line = 0;
    while let Some(cells) = r.record() {
        line += 1;
        if cells.iter().all(|c| c.trim().is_empty()) {
            continue;
        }
        let mut row = Vec::with_capacity(at.len());
        let mut bad = None;
        for (&k, n) in at.iter().zip(names) {
            let cell = cells.get(k).map_or("", |c| c.trim());
            let v = cell.parse::<f32>().ok().filter(|v| v.is_finite());
            if v.is_none() && bad.is_none() {
                bad = Some(if cell.is_empty() { format!("no value in {n}") } else { format!("{n} is \"{cell}\", not a number") });
            }
            row.push(v.unwrap_or(f32::NAN));
        }
        match bad.filter(|_| strict) {
            Some(why) => out.skipped.push((line, why)),
            None => out.rows.push(row),
        }
    }
    Ok(out)
}

/// `predict_json` over CSV text, with the rows that were left out.
pub fn predict_table(net: &modeldive_engine::graph::Network, text: &str) -> Result<Json, String> {
    let t = table_rows(net, text)?;
    if t.rows.is_empty() && !t.skipped.is_empty() {
        return Err(format!("no row can be used: row {} has {}", t.skipped[0].0, t.skipped[0].1));
    }
    let mut j = predict_json(net, t.rows)?;
    if !t.skipped.is_empty() {
        j.insert("left_out", Json::Array(t.skipped.iter().map(|(r, why)| obj! { "row" => *r, "why" => why.as_str() }).collect()));
    }
    Ok(j)
}

/// Each row's answer in words: the class and its share, or the number.
fn answers(net: &modeldive_engine::graph::Network, count: usize, out: &std::collections::HashMap<String, std::sync::Arc<modeldive_engine::graph::Tensor>>) -> Option<Json> {
    if net.origin != modeldive_engine::graph::trained::ORIGIN {
        return None;
    }
    let first = out.get(&net.outputs.first()?.name)?;
    let one = |i: usize| -> Option<Json> {
        let v = *first.data.get(i)?;
        let Some(shares) = net.outputs.get(1).and_then(|o| out.get(&o.name)) else { return Some(obj! { "value" => v as f64 }) };
        let k = v.max(0.0) as usize;
        let w = shares.data.len() / count.max(1);
        Some(obj! { "class" => net.labels.get(k).cloned().unwrap_or_else(|| k.to_string()), "share" => *shares.data.get(i * w + k)? as f64 })
    };
    (first.data.len() == count).then(|| Json::Array((0..count).filter_map(one).collect()))
}

/// A network run over rows as JSON (also `modeldive predict`).
pub fn predict_json(net: &modeldive_engine::graph::Network, rows: Vec<Vec<f32>>) -> Result<Json, String> {
    let width = rows.first().map_or(0, Vec::len);
    if width == 0 || rows.iter().any(|r| r.len() != width) {
        return Err("predict needs CSV rows with the same number of values".into());
    }
    let count = rows.len();
    let name = net.inputs.first().map(|p| p.name.clone()).unwrap_or_default();
    if !net.feature_names.is_empty() && net.feature_names.len() != width {
        return Err(format!("this network needs {} numbers in each row ({}), not {width}", net.feature_names.len(), net.feature_names.join(", ")));
    }
    let x = modeldive_engine::graph::Tensor::new(vec![count, width], rows.concat());
    let out = net.run(vec![(name, x)], &mut |_| modeldive_engine::graph::Flow::Continue).map_err(|e| e.to_string())?;
    let outputs: Vec<Json> = net
        .outputs
        .iter()
        .filter_map(|o| {
            out.get(&o.name).map(|t| {
                let mut e = obj! { "name" => o.name.clone(), "shape" => t.shape.clone(), "values" => t.data.clone() };
                if let Some(s) = t.as_strings() {
                    e.insert("strings", s.to_vec());
                }
                e
            })
        })
        .collect();
    let mut j = obj! { "rows" => count };
    if let Some(a) = answers(net, count, &out) {
        j.insert("predictions", a);
    }
    j.insert("outputs", Json::Array(outputs));
    Ok(j)
}
