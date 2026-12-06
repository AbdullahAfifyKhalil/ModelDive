//! `modeldive inspect PATH WHAT TEXT [key=value ...]`: the engine's views of a running model.

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::inspect::{self, Flow, Sampling};
use modeldive_engine::model::{Controls, Model};

pub const HELP: &str = "\
  modeldive inspect PATH generate TEXT [max=64 temp=0.7 top_k=40 top_p=0.95 min_p=0.05 rep=1.0 seed=N chat=1]
  modeldive inspect PATH lens TEXT [k=5]           What every layer would predict
  modeldive inspect PATH attention TEXT [layer=L]  Attention weights per head
  modeldive inspect PATH routing TEXT              Which experts each token goes to
  modeldive inspect PATH dla TEXT [token=ID]       Each layer's push on the next token
  modeldive inspect PATH perplexity FILE [window=512]
  modeldive inspect PATH patch CLEAN CORRUPTED answer=ID wrong=ID
  modeldive inspect PATH stream TEXT               Residual-stream size and change per layer
  modeldive inspect PATH steer TEXT layer=L plus=TEXT minus=TEXT [strength=4 max=32]
";

fn option<T: std::str::FromStr>(args: &[String], key: &str) -> Option<T> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")).and_then(|v| v.parse().ok()))
}

fn text_option(args: &[String], key: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(&format!("{key}=")).map(String::from))
}

fn pairs(v: &[(u32, f32)], tok: &modeldive_engine::Tokenizer) -> Json {
    Json::Array(v.iter().map(|&(id, p)| obj! { "id" => id, "text" => tok.decode(&[id], false), "p" => p }).collect())
}

pub fn run(args: &[String]) -> Result<Json> {
    let path = args.get(1).ok_or_else(|| Error::new(HELP))?;
    let what = args.get(2).map(String::as_str).ok_or_else(|| Error::new(HELP))?;
    let text = args.get(3).cloned().unwrap_or_default();
    let rest = &args[4.min(args.len())..];
    let source = modeldive_engine::gguf::open(std::path::Path::new(path))?;
    let tok = modeldive_engine::gguf::tokenizer(source.as_ref())?;
    if what == "template" {
            // TEXT is a JSON list of {"role", "content"}; renders the model's own chat template.
            let template = modeldive_engine::gguf::chat_template(source.as_ref()).ok_or_else(|| Error::new("This model has no chat template"))?;
            let list = Json::parse(&text).map_err(|e| Error::new(format!("Messages must be JSON: {e}")))?;
            let messages: Vec<modeldive_engine::template::Message> = list.as_array().unwrap_or(&[]).iter().map(|m| modeldive_engine::template::Message {
                role: m.get("role").and_then(Json::as_str).unwrap_or("user").into(),
                content: m.get("content").and_then(Json::as_str).unwrap_or("").into(),
            }).collect();
            let bos = tok.start_token.map(|b| tok.decode(&[b], false)).unwrap_or_default();
            let eos = tok.eos.first().map(|&e| tok.decode(&[e], false)).unwrap_or_default();
            let text = modeldive_engine::template::chat(&template, &messages, option(rest, "gen").unwrap_or(1) == 1, &bos, &eos, &[])?;
            return Ok(obj! { "text" => text });
    }
    let model = Model::load(source.as_ref(), &|_, _| {})?;
    let encode = |t: &str| tok.with_start(tok.encode(t));
    match what {
        "generate" => {
            let d = Sampling::default();
            let s = Sampling {
                temperature: option(rest, "temp").unwrap_or(d.temperature),
                top_k: option(rest, "top_k").unwrap_or(d.top_k),
                top_p: option(rest, "top_p").unwrap_or(d.top_p),
                min_p: option(rest, "min_p").unwrap_or(d.min_p),
                repetition_penalty: option(rest, "rep").unwrap_or(d.repetition_penalty),
                seed: option(rest, "seed").unwrap_or(d.seed),
                ..d
            };
            let ids = encode(&text);
            let mut session = inspect::Session::new(&model);
            let started = std::time::Instant::now();
            let steps = session.generate(&ids, &s, option(rest, "max").unwrap_or(64), &tok.eos, |_| Flow::Continue)?;
            let seconds = started.elapsed().as_secs_f64();
            let written: Vec<u32> = steps.iter().map(|s| s.token).collect();
            Ok(obj! {
                "text" => tok.decode(&written, true),
                "tokens" => Json::Array(steps.iter().map(|st| obj! {
                    "id" => st.token, "text" => tok.decode(&[st.token], false), "p" => st.probability,
                    "entropy_bits" => st.entropy, "alternatives" => pairs(&st.alternatives, &tok),
                }).collect()),
                "seconds" => seconds,
            })
        }
        "lens" => {
            let ids = encode(&text);
            let p = inspect::probe(&model, &ids, &Controls::default(), modeldive_engine::model::Record { states: true, ..Default::default() })?;
            let lens = inspect::logit_lens(&model, &p, option(rest, "k").unwrap_or(5));
            Ok(obj! {
                "tokens" => Json::Array(ids.iter().map(|&i| Json::from(tok.decode(&[i], false))).collect()),
                "layers" => Json::Array(lens.iter().map(|row| Json::Array(row.iter().map(|top| pairs(top, &tok)).collect())).collect()),
            })
        }
        "attention" => {
            let ids = encode(&text);
            let p = inspect::probe(&model, &ids, &Controls::default(), modeldive_engine::model::Record { attention: true, ..Default::default() })?;
            let layer: Option<usize> = option(rest, "layer");
            let n = ids.len();
            let layers: Vec<Json> = p
                .attention
                .iter()
                .enumerate()
                .filter(|(l, _)| layer.is_none_or(|x| x == *l))
                .map(|(l, a)| {
                    let heads = if n > 0 { a.len() / (n * n) } else { 0 };
                    obj! { "layer" => l, "heads" => heads, "weights" => a.clone() }
                })
                .collect();
            Ok(obj! { "tokens" => Json::Array(ids.iter().map(|&i| Json::from(tok.decode(&[i], false))).collect()), "layers" => Json::Array(layers) })
        }
        "routing" => {
            let ids = encode(&text);
            let p = inspect::probe(&model, &ids, &Controls::default(), modeldive_engine::model::Record { routing: true, ..Default::default() })?;
            Ok(obj! { "tokens" => Json::Array(ids.iter().map(|&i| Json::from(tok.decode(&[i], false))).collect()), "experts" => model.experts, "per_token" => model.experts_per_token, "layers" => Json::Array(p.routing.into_iter().map(Json::from).collect()) })
        }
        "dla" => {
            let ids = encode(&text);
            if ids.is_empty() {
                return Err(Error::new("input produced no tokens"));
            }
            let p = inspect::probe(&model, &ids, &Controls::default(), inspect::record_all())?;
            let last = ids.len() - 1;
            let row_start = last.checked_mul(model.vocab).ok_or_else(|| Error::new("logit offset overflow"))?;
            let row = p.logits.get(row_start..row_start.saturating_add(model.vocab)).ok_or_else(|| Error::new("logits shorter than expected"))?;
            let target = option(rest, "token").unwrap_or_else(|| inspect::argmax(row));
            let logit = *row.get(target as usize).ok_or_else(|| Error::new(format!("token id {target} out of range (vocab {})", model.vocab)))?;
            let parts = inspect::direct_logit_attribution(&model, &p, last, target);
            let through = inspect::token_through_layers(&model, &p, last, target);
            Ok(obj! {
                "token" => target, "text" => tok.decode(&[target], false),
                "logit" => logit,
                "attention" => Json::from(parts.iter().map(|x| x.0).collect::<Vec<f32>>()),
                "feed_forward" => Json::from(parts.iter().map(|x| x.1).collect::<Vec<f32>>()),
                "probability_by_layer" => Json::from(through),
            })
        }
        "perplexity" => {
            let body = std::fs::read_to_string(&text).map_err(|e| Error::new(format!("Could not read {text}: {e}")))?;
            let ids = encode(&body);
            let r = inspect::perplexity(&model, &ids, option(rest, "window").unwrap_or(512))?;
            Ok(obj! { "perplexity" => r.perplexity, "tokens" => r.tokens, "losses" => Json::from(r.losses) })
        }
        "patch" => {
            let corrupted = rest.first().cloned().unwrap_or_default();
            let (a, b) = (encode(&text), encode(&corrupted));
            let answer = option(rest, "answer").ok_or_else(|| Error::new("patch needs answer=TOKEN_ID"))?;
            let wrong = option(rest, "wrong").ok_or_else(|| Error::new("patch needs wrong=TOKEN_ID"))?;
            let map = inspect::patching_map(&model, &a, &b, answer, wrong, &|_| {})?;
            Ok(obj! { "tokens" => Json::Array(b.iter().map(|&i| Json::from(tok.decode(&[i], false))).collect()), "recovered" => Json::Array(map.into_iter().map(Json::from).collect()) })
        }
        "stream" => {
            let ids = encode(&text);
            let p = inspect::probe(&model, &ids, &Controls::default(), modeldive_engine::model::Record { states: true, ..Default::default() })?;
            let s = inspect::stream_stats(&p);
            Ok(obj! { "norm" => Json::from(s.iter().map(|x| x.0).collect::<Vec<f32>>()), "cosine_to_previous" => Json::from(s.iter().map(|x| x.1).collect::<Vec<f32>>()) })
        }
        "steer" => {
            let layer: usize = option(rest, "layer").ok_or_else(|| Error::new("steer needs layer=L"))?;
            let plus = text_option(rest, "plus").ok_or_else(|| Error::new("steer needs plus=TEXT"))?;
            let minus = text_option(rest, "minus").ok_or_else(|| Error::new("steer needs minus=TEXT"))?;
            let direction = inspect::steering_vector(&model, layer, &[encode(&plus)], &[encode(&minus)])?;
            let strength: f32 = option(rest, "strength").unwrap_or(4.0);
            let max = option(rest, "max").unwrap_or(32);
            let ids = encode(&text);
            let mut plain = inspect::Session::new(&model);
            let before: Vec<u32> = plain.generate(&ids, &Sampling::greedy(), max, &tok.eos, |_| Flow::Continue)?.iter().map(|s| s.token).collect();
            let mut steered = inspect::Session::new(&model);
            steered.controls.steering = vec![(layer, direction, strength)];
            let after: Vec<u32> = steered.generate(&ids, &Sampling::greedy(), max, &tok.eos, |_| Flow::Continue)?.iter().map(|s| s.token).collect();
            Ok(obj! { "plain" => tok.decode(&before, true), "steered" => tok.decode(&after, true) })
        }
        _ => Err(Error::new(HELP)),
    }
}
