//! `modeldive edit …`: model editing on a copy (`modeldive_engine::edit::ops`).

use modeldive_core::{Error, Json, Result};
use modeldive_engine::edit::ops;

pub const HELP: &str = "\
Model editing (always on a copy; Build → Edit):
  modeldive edit MODEL apply RECIPE.json|'{json}' [output=DIR]   Resolve, write the copy, compare before/after
  modeldive edit MODEL preview RECIPE [prompts=a|b]   Runtime preview on the loaded model (no copy)
  modeldive edit MODEL layers [count=2]                Layer similarity + which block to remove
  modeldive edit MODEL importance [by=magnitude|activation|gradient]   Head / neuron importance
  modeldive edit MODEL direction SPEC.json            Behaviour direction + automatic layer/strength search
  modeldive edit MODEL trace prompt='The capital of {} is' subject=France [answer=Paris]   Causal tracing
  modeldive edit MODEL control_vector output=F.gguf towards=.. away=.. layer=L strength=S   llama.cpp control vector
  modeldive edit MODEL licence
  Recipe: {\"edits\":[{\"kind\":\"remove_layers\",\"count\":2}, {\"kind\":\"prune_heads\",\"by\":\"activation\",\"keep\":8},
           {\"kind\":\"prune_neurons\",\"keep\":7000}, {\"kind\":\"replace_layer\",\"layer\":3,\"from\":DIR},
           {\"kind\":\"steer\",\"towards\":..,\"away\":..,\"layer\":L,\"strength\":4}, {\"kind\":\"direction\",\"a\":[..],\"b\":[..],
           \"markers_a\":[..],\"markers_b\":[..],\"goal\":\"a|b\"}, {\"kind\":\"rome\",\"prompt\":\"The capital of {} is\",
           \"subject\":..,\"target\":..}, {\"kind\":\"memit\",\"requests\":[..]}, {\"kind\":\"freeze\",\"layers\":[..]}],
           \"prompts\":[..], \"dtype\":\"bf16|f32\", \"gguf\":\"Q8_0\"}
";

fn progress(f: f64, m: &str) {
    if std::env::var_os("MODELDIVE_QUIET").is_none() {
        eprint!("\r{:5.1}%  {:<60}", f * 100.0, m.chars().take(60).collect::<String>());
    }
}

pub fn run(args: &[String]) -> Result<Json> {
    let model = args.get(1).ok_or_else(|| Error::new(HELP))?;
    let op = args.get(2).map(String::as_str).ok_or_else(|| Error::new(HELP))?;
    let mut a = Json::object();
    a.insert("model", model.as_str());
    for w in &args[3..] {
        match w.split_once('=') {
            Some((k, v)) if !w.starts_with('{') => a.insert(k, v),
            _ => a.insert("recipe", w.as_str()),
        }
    }
    let r = ops::run(op, &a, None, &progress);
    if std::env::var_os("MODELDIVE_QUIET").is_none() {
        eprintln!();
    }
    r
}
