//! `modeldive rl MODEL [ENV] [episodes=N] [seed=S] [trace]`: run an RL policy (SB3 zip, CleanRL
//! state dict, ONNX) in a built-in environment with Gymnasium's dynamics and print the returns.

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::rl_env::EnvKind;
use modeldive_engine::rl_policy::{episode, evaluate, Policy};

pub fn rl_cmd(model: &std::path::Path, rest: &[String]) -> Result<Json> {
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let p = Policy::open(model)?;
    let env = match rest.iter().find(|a| !a.contains('=') && *a != "trace") {
        Some(e) => EnvKind::parse(e).ok_or_else(|| Error::new(format!("Unknown environment {e}; built in: CartPole-v1, MountainCar-v0, Pendulum-v1, Acrobot-v1, GridWorld-5x5")))?,
        None => p.env.ok_or_else(|| Error::new("No built-in environment matches this policy; name one."))?,
    };
    let n: usize = opt("episodes").and_then(|v| v.parse().ok()).unwrap_or(5);
    let seed: u64 = opt("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
    let t = std::time::Instant::now();
    let rets = evaluate(&p, env, seed, n)?;
    let secs = t.elapsed().as_secs_f64();
    let mean = rets.iter().sum::<f64>() / rets.len().max(1) as f64;
    let sd = (rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / rets.len().max(1) as f64).sqrt();
    let mut out = obj! {
        "policy" => p.describe(),
        "env" => env.id(),
        "note" => p.note.clone(),
        "seed" => seed as f64,
        "returns" => Json::Array(rets.iter().map(|r| Json::from(*r)).collect()),
        "mean_return" => mean,
        "std_return" => sd,
        "seconds" => secs,
    };
    if rest.iter().any(|a| a == "trace") {
        let f = episode(&p, env, seed)?;
        let steps: Vec<Json> = f
            .iter()
            .map(|f| obj! {"obs" => Json::Array(f.obs.iter().map(|v| Json::from(*v)).collect()), "action" => Json::Array(f.decision.action.iter().map(|v| Json::from(*v)).collect()), "reward" => f.reward})
            .collect();
        out.insert("trace", Json::Array(steps));
    }
    Ok(out)
}
