//! Benchmark suites for RL policies: mean episodic return over N seeded episodes in the built-in
//! environment (Gymnasium-exact dynamics and reset seeds, so the same seeds give SB3's returns),
//! next to the model card's reported return when a `results.json` sits beside the file; and
//! policy + environment speed.

use std::sync::Arc;

use modeldive_engine::rl_policy::{episode, Policy};

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::tr;

pub fn suites() -> Vec<(&'static str, String, String, bool)> {
    use crate::lang::mark;
    vec![
        (mark("RETURN"), "Episodic return".into(), tr("Mean return over N episodes seeded 0, 1, 2… in the built-in environment (Gymnasium's exact dynamics), beside the return the model card reports."), true),
        (mark("SPEED"), "Policy speed".into(), tr("Policy decisions and environment steps per second on one core."), true),
    ]
}

/// The model card's reported mean return (`results.json` of the RL Zoo, beside the file).
fn card_return(p: &Policy) -> Option<f64> {
    let dir = p.path.parent()?;
    let stem = p.path.file_stem()?.to_string_lossy().into_owned();
    let file = [dir.join(format!("{stem}.results.json")), dir.join("results.json")].into_iter().find(|f| f.is_file())?;
    modeldive_core::Json::parse(&std::fs::read_to_string(file).ok()?).ok()?.get("mean_reward")?.as_f64()
}

pub fn run(p: &Arc<Policy>, suite: &str, n: usize, prog: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let env = p.env.ok_or_else(|| tr("No built-in environment fits this policy's observation and action sizes."))?;
    let n = n.clamp(1, 1000);
    let mut rets = Vec::new();
    let mut steps = 0usize;
    for s in 0..n {
        if prog.cancelled() {
            break;
        }
        prog.set(s as f32 / n as f32, format!("{} {}/{}", env.id(), s + 1, n));
        let f = episode(p, env, s as u64).map_err(|e| e.to_string())?;
        steps += f.len();
        let ret = f.last().map(|f| f.ret).unwrap_or(0.0);
        each(&Sample { prompt: format!("{} seed {s}", env.id()), expected: String::new(), got: format!("{ret:.2} in {} steps", f.len()), correct: true, score: ret });
        rets.push(ret);
    }
    let secs = started.elapsed().as_secs_f64();
    let k = rets.len().max(1) as f64;
    let mean = rets.iter().sum::<f64>() / k;
    let sd = (rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / k).sqrt();
    let mut metrics = Vec::new();
    if suite == "Policy speed" {
        metrics.push(Metric::new("steps per second", steps as f64 / secs.max(1e-9), None, "steps/s"));
        metrics.push(Metric::new("microseconds per step", secs * 1e6 / steps.max(1) as f64, None, "µs"));
    } else {
        metrics.push(Metric::new("mean return", mean, Some(sd), ""));
        if let Some(c) = card_return(p) {
            metrics.push(Metric::new("model card return (its own seeds)", c, None, ""));
        }
        metrics.push(Metric::new("mean episode length", steps as f64 / k, None, "steps"));
    }
    Ok(Run { suite: suite.into(), task: "rl".into(), model: String::new(), when: crate::bench::now_string(), config: format!("env={} episodes={} seeds=0..{} deterministic", env.id(), rets.len(), rets.len().saturating_sub(1)), metrics, samples: Vec::new(), seconds: secs })
}
