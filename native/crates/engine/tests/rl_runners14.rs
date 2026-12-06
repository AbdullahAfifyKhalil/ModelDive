//! RL environments and SB3 policies against Gymnasium 1.4 / Stable-Baselines3 2.9
//! (`research/test-models/make_runners14.py rl`).

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::rl_env::{Action, Env, EnvKind};
use modeldive_engine::rl_policy::{evaluate, Policy};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners14")
}

fn expected() -> Json {
    Json::parse(&std::fs::read_to_string(dir().join("rl_expected.json")).unwrap()).unwrap()
}

fn nums(j: &Json) -> Vec<f64> {
    j.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn action_at(env: EnvKind, i: usize) -> Action {
    match env.actions() {
        None => Action::Continuous((2.5 * (i as f64 * 0.37).sin()) as f32),
        Some(n) => Action::Discrete((i * 7 + i / 13) % n),
    }
}

#[test]
fn environments_match_gymnasium_for_1000_steps() {
    let exp = expected();
    for env in [EnvKind::CartPole, EnvKind::MountainCar, EnvKind::Acrobot, EnvKind::Pendulum] {
        let rec = exp.get("envs").unwrap().get(env.id()).unwrap();
        let mut e = Env::new(env, 42);
        assert_eq!(e.obs().iter().map(|v| *v as f64).collect::<Vec<_>>(), nums(rec.get("reset").unwrap()), "{} reset", env.id());
        let resets: Vec<usize> = nums(rec.get("resets").unwrap()).into_iter().map(|v| v as usize).collect();
        let mut got_resets = Vec::new();
        let mut sum = 0.0;
        for i in 0..1000 {
            let out = e.step(action_at(env, i));
            sum += out.reward;
            let mut obs = out.obs;
            if out.terminated {
                got_resets.push(i);
                obs = e.reset();
            }
            if let Some(want) = rec.get("obs").unwrap().get(&i.to_string()) {
                for (a, b) in obs.iter().zip(nums(want)) {
                    assert!((*a as f64 - b).abs() <= 1e-6 * b.abs().max(1.0), "{} step {i}: {obs:?} vs {want:?}", env.id());
                }
            }
        }
        assert_eq!(got_resets, resets, "{} terminations", env.id());
        let want_sum = rec.get("reward_sum").unwrap().as_f64().unwrap();
        assert!((sum - want_sum).abs() < 1e-6 * want_sum.abs().max(1.0), "{} reward {sum} vs {want_sum}", env.id());
    }
}

#[test]
fn sb3_policies_match_predict() {
    let exp = expected();
    let pols = exp.get("policies").unwrap();
    for (name, rec) in pols.as_object().unwrap() {
        let p = Policy::open(&dir().join(format!("{name}.zip"))).unwrap();
        assert_eq!(p.env.map(|e| e.id()), rec.get("env").unwrap().as_str(), "{name}");
        for row in rec.get("rows").unwrap().as_array().unwrap() {
            let obs: Vec<f32> = nums(row.get("obs").unwrap()).into_iter().map(|v| v as f32).collect();
            let d = p.act(&obs).unwrap();
            let want = row.get("action").unwrap();
            let want: Vec<f64> = match want.as_array() {
                Some(_) => nums(want),
                None => vec![want.as_f64().unwrap()],
            };
            for (a, b) in d.action.iter().zip(&want) {
                assert!((*a as f64 - b).abs() < 1e-4, "{name}: action {:?} vs {want:?}", d.action);
            }
            for (key, got) in [("probs", &d.probs), ("q", &d.q), ("mean", &d.mean)] {
                if let Some(w) = row.get(key) {
                    for (a, b) in got.iter().zip(nums(w)) {
                        assert!((*a as f64 - b).abs() < 1e-4, "{name} {key}: {got:?} vs {w:?}");
                    }
                }
            }
            if let Some(v) = row.get("value") {
                assert!((d.value.unwrap() as f64 - v.as_f64().unwrap()).abs() < 1e-4, "{name} value");
            }
        }
    }
}

#[test]
fn seeded_returns_match_sb3() {
    let exp = expected();
    for (name, rets) in exp.get("returns").unwrap().as_object().unwrap() {
        let p = Policy::open(&dir().join(format!("{name}.zip"))).unwrap();
        let got = evaluate(&p, p.env.unwrap(), 100, 3).unwrap();
        for (a, b) in got.iter().zip(nums(rets)) {
            assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{name}: {got:?} vs {rets:?}");
        }
    }
}
