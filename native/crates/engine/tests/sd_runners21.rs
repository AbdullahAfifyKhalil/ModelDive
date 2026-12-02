//! Rectified-flow transformers (round twenty-one) against diffusers on tiny random weights
//! (fixtures from research/test-models/make_runners21.py): SD3 / SD3.5 (QK-norm, dual
//! attention) and Flux dev / schnell transformer outputs in diffusers and original layouts, the
//! 16-channel VAE with a shift factor, and FlowMatchEuler trajectories.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::sd_dit::Dit;
use modeldive_engine::sd_flow::{FlowConfig, FlowScheduler};
use modeldive_engine::sd_nn::Map;
use modeldive_engine::sd_vae::Vae;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners21")
}

fn cases() -> Json {
    let text = std::fs::read_to_string(fixtures().join("cases.json")).unwrap_or_else(|e| panic!("cases.json: {e}"));
    Json::parse(&text).unwrap_or_else(|e| panic!("{e}"))
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn int(j: &Json, k: &str) -> usize {
    j.get(k).and_then(Json::as_i64).unwrap_or(0) as usize
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn config(dir: &std::path::Path) -> Json {
    Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap_or_default()).unwrap_or_default()
}

fn load(kind: &str, original: bool) -> Dit {
    let dir = fixtures().join(kind);
    if original {
        let s = modeldive_core::open(&fixtures().join(format!("{kind}_original.safetensors"))).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let prefix = if kind.starts_with("sd3") { "model.diffusion_model." } else { "" };
        // The original layout has no config: head width and RoPE axes from the diffusers one.
        let c = config(&dir);
        let mut cfg = Json::object();
        for k in ["attention_head_dim", "axes_dims_rope"] {
            if let (Some(v), Json::Object(m)) = (c.get(k), &mut cfg) {
                m.push((k.to_string(), v.clone()));
            }
        }
        Dit::load(s.as_ref(), prefix, &cfg).unwrap_or_else(|e| panic!("{kind}: {e}"))
    } else {
        let s = modeldive_core::open(&dir).unwrap_or_else(|e| panic!("{kind}: {e}"));
        Dit::load(s.as_ref(), "", &config(&dir)).unwrap_or_else(|e| panic!("{kind}: {e}"))
    }
}

#[test]
fn sd3_transformers_match_diffusers() {
    let all = cases();
    for kind in ["sd3", "sd35"] {
        for original in [false, true] {
            let dit = load(kind, original);
            let c = all.get(kind).unwrap();
            let (h, w) = (int(c, "h"), int(c, "w"));
            let x = Map::from_planar(16, h, w, &floats(c.get("sample")));
            let t = c.get("timestep").and_then(Json::as_f64).unwrap() as f32;
            let y = dit.forward_sd3(&x, t, &floats(c.get("encoder")), int(c, "tokens"), &floats(c.get("pooled")), true, &mut |_| {}).unwrap();
            let r = rel(&y.to_planar(), &floats(c.get("output")));
            println!("{kind} original={original}: rel {r:.2e}");
            assert!(r < 1e-4, "{kind} (original {original}) differs by {r}");
        }
    }
}

#[test]
fn flux_transformers_match_diffusers() {
    let all = cases();
    for kind in ["flux_dev", "flux_schnell"] {
        for original in [false, true] {
            let dit = load(kind, original);
            let c = all.get(kind).unwrap();
            let (h2, w2) = (int(c, "h2"), int(c, "w2"));
            let ids = modeldive_engine::sd_dit::image_ids(h2, w2);
            let t = c.get("timestep").and_then(Json::as_f64).unwrap() as f32;
            let g = c.get("guidance").and_then(Json::as_f64).map(|v| v as f32 * 1000.0);
            let y = dit.forward_flux(&floats(c.get("sample")), h2 * w2, &ids, t, g, &floats(c.get("encoder")), int(c, "tokens"), &floats(c.get("pooled")), true, &mut |_| {}).unwrap();
            let r = rel(&y, &floats(c.get("output")));
            println!("{kind} original={original}: rel {r:.2e}");
            assert!(r < 1e-4, "{kind} (original {original}) differs by {r}");
        }
    }
}

#[test]
fn vae16_matches_diffusers() {
    let all = cases();
    let dir = fixtures().join("vae16");
    let s = modeldive_core::open(&dir).unwrap();
    let vae = Vae::load(s.as_ref(), "", &config(&dir)).unwrap();
    let c = all.get("vae16").unwrap();
    let z = Map::from_planar(16, 4, 4, &floats(c.get("latent")));
    let img = vae.decode(&z, None).unwrap();
    let r = rel(&img.to_planar(), &floats(c.get("decoded")));
    println!("vae16: rel {r:.2e}");
    assert!(r < 1e-4, "VAE differs by {r}");
}

#[test]
fn flow_schedulers_match_diffusers() {
    let all = cases();
    for c in all.get("schedulers").and_then(Json::as_array).unwrap() {
        let name = c.get("name").and_then(Json::as_str).unwrap();
        let cfg = FlowConfig::from_json(c.get("config").unwrap()).unwrap();
        let steps = int(c, "steps");
        let mu = c.get("mu").and_then(Json::as_f64);
        let sig = (c.get("flux_sigmas").and_then(Json::as_bool) == Some(true)).then(|| (0..steps).map(|i| 1.0 + (1.0 / steps as f64 - 1.0) * i as f64 / (steps - 1).max(1) as f64).collect());
        let s = FlowScheduler::new(cfg, steps, sig, mu).unwrap();
        let rt = rel(&s.timesteps, &floats(c.get("timesteps")));
        let rs = rel(&s.sigmas, &floats(c.get("sigmas")));
        let mut x = floats(c.get("noise"));
        let traj = c.get("trajectory").and_then(Json::as_array).unwrap();
        let mut worst = 0f32;
        for (i, want) in traj.iter().enumerate() {
            let sg = s.sigmas[i];
            let v: Vec<f32> = x.iter().map(|&a| (0.4 * a as f64 * (sg as f64 * 3.0).cos() - 0.1) as f32).collect();
            x = s.step(&v, &x, i, None).0;
            worst = worst.max(rel(&x, &floats(Some(want))));
        }
        println!("{name}: timesteps {rt:.1e} sigmas {rs:.1e} trajectory {worst:.1e}");
        assert!(rt < 1e-6 && rs < 1e-6 && worst < 1e-6, "{name}: {rt} {rs} {worst}");
    }
}
