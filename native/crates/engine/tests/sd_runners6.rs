//! Latent diffusion (round six) against diffusers on tiny random weights (fixtures from
//! research/test-models/make_runners6.py): UNet noise predictions (SD 1.x, 2.x, XL layouts),
//! VAE decode and encode, every sampler's trajectory under a fixed fake model, and torch's
//! CPU normal generator.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::sd_nn::Map;
use modeldive_engine::sd_rng::TorchGen;
use modeldive_engine::sd_sched::{Config, Scheduler};
use modeldive_engine::sd_unet::{Added, Unet};
use modeldive_engine::sd_vae::Vae;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners6")
}

fn cases() -> Json {
    let text = std::fs::read_to_string(fixtures().join("cases.json")).unwrap_or_else(|e| panic!("cases.json: {e}"));
    Json::parse(&text).unwrap_or_else(|e| panic!("{e}"))
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

/// Largest difference relative to the reference's largest magnitude.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn config(dir: &std::path::Path) -> Json {
    Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap_or_default()).unwrap_or_default()
}

#[test]
fn unet_matches_diffusers() {
    let all = cases();
    for kind in ["sd1", "sd2", "sdxl"] {
        let dir = fixtures().join(format!("{kind}_unet"));
        let s = modeldive_core::open(&dir).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let unet = Unet::load(s.as_ref(), "", &config(&dir)).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let c = all.get(kind).unwrap_or_else(|| panic!("no case {kind}"));
        let x = Map::from_planar(4, 8, 8, &floats(c.get("sample")));
        let enc = floats(c.get("encoder"));
        let tokens = c.get("tokens").and_then(Json::as_i64).unwrap_or(5) as usize;
        let t = c.get("timestep").and_then(Json::as_f64).unwrap_or(0.0) as f32;
        let (te, ids) = (floats(c.get("text_embeds")), floats(c.get("time_ids")));
        let added = Added { text_embeds: &te, time_ids: &ids };
        let y = unet.forward(&x, t, &enc, tokens, if kind == "sdxl" { Some(&added) } else { None }, None, Some(modeldive_engine::sd_attn::ALL_HEADS), &mut |_, _, _| {}).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let r = rel(&y.to_planar(), &floats(c.get("output")));
        println!("unet {kind}: rel {r:.2e}");
        assert!(r < 1e-4, "{kind} UNet differs by {r}");
    }
}

#[test]
fn vae_matches_diffusers() {
    let all = cases();
    let c = all.get("vae").unwrap_or_else(|| panic!("no vae case"));
    let dir = fixtures().join("vae");
    let s = modeldive_core::open(&dir).unwrap_or_else(|e| panic!("{e}"));
    let vae = Vae::load(s.as_ref(), "", &config(&dir)).unwrap_or_else(|e| panic!("{e}"));
    let z = Map::from_planar(4, 4, 4, &floats(c.get("latent")));
    let img = vae.decode_raw(&z).unwrap_or_else(|e| panic!("{e}"));
    let r = rel(&img.to_planar(), &floats(c.get("decoded")));
    println!("vae decode: rel {r:.2e}");
    assert!(r < 1e-4, "VAE decode differs by {r}");
    let pic = Map::from_planar(3, 32, 32, &floats(c.get("image")));
    let (mean, logvar) = vae.encode_raw(&pic).unwrap_or_else(|e| panic!("{e}"));
    let (rm, rl) = (rel(&mean.to_planar(), &floats(c.get("mean"))), rel(&logvar.to_planar(), &floats(c.get("logvar"))));
    println!("vae encode: mean rel {rm:.2e}, logvar rel {rl:.2e}");
    assert!(rm < 1e-4 && rl < 1e-4, "VAE encode differs: {rm} {rl}");
}

#[test]
fn schedulers_match_diffusers() {
    let all = cases();
    let list = all.get("schedulers").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    assert!(list.len() >= 12);
    for c in &list {
        let name = c.get("name").and_then(Json::as_str).unwrap_or("?");
        let cfg = Config::from_json(c.get("config").unwrap_or(&Json::Null)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let steps = c.get("steps").and_then(Json::as_i64).unwrap_or(6) as usize;
        let mut s = Scheduler::new(cfg, steps).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want_t = floats(c.get("timesteps"));
        assert_eq!(s.timesteps.len(), want_t.len(), "{name}: step count");
        for (a, b) in s.timesteps.iter().zip(&want_t) {
            assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{name}: timesteps {:?} vs {want_t:?}", s.timesteps);
        }
        let ins = c.get("init_noise_sigma").and_then(Json::as_f64).unwrap_or(1.0) as f32;
        assert!((s.init_noise_sigma - ins).abs() < 1e-4 * ins, "{name}: init sigma {} vs {ins}", s.init_noise_sigma);
        let mut x: Vec<f32> = floats(c.get("noise")).iter().map(|v| v * s.init_noise_sigma).collect();
        let mut gen = TorchGen::new(7);
        let traj = c.get("trajectory").and_then(Json::as_array).unwrap_or(&[]).to_vec();
        let mut worst = 0f32;
        for (i, want) in traj.iter().enumerate() {
            let t = s.timesteps[i];
            let xin = s.scale_input(&x, i);
            let eps: Vec<f32> = xin.iter().map(|&v| (0.3 * v as f64 * (t as f64 / 100.0).cos() + 0.05) as f32).collect();
            let out = s.step(&eps, &x, &mut gen).unwrap_or_else(|e| panic!("{name}: {e}"));
            x = out.prev;
            let got = if name == "lcm" { &out.denoised } else { &x };
            worst = worst.max(rel(got, &floats(Some(want))));
        }
        println!("scheduler {name}: rel {worst:.2e}");
        assert!(worst < 1e-4, "{name}: trajectory differs by {worst}");
    }
}

/// Image to image and standard-UNet inpainting start part-way along the schedule: every
/// sampler's trajectory under the fake model must follow diffusers'.
#[test]
fn partial_schedules_match_diffusers() {
    let all = cases();
    let list = all.get("partial").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    assert!(list.len() >= 18, "run make_runners6.py partial");
    for c in &list {
        let name = c.get("name").and_then(Json::as_str).unwrap_or("?");
        let mode = c.get("mode").and_then(Json::as_str).unwrap_or("img2img");
        let strength = c.get("strength").and_then(Json::as_f64).unwrap_or(1.0) as f32;
        let cfg = Config::from_json(c.get("config").unwrap_or(&Json::Null)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let steps = c.get("steps").and_then(Json::as_i64).unwrap_or(8) as usize;
        let mut s = Scheduler::new(cfg, steps).unwrap_or_else(|e| panic!("{name}: {e}"));
        s.start_at(strength);
        let want_t = floats(c.get("timesteps"));
        assert_eq!(s.timesteps.len(), want_t.len(), "{name}: step count {:?} vs {want_t:?}", s.timesteps);
        for (a, b) in s.timesteps.iter().zip(&want_t) {
            assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{name}: timesteps {:?} vs {want_t:?}", s.timesteps);
        }
        let (init, noise, mask) = (floats(c.get("init")), floats(c.get("noise")), floats(c.get("mask")));
        let mut x = if mode == "inpaint" && strength >= 1.0 { noise.iter().map(|v| v * s.init_noise_sigma).collect() } else { s.add_noise(&init, &noise, 0) };
        let mut gen = TorchGen::new(7);
        let mut worst = 0f32;
        let traj = c.get("trajectory").and_then(Json::as_array).unwrap_or(&[]).to_vec();
        for (i, want) in traj.iter().enumerate() {
            let t = s.timesteps[i];
            let xin = s.scale_input(&x, i);
            let eps: Vec<f32> = xin.iter().map(|&v| (0.3 * v as f64 * (t as f64 / 100.0).cos() + 0.05) as f32).collect();
            x = s.step(&eps, &x, &mut gen).unwrap_or_else(|e| panic!("{name}: {e}")).prev;
            if mode == "inpaint" {
                s.inpaint_blend(&mut x, &init, &noise, &mask, i);
            }
            worst = worst.max(rel(&x, &floats(Some(want))));
        }
        println!("partial {name}: rel {worst:.2e}");
        assert!(worst < 1e-4, "{name}: trajectory differs by {worst}");
    }
}

#[test]
fn torch_generator_matches() {
    let all = cases();
    for c in all.get("rng").and_then(Json::as_array).unwrap_or(&[]) {
        let seed = c.get("seed").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        let mut g = TorchGen::new(seed);
        for (n, want) in floats(c.get("sizes")).iter().zip(c.get("values").and_then(Json::as_array).unwrap_or(&[])) {
            let got = g.randn(*n as usize);
            let w = floats(Some(want));
            let d = got.iter().zip(&w).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(d < 1e-5, "seed {seed} size {n}: differs by {d}");
        }
    }
}

#[test]
fn taesd_matches_diffusers() {
    use modeldive_engine::sd_taesd::Taesd;
    let dir = fixtures().join("taesd");
    let c = Json::parse(&std::fs::read_to_string(dir.join("case.json")).unwrap_or_default()).unwrap_or_else(|e| panic!("{e}"));
    let z = Map::from_planar(4, 4, 5, &floats(c.get("latent")));
    let want = floats(c.get("decoded"));
    // The diffusers folder (both coders) and the original decoder-only file.
    for file in ["diffusion_pytorch_model.safetensors", "taesd_decoder.safetensors"] {
        let s = modeldive_core::open(&dir.join(file)).unwrap_or_else(|e| panic!("{e}"));
        let t = Taesd::load(s.as_ref()).unwrap_or_else(|e| panic!("{e}"));
        let img = t.decode(&z).unwrap_or_else(|e| panic!("{e}"));
        let r = rel(&img.to_planar(), &want);
        println!("taesd decode ({file}): rel {r:.2e}");
        assert!(r < 1e-4, "TAESD decode differs by {r}");
        if t.encoder.is_some() {
            let pic = Map::from_planar(3, 16, 24, &floats(c.get("image")));
            let e = t.encode(&pic).unwrap_or_else(|e| panic!("{e}"));
            let r = rel(&e.to_planar(), &floats(c.get("encoded")));
            println!("taesd encode: rel {r:.2e}");
            assert!(r < 1e-4, "TAESD encode differs by {r}");
        }
    }
}
