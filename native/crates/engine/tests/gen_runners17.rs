//! GANs and normalising flows against their reference PyTorch code on tiny random-weight models
//! (`research/test-models/make_runners17.py`): DCGAN (pytorch/examples), StyleGAN2 (rosinality),
//! Glow (rosinality), tabular RealNVP. `MODELDIVE_GEN_FIXTURES=dir` checks a full set.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::flow::bits_per_dim;
use modeldive_engine::gen::{Gen, Model};
use modeldive_engine::gen_nn::Chw;

fn dir() -> PathBuf {
    std::env::var("MODELDIVE_GEN_FIXTURES").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners17"))
}

fn nums(j: &Json) -> Vec<f32> {
    match j.as_array() {
        Some(a) => a.iter().flat_map(nums).collect(),
        None => vec![j.as_f64().unwrap() as f32],
    }
}

fn exp() -> Json {
    Json::parse(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.len() >= b.len(), "{} < {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn dcgan_generator() {
    let e = exp();
    let g = Gen::open(&dir().join("dcgan_g.pt")).unwrap();
    assert_eq!(g.family(), "DCGAN generator");
    let z = nums(e.at(&["dcgan_g", "z"]).unwrap());
    let mut out = Vec::new();
    for zz in z.chunks(8) {
        out.extend(g.generate(zz, 1.0, 1.0).unwrap().data);
    }
    let d = max_diff(&out, &nums(e.at(&["dcgan_g", "out"]).unwrap()));
    assert!(d <= 1e-4, "dcgan: {d}");
}

#[test]
fn stylegan2_generator_and_truncation() {
    let e = exp();
    let mut g = Gen::open(&dir().join("sg2_ckpt.pt")).unwrap();
    let Model::StyleGan2(s) = &mut g.model else { panic!("not StyleGAN2") };
    assert!(s.w_avg_from_file);
    let z = nums(e.at(&["sg2", "z"]).unwrap());
    assert!(max_diff(&s.map(&z), &nums(e.at(&["sg2", "w"]).unwrap())) <= 1e-4);
    let (img, tr) = s.generate(&z, 1.0, true);
    assert!(max_diff(&img.data, &nums(e.at(&["sg2", "out"]).unwrap())) <= 1e-4);
    assert_eq!(tr.rgb.len(), 3);
    s.w_avg = nums(e.at(&["sg2", "w_avg"]).unwrap());
    let (img, _) = s.generate(&z, 0.6, false);
    assert!(max_diff(&img.data, &nums(e.at(&["sg2", "out_psi"]).unwrap())) <= 1e-4);
}

#[test]
fn glow_both_directions() {
    let e = exp();
    let g = Gen::open(&dir().join("glow.pt")).unwrap();
    let Model::Glow(gl) = &g.model else { panic!("not Glow") };
    let x = Chw::new(3, 8, 8, nums(e.at(&["glow", "x"]).unwrap()));
    let enc = gl.encode(&x);
    let lp = e.at(&["glow", "log_p"]).unwrap().as_f64().unwrap();
    let ld = e.at(&["glow", "logdet"]).unwrap().as_f64().unwrap();
    assert!((enc.log_p - lp).abs() <= 1e-4f64.max(1e-6 * lp.abs()), "log p {} vs {lp}", enc.log_p);
    assert!((enc.logdet - ld).abs() <= 1e-4, "logdet {} vs {ld}", enc.logdet);
    let bpd = e.at(&["glow", "bpd"]).unwrap().as_f64().unwrap();
    assert!((bits_per_dim(enc.log_p + enc.logdet, 192, 8) - bpd).abs() <= 1e-4);
    let per: Vec<f32> = enc.stages.iter().map(|s| s.logdet as f32).collect();
    assert!(max_diff(&per, &nums(e.at(&["glow", "flow_logdets"]).unwrap())) <= 1e-3);
    let rec = gl.decode(&enc.z, true, 1.0, None);
    assert!(max_diff(&rec.data, &x.data) <= 1e-4);
    let eps = nums(e.at(&["glow", "eps"]).unwrap());
    let s = gl.decode(&g.split_glow(gl, &eps), false, 1.0, None);
    assert!(max_diff(&s.data, &nums(e.at(&["glow", "sample"]).unwrap())) <= 1e-4);
}

#[test]
fn realnvp_both_directions() {
    let e = exp();
    let g = Gen::open(&dir().join("realnvp.pt")).unwrap();
    let Model::RealNvp(r) = &g.model else { panic!("not RealNVP") };
    let x = nums(e.at(&["realnvp", "x"]).unwrap());
    let lp = nums(e.at(&["realnvp", "log_prob"]).unwrap());
    let zr = nums(e.at(&["realnvp", "z"]).unwrap());
    for (i, row) in x.chunks(2).enumerate() {
        let (z, _, _, _) = r.encode(row);
        assert!(max_diff(&z, &zr[i * 2..i * 2 + 2]) <= 1e-4);
        assert!((r.log_prob(row) as f32 - lp[i]).abs() <= 1e-4);
        let back = r.sample(&z, None);
        assert!(max_diff(&back, row) <= 1e-4);
    }
    let zs = nums(e.at(&["realnvp", "zs"]).unwrap());
    let xs = nums(e.at(&["realnvp", "sample"]).unwrap());
    for (i, row) in zs.chunks(2).enumerate() {
        assert!(max_diff(&r.sample(row, None), &xs[i * 2..i * 2 + 2]) <= 1e-4);
    }
}

#[test]
fn latent_tools() {
    let a = vec![1.0, 0.0];
    let b = vec![0.0, 1.0];
    let m = modeldive_engine::gen::slerp(&a, &b, 0.5);
    assert!((m[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    let rows: Vec<Vec<f32>> = (0..200).map(|i| { let t = (i as f32 * 0.37).sin(); vec![3.0 * t, 0.1 * (i as f32 * 1.7).cos()] }).collect();
    let pc = modeldive_engine::gen::principal_directions(&rows, 2);
    assert!(pc[0].0[0].abs() > 0.99 && pc[0].1 > pc[1].1);
}
