//! Time-series forecasters against transformers on tiny random-weight models
//! (`research/test-models/make_runners15.py`).

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::inspect::Flow;
use modeldive_engine::ts::{Forecaster, Input, Options, Runner};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners15")
}

fn expected() -> Json {
    Json::parse(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap()
}

fn nums(j: &Json) -> Vec<f32> {
    j.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

fn rows(j: &Json) -> Vec<Vec<f32>> {
    j.as_array().unwrap().iter().map(nums).collect()
}

fn input(e: &Json) -> Input {
    Input {
        channels: rows(e.get("channels").unwrap()),
        time_features: e.get("time_features").map(rows),
        static_categorical: e.get("static_categorical").map(|v| nums(v).into_iter().map(|x| x as usize).collect()).unwrap_or_default(),
        static_real: e.get("static_real").map(nums).unwrap_or_default(),
    }
}

fn close(a: f32, b: f32, tol: f32, what: &str) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{what}: {a} vs {b}");
}

#[test]
fn patchtst_matches_transformers() {
    let exp = expected();
    for name in ["patchtst_dist", "patchtst_point"] {
        let e = exp.get(name).unwrap();
        let m = Forecaster::open(&dir().join(name)).unwrap();
        let Runner::PatchTst(p) = &m.runner else { panic!() };
        let inp = input(e);
        for ch in 0..p.channels {
            let f = p.forecast(&inp, &Options { horizon: p.prediction, samples: 1, channel: ch, ..Default::default() }, &mut |_| Flow::Continue).unwrap();
            close(f.loc, nums(e.get("loc").unwrap())[ch], 1e-4, "loc");
            close(f.scale, nums(e.get("scale").unwrap())[ch], 1e-4, "scale");
            if let Some(pt) = e.get("point") {
                for (a, b) in f.samples[0].iter().zip(&rows(pt)[ch]) {
                    close(*a, *b, 1e-4, &format!("{name} point ch{ch}"));
                }
            } else {
                let params: Vec<Vec<Vec<f32>>> = e.get("params").unwrap().as_array().unwrap().iter().map(rows).collect();
                for (t, d) in f.dists.iter().enumerate() {
                    for a in 0..3 {
                        close(d.p[a], params[a][ch][t], 1e-4, &format!("{name} param {a} ch{ch} step {t}"));
                    }
                }
            }
        }
    }
}

#[test]
fn tst_informer_autoformer_match_transformers() {
    let exp = expected();
    for name in ["tst_studentt", "tst_normal", "informer_prob", "informer_full", "autoformer"] {
        let e = exp.get(name).unwrap();
        let m = Forecaster::open(&dir().join(name)).unwrap();
        let Runner::Tst(t) = &m.runner else { panic!() };
        let inp = input(e);
        let fut = rows(e.get("future").unwrap());
        let d = t.forced(&inp, Some(&fut)).unwrap();
        let params = rows(e.get("params").unwrap());
        let (loc, scale) = (e.get("loc").unwrap().as_f64().unwrap() as f32, e.get("scale").unwrap().as_f64().unwrap() as f32);
        for (s, dist) in d.iter().enumerate() {
            if dist.kind != modeldive_engine::ts::DistKind::NegativeBinomial {
                close(dist.loc, loc, 1e-4, &format!("{name} loc"));
                close(dist.scale, scale, 1e-4, &format!("{name} scale"));
            }
            for (a, p) in params.iter().enumerate() {
                close(dist.p[a], p[s], 1e-4, &format!("{name} param {a} step {s}"));
            }
        }
        if let Some(g) = e.get("gen_quantiles") {
            let f = m.forecast(&inp, &Options { horizon: t.prediction, samples: 4000, seed: 1, ..Default::default() }).unwrap();
            let spread: Vec<f32> = nums(g.get("0.9").unwrap()).iter().zip(nums(g.get("0.1").unwrap())).map(|(a, b)| a - b).collect();
            for q in ["0.1", "0.5", "0.9"] {
                let ours = f.quantiles(q.parse().unwrap());
                for (s, (a, b)) in ours.iter().zip(nums(g.get(q).unwrap())).enumerate() {
                    assert!((a - b).abs() <= 0.08 * spread[s], "{name} q{q} step {s}: {a} vs {b} (spread {})", spread[s]);
                }
            }
        }
    }
}

#[test]
fn chronos_tokens_logits_and_samples() {
    let exp = expected();
    let e = exp.get("chronos").unwrap();
    let m = Forecaster::open(&dir().join("chronos")).unwrap();
    let Runner::Chronos(c) = &m.runner else { panic!() };
    let inp = input(e);
    let t = c.tokenize(&inp.channels[0]);
    let want: Vec<u32> = nums(e.get("ids").unwrap()).into_iter().map(|v| v as u32).collect();
    assert_eq!(t.ids, want, "token ids");
    close(t.scale, e.get("scale").unwrap().as_f64().unwrap() as f32, 1e-6, "scale");
    let dec: Vec<u32> = nums(e.get("decoder").unwrap()).into_iter().map(|v| v as u32).collect();
    let l = c.forced_logits(&t.ids, &dec).unwrap();
    let want = nums(e.get("logits").unwrap());
    let worst = l.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let range = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    eprintln!("chronos logits: max |diff| {worst:.2e} over max |logit| {range:.2}");
    assert!(worst <= 1e-4 * range.max(1.0), "logits differ by {worst}");
    let f = m.forecast(&inp, &Options { horizon: c.prediction, samples: 4000, seed: 3, ..Default::default() }).unwrap();
    let g = e.get("gen_quantiles").unwrap();
    let spread: Vec<f32> = nums(g.get("0.9").unwrap()).iter().zip(nums(g.get("0.1").unwrap())).map(|(a, b)| a - b).collect();
    for q in ["0.1", "0.5", "0.9"] {
        for (s, (a, b)) in f.quantiles(q.parse().unwrap()).iter().zip(nums(g.get(q).unwrap())).enumerate() {
            assert!((a - b).abs() <= 0.08 * spread[s].max(1e-3) + 1e-3, "chronos q{q} step {s}: {a} vs {b}");
        }
    }
}

#[test]
fn bolt_matches_port() {
    let exp = expected();
    let e = exp.get("bolt").unwrap();
    let m = Forecaster::open(&dir().join("bolt")).unwrap();
    let Runner::Bolt(b) = &m.runner else { panic!() };
    let (q, _, _, _, _, _) = b.window(&input(e).channels[0], false).unwrap();
    for (a, r) in q.iter().zip(rows(e.get("quantiles").unwrap())) {
        for (x, y) in a.iter().zip(r) {
            close(*x, y, 1e-4, "bolt quantile");
        }
    }
}

#[test]
fn metrics_and_time_features() {
    use modeldive_engine::ts::*;
    let mut s = vec![1.0, 2.0, 3.0, 4.0];
    // CRPS of an ensemble equals the energy form.
    let c = crps_samples(&mut s, 2.5);
    assert!((c - (1.0 - 0.5 * 1.25)).abs() < 1e-9, "{c}");
    assert!((smape(&[1.0, 2.0], &[1.0, 2.0])).abs() < 1e-12);
    let st = Stamp::parse("2016-07-01 13:00").unwrap();
    assert_eq!(st.weekday(), 4); // Friday
    assert_eq!(Freq::infer(&[st, Freq::Hourly.next(st)]), Some(Freq::Hourly));
    assert_eq!(Freq::Monthly.next(Stamp::parse("1979-01-31").unwrap()).day, 28);
}
