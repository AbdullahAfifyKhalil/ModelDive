//! Every scikit-learn estimator that predicts (fixtures/classic, made by make.py): the labels and
//! scores match scikit-learn's own, and damaged copies never panic.

use modeldive_core::Json;
use modeldive_engine::graph::{Flow, Network, Tensor};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn models() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/classic");
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "joblib")).collect();
    out.sort();
    out
}

fn table(j: &Json) -> Vec<Vec<f64>> {
    j.as_array().unwrap_or(&[]).iter().map(|r| r.as_array().unwrap_or(&[]).iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()).collect()
}

fn run(model: &Path, rows: &[Vec<f64>]) -> Result<Vec<Tensor>, String> {
    let net = Network::open(model).map_err(|e| e.0)?;
    let data = rows.iter().flatten().map(|&v| v as f32).collect();
    let input = net.inputs.first().map(|i| i.name.clone()).ok_or("no input")?;
    let end = Instant::now() + Duration::from_secs(20);
    let out = net.run(vec![(input, Tensor::new(vec![rows.len(), rows[0].len()], data))], &mut |_| if Instant::now() > end { Flow::Stop } else { Flow::Continue }).map_err(|e| e.0)?;
    Ok(net.outputs.iter().filter_map(|o| out.get(&o.name).map(|t| (**t).clone())).collect())
}

fn near(got: f32, want: f64, size: f64) -> bool {
    got.is_nan() && want.is_nan() || (got as f64 - want).abs() <= 2e-4 * size.max(1.0)
}

#[test]
fn every_estimator_answers_like_scikit_learn() {
    let (mut wrong, mut checked) = (Vec::new(), 0);
    for m in models() {
        let name = m.file_stem().unwrap().to_string_lossy().into_owned();
        let want = Json::parse(&std::fs::read_to_string(m.with_extension("json")).unwrap()).unwrap();
        let rows = table(want.get("rows").unwrap());
        let out = match run(&m, &rows) {
            Ok(o) => o,
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        };
        let labels = want.get("label").and_then(Json::as_array).unwrap();
        if let Some(text) = out[0].as_strings() {
            if !text.iter().map(String::as_str).eq(labels.iter().filter_map(Json::as_str)) {
                wrong.push(format!("{name}: labels {text:?}"));
            }
        } else {
            let w: Vec<f64> = labels.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect();
            let size = w.iter().map(|v| v.abs()).fold(0.0, f64::max);
            if w.len() != out[0].data.len() || !out[0].data.iter().zip(&w).all(|(g, w)| near(*g, *w, size)) {
                wrong.push(format!("{name}: {:?} instead of {w:?}", out[0].data));
            }
        }
        if let (Some(scores), Some(got)) = (want.get("scores").filter(|s| s.as_array().is_some()), out.get(1)) {
            let w = table(scores);
            let width = got.data.len() / rows.len();
            let size = w.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
            for (r, w) in w.iter().enumerate() {
                let g = &got.data[r * width..(r + 1) * width];
                // One column (two classes) is the last of ours.
                let g = if w.len() == 1 { &g[width - 1..] } else { g };
                if g.len() != w.len() || !g.iter().zip(w).all(|(g, w)| near(*g, *w, size)) {
                    wrong.push(format!("{name}: scores of row {r}: {g:?} instead of {w:?}"));
                    break;
                }
            }
        }
        checked += 1;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(checked >= 110, "only {checked} estimators checked");
}

#[test]
fn damaged_models_do_not_panic() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("classic");
    std::fs::create_dir_all(&dir).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for m in models() {
        let want = Json::parse(&std::fs::read_to_string(m.with_extension("json")).unwrap()).unwrap();
        let rows = table(want.get("rows").unwrap());
        // The pickle inside, so that damage reaches the fitted values and not the compression.
        let packed = std::fs::read(&m).unwrap();
        let bytes = modeldive_core::readers::inflate::inflate_max(&packed[2..], packed.len() * 4, 1 << 26).unwrap();
        let target = dir.join(m.file_stem().unwrap()).with_extension("pkl");
        for _ in 0..12 {
            let mut b = bytes.clone();
            for _ in 0..3 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = seed as usize % b.len();
                b[at] ^= 1 << (seed >> 61);
            }
            std::fs::write(&target, &b).unwrap();
            let _ = run(&target, &rows[..2]);
        }
        // Rows of the wrong width.
        let _ = run(&m, &[vec![1.0; 2]]);
    }
}
