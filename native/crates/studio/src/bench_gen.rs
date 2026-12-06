//! Benchmark suites for GANs and normalising flows. Speed: pictures per second (one core per
//! picture, the engine's thread pool inside). Flow bits per dimension: MNIST test digits from the
//! Hugging Face datasets-server (ylecun/mnist), area-averaged to the model's size; when the server
//! cannot be reached, the 32 bundled MNIST test digits (labelled as such); RealNVP: negative
//! log-likelihood of points from the two-moons distribution (synthetic). GAN quality: FID needs
//! an Inception network and thousands of pictures, so it is out of scope; no quality metric is
//! reported (a CLIP-space precision/recall would not mean much for 32-pixel digits).

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::gen::{Gen, Model};

use crate::bench::{fetch_rows, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};

pub const SUITES: [&str; 2] = ["Generation speed", "Flow bits per dimension"];

pub fn suites() -> Vec<(&'static str, String, String, bool)> {
    use crate::lang::mark;
    vec![
        (mark("SPEED"), SUITES[0].into(), tr("Pictures per second from seeds 0, 1, 2… (StyleGAN2 without truncation). FID is out of scope; no quality metric is given for GANs."), true),
        (mark("LIKELIHOOD"), SUITES[1].into(), tr("Flows: bits per dimension on MNIST test digits (datasets-server; 32 bundled digits offline), or RealNVP's negative log-likelihood on two-moons points."), true),
    ]
}

/// MNIST test digits as 28 × 28 grey values, from the datasets-server.
fn mnist_rows(n: usize, p: &Progress) -> Result<Vec<(Vec<u8>, i64)>, String> {
    let rows = fetch_rows("ylecun/mnist", "mnist", "test", n, p)?;
    let dir = crate::settings::dir().join("tmp").join(format!("bench-mnist-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if p.cancelled() {
            break;
        }
        p.set(i as f32 / rows.len().max(1) as f32, trf("Fetching picture {} of {}", &[&(i + 1), &rows.len()]));
        let Some(url) = r.at(&["image", "src"]).and_then(Json::as_str) else { continue };
        if let Some(img) = crate::bench_image::picture(url, &dir, i) {
            let grey: Vec<u8> = img.rgb.chunks(3).map(|c| ((c[0] + c[1] + c[2]) / 3.0).round().clamp(0.0, 255.0) as u8).collect();
            if img.width == 28 && img.height == 28 {
                out.push((grey, r.get("label").and_then(Json::as_i64).unwrap_or(-1)));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if out.is_empty() {
        return Err(tr("no picture could be fetched"));
    }
    Ok(out)
}

/// 28 × 28 → 16 × 16 by area averaging (as torch's `interpolate(mode="area")`), floored.
fn area16(d: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    for y in 0usize..16 {
        for x in 0usize..16 {
            let (y0, y1) = (y * 28 / 16, ((y + 1) * 28).div_ceil(16));
            let (x0, x1) = (x * 28 / 16, ((x + 1) * 28).div_ceil(16));
            let mut s = 0.0;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += d[yy * 28 + xx] as f32;
                }
            }
            out[y * 16 + x] = (s / ((y1 - y0) * (x1 - x0)) as f32).floor() as u8;
        }
    }
    out
}

fn moons(n: usize) -> Vec<[f32; 2]> {
    let mut rng = modeldive_engine::sd_rng::TorchGen::new(7);
    let u = rng.randn(n * 4);
    (0..n)
        .map(|i| {
            let t = (u[i * 4].abs() * 1.3).min(std::f32::consts::PI);
            let top = u[i * 4 + 1] > 0.0;
            let (x, y) = if top { (t.cos(), t.sin()) } else { (1.0 - t.cos(), 0.5 - t.sin()) };
            [((x + 0.05 * u[i * 4 + 2]) - 0.5) / 0.8, ((y + 0.05 * u[i * 4 + 3]) - 0.25) / 0.8]
        })
        .collect()
}

pub fn run(g: &Arc<Gen>, suite: &str, n: usize, prog: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let n = n.clamp(1, 2000);
    let mut metrics = Vec::new();
    let config;
    if suite == SUITES[1] {
        match &g.model {
            Model::Glow(gl) => {
                if gl.in_channel != 1 {
                    return Err(tr("Bits per dimension here uses MNIST digits; this Glow takes colour pictures."));
                }
                let (digits, source) = match mnist_rows(n, prog) {
                    Ok(d) => (d.into_iter().map(|(px, l)| (area16(&px), l)).collect::<Vec<_>>(), format!("ylecun/mnist/mnist/test rows 0–{}", n - 1)),
                    Err(e) if e == "stopped" => return Err(e),
                    Err(e) => (crate::mnist16::DIGITS.iter().zip(crate::mnist16::LABELS).take(n).map(|(d, l)| (d.to_vec(), l as i64)).collect(), trf("fallback: {} bundled MNIST test digits ({})", &[&n.min(32), &e.chars().take(60).collect::<String>()])),
                };
                let mut b = Vec::new();
                for (i, (d, label)) in digits.iter().enumerate() {
                    if prog.cancelled() {
                        break;
                    }
                    prog.set(i as f32 / digits.len() as f32, trf("Encoding digit {} of {}", &[&(i + 1), &digits.len()]));
                    let v = crate::views::gen_run::digit_bpd(g, d).unwrap_or(f64::NAN);
                    each(&Sample { prompt: format!("digit {i} (label {label})"), expected: String::new(), got: format!("{v:.3} bits/dim"), correct: true, score: v });
                    b.push(v);
                }
                let k = b.len().max(1) as f64;
                let mean = b.iter().sum::<f64>() / k;
                let sd = (b.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / k).sqrt();
                metrics.push(Metric::new("bits per dimension", mean, Some(sd / k.sqrt()), "bits/dim"));
                config = format!("{source}; 28×28 area-averaged to 16×16, 8-bit, n={}", b.len());
            }
            Model::RealNvp(r) => {
                let pts = moons(n);
                let mut nll = Vec::new();
                for (i, p) in pts.iter().enumerate() {
                    let v = -r.log_prob(p);
                    if i < 50 {
                        each(&Sample { prompt: format!("({:.2}, {:.2})", p[0], p[1]), expected: String::new(), got: format!("{v:.3} nats"), correct: true, score: v });
                    }
                    nll.push(v);
                }
                let k = nll.len() as f64;
                let mean = nll.iter().sum::<f64>() / k;
                metrics.push(Metric::new("negative log-likelihood", mean, None, "nats"));
                config = format!("synthetic two-moons points (seed 7, noise 0.05), n={}", nll.len());
            }
            _ => return Err(tr("Only normalising flows have an exact likelihood; GANs have none.")),
        }
    } else {
        let t = std::time::Instant::now();
        let mut done = 0usize;
        for i in 0..n.min(200) {
            if prog.cancelled() {
                break;
            }
            prog.set(i as f32 / n.min(200) as f32, trf("Picture {} of {}", &[&(i + 1), &n.min(200)]));
            let z = g.z_from_seed(i as u64);
            g.generate(&z, 1.0, 1.0).map_err(|e| e.to_string())?;
            done += 1;
        }
        let secs = t.elapsed().as_secs_f64();
        metrics.push(Metric::new("pictures per second", done as f64 / secs.max(1e-9), None, "pictures/s"));
        metrics.push(Metric::new("milliseconds per picture", secs * 1000.0 / done.max(1) as f64, None, "ms"));
        config = format!("seeds 0..{}, batch 1, {} threads", done.saturating_sub(1), modeldive_engine::linear::threads());
    }
    Ok(Run { suite: suite.into(), task: "generative".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples: Vec::new(), seconds: started.elapsed().as_secs_f64() })
}
