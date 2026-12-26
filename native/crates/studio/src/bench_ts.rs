//! Benchmark suites for time-series forecasters: MASE, sMAPE, CRPS (from samples, or from the
//! quantiles of Chronos-Bolt) and the coverage of the 80% interval, on rolling windows at the end
//! of ETTh1 (OT), the first M4-hourly series and the exchange-rate series, fetched from the Hugging
//! Face datasets-server (with retries, cached in the settings folder). When the server cannot be
//! reached, a bundled synthetic series is used and the run says it is not a real score. Plus
//! forecast speed.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::ts::{crps_quantiles, crps_samples, mase, smape, Forecaster, Table};

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{tr, trf};
use crate::views::forecast::Series;

/// The tests this file runs.
pub const NAMES: [&str; 5] = ["Practice series", "ETTh1 forecast", "M4 hourly forecast", "Exchange-rate forecast", "Forecast speed"];

/// One test case: history (one or more channels as a table), truth, seasonality.
struct Case {
    name: String,
    series: Series,
    truth: Vec<f32>,
    season: usize,
}

fn cached_rows(dataset: &str, config: &str, n: usize, p: &Progress) -> Result<Vec<Json>, String> {
    let file = crate::settings::dir().join(format!("bench-ts-{}-{config}-{n}.json", dataset.replace('/', "_")));
    if let Some(j) = std::fs::read_to_string(&file).ok().and_then(|t| Json::parse(&t).ok()) {
        if let Some(a) = j.as_array() {
            return Ok(a.to_vec());
        }
    }
    let rows = crate::bench::fetch_rows(dataset, config, "train", n, p)?;
    let _ = std::fs::create_dir_all(crate::settings::dir());
    let _ = std::fs::write(&file, Json::Array(rows.clone()).to_compact());
    Ok(rows)
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().map(|x| x as f32).unwrap_or(f32::NAN)).collect()).unwrap_or_default()
}

/// A table from named columns (time first when given).
fn table(time: Option<&[Json]>, cols: &[(&str, Vec<f32>)], upto: usize) -> Series {
    let mut names = Vec::new();
    let mut columns = Vec::new();
    if let Some(t) = time {
        names.push("timestamp".to_string());
        columns.push(t.iter().take(upto).map(|v| v.as_str().unwrap_or("").to_string()).collect());
    }
    for (n, v) in cols {
        names.push(n.to_string());
        columns.push(v.iter().take(upto).map(|x| x.to_string()).collect());
    }
    let tcol = time.map(|_| 0);
    let target = if time.is_some() { names.len() - cols.len() } else { 0 };
    Series { label: String::new(), path: None, table: Table { names, columns }, target, time: tcol }
}

fn cases(suite: &str, horizon: usize, n: usize, p: &Progress) -> Result<(Vec<Case>, bool), String> {
    if suite == "Practice series" {
        // Every other window from the hourly series (a day apart), the rest from the monthly one.
        let mut out = Vec::new();
        for k in 0..n.clamp(2, 24) {
            let (monthly, back) = (k % 2 == 1, k / 2 + 1);
            let s = Series::example(monthly);
            let (v, season) = (s.values(), if monthly { 12 } else { 24 });
            let h = horizon.min(season);
            let Some(at) = v.len().checked_sub(h + (back - 1) * season).filter(|a| *a > season * 4) else { continue };
            out.push(Case { name: if monthly { trf("Monthly series, first {} values", &[&at]) } else { trf("Hourly series, first {} values", &[&at]) }, truth: v[at..at + h].to_vec(), series: s.head(at), season });
        }
        return Ok((out, true));
    }
    let fetched: Result<Vec<Case>, String> = (|| {
        match suite {
            "ETTh1 forecast" => {
                let rows = cached_rows("autogluon/fev_datasets", "ETT_1H", 1, p)?;
                let r = rows.first().ok_or("no rows")?;
                let names = ["OT", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"];
                let cols: Vec<(&str, Vec<f32>)> = names.iter().map(|c| (*c, floats(r.get(c)))).collect();
                let len = cols[0].1.len();
                let time = r.get("timestamp").and_then(Json::as_array).map(|a| a.to_vec());
                let mut out = Vec::new();
                for k in 0..n.clamp(1, 50) {
                    let origin = len - horizon * (k + 1);
                    let mut s = table(time.as_deref(), &cols, origin);
                    s.target = s.table.find("OT").unwrap_or(s.target);
                    s.label = format!("ETTh1 OT ≤ {origin}");
                    out.push(Case { name: s.label.clone(), truth: cols[0].1[origin..origin + horizon].to_vec(), series: s, season: 24 });
                }
                Ok(out)
            }
            "M4 hourly forecast" | "Exchange-rate forecast" => {
                let (config, season, count) = if suite.starts_with("M4") { ("m4_hourly", 24, n.clamp(1, 100)) } else { ("exchange_rate", 1, n.clamp(1, 8)) };
                let rows = cached_rows("autogluon/chronos_datasets", config, count, p)?;
                Ok(rows
                    .iter()
                    .filter_map(|r| {
                        let v = floats(r.get("target"));
                        let len = v.len();
                        (len > horizon + 32).then(|| {
                            let time = r.get("timestamp").and_then(Json::as_array).map(|a| a.to_vec());
                            let mut s = table(time.as_deref(), &[("target", v.clone())], len - horizon);
                            s.label = r.get("id").and_then(Json::as_str).unwrap_or("?").to_string();
                            Case { name: s.label.clone(), truth: v[len - horizon..].to_vec(), series: s, season }
                        })
                    })
                    .collect())
            }
            _ => Err("unknown suite".into()),
        }
    })();
    match fetched {
        Ok(c) if !c.is_empty() => Ok((c, true)),
        _ => {
            // Bundled fallback: the synthetic hourly example, last `horizon` values held out.
            let s = Series::example(false);
            let len = s.table.rows();
            let v = s.values();
            Ok((vec![Case { name: tr("built-in synthetic series"), truth: v[len - horizon..].to_vec(), series: s.head(len - horizon), season: 24 }], false))
        }
    }
}

pub fn run(m: &Arc<Forecaster>, suite: &str, n: usize, prog: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let dataset_h = match suite {
        "Practice series" => 24,
        "M4 hourly forecast" => 48,
        "Exchange-rate forecast" => 30,
        _ => 96,
    };
    let horizon = dataset_h.min(m.max_horizon());
    let samples = 100;
    if suite == "Forecast speed" {
        let s = Series::example(false);
        let k = n.clamp(1, 50);
        let t0 = std::time::Instant::now();
        for i in 0..k {
            if prog.cancelled() {
                break;
            }
            prog.set(i as f32 / k as f32, format!("{}/{k}", i + 1));
            crate::views::forecast::run(m, &s, m.prediction_length(), 20, i as u64, None, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
        }
        let secs = t0.elapsed().as_secs_f64();
        let metrics = vec![Metric::new("forecasts per second", k as f64 / secs.max(1e-9), None, "/s"), Metric::new("milliseconds per forecast", secs * 1000.0 / k as f64, None, "ms")];
        return Ok(Run { suite: suite.into(), task: "forecast".into(), model: String::new(), when: crate::bench::now_string(), config: format!("built-in hourly series, horizon {}, 20 samples, {k} runs", m.prediction_length()), metrics, samples: Vec::new(), seconds: started.elapsed().as_secs_f64() });
    }
    let (cases, real) = cases(suite, horizon, n, prog)?;
    let (mut mases, mut smapes, mut crpss, mut covered, mut total) = (Vec::new(), Vec::new(), Vec::new(), 0usize, 0usize);
    let mut probabilistic = false;
    for (i, c) in cases.iter().enumerate() {
        if prog.cancelled() {
            break;
        }
        prog.set(i as f32 / cases.len() as f32, format!("{} ({}/{})", c.name, i + 1, cases.len()));
        let f = crate::views::forecast::run(m, &c.series, horizon, samples, i as u64, None, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
        let point = f.point_forecast();
        let h = horizon.min(point.len()).min(c.truth.len());
        let hist = c.series.values();
        let ms = mase(&hist, &c.truth[..h], &point[..h], c.season);
        let sm = smape(&c.truth[..h], &point[..h]);
        let scale = c.truth[..h].iter().map(|v| v.abs() as f64).sum::<f64>() / h.max(1) as f64;
        let crps: f64 = if !f.direct_quantiles.is_empty() {
            (0..h).map(|t| crps_quantiles(&f.direct_quantiles.iter().map(|(q, v)| (*q, v[t])).collect::<Vec<_>>(), c.truth[t])).sum::<f64>() / h as f64
        } else {
            (0..h).map(|t| crps_samples(&mut f.step_values(t), c.truth[t])).sum::<f64>() / h as f64
        };
        let (lo, hi) = (f.quantiles(0.1), f.quantiles(0.9));
        if !f.point {
            probabilistic = true;
            covered += (0..h).filter(|&t| c.truth[t] >= lo[t] && c.truth[t] <= hi[t]).count();
            total += h;
        }
        each(&Sample { prompt: c.name.clone(), expected: format!("{:.3} … {:.3}", c.truth[0], c.truth[h - 1]), got: format!("{:.3} … {:.3} (MASE {ms:.3})", point[0], point[h - 1]), correct: ms.is_finite() && ms < 1.0, score: ms });
        if ms.is_finite() {
            mases.push(ms);
        }
        smapes.push(sm);
        crpss.push(crps / scale.max(1e-9));
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let sd = |v: &[f64]| { let m = mean(v); (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt() };
    let mut metrics = vec![
        Metric::new("MASE", mean(&mases), Some(sd(&mases)), ""),
        Metric::new("sMAPE", mean(&smapes), Some(sd(&smapes)), "%"),
        Metric::new(if probabilistic { "CRPS ÷ mean |y|" } else { "CRPS ÷ mean |y| (point forecast: = MAE)" }, mean(&crpss), Some(sd(&crpss)), ""),
    ];
    if probabilistic {
        metrics.push(Metric::new("coverage of the 80% interval", 100.0 * covered as f64 / total.max(1) as f64, None, "%"));
    }
    let src = if suite == "Practice series" { format!("n={} practice series", cases.len()) } else if real { format!("{} windows/series from the HF datasets-server", cases.len()) } else { tr("made-up series that come with the app, not a real score") };
    Ok(Run { suite: suite.into(), task: "forecast".into(), model: String::new(), when: crate::bench::now_string(), config: format!("{src}; horizon {horizon}; {samples} samples; median as the point forecast"), metrics, samples: Vec::new(), seconds: started.elapsed().as_secs_f64() })
}
