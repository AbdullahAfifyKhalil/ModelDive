//! Tests for networks on tables (and any other network that runs): how many labelled rows they get
//! right, or how far they miss a number; how much of that is left when the inputs are noisy; and
//! rows a second. When the table is the one a network was trained on here, only the rows kept
//! apart from its training are scored: their averages give the split away.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::graph::{Flow, Network, Tensor};
use modeldive_engine::train::params::Rng;

use crate::bench::{now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::{mark, tr, trf};

pub const SUITES: [&str; 3] = [mark("Labelled table"), mark("Noise"), mark("Network speed")];

/// Noise added to the inputs, in spreads (standard deviations) of each column.
const NOISE: [f64; 7] = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0];

pub enum Truth {
    Classes(Vec<String>),
    Numbers(Vec<f64>),
}

/// The rows of a file that a network can be tested on.
pub struct Labelled {
    pub rows: Vec<Vec<f32>>,
    pub columns: Vec<String>,
    pub target: String,
    pub truth: Truth,
    /// Rows without a value where one is needed.
    pub left_out: usize,
    /// The file is the one it learned from, and only the rows it never saw are here.
    pub held_back: bool,
}

fn list(prep: Option<&Json>, key: &str) -> Vec<String> {
    prep.and_then(|p| p.get(key)).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(String::from).collect()
}

fn width_of(net: &Network) -> Option<usize> {
    let p = net.inputs.first()?;
    (p.dims.len() == 2).then(|| p.dims[1]).flatten().or((!net.feature_names.is_empty()).then_some(net.feature_names.len()))
}

/// Whether this network takes a row of numbers.
pub fn takes_rows(net: &Network) -> bool {
    net.inputs.len() == 1 && (width_of(net).is_some() || net.inputs[0].dims.len() == 2)
}

/// The practice table, when it has the columns this network learned from.
pub fn practice_fits(net: &Network) -> bool {
    let cols = ["petal_length_cm", "petal_width_cm", "stem_height_cm", "leaves"];
    !net.feature_names.is_empty() && net.feature_names.iter().all(|n| cols.contains(&n.as_str()))
}

fn cell(v: Option<&Json>) -> Option<String> {
    let v = v?;
    let s = v.as_str().map(|s| s.trim().to_string()).unwrap_or_else(|| if v.is_null() { String::new() } else { v.to_compact() });
    (!s.is_empty()).then_some(s)
}

fn number(v: Option<&Json>) -> Option<f64> {
    v?.as_f64().or_else(|| v?.as_bool().map(|b| f64::from(u8::from(b)))).or_else(|| v?.as_str()?.trim().parse().ok()).filter(|v| v.is_finite())
}

/// Read a labelled table for a network. `prep` is what its training kept (columns, answer, averages).
pub fn read(net: &Network, prep: Option<&Json>, path: &str) -> Result<Labelled, String> {
    let all = crate::train_job::read_rows(std::path::Path::new(path), 100_000).map_err(|e| e.to_string())?;
    let Some(first) = all.first() else { return Err(tr("The file has no rows.")) };
    let have: Vec<String> = first.as_object().map(|o| o.iter().map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    let given = prep.and_then(|p| p.get("target")).and_then(Json::as_str).filter(|t| have.iter().any(|h| h == t)).map(String::from);
    let mut columns = if net.feature_names.is_empty() { list(prep, "features") } else { net.feature_names.clone() };
    let target = match given {
        Some(t) => t,
        None => {
            // The answer: a usual name for it, else the last column the network does not read.
            let free = |c: &&String| !columns.contains(c);
            let named = ["label", "class", "target", "y", "species", "flower"];
            have.iter().filter(free).find(|c| named.contains(&c.to_ascii_lowercase().as_str())).or_else(|| have.iter().rev().find(free)).cloned().ok_or_else(|| tr("The table has no column with the answer."))?
        }
    };
    if columns.is_empty() {
        let w = width_of(net);
        columns = have.iter().filter(|c| **c != target && all.iter().take(200).filter(|r| number(r.get(c)).is_some()).count() * 2 > all.len().min(200)).cloned().collect();
        if let Some(w) = w.filter(|w| *w != columns.len()) {
            return Err(trf("This network reads {} numbers in each row; the table has {} columns of numbers beside the answer.", &[&w, &columns.len()]));
        }
    } else if let Some(c) = columns.iter().find(|c| !have.contains(c)) {
        return Err(trf("The table has no column \"{}\", which this network needs. Its columns are: {}", &[c, &have.join(", ")]));
    }
    let (mut rows, mut answers) = (Vec::new(), Vec::new());
    for r in &all {
        let x: Option<Vec<f32>> = columns.iter().map(|c| number(r.get(c)).map(|v| v as f32)).collect();
        if let (Some(x), Some(a)) = (x, cell(r.get(&target))) {
            rows.push(x);
            answers.push(a);
        }
    }
    if rows.len() < 2 {
        return Err(trf("Fewer than two rows have every number and a value in \"{}\".", &[&target]));
    }
    let left_out = all.len() - rows.len();
    let held = learned_from(prep, &rows);
    if let Some(h) = &held {
        (rows, answers) = (h.iter().map(|&i| rows[i].clone()).collect(), h.iter().map(|&i| answers[i].clone()).collect());
    }
    let nums: Vec<f64> = answers.iter().filter_map(|a| a.parse().ok()).collect();
    let regress = match prep {
        Some(p) => p.get("target_mean").is_some(),
        None => net.outputs.len() < 2 && net.labels.is_empty() && nums.len() == answers.len() && nums.iter().any(|v| v.fract() != 0.0),
    };
    let truth = if regress {
        if nums.len() != answers.len() {
            return Err(trf("\"{}\" must hold numbers: this network predicts an amount.", &[&target]));
        }
        Truth::Numbers(nums)
    } else {
        Truth::Classes(answers)
    };
    Ok(Labelled { rows, columns, target, truth, left_out, held_back: held.is_some() })
}

/// The rows training kept apart, when these are the rows it learned from. Its averages were taken
/// over the training rows only, so a split whose averages are the same is the split it used.
pub fn learned_from(prep: Option<&Json>, rows: &[Vec<f32>]) -> Option<Vec<usize>> {
    let mean: Vec<f64> = prep?.get("mean")?.as_array()?.iter().filter_map(Json::as_f64).collect();
    let n = rows.len();
    if mean.is_empty() || rows[0].len() != mean.len() || n < 10 {
        return None;
    }
    for val in [0.1f32, 0.2, 0.15, 0.25, 0.3, 0.05] {
        for seed in 0..20 {
            let (train, held) = crate::train_job::split(n, val, seed);
            if held.is_empty() {
                continue;
            }
            let same = mean.iter().enumerate().all(|(c, m)| {
                let own = train.iter().map(|&i| f64::from(rows[i][c])).sum::<f64>() / train.len() as f64;
                (own - m).abs() <= 1e-6 * m.abs().max(1.0)
            });
            if same {
                return Some(held);
            }
        }
    }
    None
}

/// What the network says for each row: a class, or a number, with how sure it is.
enum Said {
    Class(String, f64),
    Number(f64),
}

fn say(net: &Network, rows: &[Vec<f32>], names: &[String]) -> Result<Vec<Said>, String> {
    let (n, w) = (rows.len(), rows[0].len());
    let port = &net.inputs[0].name;
    let mut out = Vec::with_capacity(n);
    // A file may fix the batch at one row.
    let batch = match net.inputs[0].dims.first() { Some(Some(b)) => (*b).max(1), _ => 256 };
    for part in rows.chunks(batch) {
        let k = part.len();
        let r = net.run(vec![(port.clone(), Tensor::new(vec![k, w], part.concat()))], &mut |_| Flow::Continue).map_err(|e| e.to_string())?;
        let get = |i: usize| net.outputs.get(i).and_then(|o| r.get(&o.name));
        let first = get(0).ok_or_else(|| tr("The network gave no answer."))?;
        let shares = get(1).filter(|t| t.data.len() >= k && t.data.len() % k == 0);
        let share = |i: usize| shares.map_or(1.0, |t| { let c = t.data.len() / k; f64::from(t.data[i * c..(i + 1) * c].iter().copied().fold(0.0, f32::max)) });
        if let Some(s) = first.as_strings().filter(|s| s.len() == k) {
            out.extend(s.iter().enumerate().map(|(i, s)| Said::Class(s.clone(), share(i))));
        } else if first.data.len() == k && (shares.is_some() || !net.labels.is_empty()) {
            let word = |v: f32| net.labels.get(v.max(0.0) as usize).cloned().unwrap_or_else(|| format!("{v}"));
            out.extend(first.data.iter().enumerate().map(|(i, &v)| Said::Class(word(v), share(i))));
        } else if first.data.len() == k {
            out.extend(first.data.iter().map(|&v| Said::Number(f64::from(v))));
        } else {
            // One score per class: the largest wins.
            let c = first.data.len() / k;
            let labels = if net.labels.len() == c { &net.labels } else { names };
            for i in 0..k {
                let row = &first.data[i * c..(i + 1) * c];
                let best = modeldive_engine::inspect::argmax(row) as usize;
                let p = modeldive_engine::model::softmax_vec(row)[best];
                out.push(Said::Class(if labels.len() == c { labels[best].clone() } else { best.to_string() }, f64::from(p)));
            }
        }
    }
    Ok(out)
}

fn same(a: &str, b: &str) -> bool {
    a == b || matches!((a.parse::<f64>(), b.parse::<f64>()), (Ok(x), Ok(y)) if x == y)
}

/// (share of the largest class, mean of the shares right in each class, mean F1), in percent.
pub fn class_scores(truth: &[String], said: &[String]) -> (f64, f64, f64) {
    let mut names: Vec<&String> = truth.iter().collect();
    names.sort();
    names.dedup();
    let (mut most, mut recall, mut f1) = (0usize, 0.0, 0.0);
    for c in &names {
        let n = truth.iter().filter(|t| t == c).count();
        let hit = truth.iter().zip(said).filter(|(t, s)| t == c && same(t, s)).count();
        let called = said.iter().filter(|s| same(c, s)).count();
        most = most.max(n);
        recall += hit as f64 / n as f64;
        f1 += 2.0 * hit as f64 / (n + called) as f64;
    }
    let k = names.len().max(1) as f64;
    (100.0 * most as f64 / truth.len().max(1) as f64, 100.0 * recall / k, 100.0 * f1 / k)
}

fn words(columns: &[String], row: &[f32]) -> String {
    columns.iter().zip(row).map(|(c, v)| format!("{c} {}", modeldive_ui::charts::fmt(*v))).collect::<Vec<_>>().join(", ")
}

fn spreads(rows: &[Vec<f32>]) -> Vec<f64> {
    let n = rows.len() as f64;
    (0..rows[0].len())
        .map(|c| {
            let m = rows.iter().map(|r| f64::from(r[c])).sum::<f64>() / n;
            (rows.iter().map(|r| (f64::from(r[c]) - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt()
        })
        .collect()
}

pub fn run(net: &Arc<Network>, prep: Option<&Json>, suite: &str, path: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let done = |task: String, config: String, metrics, samples| Run { suite: suite.into(), task, model: String::new(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() };
    if suite == SUITES[2] {
        let (task, config, metrics) = speed(net, n, p)?;
        return Ok(done(task, config, metrics, Vec::new()));
    }
    if path.trim().is_empty() {
        return Err(tr("Choose a table with the answers first."));
    }
    if !takes_rows(net) {
        return Err(tr("This network does not take rows of numbers, so a table cannot be scored. Its speed can still be measured."));
    }
    p.set(0.0, tr("Reading the table"));
    let mut t = read(net, prep, path)?;
    t.rows.truncate(n.max(2));
    match &mut t.truth {
        Truth::Classes(v) => v.truncate(n.max(2)),
        Truth::Numbers(v) => v.truncate(n.max(2)),
    }
    let file = std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let config = format!("n={} answer={}{}{}", t.rows.len(), t.target, if t.held_back { " rows-kept-apart" } else { "" }, if t.left_out > 0 { format!(" left-out={}", t.left_out) } else { String::new() });
    let mut names: Vec<String> = if let Truth::Classes(v) = &t.truth { v.clone() } else { Vec::new() };
    names.sort();
    names.dedup();
    if suite == SUITES[1] {
        let Truth::Classes(truth) = &t.truth else { return Err(tr("The noise test counts right answers, so it needs a network that names classes.")) };
        let sd = spreads(&t.rows);
        let mut metrics = Vec::new();
        for (i, k) in NOISE.iter().enumerate() {
            if p.cancelled() {
                return Err("stopped".into());
            }
            p.set(i as f32 / NOISE.len() as f32, trf("Noise of {} spreads", &[k]));
            // Every row several times, so that chance in the noise evens out.
            let (mut right, mut asked) = (0usize, 0usize);
            for round in 0..if *k == 0.0 { 1 } else { 10 } {
                let mut rng = Rng::new(1000 + round);
                let rows: Vec<Vec<f32>> = t.rows.iter().map(|r| r.iter().zip(&sd).map(|(v, s)| v + (rng.normal() as f64 * k * s) as f32).collect()).collect();
                let said = say(net, &rows, &names)?;
                right += said.iter().zip(truth).filter(|(s, t)| matches!(s, Said::Class(c, _) if same(c, t))).count();
                asked += rows.len();
            }
            let a = right as f64 / asked as f64;
            metrics.push(Metric::new(&format!("noise {k}"), a * 100.0, Some((a * (1.0 - a) / t.rows.len() as f64).sqrt() * 100.0), "%"));
        }
        metrics.push(Metric::new("chance", class_scores(truth, truth).0, None, "%"));
        return Ok(done(file, config, metrics, Vec::new()));
    }
    let said = say(net, &t.rows, &names)?;
    let mut samples = Vec::with_capacity(said.len());
    let metrics = match &t.truth {
        Truth::Classes(truth) => {
            let got: Vec<String> = said.iter().map(|s| match s { Said::Class(c, _) => c.clone(), Said::Number(v) => format!("{}", v.round()) }).collect();
            for (i, s) in said.iter().enumerate() {
                let score = if let Said::Class(_, p) = s { *p } else { 0.0 };
                let s = Sample { prompt: words(&t.columns, &t.rows[i]), expected: truth[i].clone(), got: got[i].clone(), correct: same(&truth[i], &got[i]), score };
                each(&s);
                samples.push(s);
            }
            let a = samples.iter().filter(|s| s.correct).count() as f64 / samples.len() as f64;
            let (most, balanced, f1) = class_scores(truth, &got);
            vec![Metric::new("accuracy", a * 100.0, Some((a * (1.0 - a) / samples.len() as f64).sqrt() * 100.0), "%"), Metric::new("balanced accuracy", balanced, None, "%"), Metric::new("macro F1", f1, None, "%"), Metric::new("chance", most, None, "%")]
        }
        Truth::Numbers(truth) => {
            let got: Vec<f64> = said.iter().map(|s| if let Said::Number(v) = s { *v } else { f64::NAN }).collect();
            if got.iter().any(|v| !v.is_finite()) {
                return Err(tr("The network answered with something that is not a number."));
            }
            let k = truth.len() as f64;
            let mean = truth.iter().sum::<f64>() / k;
            let base = truth.iter().map(|t| (t - mean).abs()).sum::<f64>() / k;
            let miss: Vec<f64> = truth.iter().zip(&got).map(|(t, g)| (t - g).abs()).collect();
            for (i, m) in miss.iter().enumerate() {
                let s = Sample { prompt: words(&t.columns, &t.rows[i]), expected: crate::bench_read::few(truth[i]), got: crate::bench_read::few(got[i]), correct: *m <= base, score: *m };
                each(&s);
                samples.push(s);
            }
            let mae = miss.iter().sum::<f64>() / k;
            let sd = (miss.iter().map(|m| (m - mae).powi(2)).sum::<f64>() / (k - 1.0).max(1.0)).sqrt();
            let sq = miss.iter().map(|m| m * m).sum::<f64>();
            let total = truth.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
            vec![Metric::new("average miss", mae, Some(sd / k.sqrt()), ""), Metric::new("RMSE", (sq / k).sqrt(), None, ""), Metric::new("share of the spread explained", 100.0 * (1.0 - sq / total.max(1e-300)), None, "%"), Metric::new("always the average", base, None, "")]
        }
    };
    Ok(done(file, config, metrics, samples))
}

/// Runs of one row and of a batch, on middling numbers.
fn speed(net: &Arc<Network>, n: usize, p: &Progress) -> Result<(String, String, Vec<Metric>), String> {
    let free = net.inputs.first().is_some_and(|i| i.dims.first() == Some(&None));
    let feeds = |batch: usize| -> Vec<(String, Tensor)> {
        net.inputs
            .iter()
            .map(|port| {
                let mut dims = port.concrete(8);
                if let Some(d) = dims.first_mut().filter(|_| port.dims.first() == Some(&None)) {
                    *d = batch;
                }
                if dims.len() == 2 && port.dims[1].is_none() && !net.feature_names.is_empty() {
                    dims[1] = net.feature_names.len();
                }
                let k = dims.iter().product::<usize>();
                (port.name.clone(), Tensor::new(dims, (0..k).map(|i| if port.integer { 1.0 } else { (i % 7) as f32 / 7.0 }).collect()))
            })
            .collect()
    };
    let once = |f: &[(String, Tensor)]| -> Result<f64, String> {
        let f = f.to_vec();
        let t = std::time::Instant::now();
        net.run(f, &mut |_| Flow::Continue).map_err(|e| e.to_string())?;
        Ok(t.elapsed().as_secs_f64())
    };
    let one = feeds(1);
    p.set(0.1, tr("One row at a time"));
    once(&one)?;
    let mut waits = Vec::new();
    let begin = std::time::Instant::now();
    while waits.len() < n.clamp(20, 2000) && (waits.len() < 5 || begin.elapsed().as_secs_f64() < 1.5) {
        if p.cancelled() {
            return Err("stopped".into());
        }
        waits.push(once(&one)?);
    }
    waits.sort_by(f64::total_cmp);
    let at = |q: f64| waits[((waits.len() - 1) as f64 * q).round() as usize];
    let single = waits.len() as f64 / waits.iter().sum::<f64>().max(1e-12);
    let mut metrics = Vec::new();
    const BATCH: usize = 64;
    if free {
        p.set(0.6, trf("{} rows at once", &[&BATCH]));
        let many = feeds(BATCH);
        once(&many)?;
        let (mut runs, begin) = (0usize, std::time::Instant::now());
        while runs < 3 || runs < 2000 && begin.elapsed().as_secs_f64() < 1.0 {
            if p.cancelled() {
                return Err("stopped".into());
            }
            once(&many)?;
            runs += 1;
        }
        metrics.push(Metric::new("rows per second", (runs * BATCH) as f64 / begin.elapsed().as_secs_f64().max(1e-12), None, "/s"));
    }
    metrics.push(Metric::new("one at a time", single, None, "/s"));
    metrics.push(Metric::new("one row p50", at(0.5) * 1000.0, None, "ms"));
    metrics.push(Metric::new("one row p95", at(0.95) * 1000.0, None, "ms"));
    Ok((if free { trf("{} rows at once", &[&BATCH]) } else { tr("One row at a time") }, format!("runs={} threads={}", waits.len(), modeldive_engine::pool::size()), metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network that answers y = 2a + b + 1.
    fn line() -> Network {
        use modeldive_engine::graph::{Family, Node, Port};
        let port = |n: &str, w: usize| Port { name: n.into(), dims: vec![None, Some(w)], integer: false };
        Network {
            nodes: vec![Node::new("y", "Gemm", &["X", "w", "b"], &["y"], Json::object())],
            weights: [("w", Tensor::new(vec![2, 1], vec![2.0, 1.0])), ("b", Tensor::new(vec![1], vec![1.0]))].into_iter().map(|(n, t)| (n.to_string(), Arc::new(t))).collect(),
            inputs: vec![port("X", 2)],
            outputs: vec![port("y", 1)],
            family: Family::Mlp,
            params: 3,
            census: Vec::new(),
            origin: String::new(),
            labels: Vec::new(),
            feature_names: Vec::new(),
            vocab: Vec::new(),
            embedding: None,
            opset: 17,
            dtypes: Default::default(),
            torch: None,
        }
    }

    #[test]
    fn a_table_of_amounts_is_scored_by_hand() {
        let d = std::env::temp_dir().join(format!("modeldive-bench-net-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let csv = d.join("t.csv");
        // It says 1, 3, 2, 4. Misses 0.5, 0.5, 0, 1; the mean of the answers is 3.
        std::fs::write(&csv, "a,b,price\n0,0,1.5\n1,0,3.5\n0,1,2\n1,1,5\n,1,9.5\n").unwrap();
        let r = run(&Arc::new(line()), None, "Labelled table", &csv.to_string_lossy(), 100, &Progress::default(), &|_| {}).unwrap();
        let m = |n: &str| r.metrics.iter().find(|m| m.name == n).unwrap().value;
        assert!((m("average miss") - 0.5).abs() < 1e-6 && (m("RMSE") - 0.375f64.sqrt()).abs() < 1e-6, "{:?}", r.metrics);
        // Always 3 misses by 1.5, 0.5, 1, 2; squares sum to 7.5, the network's to 1.5.
        assert!((m("always the average") - 1.25).abs() < 1e-6 && (m("share of the spread explained") - 80.0).abs() < 1e-4);
        assert!(r.config.contains("n=4") && r.config.contains("left-out=1"), "{}", r.config);
        let v = run(&Arc::new(line()), None, "Network speed", "", 20, &Progress::default(), &|_| {}).unwrap();
        assert!(v.metrics.iter().all(|m| m.value > 0.0) && v.metrics[0].name == "rows per second");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn scores_by_hand() {
        // Truth a a a b, said a a b b: largest class 75%; recall (2/3 + 1) / 2; F1: a = 4/5, b = 2/3.
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let (most, recall, f1) = class_scores(&s(&["a", "a", "a", "b"]), &s(&["a", "a", "b", "b"]));
        assert!((most - 75.0).abs() < 1e-9 && (recall - 100.0 * 5.0 / 6.0).abs() < 1e-9 && (f1 - 100.0 * (0.8 + 2.0 / 3.0) / 2.0).abs() < 1e-9);
    }
}
