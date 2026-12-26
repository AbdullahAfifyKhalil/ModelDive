//! Calibration and robustness of a classifier's predictions (ROADMAP E21), from a predictions
//! file you bring (E16-style): does "90 % sure" mean right nine times in ten?
//!
//! Input (CSV / TSV with a header, or JSON lines):
//! - binary: a `label` column (0/1) and one probability column (`prob`, `p`, `score`, `p1`);
//! - multi-class: a `label` column (class index) and one column per class (`p0`, `p1`, … or any
//!   names, in order), or JSON lines `{"label": k, "probs": [..]}` / `{"label": k, "logits": [..]}`;
//! - rows that do not sum to 1 or hold negatives are taken as logits and passed through softmax;
//! - an optional `group` column gives per-slice numbers (robustness across slices).
//!
//! Metrics follow torchmetrics / sklearn: ECE = Σ_b |B_b|/N · |acc_b − conf_b| over equal-width
//! confidence bins of the top-label confidence (torchmetrics `MulticlassCalibrationError`, l1, 15
//! bins; for binary, `BinaryCalibrationError` uses the positive-class probability); MCE the
//! largest gap; Brier as sklearn `brier_score_loss` for binary (mean (p−y)²) and the multi-class
//! sum over classes for more; NLL as sklearn `log_loss` (probabilities clipped to [ε, 1−ε]).
//! Temperature scaling (Guo et al. 2017) fits one T on the logs by golden-section search on log T.
//! Robustness: bootstrap 95 % intervals of accuracy and ECE (fixed seed), and per-group numbers.

use modeldive_core::{obj, Json};

pub struct Preds {
    /// Probabilities per row (each sums to 1); binary rows are [1−p, p].
    pub probs: Vec<Vec<f64>>,
    pub labels: Vec<usize>,
    pub groups: Vec<String>,
    pub binary: bool,
    pub classes: Vec<String>,
}

fn softmax(v: &[f64]) -> Vec<f64> {
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

fn normalise(v: Vec<f64>, binary: bool) -> Vec<f64> {
    if binary {
        let p = v[0];
        if (0.0..=1.0).contains(&p) {
            return vec![1.0 - p, p];
        }
        let p = 1.0 / (1.0 + (-p).exp());
        return vec![1.0 - p, p];
    }
    let s: f64 = v.iter().sum();
    if v.iter().all(|x| *x >= 0.0) && (s - 1.0).abs() < 1e-3 {
        v.into_iter().map(|x| x / s).collect()
    } else {
        softmax(&v)
    }
}

fn label_of(s: &str) -> Result<usize, String> {
    let t = s.trim().trim_matches('"');
    match t.to_ascii_lowercase().as_str() {
        "true" | "yes" => return Ok(1),
        "false" | "no" => return Ok(0),
        _ => {}
    }
    t.parse::<f64>().ok().filter(|x| *x >= 0.0 && x.fract() == 0.0).map(|x| x as usize).ok_or_else(|| format!("label {t:?} is not a class index"))
}

/// Read a predictions file's text.
pub fn parse(text: &str) -> Result<Preds, String> {
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    if first.trim_start().starts_with('{') {
        return parse_jsonl(text);
    }
    let sep = if first.contains('\t') { '\t' } else if first.contains(';') && !first.contains(',') { ';' } else { ',' };
    let split = |l: &str| l.split(sep).map(|c| c.trim().trim_matches('"').to_string()).collect::<Vec<_>>();
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<String> = split(lines.next().ok_or("the file is empty")?).iter().map(|h| h.to_ascii_lowercase()).collect();
    let li = head.iter().position(|h| matches!(h.as_str(), "label" | "y" | "target" | "y_true" | "truth" | "class")).ok_or("no label column (label, y, target or y_true)")?;
    let gi = head.iter().position(|h| matches!(h.as_str(), "group" | "slice" | "subgroup"));
    let skip = ["id", "index", "text", "input", "pred", "prediction", "y_pred"];
    let pcols: Vec<usize> = (0..head.len()).filter(|&i| i != li && Some(i) != gi && !skip.contains(&head[i].as_str())).collect();
    if pcols.is_empty() {
        return Err("no probability columns".into());
    }
    let binary = pcols.len() == 1;
    let mut p = Preds { probs: vec![], labels: vec![], groups: vec![], binary, classes: if binary { vec!["0".into(), "1".into()] } else { pcols.iter().map(|&i| head[i].clone()).collect() } };
    for (n, l) in lines.enumerate() {
        let c = split(l);
        if c.len() < head.len() {
            return Err(format!("row {} has {} columns, the header {}", n + 2, c.len(), head.len()));
        }
        let v: Result<Vec<f64>, String> = pcols.iter().map(|&i| c[i].parse::<f64>().map_err(|_| format!("row {}: {:?} is not a number", n + 2, c[i]))).collect();
        p.probs.push(normalise(v?, binary));
        // The class by its name, as the header writes it, or by its number.
        let named = p.classes.iter().position(|k| !binary && k.eq_ignore_ascii_case(c[li].trim()));
        p.labels.push(named.map(Ok).unwrap_or_else(|| label_of(&c[li])).map_err(|e| format!("row {}: {e}", n + 2))?);
        p.groups.push(gi.map(|g| c[g].clone()).unwrap_or_default());
    }
    check(p)
}

fn parse_jsonl(text: &str) -> Result<Preds, String> {
    let mut p = Preds { probs: vec![], labels: vec![], groups: vec![], binary: false, classes: vec![] };
    for (n, l) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let j = Json::parse(l).map_err(|e| format!("line {}: {e}", n + 1))?;
        let label = match j.get("label").or(j.get("y")) {
            Some(Json::Str(s)) => label_of(s)?,
            Some(Json::Bool(b)) => *b as usize,
            Some(v) => v.as_f64().filter(|x| *x >= 0.0).ok_or(format!("line {}: bad label", n + 1))? as usize,
            None => return Err(format!("line {}: no \"label\"", n + 1)),
        };
        let nums = |k: &str| j.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect::<Vec<_>>());
        let row = if let Some(v) = nums("probs").or(nums("probabilities")) {
            v
        } else if let Some(v) = nums("logits") {
            softmax(&v)
        } else if let Some(x) = j.get("prob").or(j.get("score")).and_then(Json::as_f64) {
            p.binary = true;
            vec![x]
        } else {
            return Err(format!("line {}: no probs, logits or prob", n + 1));
        };
        p.probs.push(if p.binary { normalise(row, true) } else { normalise(row, false) });
        p.labels.push(label);
        p.groups.push(j.get("group").and_then(Json::as_str).unwrap_or("").to_string());
    }
    let k = p.probs.first().map(|r| r.len()).unwrap_or(2);
    p.classes = (0..k).map(|i| i.to_string()).collect();
    check(p)
}

fn check(p: Preds) -> Result<Preds, String> {
    if p.probs.is_empty() {
        return Err("no rows".into());
    }
    let k = p.probs[0].len();
    if p.probs.iter().any(|r| r.len() != k) {
        return Err("rows have different numbers of classes".into());
    }
    if let Some(l) = p.labels.iter().find(|&&l| l >= k) {
        return Err(format!("label {l} but only {k} classes"));
    }
    Ok(p)
}

pub struct Bin {
    pub lo: f64,
    pub hi: f64,
    pub count: usize,
    pub confidence: f64,
    pub accuracy: f64,
}

pub struct Scores {
    pub n: usize,
    pub accuracy: f64,
    pub ece: f64,
    pub mce: f64,
    pub brier: f64,
    pub nll: f64,
    pub bins: Vec<Bin>,
}

/// (confidence, correct) per row: the top label's, or the positive class's for binary
/// (torchmetrics `BinaryCalibrationError` bins the positive probability against the label).
fn conf_hits(probs: &[Vec<f64>], labels: &[usize], binary: bool, idx: &[usize]) -> Vec<(f64, f64)> {
    idx.iter()
        .map(|&i| {
            let r = &probs[i];
            if binary {
                (r[1], labels[i] as f64)
            } else {
                let (am, &c) = r.iter().enumerate().fold((0, &r[0]), |a, b| if b.1 > a.1 { b } else { a });
                (c, (am == labels[i]) as u8 as f64)
            }
        })
        .collect()
}

fn ece_of(ch: &[(f64, f64)], nbins: usize) -> (f64, f64, Vec<Bin>) {
    let mut bins: Vec<Bin> = (0..nbins).map(|b| Bin { lo: b as f64 / nbins as f64, hi: (b + 1) as f64 / nbins as f64, count: 0, confidence: 0.0, accuracy: 0.0 }).collect();
    for &(c, h) in ch {
        // torchmetrics: bucketize with right=True on boundaries linspace(0,1,n+1), minus one.
        let mut b = (c * nbins as f64).ceil() as isize - 1;
        b = b.clamp(0, nbins as isize - 1);
        let bin = &mut bins[b as usize];
        bin.count += 1;
        bin.confidence += c;
        bin.accuracy += h;
    }
    let n = ch.len().max(1) as f64;
    let (mut ece, mut mce) = (0.0, 0.0f64);
    for b in bins.iter_mut().filter(|b| b.count > 0) {
        b.confidence /= b.count as f64;
        b.accuracy /= b.count as f64;
        let gap = (b.accuracy - b.confidence).abs();
        ece += b.count as f64 / n * gap;
        mce = mce.max(gap);
    }
    (ece, mce, bins)
}

const EPS: f64 = 1e-15;

/// All scores over the rows `idx`.
pub fn scores(p: &Preds, idx: &[usize], nbins: usize) -> Scores {
    let ch = conf_hits(&p.probs, &p.labels, p.binary, idx);
    let (ece, mce, bins) = ece_of(&ch, nbins);
    let n = idx.len().max(1) as f64;
    let mut acc = 0.0;
    let mut brier = 0.0;
    let mut nll = 0.0;
    for &i in idx {
        let r = &p.probs[i];
        let y = p.labels[i];
        let am = r.iter().enumerate().fold(0, |a, (k, v)| if *v > r[a] { k } else { a });
        acc += (am == y) as u8 as f64;
        brier += if p.binary { (r[1] - y as f64).powi(2) } else { r.iter().enumerate().map(|(k, v)| (v - (k == y) as u8 as f64).powi(2)).sum::<f64>() };
        // sklearn log_loss: clip, renormalise, −log p_y.
        let s: f64 = r.iter().map(|v| v.clamp(EPS, 1.0 - EPS)).sum();
        nll -= (r[y].clamp(EPS, 1.0 - EPS) / s).ln();
    }
    Scores { n: idx.len(), accuracy: acc / n, ece, mce, brier: brier / n, nll: nll / n, bins }
}

/// Probabilities after dividing the log-probabilities by T.
pub fn scaled(p: &Preds, t: f64) -> Preds {
    let probs = p.probs.iter().map(|r| softmax(&r.iter().map(|v| v.max(EPS).ln() / t).collect::<Vec<_>>())).collect();
    Preds { probs, labels: p.labels.clone(), groups: p.groups.clone(), binary: p.binary, classes: p.classes.clone() }
}

/// The temperature minimising NLL (golden-section search on log T over [1/20, 20]).
pub fn fit_temperature(p: &Preds) -> f64 {
    let all: Vec<usize> = (0..p.labels.len()).collect();
    let f = |lt: f64| scores(&scaled(p, lt.exp()), &all, 1).nll;
    let (mut a, mut b) = ((0.05f64).ln(), 20f64.ln());
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..60 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = f(d);
        }
    }
    ((a + b) / 2.0).exp()
}

fn scores_json(s: &Scores) -> Json {
    obj! {
        "rows" => s.n as i64, "accuracy" => s.accuracy, "ece" => s.ece, "mce" => s.mce, "brier" => s.brier, "nll" => s.nll,
        "bins" => Json::Array(s.bins.iter().map(|b| obj! { "lo" => b.lo, "hi" => b.hi, "count" => b.count as i64, "confidence" => b.confidence, "accuracy" => b.accuracy }).collect()),
    }
}

/// The whole analysis as data. `progress(k)` is called during the bootstrap; false stops it.
pub fn analyse(p: &Preds, nbins: usize, resamples: usize, progress: &mut dyn FnMut(f32) -> bool) -> Json {
    let all: Vec<usize> = (0..p.labels.len()).collect();
    let base = scores(p, &all, nbins);
    let t = fit_temperature(p);
    let after = scores(&scaled(p, t), &all, nbins);
    // Bootstrap (xorshift, fixed seed so the numbers repeat).
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let ch = conf_hits(&p.probs, &p.labels, p.binary, &all);
    let top: Vec<f64> = if p.binary { conf_hits(&p.probs, &p.labels, false, &all).iter().map(|x| x.1).collect() } else { ch.iter().map(|x| x.1).collect() };
    let (mut accs, mut eces) = (vec![], vec![]);
    let n = all.len();
    for r in 0..resamples {
        let pick: Vec<usize> = (0..n).map(|_| (rnd() % n as u64) as usize).collect();
        let sub: Vec<(f64, f64)> = pick.iter().map(|&i| ch[i]).collect();
        eces.push(ece_of(&sub, nbins).0);
        accs.push(pick.iter().map(|&i| top[i]).sum::<f64>() / n as f64);
        if r % 16 == 0 && !progress(r as f32 / resamples as f32) {
            break;
        }
    }
    let ci = |v: &mut Vec<f64>| -> Json {
        if v.is_empty() {
            return Json::Null;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let q = |k: f64| v[((v.len() - 1) as f64 * k).round() as usize];
        Json::Array(vec![q(0.025).into(), q(0.975).into()])
    };
    // Per group.
    let mut names: Vec<String> = p.groups.iter().filter(|g| !g.is_empty()).cloned().collect();
    names.sort();
    names.dedup();
    let groups: Vec<Json> = names
        .iter()
        .take(64)
        .map(|g| {
            let idx: Vec<usize> = all.iter().copied().filter(|&i| &p.groups[i] == g).collect();
            let s = scores(p, &idx, nbins);
            obj! { "group" => g.clone(), "rows" => s.n as i64, "accuracy" => s.accuracy, "ece" => s.ece, "brier" => s.brier, "nll" => s.nll }
        })
        .collect();
    // The most confident mistakes (the failure list).
    let mut wrong: Vec<(usize, usize, f64)> = all
        .iter()
        .filter_map(|&i| {
            let r = &p.probs[i];
            let am = r.iter().enumerate().fold(0, |a, (k, v)| if *v > r[a] { k } else { a });
            (am != p.labels[i]).then_some((i, am, r[am]))
        })
        .collect();
    wrong.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mistakes: Vec<Json> = wrong.iter().take(50).map(|&(i, am, c)| obj! { "row" => (i + 1) as i64, "label" => p.classes.get(p.labels[i]).cloned().unwrap_or_default(), "predicted" => p.classes.get(am).cloned().unwrap_or_default(), "confidence" => c, "group" => p.groups[i].clone() }).collect();
    let verdict = if base.ece < 0.02 {
        "well"
    } else if base.ece < 0.06 {
        "slightly"
    } else if after.ece < base.ece * 0.5 {
        "fixable"
    } else {
        "poorly"
    };
    let direction = {
        let gap: f64 = base.bins.iter().filter(|b| b.count > 0).map(|b| (b.confidence - b.accuracy) * b.count as f64).sum::<f64>() / n.max(1) as f64;
        if p.binary {
            "n/a"
        } else if gap > 0.01 {
            "overconfident"
        } else if gap < -0.01 {
            "underconfident"
        } else {
            "balanced"
        }
    };
    obj! {
        "rows" => n as i64, "classes" => p.classes.len() as i64, "binary" => p.binary, "bins" => nbins as i64,
        "before" => scores_json(&base), "temperature" => t, "after" => scores_json(&after),
        "accuracy_ci" => ci(&mut accs), "ece_ci" => ci(&mut eces), "resamples" => accs.len() as i64,
        "groups" => Json::Array(groups), "mistakes" => Json::Array(mistakes), "mistakes_total" => wrong.len() as i64,
        "verdict" => verdict, "direction" => direction,
    }
}

/// Read and analyse a file.
pub fn analyse_file(path: &str, nbins: usize, resamples: usize, progress: &mut dyn FnMut(f32) -> bool) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let p = parse(&text)?;
    let mut j = analyse(&p, nbins.clamp(2, 100), resamples, progress);
    j.insert("file", path.to_string());
    Ok(j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_and_binary() {
        let p = parse("label,prob\n1,1\n0,0\n1,1\n0,0\n").unwrap();
        let s = scores(&p, &[0, 1, 2, 3], 15);
        assert!(s.ece < 1e-12 && s.accuracy == 1.0 && s.brier == 0.0);
        let p = parse("label,p0,p1,p2\n0,0.7,0.2,0.1\n1,0.6,0.3,0.1\n2,0.1,0.1,0.8\n").unwrap();
        let s = scores(&p, &[0, 1, 2], 15);
        // conf 0.7 hit, 0.6 miss, 0.8 hit -> bins (0.6,0.667]:1 miss gap .6, (0.667,0.733] hit .3, (0.733,0.8] hit .2
        assert!((s.ece - (0.6 + 0.3 + 0.2) / 3.0).abs() < 1e-9, "{}", s.ece);
        assert!((s.accuracy - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn temperature_cools_overconfidence() {
        let mut t = String::from("label,p0,p1\n");
        for i in 0..200 {
            t.push_str(if i % 10 < 7 { "0,0.99,0.01\n" } else { "1,0.99,0.01\n" });
        }
        let p = parse(&t).unwrap();
        let tt = fit_temperature(&p);
        assert!(tt > 1.5, "{tt}");
    }
}
