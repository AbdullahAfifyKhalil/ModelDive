//! Benchmarks for encoder-only models: sentence similarity (STS-B, Spearman), classification
//! accuracy (GLUE SST-2 / MRPC with the model's own head), a small retrieval set (nDCG@10) and
//! speed (sentences and tokens per second). Rows come from the Hugging Face datasets-server.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::encoder::{cosine, softmax, Encoder, Task};

use crate::bench::{fetch_rows, now_string, Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::trf;

/// The encoder suites and where their rows come from (dataset, config, split).
pub const SUITES: &[(&str, &str, &str, &str)] = &[
    ("Practice quiz", "", "", ""),
    ("STS-B", "sentence-transformers/stsb", "default", "test"),
    ("SST-2", "nyu-mll/glue", "sst2", "validation"),
    ("MRPC", "nyu-mll/glue", "mrpc", "validation"),
    ("SciFact-mini", "mteb/scifact", "default", "test"),
    ("speed", "", "", ""),
];

fn text(row: &Json, keys: &[&str]) -> String {
    keys.iter().find_map(|k| row.get(k).and_then(Json::as_str)).unwrap_or("").to_string()
}

fn num(row: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| row.get(k).and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64))))
}

/// Ranks with ties averaged (for Spearman's correlation).
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (ra, rb) = (ranks(a), ranks(b));
    let n = ra.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt().max(1e-12)
}

/// nDCG@k for one query: `relevant` holds the indices of the relevant documents.
pub fn ndcg_at(scores: &[f32], relevant: &[usize], k: usize) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let dcg: f64 = order.iter().take(k).enumerate().filter(|(_, d)| relevant.contains(d)).map(|(i, _)| 1.0 / ((i + 2) as f64).log2()).sum();
    let ideal: f64 = (0..relevant.len().min(k)).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
    if ideal == 0.0 {
        0.0
    } else {
        dcg / ideal
    }
}

fn finish(suite: &str, enc: &Encoder, metrics: Vec<Metric>, samples: Vec<Sample>, started: std::time::Instant, config: String) -> Run {
    Run { suite: suite.into(), task: enc.task.name().into(), model: enc.folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), when: now_string(), config, metrics, samples, seconds: started.elapsed().as_secs_f64() }
}

/// Run one encoder suite on up to `n` rows.
pub fn run(enc: &Arc<Encoder>, suite: &str, n: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let Some(&(_, dataset, config, split)) = SUITES.iter().find(|s| s.0 == suite) else { return Err(trf("Unknown encoder benchmark {}", &[&suite])) };
    let embed = |t: &str| enc.embed(t).map_err(|e| e.to_string());
    let mut samples = Vec::new();
    match suite {
        "Practice quiz" => {
            // The answer nearest in meaning to the question is taken as the model's answer.
            let items = crate::bench::practice_quiz()?;
            let items = &items[..items.len().min(n.max(5))];
            for (i, q) in items.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / items.len() as f32, trf("Question {} of {}", &[&(i + 1), &items.len()]));
                let e = embed(&q.question)?;
                let mut near = Vec::new();
                for c in &q.choices {
                    near.push(cosine(&e, &embed(c.continuation.trim())?));
                }
                let best = modeldive_engine::inspect::argmax(&near) as usize;
                let word = |k: usize| q.choices[k].continuation.trim().to_string();
                let s = Sample { prompt: q.question.clone(), expected: word(q.gold), got: word(best), correct: best == q.gold, score: f64::from(near[best]) };
                each(&s);
                samples.push(s);
            }
            let a = samples.iter().filter(|s| s.correct).count() as f64 / samples.len().max(1) as f64;
            let config = format!("n={} nearest answer", samples.len());
            Ok(finish(suite, enc, vec![Metric::new("accuracy", a * 100.0, Some((a * (1.0 - a) / samples.len().max(1) as f64).sqrt() * 100.0), "%"), Metric::new("chance", crate::bench::chance_of(items), None, "%")], samples, started, config))
        }
        "speed" => {
            let sentences = ["The quick brown fox jumps over the lazy dog.", "A man is playing a guitar on the stage tonight.", "Encoder models read the whole sentence in both directions at once."];
            let (mut count, mut tokens) = (0usize, 0usize);
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_secs_f64() < 2.0 && count < n.max(30) * 10 {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                let pass = enc.forward(sentences[count % 3], None, false).map_err(|e| e.to_string())?;
                tokens += pass.encoding.ids.len();
                count += 1;
            }
            let secs = t0.elapsed().as_secs_f64();
            Ok(finish(suite, enc, vec![Metric::new("sentences/s", count as f64 / secs, None, "/s"), Metric::new("tokens/s", tokens as f64 / secs, None, "/s")], samples, started, format!("threads={}", modeldive_engine::pool::size())))
        }
        "STS-B" => {
            let rows = fetch_rows(dataset, config, split, n, p)?;
            let (mut gold, mut got) = (Vec::new(), Vec::new());
            for (i, r) in rows.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / rows.len().max(1) as f32, trf("Scoring pair {} of {}", &[&(i + 1), &rows.len()]));
                let (a, b) = (text(r, &["sentence1"]), text(r, &["sentence2"]));
                let Some(score) = num(r, &["score", "label"]) else { continue };
                let c = cosine(&embed(&a)?, &embed(&b)?) as f64;
                gold.push(score);
                got.push(c);
                let s = Sample { prompt: format!("{a} | {b}"), expected: format!("{score:.2}"), got: format!("{c:.3}"), correct: true, score: c };
                each(&s);
                samples.push(s);
            }
            let rho = spearman(&gold, &got);
            Ok(finish(suite, enc, vec![Metric::new("Spearman", rho * 100.0, None, "")], samples, started, format!("{dataset}/{split} n={}", gold.len())))
        }
        "SST-2" | "MRPC" => {
            if enc.task != Task::Classify {
                return Err(trf("{} needs a sequence-classification model; this one is {}", &[&suite, &enc.task.name()]));
            }
            let rows = fetch_rows(dataset, config, split, n, p)?;
            let mut right = 0;
            for (i, r) in rows.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / rows.len().max(1) as f32, trf("Classifying row {} of {}", &[&(i + 1), &rows.len()]));
                let label = num(r, &["label"]).unwrap_or(-1.0) as i64;
                let pass = if suite == "MRPC" { enc.forward(&text(r, &["sentence1"]), Some(&text(r, &["sentence2"])), false) } else { enc.forward(&text(r, &["sentence"]), None, false) }.map_err(|e| e.to_string())?;
                let probs = softmax(&enc.head_output(&pass).map_err(|e| e.to_string())?);
                let best = probs.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as i64;
                right += (best == label) as usize;
                let s = Sample { prompt: text(r, &["sentence", "sentence1"]), expected: label.to_string(), got: enc.label(best as usize), correct: best == label, score: probs.get(best as usize).copied().unwrap_or(0.0) as f64 };
                each(&s);
                samples.push(s);
            }
            let total = samples.len().max(1) as f64;
            let config = format!("{dataset}/{config}/{split} n={}", samples.len());
            Ok(finish(suite, enc, vec![Metric::new("accuracy", right as f64 / total * 100.0, Some((right as f64 / total * (1.0 - right as f64 / total) / total).sqrt() * 100.0), "%")], samples, started, config))
        }
        _ => {
            // Retrieval: queries and a corpus from MTEB's SciFact (qrels name the relevant documents).
            // The corpus is the first `n` documents; queries are the ones with a relevant document among them
            // (a far smaller pool than the full 5k corpus, so scores run higher than MTEB's).
            let corpus = fetch_rows(dataset, "corpus", "corpus", n.clamp(20, 2000), p)?;
            let queries = fetch_rows(dataset, "queries", "queries", 1200, p)?;
            let qrels = fetch_rows(dataset, "default", split, 400, p)?;
            let doc_ids: Vec<String> = corpus.iter().map(|d| text(d, &["_id", "id"])).collect();
            let mut docs = Vec::new();
            for (i, d) in corpus.iter().enumerate() {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                p.set(i as f32 / corpus.len().max(1) as f32, trf("Embedding document {} of {}", &[&(i + 1), &corpus.len()]));
                let body = format!("{} {}", text(d, &["title"]), text(d, &["text"]));
                docs.push(embed(&body.chars().take(1500).collect::<String>())?);
            }
            let mut total = 0.0;
            let mut counted = 0;
            for q in &queries {
                let qid = text(q, &["_id", "id"]);
                let relevant: Vec<usize> = qrels.iter().filter(|r| r.get("query-id").map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.as_i64().unwrap_or(-1).to_string())) == Some(qid.clone())).filter_map(|r| {
                    let c = r.get("corpus-id")?;
                    let c = c.as_str().map(str::to_string).unwrap_or_else(|| c.as_i64().unwrap_or(-1).to_string());
                    doc_ids.iter().position(|d| *d == c)
                }).collect();
                if relevant.is_empty() {
                    continue;
                }
                let qv = embed(&text(q, &["text"]))?;
                let scores: Vec<f32> = docs.iter().map(|d| cosine(&qv, d)).collect();
                let g = ndcg_at(&scores, &relevant, 10);
                total += g;
                counted += 1;
                let s = Sample { prompt: text(q, &["text"]), expected: format!("{} relevant", relevant.len()), got: format!("nDCG@10 {g:.3}"), correct: g > 0.0, score: g };
                each(&s);
                samples.push(s);
            }
            if counted == 0 {
                return Err(trf("None of the {} queries has a relevant document among the {} fetched", &[&queries.len(), &corpus.len()]));
            }
            Ok(finish(suite, enc, vec![Metric::new("nDCG@10", total / counted as f64 * 100.0, None, "")], samples, started, format!("{dataset} queries={counted} corpus={}", corpus.len())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spearman_and_ndcg() {
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) - 1.0).abs() < 1e-9);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-9);
        assert!((ndcg_at(&[0.9, 0.1, 0.5], &[0], 10) - 1.0).abs() < 1e-9);
        assert!(ndcg_at(&[0.1, 0.9], &[0], 10) < 1.0);
    }
}
