//! Benchmark suites for recommenders: leave-one-out on the model's dataset (MovieLens-100K or the
//! sidecar's JSON) — each user's last interaction by time held out, ranked against every item the
//! user has not interacted with in training: HR@10, NDCG@10, recall@20/50, MRR — and speed
//! (full-catalogue queries per second).

use std::collections::HashSet;
use std::sync::Arc;

use modeldive_engine::rec::Query;
use modeldive_engine::rec_data::{add_rank, finish, rank_of, Metrics};

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::tr;
use crate::views::rec_run::RecRun;

pub const SUITES: [&str; 2] = ["Leave-one-out ranking", "Recommendation speed"];

pub fn suites() -> Vec<(&'static str, String, String, bool)> {
    use crate::lang::mark;
    vec![
        (mark("RANKING"), SUITES[0].into(), tr("Leave-one-out: each user's last item is hidden; HR@10, NDCG@10, recall and MRR over the whole catalogue."), true),
        (mark("SPEED"), SUITES[1].into(), tr("Full-catalogue queries per second."), true),
    ]
}

pub fn run(r: &Arc<RecRun>, suite: &str, n: usize, prog: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let d = r.data.as_ref().ok_or_else(|| tr("This model has no dataset to evaluate on."))?;
    let split = d.leave_one_out();
    let m = &r.model;
    let mut metrics = Vec::new();
    let mut config = format!("dataset={} items={} model={}", d.name, m.items, m.arch.id());
    if suite == SUITES[1] {
        let runs = n.clamp(1, 1000).min(split.len());
        let t = std::time::Instant::now();
        for (u, train, _) in split.iter().take(runs) {
            let q = Query { user: Some(*u), history: train.clone() };
            m.score_all(&q, Some(d)).map_err(|e| e.to_string())?;
        }
        let secs = t.elapsed().as_secs_f64() / runs.max(1) as f64;
        metrics.push(Metric::new("query (all items)", secs * 1000.0, None, "ms"));
        metrics.push(Metric::new("items scored per second", m.items as f64 / secs.max(1e-12), None, "items/s"));
    } else {
        let mut acc = Metrics::default();
        for (k, (u, train, test)) in split.iter().enumerate() {
            if prog.cancelled() {
                break;
            }
            prog.set(k as f32 / split.len() as f32, format!("{}/{}", k + 1, split.len()));
            let q = Query { user: Some(*u), history: train.clone() };
            let s = m.score_all(&q, Some(d)).map_err(|e| e.to_string())?;
            let ex: HashSet<usize> = train.iter().copied().collect();
            if let Some(rank) = rank_of(m.item_ids(), &s, *test, &ex) {
                add_rank(&mut acc, rank, 10, &[20, 50]);
                if k < n.max(1) {
                    each(&Sample { prompt: format!("user {u}"), expected: r.title(*test), got: format!("rank {}", rank + 1), correct: rank < 10, score: 1.0 / (rank + 1) as f64 });
                }
            }
        }
        finish(&mut acc);
        metrics.push(Metric::new("HR@10", acc.hr, None, ""));
        metrics.push(Metric::new("NDCG@10", acc.ndcg, None, ""));
        for (k, v) in &acc.recall {
            metrics.push(Metric::new(&format!("recall@{k}"), *v, None, ""));
        }
        metrics.push(Metric::new("MRR", acc.mrr, None, ""));
        config.push_str(&format!(" users={}", acc.users));
    }
    Ok(Run { suite: suite.into(), task: "recommend".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples: Vec::new(), seconds: started.elapsed().as_secs_f64() })
}
