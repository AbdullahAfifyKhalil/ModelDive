//! Benchmark suites for graph neural networks, on the bundled datasets: Cora node classification
//! (Planetoid's standard split: 140 train / 500 validation / 1,000 test nodes), MUTAG graph
//! classification (all 188 molecules, and the held-out fold ModelDive's training script uses:
//! graphs whose index % 5 == 0), the Karate club (the 30 members outside PyG's training mask),
//! and speed (forward passes and layout iterations per second).

use std::sync::Arc;

use modeldive_engine::gnn::{Gnn, Task};
use modeldive_engine::gnn_data::{accuracy, bundled};

use crate::bench::{Metric, Run, Sample};
use crate::jobs::Progress;
use crate::lang::tr;

pub const SUITES: [&str; 4] = ["Cora node classification", "MUTAG graph classification", "Karate club", "Graph speed"];

pub fn suites() -> Vec<(&'static str, String, String, bool)> {
    use crate::lang::mark;
    vec![
        (mark("NODES"), SUITES[0].into(), tr("Accuracy on Cora's standard split (Planetoid: 140 train, 500 validation, 1,000 test papers), and per topic."), true),
        (mark("GRAPHS"), SUITES[1].into(), tr("Accuracy on all 188 MUTAG molecules and on a held-out fold (every fifth molecule)."), true),
        (mark("NODES"), SUITES[2].into(), tr("Accuracy on the 30 Karate club members outside the 4 labelled ones."), true),
        (mark("SPEED"), SUITES[3].into(), tr("Forward passes per second on the model's dataset, and force-layout iterations per second."), true),
    ]
}

/// The default suite for a model: its dataset's.
pub fn default_suite(m: &Gnn) -> &'static str {
    match m.dataset.as_deref() {
        Some("mutag") => SUITES[1],
        Some("karate") => SUITES[2],
        Some("cora") => SUITES[0],
        _ => SUITES[3],
    }
}

pub fn run(m: &Arc<Gnn>, suite: &str, n: usize, prog: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let data = match suite {
        "Cora node classification" => "cora",
        "MUTAG graph classification" => "mutag",
        "Karate club" => "karate",
        _ => m.dataset.as_deref().ok_or_else(|| tr("No bundled dataset fits this model."))?,
    };
    let g = bundled(data).map_err(|e| e.to_string())?;
    if g.f != m.in_features {
        return Err(crate::lang::trf("This dataset has {} node features; the model expects {}.", &[&g.f, &m.in_features]));
    }
    prog.set(0.1, format!("{} · {}", g.title, m.summary()));
    let mut metrics = Vec::new();
    let mut config = format!("dataset={data} nodes={} edges={} model={}", g.n, g.edges(), m.summary());
    if suite == "Graph speed" {
        let runs = n.clamp(1, 1000);
        let t = std::time::Instant::now();
        for k in 0..runs {
            if prog.cancelled() {
                break;
            }
            prog.set(k as f32 / runs as f32, format!("{}/{runs}", k + 1));
            m.run(&g).map_err(|e| e.to_string())?;
        }
        let secs = t.elapsed().as_secs_f64() / runs as f64;
        metrics.push(Metric::new("forward pass", secs * 1000.0, None, "ms"));
        metrics.push(Metric::new("nodes per second", g.n as f64 / secs.max(1e-12), None, "nodes/s"));
        let mut l = modeldive_engine::gnn_layout::Layout::new(g.n, &g.src, &g.dst, &g.batch, 0);
        let t = std::time::Instant::now();
        for _ in 0..50 {
            l.step();
        }
        metrics.push(Metric::new("layout iterations per second", 50.0 / t.elapsed().as_secs_f64().max(1e-9), None, "it/s"));
        config.push_str(&format!(" runs={runs}"));
    } else {
        let (pred, conf, _) = m.predict(&g).map_err(|e| e.to_string())?;
        let pct = |(r, t): (usize, usize)| 100.0 * r as f64 / t.max(1) as f64;
        if m.task == Task::Graph {
            let all = accuracy(&pred, &g.graph_y, &[]);
            let fold: Vec<bool> = (0..g.graph_count()).map(|i| i % 5 == 0).collect();
            let held = accuracy(&pred, &g.graph_y, &fold);
            metrics.push(Metric::new("accuracy, held-out fold (index % 5 = 0)", pct(held), None, "%"));
            metrics.push(Metric::new("accuracy, all graphs", pct(all), None, "%"));
            for (i, (&p, &y)) in pred.iter().zip(&g.graph_y).enumerate().filter(|(i, _)| i % 5 == 0) {
                let cls = |k: i64| g.classes.get(k.max(0) as usize).cloned().unwrap_or_default();
                each(&Sample { prompt: format!("graph {i}"), expected: cls(y), got: format!("{} ({:.0}%)", cls(p as i64), conf[i] * 100.0), correct: p as i64 == y, score: conf[i] as f64 });
            }
            config.push_str(&format!(" graphs={} held_out={}", g.graph_count(), held.1));
        } else {
            let test = accuracy(&pred, &g.y, &g.test);
            metrics.push(Metric::new("test accuracy", pct(test), None, "%"));
            if !g.val.is_empty() {
                metrics.push(Metric::new("validation accuracy", pct(accuracy(&pred, &g.y, &g.val)), None, "%"));
            }
            metrics.push(Metric::new("train accuracy", pct(accuracy(&pred, &g.y, &g.train)), None, "%"));
            // Per class on the test split.
            for (k, name) in g.classes.iter().enumerate() {
                let mask: Vec<bool> = (0..g.n).map(|i| g.test.get(i).copied().unwrap_or(false) && g.y[i] == k as i64).collect();
                let a = accuracy(&pred, &g.y, &mask);
                if a.1 > 0 {
                    metrics.push(Metric::new(&format!("test accuracy · {name}"), pct(a), None, "%"));
                }
            }
            let shown = n.clamp(1, 1000);
            for i in (0..g.n).filter(|&i| g.test.get(i).copied().unwrap_or(false)).take(shown) {
                let cls = |k: i64| g.classes.get(k.max(0) as usize).cloned().unwrap_or_else(|| k.to_string());
                each(&Sample { prompt: format!("node {i}"), expected: cls(g.y[i]), got: format!("{} ({:.0}%)", cls(pred[i] as i64), conf[i] * 100.0), correct: pred[i] as i64 == g.y[i], score: conf[i] as f64 });
            }
            config.push_str(&format!(" test_nodes={}", test.1));
        }
    }
    let secs = started.elapsed().as_secs_f64();
    Ok(Run { suite: suite.into(), task: "graph".into(), model: String::new(), when: crate::bench::now_string(), config, metrics, samples: Vec::new(), seconds: secs })
}
