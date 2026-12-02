//! `modeldive gnn MODEL [DATA] [split=train|val|test|all] [features=FILE] [directed] [values]
//! [layout=ITER seed=S] [pairs=a-b,c-d] [edges=FILE.json]`: run a graph neural network (PyG state dict, pickled
//! model, TorchScript, ONNX) on a bundled dataset (karate, cora, mutag), an edge-list CSV / TSV, or
//! a JSON graph (`{"x": [[..]], "edge_index": [[..],[..]], "edge_attr", "batch"}`; `file.json#key`
//! picks a member), and print the predictions and accuracy.

use std::path::Path;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::gnn::{Graph, Task};
use modeldive_engine::{gnn_data, gnn_layout, gnn_load};

fn nums(j: &Json) -> Vec<f32> {
    match j.as_array() {
        Some(a) => a.iter().flat_map(nums).collect(),
        None => j.as_f64().map(|v| vec![v as f32]).unwrap_or_default(),
    }
}

/// A graph from a JSON object with `x`, `edge_index` and optionally `edge_attr`, `batch`, `y`.
pub fn graph_from_json(j: &Json) -> Result<Graph> {
    let x = j.get("x").and_then(Json::as_array).ok_or_else(|| Error::new("graph JSON: no `x`"))?;
    let n = x.len();
    let xs = nums(j.get("x").unwrap_or(&Json::Null));
    let ei = j.get("edge_index").and_then(Json::as_array).filter(|a| a.len() == 2).ok_or_else(|| Error::new("graph JSON: `edge_index` must be [[sources], [targets]]"))?;
    let src: Vec<u32> = nums(&ei[0]).into_iter().map(|v| v as u32).collect();
    let dst: Vec<u32> = nums(&ei[1]).into_iter().map(|v| v as u32).collect();
    let ea = j.get("edge_attr").map(nums).unwrap_or_default();
    let edge_f = if src.is_empty() { 0 } else { ea.len() / src.len() };
    let batch: Vec<u32> = j.get("batch").map(|b| nums(b).into_iter().map(|v| v as u32).collect()).unwrap_or_else(|| vec![0; n]);
    let graphs = batch.iter().max().map_or(1, |&m| m as usize + 1);
    let y = j.get("y").map(|v| nums(v).into_iter().map(|v| v as i64).collect()).unwrap_or_else(|| vec![-1; n]);
    let g = Graph { n, f: xs.len().checked_div(n).unwrap_or(0), x: xs, src, dst, edge_attr: ea, edge_f, batch, graphs, y, ..Default::default() };
    g.validate()?;
    Ok(g)
}

/// DATA argument → graph.
pub fn load_graph(spec: &str, features: Option<&Path>, directed: bool) -> Result<Graph> {
    if gnn_data::BUNDLED.iter().any(|(id, _, _)| id.eq_ignore_ascii_case(spec)) {
        return gnn_data::bundled(spec);
    }
    let (file, key) = spec.split_once('#').map_or((spec, None), |(f, k)| (f, Some(k)));
    if file.ends_with(".json") {
        let j = Json::parse(&std::fs::read_to_string(file).map_err(|e| Error::new(format!("{file}: {e}")))?)?;
        let j = match key {
            Some(k) => j.get(k).cloned().ok_or_else(|| Error::new(format!("{file}: no member {k}")))?,
            None => j,
        };
        return graph_from_json(&j);
    }
    gnn_data::from_edge_list(Path::new(file), features, directed)
}

pub fn gnn_cmd(model: &Path, rest: &[String]) -> Result<Json> {
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let flag = |k: &str| rest.iter().any(|a| a == k);
    let t0 = std::time::Instant::now();
    let m = gnn_load::open(model)?;
    let load_s = t0.elapsed().as_secs_f64();
    let spec = rest.iter().find(|a| !a.contains('=') && !matches!(a.as_str(), "values" | "directed")).cloned().or_else(|| m.dataset.clone()).ok_or_else(|| Error::new("No dataset fits this model's input width; name one (karate, cora, mutag, an edge list or a JSON graph)."))?;
    let features = opt("features");
    let mut g = load_graph(&spec, features.as_deref().map(Path::new), flag("directed"))?;
    // `edges=FILE.json` ([[sources], [targets]]) replaces the edges (a link-prediction training graph).
    if let Some(e) = opt("edges") {
        let j = Json::parse(&std::fs::read_to_string(&e).map_err(|err| Error::new(format!("{e}: {err}")))?)?;
        let a = j.as_array().filter(|a| a.len() == 2).ok_or_else(|| Error::new("edges: expected [[sources], [targets]]"))?;
        g.src = nums(&a[0]).into_iter().map(|v| v as u32).collect();
        g.dst = nums(&a[1]).into_iter().map(|v| v as u32).collect();
        g.edge_attr.clear();
        g.edge_f = 0;
        g.validate()?;
    }
    let t1 = std::time::Instant::now();
    let (pred, conf, tr) = m.predict(&g)?;
    let run_s = t1.elapsed().as_secs_f64();
    let split = opt("split").unwrap_or_else(|| "test".into());
    let mut out = obj! {
        "model" => m.summary(),
        "origin" => m.origin.clone(),
        "class" => m.class_name.clone(),
        "params" => m.params() as f64,
        "task" => m.task.name(),
        "graph" => obj! {"title" => g.title.clone(), "nodes" => g.n as f64, "edges" => g.edges() as f64, "features" => g.f as f64, "graphs" => g.graph_count() as f64},
        "steps" => Json::Array(m.names.iter().zip(&m.steps).map(|(n, s)| obj! {"name" => n.as_str(), "kind" => s.kind(), "params" => s.params() as f64}).collect()),
        "notes" => Json::Array(m.notes.iter().map(|n| Json::from(n.as_str())).collect()),
        "load_seconds" => load_s,
        "run_seconds" => run_s,
        "pred" => Json::Array(pred.iter().map(|&p| Json::from(p as f64)).collect()),
        "confidence" => Json::Array(conf.iter().map(|&p| Json::from(p as f64)).collect()),
    };
    match m.task {
        Task::Graph => {
            let (r, t) = gnn_data::accuracy(&pred, &g.graph_y, &[]);
            if t > 0 {
                out.insert("accuracy", r as f64 / t as f64);
                out.insert("labelled", t as f64);
            }
        }
        _ => {
            let mask = match split.as_str() {
                "train" => g.train.clone(),
                "val" => g.val.clone(),
                "all" => Vec::new(),
                _ => g.test.clone(),
            };
            let (r, t) = gnn_data::accuracy(&pred, &g.y, &mask);
            if t > 0 {
                out.insert("accuracy", r as f64 / t as f64);
                out.insert("split", if mask.is_empty() { "all" } else { split.as_str() });
                out.insert("labelled", t as f64);
            }
        }
    }
    if flag("values") {
        out.insert("out", Json::Array(tr.output().map(|l| l.values.iter().map(|&v| Json::from(v as f64)).collect()).unwrap_or_default()));
        out.insert("layers", Json::Array(tr.layers.iter().map(|l| obj! {"name" => l.name.as_str(), "kind" => l.kind, "rows" => l.rows as f64, "width" => l.width as f64}).collect()));
        if let Some(a) = tr.attention.first() {
            out.insert("alpha", Json::Array(a.alpha.iter().map(|&v| Json::from(v as f64)).collect()));
        }
    }
    if let Some(p) = opt("pairs") {
        let pairs: Vec<(usize, usize)> = p.split(',').filter_map(|s| s.split_once('-')).filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).collect();
        out.insert("scores", Json::Array(m.link_scores(&tr, &pairs).into_iter().map(|v| Json::from(v as f64)).collect()));
    }
    if let Some(iters) = opt("layout").and_then(|v| v.parse::<usize>().ok()) {
        let seed = opt("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
        let t2 = std::time::Instant::now();
        let mut l = gnn_layout::Layout::new(g.n, &g.src, &g.dst, &g.batch, seed);
        for _ in 0..iters {
            l.step();
        }
        out.insert("layout_seconds", t2.elapsed().as_secs_f64());
        out.insert("layout_bounds", Json::Array(l.bounds().iter().map(|&v| Json::from(v as f64)).collect()));
        out.insert("layout_first", Json::Array(l.pos.iter().take(4).flat_map(|p| [Json::from(p[0] as f64), Json::from(p[1] as f64)]).collect()));
    }
    Ok(out)
}
