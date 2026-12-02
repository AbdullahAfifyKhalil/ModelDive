//! Graph neural networks against PyTorch Geometric on tiny random-weight models
//! (`research/test-models/make_runners16.py`): every layer type and readout, on the state-dict,
//! pickled-model, TorchScript and ONNX load paths. `MODELDIVE_GNN_FIXTURES=dir` checks a full set.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::gnn::{Graph, Task};
use modeldive_engine::{gnn_data, gnn_layout, gnn_load};

fn dir() -> PathBuf {
    std::env::var("MODELDIVE_GNN_FIXTURES").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners16"))
}

fn nums(j: &Json) -> Vec<f32> {
    j.as_array().unwrap().iter().flat_map(|v| if v.as_array().is_some() { nums(v) } else { vec![v.as_f64().unwrap() as f32] }).collect()
}

fn graph(j: &Json, batch: bool) -> Graph {
    let x = j.get("x").unwrap();
    let n = x.as_array().unwrap().len();
    let ei = j.get("edge_index").unwrap().as_array().unwrap();
    let src: Vec<u32> = nums(&ei[0]).into_iter().map(|v| v as u32).collect();
    let dst: Vec<u32> = nums(&ei[1]).into_iter().map(|v| v as u32).collect();
    let ea = nums(j.get("edge_attr").unwrap());
    let edge_f = ea.len() / src.len();
    let xs = nums(x);
    let b: Vec<u32> = if batch { nums(j.get("batch").unwrap()).into_iter().map(|v| v as u32).collect() } else { vec![0; n] };
    let graphs = if batch { j.get("graphs").unwrap().as_i64().unwrap() as usize } else { 1 };
    Graph { n, f: xs.len() / n, x: xs, src, dst, edge_attr: ea, edge_f, batch: b, graphs, y: vec![-1; n], ..Default::default() }
}

fn check(file: &str, exp: &Json, tol: f32) -> Option<f32> {
    let path = dir().join(file);
    if !path.exists() {
        return None;
    }
    let m = gnn_load::open(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
    let task = exp.get("task").unwrap().as_str().unwrap();
    let all = Json::parse(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap();
    let g = if task == "graph" { graph(all.get("batch").unwrap(), true) } else { graph(all.get("graph").unwrap(), false) };
    let tr = m.run(&g).unwrap_or_else(|e| panic!("{file}: {e}"));
    let out = &tr.output().unwrap().values;
    let want = nums(exp.get("out").unwrap());
    assert_eq!(out.len(), want.len(), "{file}: {} values, expected {}", out.len(), want.len());
    let diff = out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(diff <= tol, "{file}: max diff {diff} (model {})", m.summary());
    if task == "graph" {
        assert_eq!(m.task, Task::Graph, "{file}: task");
    }
    if let Some(sc) = exp.get("scores") {
        let pairs: Vec<(usize, usize)> = sc.as_array().unwrap().iter().zip(exp.get("pairs").unwrap().as_array().unwrap()).map(|(_, p)| (p.as_array().unwrap()[0].as_i64().unwrap() as usize, p.as_array().unwrap()[1].as_i64().unwrap() as usize)).collect();
        let s = m.link_scores(&tr, &pairs);
        for (a, b) in s.iter().zip(nums(sc)) {
            assert!((a - b).abs() < 1e-4, "{file}: link score {a} vs {b}");
        }
    }
    if let Some(alpha) = exp.get("alpha") {
        if m.onnx.is_none() {
            let att = &tr.attention[0];
            let want = nums(alpha);
            let ei = exp.get("att_edge_index").unwrap().as_array().unwrap();
            assert_eq!(nums(&ei[0]).into_iter().map(|v| v as u32).collect::<Vec<_>>(), att.src, "{file}: attention edges");
            let d = att.alpha.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < 1e-5, "{file}: attention diff {d}");
        }
    }
    Some(diff)
}

#[test]
fn every_layer_matches_pyg_on_every_load_path() {
    let all = Json::parse(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap();
    let mut checked = 0;
    let mut report = Vec::new();
    let mut failed = Vec::new();
    for (name, exp) in all.get("models").unwrap().as_object().unwrap() {
        for suffix in [".pt", "_full.pt", "_ts.pt", ".onnx"] {
            let file = format!("{name}{suffix}");
            match std::panic::catch_unwind(|| check(&file, exp, 1e-4)) {
                Ok(Some(d)) => {
                    checked += 1;
                    report.push(format!("{file}: {d:.2e}"));
                }
                Ok(None) => {}
                Err(_) => failed.push(file),
            }
        }
    }
    eprintln!("{}", report.join("\n"));
    assert!(failed.is_empty(), "failed: {failed:?}");
    assert!(checked >= 36, "only {checked} files checked");
}

#[test]
fn bundled_datasets_load() {
    let k = gnn_data::bundled("karate").unwrap();
    assert_eq!((k.n, k.edges(), k.f), (34, 156, 34));
    let c = gnn_data::bundled("cora").unwrap();
    assert_eq!((c.n, c.edges(), c.f, c.classes.len()), (2708, 10556, 1433, 7));
    assert_eq!((c.train.iter().filter(|&&b| b).count(), c.val.iter().filter(|&&b| b).count(), c.test.iter().filter(|&&b| b).count()), (140, 500, 1000));
    let m = gnn_data::bundled("mutag").unwrap();
    assert_eq!((m.graphs, m.graph_y.len(), m.f, m.edge_f), (188, 188, 7, 4));
    let one = m.subgraph(0);
    assert_eq!((one.n, one.edges()), (17, 38));
}

#[test]
fn layout_is_deterministic_for_a_seed() {
    let k = gnn_data::bundled("karate").unwrap();
    let run = |seed| {
        let mut l = gnn_layout::Layout::new(k.n, &k.src, &k.dst, &k.batch, seed);
        l.settle(300);
        l.pos
    };
    let (a, b, c) = (run(7), run(7), run(8));
    assert_eq!(a, b);
    assert_ne!(a, c);
    // Neighbours end up closer than random pairs on average.
    let d = |p: &[[f32; 2]], i: usize, j: usize| ((p[i][0] - p[j][0]).powi(2) + (p[i][1] - p[j][1]).powi(2)).sqrt();
    let edge_mean: f32 = k.src.iter().zip(&k.dst).map(|(&s, &t)| d(&a, s as usize, t as usize)).sum::<f32>() / k.edges() as f32;
    let all_mean: f32 = (0..k.n).flat_map(|i| (0..k.n).map(move |j| (i, j))).map(|(i, j)| d(&a, i, j)).sum::<f32>() / (k.n * k.n) as f32;
    assert!(edge_mean < all_mean * 0.8, "edges {edge_mean} vs all {all_mean}");
}

#[test]
fn edge_list_csv_reads() {
    let dir = std::env::temp_dir().join("modeldive-gnn-test");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("e.csv"), "source,target\na,b\nb,c\nc,a\n").unwrap();
    std::fs::write(dir.join("f.csv"), "id,f1,f2,label\na,1,0,0\nb,0,1,1\nc,1,1,0\n").unwrap();
    let g = gnn_data::from_edge_list(&dir.join("e.csv"), Some(&dir.join("f.csv")), false).unwrap();
    assert_eq!((g.n, g.edges(), g.f), (3, 6, 2));
    assert_eq!(g.y, vec![0, 1, 0]);
    std::fs::write(dir.join("e.tsv"), "0\t1\n1\t2\n").unwrap();
    let g = gnn_data::from_edge_list(&dir.join("e.tsv"), None, true).unwrap();
    assert_eq!((g.n, g.edges(), g.f), (3, 2, 3));
}
