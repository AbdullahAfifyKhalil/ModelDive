//! Graph inputs: the bundled datasets (Karate club, Cora, MUTAG), edge-list CSV / TSV files and
//! node-feature CSVs.
//!
//! The bundled copies are our own small text format, gzip-compressed (written by
//! `research/test-models/gnn_data16.py` from PyTorch Geometric's `KarateClub`, `Planetoid("Cora")`
//! and `TUDataset("MUTAG")`, so node order, features, edges and the standard split are PyG's).

use std::path::Path;

use crate::gnn::Graph;
use modeldive_core::{bail, Error, Result};

const KARATE: &[u8] = include_bytes!("../data/karate.mdg.gz");
const CORA: &[u8] = include_bytes!("../data/cora.mdg.gz");
const MUTAG: &[u8] = include_bytes!("../data/mutag.mdg.gz");

/// The bundled datasets: (id, title, what it is for).
pub const BUNDLED: [(&str, &str, &str); 3] = [
    ("karate", "Zachary's karate club", "34 members, 78 friendships, 4 communities (node classification)"),
    ("cora", "Cora", "2,708 papers, 10,556 citation links, 7 topics (node classification, standard split)"),
    ("mutag", "MUTAG", "188 molecules, mutagenic or not (graph classification)"),
];

/// A bundled dataset by id ("karate", "cora", "mutag"). MUTAG comes back as one batch of all
/// 188 graphs (`batch`, `graph_y`).
pub fn bundled(id: &str) -> Result<Graph> {
    let raw = match id.to_ascii_lowercase().as_str() {
        "karate" | "karateclub" | "karate club" => KARATE,
        "cora" => CORA,
        "mutag" => MUTAG,
        other => bail!("no bundled graph dataset {other:?} (karate, cora, mutag)"),
    };
    let text = modeldive_core::datasets::compress::gzip(raw, 1 << 20)?;
    parse_mdg(std::str::from_utf8(&text).map_err(|_| Error::new("bundled graph is not UTF-8"))?)
}

/// The id of a bundled dataset that a model with `features` inputs fits.
pub fn fitting(features: usize, edge_features: usize) -> Option<&'static str> {
    match (features, edge_features) {
        (1433, _) => Some("cora"),
        (7, _) => Some("mutag"),
        (34, _) => Some("karate"),
        _ => None,
    }
}

fn ranges(spec: &str, n: usize) -> Vec<bool> {
    let mut m = vec![false; n];
    for part in spec.split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
            for v in m.iter_mut().take(b.min(n.saturating_sub(1)) + 1).skip(a) {
                *v = true;
            }
        }
    }
    m
}

/// Parse the `mdgraph 1` text format.
pub fn parse_mdg(text: &str) -> Result<Graph> {
    let mut g = Graph::default();
    let mut binary = false;
    let mut node = 0usize;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("mdgraph 1") {
        bail!("not an mdgraph file");
    }
    let mut splits: Vec<(String, String)> = Vec::new();
    let num = |s: Option<&str>| -> Result<usize> { s.and_then(|v| v.parse().ok()).ok_or_else(|| Error::new("mdgraph: bad header number")) };
    for line in lines {
        let mut it = line.split(' ');
        match it.next() {
            Some("title") => g.title = line[6..].to_string(),
            Some("classes") => g.classes = it.map(str::to_string).collect(),
            Some("node_classes") => {
                // Atom types (MUTAG): used as node names.
                let names: Vec<String> = it.map(str::to_string).collect();
                g.names = names;
            }
            Some("nodes") => {
                g.n = num(it.next())?;
                g.f = num(it.next())?;
                g.x = vec![0.0; g.n.checked_mul(g.f).filter(|&v| v < 50_000_000).ok_or_else(|| Error::new("mdgraph: too large"))?];
                g.y = vec![-1; g.n];
                g.batch = vec![0; g.n];
            }
            Some("edges") => {
                let e = num(it.next())?;
                g.edge_f = num(it.next())?;
                g.src.reserve(e);
                g.dst.reserve(e);
            }
            Some("graphs") => g.graphs = num(it.next())?,
            Some("binary") => binary = it.next() == Some("1"),
            Some("split") => {
                let name = it.next().unwrap_or("").to_string();
                splits.push((name, it.next().unwrap_or("").to_string()));
            }
            Some("n") => {
                if node >= g.n {
                    bail!("mdgraph: more node lines than nodes");
                }
                g.y[node] = it.next().and_then(|v| v.parse().ok()).unwrap_or(-1);
                g.batch[node] = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let row = &mut g.x[node * g.f..(node + 1) * g.f];
                for (j, v) in it.filter(|v| !v.is_empty()).enumerate() {
                    if binary {
                        let k: usize = v.parse().map_err(|_| Error::new("mdgraph: bad feature index"))?;
                        if k < row.len() {
                            row[k] = 1.0;
                        }
                    } else if j < row.len() {
                        row[j] = v.parse().unwrap_or(0.0);
                    }
                }
                node += 1;
            }
            Some("g") => g.graph_y.push(it.next().and_then(|v| v.parse().ok()).unwrap_or(-1)),
            Some("e") => {
                let a: u32 = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| Error::new("mdgraph: bad edge"))?;
                let b: u32 = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| Error::new("mdgraph: bad edge"))?;
                g.src.push(a);
                g.dst.push(b);
                for _ in 0..g.edge_f {
                    g.edge_attr.push(it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0));
                }
            }
            _ => {}
        }
    }
    for (name, spec) in splits {
        let m = ranges(&spec, g.n);
        match name.as_str() {
            "train" => g.train = m,
            "val" => g.val = m,
            "test" => g.test = m,
            _ => {}
        }
    }
    // Karate: only the 4 labelled members are a training split; every other member is the test.
    if g.test.is_empty() && !g.train.is_empty() {
        g.test = g.train.iter().map(|&t| !t).collect();
    }
    // MUTAG: node names are atom symbols, node labels the atom type.
    if g.graphs > 1 && !g.names.is_empty() {
        let atoms = std::mem::take(&mut g.names);
        g.names = g.y.iter().map(|&t| atoms.get(t.max(0) as usize).cloned().unwrap_or_default()).collect();
    }
    if g.graphs == 0 {
        g.graphs = 1;
    }
    g.validate()?;
    Ok(g)
}

fn split_row(line: &str) -> Vec<&str> {
    let sep = if line.contains('\t') {
        '\t'
    } else if line.contains(',') {
        ','
    } else if line.contains(';') {
        ';'
    } else {
        ' '
    };
    line.split(sep).map(|s| s.trim().trim_matches('"')).filter(|s| !(sep == ' ' && s.is_empty())).collect()
}

/// An edge list (CSV, TSV or whitespace separated): `source,target[,weight…]` per line, an
/// optional header, node ids as numbers or names. Undirected unless `directed`: each line adds
/// both directions (as PyG's `to_undirected`). Node features: a CSV beside it (`features`) whose
/// first column is the node id (or none: one-hot identity features, as for the Karate club).
pub fn from_edge_list(edges: &Path, features: Option<&Path>, directed: bool) -> Result<Graph> {
    let text = std::fs::read_to_string(edges).map_err(|e| Error::new(format!("{}: {e}", edges.display())))?;
    let mut ids: Vec<String> = Vec::new();
    let mut index = std::collections::HashMap::new();
    let mut id_of = |s: &str, ids: &mut Vec<String>| -> u32 {
        *index.entry(s.to_string()).or_insert_with(|| {
            ids.push(s.to_string());
            (ids.len() - 1) as u32
        })
    };
    let mut pairs = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('%') {
            continue;
        }
        let cols = split_row(line);
        if cols.len() < 2 {
            bail!("{}: line {} has fewer than two columns", edges.display(), ln + 1);
        }
        if ln == 0 && cols[0].parse::<f64>().is_err() && ["source", "src", "from", "node1", "u", "a"].contains(&cols[0].to_ascii_lowercase().as_str()) {
            continue;
        }
        let a = id_of(cols[0], &mut ids);
        let b = id_of(cols[1], &mut ids);
        pairs.push((a, b));
    }
    // Numeric ids keep their numbers when they are 0..n (PyG style); names keep first-seen order.
    let numeric: Option<Vec<usize>> = ids.iter().map(|s| s.parse::<usize>().ok()).collect();
    let (n, remap): (usize, Vec<u32>) = match &numeric {
        Some(nums) if nums.iter().all(|&v| v < 10_000_000) => (nums.iter().max().map_or(0, |m| m + 1), nums.iter().map(|&v| v as u32).collect()),
        _ => (ids.len(), (0..ids.len() as u32).collect()),
    };
    let mut g = Graph { n, graphs: 1, batch: vec![0; n], y: vec![-1; n], title: modeldive_core::source::display_name(edges), ..Default::default() };
    g.names = match &numeric {
        Some(_) => (0..n).map(|i| i.to_string()).collect(),
        None => ids.clone(),
    };
    for (a, b) in pairs {
        let (a, b) = (remap[a as usize], remap[b as usize]);
        g.src.push(a);
        g.dst.push(b);
        if !directed && a != b {
            g.src.push(b);
            g.dst.push(a);
        }
    }
    match features {
        Some(fp) => {
            let ft = std::fs::read_to_string(fp).map_err(|e| Error::new(format!("{}: {e}", fp.display())))?;
            let mut rows: Vec<(usize, Vec<f32>, i64)> = Vec::new();
            let mut label_col = None;
            for (ln, line) in ft.lines().enumerate() {
                let cols = split_row(line.trim());
                if cols.len() < 2 {
                    continue;
                }
                if ln == 0 && cols[1].parse::<f32>().is_err() {
                    label_col = cols.iter().position(|c| matches!(c.to_ascii_lowercase().as_str(), "label" | "y" | "class"));
                    continue;
                }
                let node = g.names.iter().position(|s| s == cols[0]).ok_or_else(|| Error::new(format!("{}: node {:?} is not in the edge list", fp.display(), cols[0])))?;
                let label = label_col.and_then(|c| cols.get(c)).and_then(|v| v.parse().ok()).unwrap_or(-1);
                let vals: Vec<f32> = cols.iter().enumerate().skip(1).filter(|(i, _)| Some(*i) != label_col).map(|(_, v)| v.parse().unwrap_or(0.0)).collect();
                rows.push((node, vals, label));
            }
            g.f = rows.first().map_or(0, |r| r.1.len());
            g.x = vec![0.0; n * g.f];
            for (node, vals, label) in rows {
                for (j, v) in vals.into_iter().take(g.f).enumerate() {
                    g.x[node * g.f + j] = v;
                }
                g.y[node] = label;
            }
        }
        None => {
            g.f = n;
            g.x = vec![0.0; n * n];
            for i in 0..n {
                g.x[i * n + i] = 1.0;
            }
        }
    }
    g.validate()?;
    Ok(g)
}

/// Accuracy of `pred` against labels over a mask (all labelled rows when the mask is empty).
pub fn accuracy(pred: &[usize], labels: &[i64], mask: &[bool]) -> (usize, usize) {
    let mut right = 0;
    let mut total = 0;
    for (i, (&p, &y)) in pred.iter().zip(labels).enumerate() {
        if y < 0 || (!mask.is_empty() && !mask.get(i).copied().unwrap_or(false)) {
            continue;
        }
        total += 1;
        right += (p as i64 == y) as usize;
    }
    (right, total)
}
