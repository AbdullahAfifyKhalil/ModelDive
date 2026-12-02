//! Datasets 3-D for graph datasets (rows that are edges: source/target, src/dst, from/to…): the
//! nodes laid out in 3-D by a force layout (Fruchterman–Reingold with a cell grid for the
//! repulsion), published while it settles, edges kept for drawing. Node features for colour:
//! degree (as "length"), connected component (as "cluster"), the edge rows' label when any.

use std::sync::atomic::{AtomicBool, Ordering};

use modeldive_analysis::manifold::Rng;
use modeldive_core::{obj, Json};

use super::data3d_embed::{normalise, Handle, Modality};

/// Nodes kept (by degree) and layout steps.
const MAX_NODES: usize = 20_000;
const STEPS: usize = 240;

fn key(v: &Json) -> Option<String> {
    v.as_str().map(String::from).or_else(|| v.as_i64().map(|i| i.to_string())).or_else(|| v.as_f64().map(|f| f.to_string()))
}

pub fn run(rows: &[Json], sh: &Handle, stop: &AtomicBool, seed: u64) -> Result<(), String> {
    let first = rows.first().and_then(Json::as_object).ok_or("no rows")?;
    let keys: Vec<String> = first.iter().map(|(k, _)| k.clone()).collect();
    let (a, b) = [("source", "target"), ("src", "dst"), ("from", "to"), ("head", "tail"), ("u", "v"), ("node1", "node2")]
        .into_iter()
        .find(|(a, b)| keys.iter().any(|k| k == a) && keys.iter().any(|k| k == b))
        .ok_or("not an edge list")?;
    let mut ids: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut edge_label: Vec<Option<String>> = Vec::new();
    for r in rows {
        let (Some(s), Some(t)) = (r.get(a).and_then(key), r.get(b).and_then(key)) else { continue };
        let mut id = |k: String| -> u32 {
            if let Some(&i) = ids.get(&k) {
                return i;
            }
            let i = names.len() as u32;
            ids.insert(k.clone(), i);
            names.push(k);
            i
        };
        let (si, ti) = (id(s), id(t));
        edges.push((si, ti));
        edge_label.push(r.get("label").or_else(|| r.get("type")).or_else(|| r.get("relation")).and_then(key));
    }
    let mut n = names.len();
    if n < 2 {
        return Err("The edge list names fewer than two nodes".into());
    }
    let mut degree = vec![0u32; n];
    for &(s, t) in &edges {
        degree[s as usize] += 1;
        degree[t as usize] += 1;
    }
    // Very large graphs: keep the best-connected nodes.
    if n > MAX_NODES {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|x, y| degree[*y].cmp(&degree[*x]));
        let mut remap = vec![u32::MAX; n];
        for (j, &i) in order.iter().take(MAX_NODES).enumerate() {
            remap[i] = j as u32;
        }
        let keep: Vec<(u32, u32)> = edges.iter().filter(|&&(s, t)| remap[s as usize] != u32::MAX && remap[t as usize] != u32::MAX).map(|&(s, t)| (remap[s as usize], remap[t as usize])).collect();
        names = order.iter().take(MAX_NODES).map(|&i| names[i].clone()).collect();
        degree = order.iter().take(MAX_NODES).map(|&i| degree[i]).collect();
        edges = keep;
        edge_label.clear();
        n = MAX_NODES;
    }
    // Components (union–find) as the cluster colouring.
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    for &(s, t) in &edges {
        let (x, y) = (find(&mut p, s as usize), find(&mut p, t as usize));
        p[x] = y;
    }
    let mut comp_id = std::collections::HashMap::new();
    let cluster: Vec<i32> = (0..n).map(|i| {
        let r = find(&mut p, i);
        let k = comp_id.len() as i32;
        *comp_id.entry(r).or_insert(k)
    }).collect();
    // A node's label: the most common label of its edges.
    let mut node_label: Vec<Option<String>> = vec![None; n];
    if !edge_label.is_empty() {
        for (e, l) in edges.iter().zip(&edge_label) {
            if let Some(l) = l {
                node_label[e.0 as usize].get_or_insert_with(|| l.clone());
                node_label[e.1 as usize].get_or_insert_with(|| l.clone());
            }
        }
    }
    if let Ok(mut s) = sh.lock() {
        s.modality = Some(Modality::Graph);
        s.embedder = "3-D force layout (Fruchterman–Reingold)".into();
        s.total = n;
        s.dim = 3;
        s.rows = names.iter().zip(&degree).map(|(nm, d)| obj! { "node" => nm.as_str(), "degree" => *d as i64 }).collect();
        s.splits = vec!["graph".into(); n];
        s.labels = node_label;
        s.lengths = degree.iter().map(|d| *d as f32).collect();
        s.times = vec![None; n];
        s.pred = vec![None; n];
        s.loss = vec![None; n];
        s.cluster = cluster;
        s.clusters = comp_id.len();
        s.dup = vec![-1; n];
        s.outlier = {
            let max = degree.iter().copied().max().unwrap_or(1).max(1) as f32;
            degree.iter().map(|d| 1.0 - *d as f32 / max).collect()
        };
        s.edges = edges.clone();
    }
    // Layout.
    let mut rng = Rng::new(seed);
    let mut pos: Vec<f32> = (0..n * 3).map(|_| rng.normal()).collect();
    let k = (1.0 / n as f32).cbrt() * 2.0;
    let mut temp = 0.5f32;
    for step in 0..STEPS {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut disp = vec![0f32; n * 3];
        // Repulsion through a grid of cells of size 2k: only nearby nodes push.
        let cell = 2.0 * k;
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<u32>> = std::collections::HashMap::new();
        for i in 0..n {
            let c = ((pos[i * 3] / cell).floor() as i32, (pos[i * 3 + 1] / cell).floor() as i32, (pos[i * 3 + 2] / cell).floor() as i32);
            grid.entry(c).or_default().push(i as u32);
        }
        for i in 0..n {
            let c = ((pos[i * 3] / cell).floor() as i32, (pos[i * 3 + 1] / cell).floor() as i32, (pos[i * 3 + 2] / cell).floor() as i32);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let Some(list) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) else { continue };
                        for &j in list {
                            let j = j as usize;
                            if j == i {
                                continue;
                            }
                            let d = [pos[i * 3] - pos[j * 3], pos[i * 3 + 1] - pos[j * 3 + 1], pos[i * 3 + 2] - pos[j * 3 + 2]];
                            let l2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-6);
                            let f = k * k / l2;
                            for c in 0..3 {
                                disp[i * 3 + c] += d[c] * f;
                            }
                        }
                    }
                }
            }
        }
        for &(s, t) in &edges {
            let (s, t) = (s as usize, t as usize);
            if s == t {
                continue;
            }
            let d = [pos[s * 3] - pos[t * 3], pos[s * 3 + 1] - pos[t * 3 + 1], pos[s * 3 + 2] - pos[t * 3 + 2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
            let f = l / k;
            for c in 0..3 {
                disp[s * 3 + c] -= d[c] * f;
                disp[t * 3 + c] += d[c] * f;
            }
        }
        // Gentle pull to the centre keeps components together.
        for i in 0..n {
            let mut l = 0f32;
            for c in 0..3 {
                disp[i * 3 + c] -= pos[i * 3 + c] * 0.05;
                l += disp[i * 3 + c] * disp[i * 3 + c];
            }
            let l = l.sqrt().max(1e-9);
            let m = l.min(temp) / l;
            for c in 0..3 {
                pos[i * 3 + c] += disp[i * 3 + c] * m;
            }
        }
        temp = (temp * 0.985).max(0.005);
        if step % 6 == 5 || step + 1 == STEPS {
            if let Ok(mut s) = sh.lock() {
                s.pos = normalise(&pos, n, 3);
                s.version += 1;
                s.method_step = (step + 1, STEPS);
                s.phase = format!("Force layout step {} of {STEPS}", step + 1);
                s.fraction = (step + 1) as f32 / STEPS as f32;
            }
        }
    }
    if let Ok(mut s) = sh.lock() {
        s.phase = "Done".into();
    }
    Ok(())
}
