//! Graph algorithms: traversal, shortest paths, spanning trees, flow, matching, components,
//! ordering, colouring, tours, centrality, cuts, and grid path finding.

use super::{e, idx_json, nums_json, Entry, Frame, Graph, Input, Kind, Res, Shape, Tracer};
use modeldive_core::{obj, Json};
use std::collections::{BinaryHeap, VecDeque};

const INF: f64 = f64::INFINITY;

fn gf(t: &mut Tracer, note: impl FnOnce() -> String, node: &[f64], hi: &[usize], edges: &[usize], done: &[usize]) {
    t.lazy(note, || Frame::Graph { node: node.to_vec(), hi: hi.to_vec(), edges: edges.to_vec(), done: done.to_vec() });
}

fn dist_json(d: &[f64]) -> Json {
    Json::Array(d.iter().map(|&x| if x.is_finite() { Json::from(x) } else { Json::Null }).collect())
}

fn src(i: &Input) -> Result<usize, String> {
    if i.graph.n == 0 {
        return Err("the graph has no nodes".into());
    }
    Ok(i.k.min(i.graph.n - 1))
}

#[derive(PartialEq)]
struct Q(f64, usize);
impl Eq for Q {}
impl PartialOrd for Q {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Q {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

fn bfs(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let a = i.graph.adj();
    let mut d = vec![INF; i.graph.n];
    let mut order = Vec::new();
    let mut tree = Vec::new();
    d[s] = 0.0;
    let mut q = VecDeque::from([s]);
    while let Some(u) = q.pop_front() {
        order.push(u);
        gf(t, || format!("visit {u}"), &d, &[u], &tree, &order);
        for &(v, _, ei) in &a[u] {
            t.read();
            if d[v].is_infinite() {
                d[v] = d[u] + 1.0;
                tree.push(ei);
                q.push_back(v);
            }
        }
    }
    Ok(obj! { "order" => idx_json(&order), "dist" => dist_json(&d) })
}

fn dfs(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let a = i.graph.adj();
    let mut seen = vec![false; i.graph.n];
    let mut order = Vec::new();
    let mut tree = Vec::new();
    let mut st = vec![(s, usize::MAX)];
    while let Some((u, via)) = st.pop() {
        t.read();
        if seen[u] {
            continue;
        }
        seen[u] = true;
        if via != usize::MAX {
            tree.push(via);
        }
        order.push(u);
        let node: Vec<f64> = (0..i.graph.n).map(|k| order.iter().position(|&x| x == k).map(|p| p as f64).unwrap_or(INF)).collect();
        gf(t, || format!("visit {u}"), &node, &[u], &tree, &order);
        for &(v, _, ei) in a[u].iter().rev() {
            if !seen[v] {
                st.push((v, ei));
            }
        }
    }
    Ok(obj! { "order" => idx_json(&order) })
}

fn iddfs(i: &Input, t: &mut Tracer) -> Res {
    // Depth-limited DFS with growing limits: distances (in edges) from the source.
    let s = src(i)?;
    let a = i.graph.adj();
    let n = i.graph.n;
    let mut d = vec![INF; n];
    d[s] = 0.0;
    fn dl(a: &[Vec<(usize, f64, usize)>], u: usize, depth: usize, lim: usize, d: &mut [f64], path: &mut Vec<usize>, t: &mut Tracer) {
        t.read();
        if (depth as f64) < d[u] {
            d[u] = depth as f64;
        }
        if depth == lim {
            return;
        }
        for &(v, _, _) in &a[u] {
            if !path.contains(&v) {
                path.push(v);
                dl(a, v, depth + 1, lim, d, path, t);
                path.pop();
            }
        }
    }
    let mut lim = 0;
    loop {
        let before = d.iter().filter(|x| x.is_finite()).count();
        dl(&a, s, 0, lim, &mut d, &mut vec![s], t);
        gf(t, || format!("depth limit {lim}"), &d, &[s], &[], &[]);
        let after = d.iter().filter(|x| x.is_finite()).count();
        if after == before && lim > 0 || lim >= n || t.over() {
            break;
        }
        lim += 1;
    }
    Ok(obj! { "dist" => dist_json(&d) })
}

fn bidir_bfs(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let goal = i.graph.n - 1;
    let a = i.graph.adj();
    let n = i.graph.n;
    let (mut ds, mut dt) = (vec![INF; n], vec![INF; n]);
    ds[s] = 0.0;
    dt[goal] = 0.0;
    let (mut qs, mut qt) = (VecDeque::from([s]), VecDeque::from([goal]));
    let mut best = if s == goal { 0.0 } else { INF };
    while !qs.is_empty() && !qt.is_empty() && best.is_infinite() {
        for side in 0..2 {
            let (q, d, other) = if side == 0 { (&mut qs, &mut ds, &dt) } else { (&mut qt, &mut dt, &ds) };
            let layer = q.len();
            for _ in 0..layer {
                let u = q.pop_front().unwrap();
                for &(v, _, _) in &a[u] {
                    t.read();
                    if d[v].is_infinite() {
                        d[v] = d[u] + 1.0;
                        q.push_back(v);
                    }
                    if other[v].is_finite() {
                        best = best.min(d[v] + other[v]);
                    }
                }
            }
            let node: Vec<f64> = (0..n).map(|k| if ds[k].is_finite() { ds[k] } else if dt[k].is_finite() { -dt[k] } else { INF }).collect();
            gf(t, || "frontiers grow from both ends".into(), &node, &[s, goal], &[], &[]);
            if best.is_finite() {
                break;
            }
        }
    }
    Ok(obj! { "distance" => if best.is_finite() { Json::from(best) } else { Json::Null }, "from" => s, "to" => goal })
}

fn dijkstra(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    if i.graph.edges.iter().any(|e| e.2 < 0.0) {
        return Err("Dijkstra needs non-negative weights".into());
    }
    let a = i.graph.adj();
    let n = i.graph.n;
    let mut d = vec![INF; n];
    let mut done = vec![false; n];
    let mut fin = Vec::new();
    let mut via = vec![usize::MAX; n];
    d[s] = 0.0;
    let mut h = BinaryHeap::from([Q(0.0, s)]);
    while let Some(Q(du, u)) = h.pop() {
        t.op(1);
        if done[u] || du > d[u] {
            continue;
        }
        done[u] = true;
        fin.push(u);
        for &(v, w, ei) in &a[u] {
            t.cmp();
            if d[u] + w < d[v] {
                d[v] = d[u] + w;
                via[v] = ei;
                h.push(Q(d[v], v));
                t.write();
            }
        }
        let tree: Vec<usize> = via.iter().copied().filter(|&x| x != usize::MAX).collect();
        gf(t, || format!("settle {u} at {du}"), &d, &[u], &tree, &fin);
    }
    Ok(obj! { "dist" => dist_json(&d) })
}

fn bellman_ford(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let n = i.graph.n;
    let mut es: Vec<(usize, usize, f64, usize)> = i.graph.edges.iter().enumerate().map(|(k, e)| (e.0, e.1, e.2, k)).collect();
    if !i.graph.directed {
        es.extend(i.graph.edges.iter().enumerate().map(|(k, e)| (e.1, e.0, e.2, k)));
    }
    let mut d = vec![INF; n];
    d[s] = 0.0;
    for round in 0..n {
        let mut changed = Vec::new();
        for &(u, v, w, k) in &es {
            t.cmp();
            if d[u].is_finite() && d[u] + w < d[v] {
                d[v] = d[u] + w;
                changed.push(k);
                t.write();
            }
        }
        gf(t, || format!("round {}", round + 1), &d, &[], &changed, &[]);
        if changed.is_empty() {
            return Ok(obj! { "dist" => dist_json(&d), "negative_cycle" => false });
        }
    }
    Ok(obj! { "dist" => dist_json(&d), "negative_cycle" => true })
}

fn spfa(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let a = i.graph.adj();
    let n = i.graph.n;
    let mut d = vec![INF; n];
    let mut inq = vec![false; n];
    let mut cnt = vec![0usize; n];
    d[s] = 0.0;
    let mut q = VecDeque::from([s]);
    inq[s] = true;
    while let Some(u) = q.pop_front() {
        inq[u] = false;
        for &(v, w, _) in &a[u] {
            t.cmp();
            if d[u] + w < d[v] {
                d[v] = d[u] + w;
                if !inq[v] {
                    cnt[v] += 1;
                    if cnt[v] > n {
                        return Ok(obj! { "dist" => dist_json(&d), "negative_cycle" => true });
                    }
                    q.push_back(v);
                    inq[v] = true;
                }
            }
        }
        gf(t, || format!("relax from {u}"), &d, &[u], &[], &[]);
    }
    Ok(obj! { "dist" => dist_json(&d), "negative_cycle" => false })
}

fn zero_one_bfs(i: &Input, t: &mut Tracer) -> Res {
    let s = src(i)?;
    let mut g = i.graph.clone();
    for e in g.edges.iter_mut() {
        e.2 = if e.2 > 10.0 { 1.0 } else { 0.0 };
    }
    let a = g.adj();
    let mut d = vec![INF; g.n];
    d[s] = 0.0;
    let mut q = VecDeque::from([s]);
    while let Some(u) = q.pop_front() {
        for &(v, w, _) in &a[u] {
            t.cmp();
            if d[u] + w < d[v] {
                d[v] = d[u] + w;
                if w == 0.0 {
                    q.push_front(v);
                } else {
                    q.push_back(v);
                }
            }
        }
        gf(t, || format!("pop {u}"), &d, &[u], &[], &[]);
    }
    Ok(obj! { "dist" => dist_json(&d), "note" => "weights above 10 count 1, others 0" })
}

fn floyd(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n > 400 {
        return Err("Floyd–Warshall is limited to 400 nodes here".into());
    }
    let mut m = vec![INF; n * n];
    for k in 0..n {
        m[k * n + k] = 0.0;
    }
    for &(u, v, w) in &i.graph.edges {
        m[u * n + v] = m[u * n + v].min(w);
        if !i.graph.directed {
            m[v * n + u] = m[v * n + u].min(w);
        }
    }
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                t.cmp();
                if m[a * n + k] + m[k * n + b] < m[a * n + b] {
                    m[a * n + b] = m[a * n + k] + m[k * n + b];
                    t.write();
                }
            }
        }
        t.lazy(|| format!("through node {k}"), || Frame::Matrix { m: super::Mat { r: n, c: n, v: m.iter().map(|&x| if x.is_finite() { x } else { -1.0 }).collect() }, hi: (0..n).map(|x| (k, x)).collect() });
    }
    let s = src(i)?;
    Ok(obj! { "dist" => dist_json(&m[s * n..s * n + n]), "all" => Json::Array((0..n).map(|r| dist_json(&m[r * n..r * n + n])).collect()) })
}

fn johnson(i: &Input, t: &mut Tracer) -> Res {
    // Bellman–Ford from a new node gives potentials; then Dijkstra on reweighted edges.
    let n = i.graph.n;
    let mut es: Vec<(usize, usize, f64)> = i.graph.edges.clone();
    if !i.graph.directed {
        es.extend(i.graph.edges.iter().map(|e| (e.1, e.0, e.2)));
    }
    let mut h = vec![0.0; n];
    for _ in 0..n {
        let mut ch = false;
        for &(u, v, w) in &es {
            t.cmp();
            if h[u] + w < h[v] {
                h[v] = h[u] + w;
                ch = true;
            }
        }
        if !ch {
            break;
        }
    }
    gf(t, || "potentials h(v) from Bellman–Ford".into(), &h, &[], &[], &[]);
    let rw = Graph { n, edges: es.iter().map(|&(u, v, w)| (u, v, w + h[u] - h[v])).collect(), directed: true };
    let s = src(i)?;
    let mut all = Vec::new();
    for from in 0..n {
        let r = dijkstra(&Input { graph: rw.clone(), k: from, ..Default::default() }, t)?;
        let d: Vec<f64> = r.get("dist").and_then(Json::as_array).unwrap().iter().enumerate().map(|(v, x)| x.as_f64().map(|x| x - h[from] + h[v]).unwrap_or(INF)).collect();
        all.push(d);
    }
    Ok(obj! { "dist" => dist_json(&all[s]), "all" => Json::Array(all.iter().map(|d| dist_json(d)).collect()) })
}

fn dag_shortest(i: &Input, t: &mut Tracer) -> Res {
    let order = topo(&i.graph, t).ok_or("the graph has a cycle")?;
    let s = src(i)?;
    let a = i.graph.adj();
    let mut d = vec![INF; i.graph.n];
    d[s] = 0.0;
    for &u in &order {
        if d[u].is_finite() {
            for &(v, w, _) in &a[u] {
                t.cmp();
                if d[u] + w < d[v] {
                    d[v] = d[u] + w;
                }
            }
        }
        gf(t, || format!("relax out of {u} in topological order"), &d, &[u], &[], &[]);
    }
    Ok(obj! { "dist" => dist_json(&d) })
}

fn dag_longest(i: &Input, t: &mut Tracer) -> Res {
    let order = topo(&i.graph, t).ok_or("the graph has a cycle")?;
    let a = i.graph.adj();
    let mut d = vec![0.0; i.graph.n];
    for &u in &order {
        for &(v, w, _) in &a[u] {
            t.cmp();
            if d[u] + w > d[v] {
                d[v] = d[u] + w;
            }
        }
        gf(t, || format!("longest path ending at each node, after {u}"), &d, &[u], &[], &[]);
    }
    Ok(obj! { "longest" => d.iter().copied().fold(0.0, f64::max), "ending" => nums_json(&d) })
}

fn topo(g: &Graph, t: &mut Tracer) -> Option<Vec<usize>> {
    let mut indeg = vec![0; g.n];
    for e in &g.edges {
        indeg[e.1] += 1;
    }
    let a = g.adj();
    let mut q: VecDeque<usize> = (0..g.n).filter(|&v| indeg[v] == 0).collect();
    let mut out = Vec::new();
    while let Some(u) = q.pop_front() {
        out.push(u);
        for &(v, _, _) in &a[u] {
            t.op(1);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    (out.len() == g.n).then_some(out)
}

fn need_directed(i: &Input) -> Result<(), String> {
    if i.graph.directed {
        Ok(())
    } else {
        Err("needs a directed graph".into())
    }
}

fn kahn(i: &Input, t: &mut Tracer) -> Res {
    need_directed(i)?;
    let mut indeg = vec![0; i.graph.n];
    for e in &i.graph.edges {
        indeg[e.1] += 1;
    }
    let a = i.graph.adj();
    let mut q: VecDeque<usize> = (0..i.graph.n).filter(|&v| indeg[v] == 0).collect();
    let mut out = Vec::new();
    while let Some(u) = q.pop_front() {
        out.push(u);
        let node: Vec<f64> = indeg.iter().map(|&x| x as f64).collect();
        gf(t, || format!("take {u} (no edges left into it)"), &node, &[u], &[], &out);
        for &(v, _, _) in &a[u] {
            t.op(1);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if out.len() != i.graph.n {
        return Err("the graph has a cycle".into());
    }
    Ok(obj! { "order" => idx_json(&out) })
}

fn topo_dfs(i: &Input, t: &mut Tracer) -> Res {
    need_directed(i)?;
    let a = i.graph.adj();
    let n = i.graph.n;
    let mut state = vec![0u8; n];
    let mut out = Vec::new();
    for s in 0..n {
        if state[s] != 0 {
            continue;
        }
        let mut st = vec![(s, 0usize)];
        state[s] = 1;
        while let Some(&mut (u, ref mut k)) = st.last_mut() {
            t.op(1);
            if *k < a[u].len() {
                let v = a[u][*k].0;
                *k += 1;
                if state[v] == 1 {
                    return Err("the graph has a cycle".into());
                }
                if state[v] == 0 {
                    state[v] = 1;
                    st.push((v, 0));
                }
            } else {
                state[u] = 2;
                out.push(u);
                st.pop();
                gf(t, || format!("{u} finished"), &state.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[u], &[], &out);
            }
        }
    }
    out.reverse();
    Ok(obj! { "order" => idx_json(&out) })
}

/// Union–find with path halving and union by size.
pub struct Dsu {
    pub p: Vec<usize>,
    pub sz: Vec<usize>,
}
impl Dsu {
    pub fn new(n: usize) -> Dsu {
        Dsu { p: (0..n).collect(), sz: vec![1; n] }
    }
    pub fn find(&mut self, mut x: usize) -> usize {
        while self.p[x] != x {
            self.p[x] = self.p[self.p[x]];
            x = self.p[x];
        }
        x
    }
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        if self.sz[a] < self.sz[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.p[b] = a;
        self.sz[a] += self.sz[b];
        true
    }
}

fn mst_out(i: &Input, chosen: &[usize]) -> Res {
    let w: f64 = chosen.iter().map(|&k| i.graph.edges[k].2).sum();
    Ok(obj! { "weight" => w, "edges" => idx_json(chosen) })
}

fn kruskal(i: &Input, t: &mut Tracer) -> Res {
    let mut idx: Vec<usize> = (0..i.graph.edges.len()).collect();
    idx.sort_by(|&a, &b| {
        t.cmp();
        i.graph.edges[a].2.total_cmp(&i.graph.edges[b].2)
    });
    let mut d = Dsu::new(i.graph.n);
    let mut out = Vec::new();
    for k in idx {
        let (u, v, w) = i.graph.edges[k];
        t.op(1);
        if d.union(u, v) {
            out.push(k);
            gf(t, || format!("take edge {u}–{v} ({w})"), &vec![0.0; i.graph.n], &[u, v], &out, &[]);
        }
    }
    mst_out(i, &out)
}

fn prim(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let a = i.graph.adj();
    let mut inside = vec![false; n];
    let mut out = Vec::new();
    let mut best = vec![INF; n];
    let mut via = vec![usize::MAX; n];
    for s in 0..n {
        if inside[s] {
            continue;
        }
        best[s] = 0.0;
        let mut h = BinaryHeap::from([Q(0.0, s)]);
        while let Some(Q(_, u)) = h.pop() {
            t.op(1);
            if inside[u] {
                continue;
            }
            inside[u] = true;
            if via[u] != usize::MAX {
                out.push(via[u]);
            }
            for &(v, w, ei) in &a[u] {
                t.cmp();
                if !inside[v] && w < best[v] {
                    best[v] = w;
                    via[v] = ei;
                    h.push(Q(w, v));
                }
            }
            let done: Vec<usize> = (0..n).filter(|&k| inside[k]).collect();
            gf(t, || format!("add {u}"), &best, &[u], &out, &done);
        }
    }
    mst_out(i, &out)
}

fn boruvka(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut d = Dsu::new(n);
    let mut out = Vec::new();
    loop {
        let mut cheapest = vec![usize::MAX; n];
        for (k, &(u, v, w)) in i.graph.edges.iter().enumerate() {
            let (a, b) = (d.find(u), d.find(v));
            t.cmp();
            if a == b {
                continue;
            }
            for c in [a, b] {
                // Ties broken by edge index so no cycle forms.
                if cheapest[c] == usize::MAX || (w, k) < (i.graph.edges[cheapest[c]].2, cheapest[c]) {
                    cheapest[c] = k;
                }
            }
        }
        let mut any = false;
        for c in 0..n {
            let k = cheapest[c];
            if k != usize::MAX {
                let (u, v, _) = i.graph.edges[k];
                if d.union(u, v) {
                    out.push(k);
                    any = true;
                }
            }
        }
        gf(t, || "every component takes its cheapest outgoing edge".into(), &(0..n).map(|v| d.find(v) as f64).collect::<Vec<_>>(), &[], &out, &[]);
        if !any {
            break;
        }
    }
    mst_out(i, &out)
}

fn reverse_delete(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut keep = vec![true; i.graph.edges.len()];
    let mut idx: Vec<usize> = (0..i.graph.edges.len()).collect();
    idx.sort_by(|&a, &b| i.graph.edges[b].2.total_cmp(&i.graph.edges[a].2));
    let comps = |keep: &[bool], t: &mut Tracer| {
        let mut d = Dsu::new(n);
        let mut c = n;
        for (k, e) in i.graph.edges.iter().enumerate() {
            t.op(1);
            if keep[k] && d.union(e.0, e.1) {
                c -= 1;
            }
        }
        c
    };
    let base = comps(&keep, t);
    for k in idx {
        keep[k] = false;
        if comps(&keep, t) != base {
            keep[k] = true;
        }
        let kept: Vec<usize> = (0..keep.len()).filter(|&x| keep[x]).collect();
        gf(t, || format!("try removing edge {k}"), &vec![0.0; n], &[], &kept, &[]);
    }
    let out: Vec<usize> = (0..keep.len()).filter(|&x| keep[x]).collect();
    mst_out(i, &out)
}

/// Residual graph for flow algorithms (directed; an undirected edge is two arcs).
struct Flow {
    n: usize,
    to: Vec<usize>,
    cap: Vec<f64>,
    head: Vec<Vec<usize>>,
}
impl Flow {
    fn of(g: &Graph) -> Flow {
        let mut f = Flow { n: g.n, to: Vec::new(), cap: Vec::new(), head: vec![Vec::new(); g.n] };
        for &(u, v, w) in &g.edges {
            f.add(u, v, w);
            if !g.directed {
                f.add(v, u, w);
            }
        }
        f
    }
    fn add(&mut self, u: usize, v: usize, c: f64) {
        self.head[u].push(self.to.len());
        self.to.push(v);
        self.cap.push(c);
        self.head[v].push(self.to.len());
        self.to.push(u);
        self.cap.push(0.0);
    }
}

fn st(i: &Input) -> Result<(usize, usize), String> {
    if i.graph.n < 2 {
        return Err("needs at least two nodes".into());
    }
    Ok((0, i.graph.n - 1))
}

fn edmonds_karp(i: &Input, t: &mut Tracer) -> Res {
    let (s, sink) = st(i)?;
    let mut f = Flow::of(&i.graph);
    let mut total = 0.0;
    loop {
        let mut prev = vec![usize::MAX; f.n];
        let mut q = VecDeque::from([s]);
        let mut seen = vec![false; f.n];
        seen[s] = true;
        while let Some(u) = q.pop_front() {
            for &a in &f.head[u] {
                t.read();
                if f.cap[a] > 1e-12 && !seen[f.to[a]] {
                    seen[f.to[a]] = true;
                    prev[f.to[a]] = a;
                    q.push_back(f.to[a]);
                }
            }
        }
        if !seen[sink] {
            break;
        }
        let mut b = INF;
        let mut v = sink;
        while v != s {
            b = b.min(f.cap[prev[v]]);
            v = f.to[prev[v] ^ 1];
        }
        let mut v = sink;
        let mut path = Vec::new();
        while v != s {
            f.cap[prev[v]] -= b;
            f.cap[prev[v] ^ 1] += b;
            t.write();
            path.push(v);
            v = f.to[prev[v] ^ 1];
        }
        total += b;
        gf(t, || format!("augment by {b} (total {total})"), &vec![0.0; f.n], &path, &[], &[]);
    }
    Ok(obj! { "flow" => total })
}

fn ford_fulkerson(i: &Input, t: &mut Tracer) -> Res {
    let (s, sink) = st(i)?;
    let mut f = Flow::of(&i.graph);
    let mut total = 0.0;
    fn go(f: &mut Flow, u: usize, sink: usize, b: f64, seen: &mut [bool], t: &mut Tracer) -> f64 {
        if u == sink {
            return b;
        }
        seen[u] = true;
        for k in 0..f.head[u].len() {
            let a = f.head[u][k];
            t.read();
            let v = f.to[a];
            if f.cap[a] > 1e-12 && !seen[v] {
                let got = go(f, v, sink, b.min(f.cap[a]), seen, t);
                if got > 0.0 {
                    f.cap[a] -= got;
                    f.cap[a ^ 1] += got;
                    return got;
                }
            }
        }
        0.0
    }
    loop {
        let mut seen = vec![false; f.n];
        let b = go(&mut f, s, sink, INF, &mut seen, t);
        if b <= 0.0 {
            break;
        }
        total += b;
        gf(t, || format!("augmenting path adds {b}"), &seen.iter().map(|&x| x as u8 as f64).collect::<Vec<_>>(), &[], &[], &[]);
    }
    Ok(obj! { "flow" => total })
}

fn dinic(i: &Input, t: &mut Tracer) -> Res {
    let (s, sink) = st(i)?;
    let mut f = Flow::of(&i.graph);
    let mut total = 0.0;
    loop {
        let mut level = vec![-1i64; f.n];
        level[s] = 0;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &a in &f.head[u] {
                t.read();
                if f.cap[a] > 1e-12 && level[f.to[a]] < 0 {
                    level[f.to[a]] = level[u] + 1;
                    q.push_back(f.to[a]);
                }
            }
        }
        if level[sink] < 0 {
            break;
        }
        gf(t, || "level graph".into(), &level.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[s, sink], &[], &[]);
        let mut it = vec![0usize; f.n];
        fn push(f: &mut Flow, u: usize, sink: usize, b: f64, level: &[i64], it: &mut [usize], t: &mut Tracer) -> f64 {
            if u == sink {
                return b;
            }
            while it[u] < f.head[u].len() {
                let a = f.head[u][it[u]];
                let v = f.to[a];
                t.read();
                if f.cap[a] > 1e-12 && level[v] == level[u] + 1 {
                    let d = push(f, v, sink, b.min(f.cap[a]), level, it, t);
                    if d > 0.0 {
                        f.cap[a] -= d;
                        f.cap[a ^ 1] += d;
                        return d;
                    }
                }
                it[u] += 1;
            }
            0.0
        }
        loop {
            let d = push(&mut f, s, sink, INF, &level, &mut it, t);
            if d <= 0.0 {
                break;
            }
            total += d;
        }
    }
    Ok(obj! { "flow" => total })
}

fn push_relabel(i: &Input, t: &mut Tracer) -> Res {
    let (s, sink) = st(i)?;
    let mut f = Flow::of(&i.graph);
    let n = f.n;
    let mut h = vec![0usize; n];
    let mut ex = vec![0.0; n];
    h[s] = n;
    for k in 0..f.head[s].len() {
        let a = f.head[s][k];
        let c = f.cap[a];
        f.cap[a] = 0.0;
        f.cap[a ^ 1] += c;
        ex[f.to[a]] += c;
        ex[s] -= c;
    }
    let mut active: VecDeque<usize> = (0..n).filter(|&v| v != s && v != sink && ex[v] > 1e-12).collect();
    while let Some(u) = active.pop_front() {
        while ex[u] > 1e-12 {
            let mut pushed = false;
            for k in 0..f.head[u].len() {
                let a = f.head[u][k];
                let v = f.to[a];
                t.read();
                if f.cap[a] > 1e-12 && h[u] == h[v] + 1 {
                    let d = ex[u].min(f.cap[a]);
                    f.cap[a] -= d;
                    f.cap[a ^ 1] += d;
                    ex[u] -= d;
                    ex[v] += d;
                    t.write();
                    if v != s && v != sink && !active.contains(&v) {
                        active.push_back(v);
                    }
                    pushed = true;
                    if ex[u] <= 1e-12 {
                        break;
                    }
                }
            }
            if !pushed {
                let m = f.head[u].iter().filter(|&&a| f.cap[a] > 1e-12).map(|&a| h[f.to[a]]).min();
                match m {
                    Some(m) => h[u] = m + 1,
                    None => break,
                }
                t.op(1);
                if h[u] > 2 * n + 2 {
                    break;
                }
            }
            gf(t, || format!("node {u}: height {}, excess {:.3}", h[u], ex[u]), &ex, &[u], &[], &[]);
        }
    }
    Ok(obj! { "flow" => ex[sink] })
}

fn min_cost_flow(i: &Input, t: &mut Tracer) -> Res {
    // Successive shortest paths (Bellman–Ford on the residual graph); cost = weight, capacity =
    // the `cap` parameter on every edge, sending as much flow as possible from 0 to n−1.
    let (s, sink) = st(i)?;
    let capv = i.p("cap", 1.0);
    let n = i.graph.n;
    let mut to = Vec::new();
    let mut cap = Vec::new();
    let mut cost = Vec::new();
    let mut add = |u: usize, v: usize, c: f64, w: f64| {
        to.push((u, v));
        cap.push(c);
        cost.push(w);
        to.push((v, u));
        cap.push(0.0);
        cost.push(-w);
    };
    for &(u, v, w) in &i.graph.edges {
        add(u, v, capv, w);
        if !i.graph.directed {
            add(v, u, capv, w);
        }
    }
    let (mut flow, mut total) = (0.0, 0.0);
    loop {
        let mut d = vec![INF; n];
        let mut prev = vec![usize::MAX; n];
        d[s] = 0.0;
        for _ in 0..n {
            let mut ch = false;
            for a in 0..to.len() {
                t.cmp();
                let (u, v) = to[a];
                if cap[a] > 1e-12 && d[u] + cost[a] < d[v] - 1e-12 {
                    d[v] = d[u] + cost[a];
                    prev[v] = a;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        if d[sink].is_infinite() {
            break;
        }
        let mut b = INF;
        let mut v = sink;
        while v != s {
            b = b.min(cap[prev[v]]);
            v = to[prev[v]].0;
        }
        let mut v = sink;
        while v != s {
            cap[prev[v]] -= b;
            cap[prev[v] ^ 1] += b;
            v = to[prev[v]].0;
        }
        flow += b;
        total += b * d[sink];
        gf(t, || format!("cheapest path costs {} per unit; flow {flow}", d[sink]), &d, &[s, sink], &[], &[]);
    }
    Ok(obj! { "flow" => flow, "cost" => total })
}

fn sides(i: &Input) -> (Vec<usize>, Vec<Vec<usize>>) {
    // Left side: even nodes; edges go to odd nodes.
    let n = i.graph.n;
    let mut adj = vec![Vec::new(); n];
    for &(u, v, _) in &i.graph.edges {
        if u % 2 == 0 && v % 2 == 1 {
            adj[u].push(v);
        } else if v % 2 == 0 && u % 2 == 1 {
            adj[v].push(u);
        }
    }
    ((0..n).filter(|v| v % 2 == 0).collect(), adj)
}

fn kuhn(i: &Input, t: &mut Tracer) -> Res {
    let (left, adj) = sides(i);
    let n = i.graph.n;
    let mut mt = vec![usize::MAX; n];
    fn tr(u: usize, adj: &[Vec<usize>], seen: &mut [bool], mt: &mut [usize], t: &mut Tracer) -> bool {
        for &v in &adj[u] {
            t.read();
            if !seen[v] {
                seen[v] = true;
                if mt[v] == usize::MAX || tr(mt[v], adj, seen, mt, t) {
                    mt[v] = u;
                    return true;
                }
            }
        }
        false
    }
    let mut size = 0;
    for &u in &left {
        let mut seen = vec![false; n];
        if tr(u, &adj, &mut seen, &mut mt, t) {
            size += 1;
        }
        let node: Vec<f64> = mt.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect();
        gf(t, || format!("try to match {u}: size {size}"), &node, &[u], &[], &[]);
    }
    let pairs: Vec<Json> = (0..n).filter(|&v| mt[v] != usize::MAX).map(|v| Json::Array(vec![mt[v].into(), v.into()])).collect();
    Ok(obj! { "size" => size, "pairs" => Json::Array(pairs) })
}

fn hopcroft_karp(i: &Input, t: &mut Tracer) -> Res {
    let (left, adj) = sides(i);
    let n = i.graph.n;
    let (mut ml, mut mr) = (vec![usize::MAX; n], vec![usize::MAX; n]);
    let mut size = 0;
    loop {
        let mut dist = vec![INF; n];
        let mut q = VecDeque::new();
        for &u in &left {
            if ml[u] == usize::MAX {
                dist[u] = 0.0;
                q.push_back(u);
            }
        }
        let mut found = false;
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                t.read();
                let w = mr[v];
                if w == usize::MAX {
                    found = true;
                } else if dist[w].is_infinite() {
                    dist[w] = dist[u] + 1.0;
                    q.push_back(w);
                }
            }
        }
        if !found {
            break;
        }
        fn aug(u: usize, adj: &[Vec<usize>], dist: &mut [f64], ml: &mut [usize], mr: &mut [usize], t: &mut Tracer) -> bool {
            for k in 0..adj[u].len() {
                let v = adj[u][k];
                t.read();
                let w = mr[v];
                if w == usize::MAX || (dist[w] == dist[u] + 1.0 && aug(w, adj, dist, ml, mr, t)) {
                    ml[u] = v;
                    mr[v] = u;
                    return true;
                }
            }
            dist[u] = INF;
            false
        }
        for &u in &left {
            if ml[u] == usize::MAX && aug(u, &adj, &mut dist, &mut ml, &mut mr, t) {
                size += 1;
            }
        }
        gf(t, || format!("phase done: matching size {size}"), &dist, &[], &[], &[]);
    }
    Ok(obj! { "size" => size })
}

fn tarjan_scc(i: &Input, t: &mut Tracer) -> Res {
    let a = i.graph.adj();
    let n = i.graph.n;
    let mut idx = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut on = vec![false; n];
    let mut st = Vec::new();
    let mut comp = vec![usize::MAX; n];
    let mut c = 0;
    let mut counter = 0;
    fn sc(u: usize, a: &[Vec<(usize, f64, usize)>], idx: &mut [usize], low: &mut [usize], on: &mut [bool], st: &mut Vec<usize>, comp: &mut [usize], c: &mut usize, counter: &mut usize, t: &mut Tracer) {
        idx[u] = *counter;
        low[u] = *counter;
        *counter += 1;
        st.push(u);
        on[u] = true;
        for &(v, _, _) in &a[u] {
            t.read();
            if idx[v] == usize::MAX {
                sc(v, a, idx, low, on, st, comp, c, counter, t);
                low[u] = low[u].min(low[v]);
            } else if on[v] {
                low[u] = low[u].min(idx[v]);
            }
        }
        if low[u] == idx[u] {
            loop {
                let w = st.pop().unwrap();
                on[w] = false;
                comp[w] = *c;
                if w == u {
                    break;
                }
            }
            *c += 1;
            let node: Vec<f64> = comp.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect();
            gf(t, || format!("component {} closed at {u}", *c - 1), &node, &[u], &[], &[]);
        }
    }
    for s in 0..n {
        if idx[s] == usize::MAX {
            sc(s, &a, &mut idx, &mut low, &mut on, &mut st, &mut comp, &mut c, &mut counter, t);
        }
    }
    Ok(obj! { "count" => c, "component" => idx_json(&comp) })
}

fn kosaraju(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let a = i.graph.adj();
    let mut ra = vec![Vec::new(); n];
    for &(u, v, _) in &i.graph.edges {
        ra[v].push(u);
        if !i.graph.directed {
            ra[u].push(v);
        }
    }
    let mut seen = vec![false; n];
    let mut order = Vec::new();
    for s in 0..n {
        if seen[s] {
            continue;
        }
        let mut stck = vec![(s, 0usize)];
        seen[s] = true;
        while let Some(&mut (u, ref mut k)) = stck.last_mut() {
            t.read();
            if *k < a[u].len() {
                let v = a[u][*k].0;
                *k += 1;
                if !seen[v] {
                    seen[v] = true;
                    stck.push((v, 0));
                }
            } else {
                order.push(u);
                stck.pop();
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut c = 0;
    for &s in order.iter().rev() {
        if comp[s] != usize::MAX {
            continue;
        }
        let mut stck = vec![s];
        comp[s] = c;
        while let Some(u) = stck.pop() {
            for &v in &ra[u] {
                t.read();
                if comp[v] == usize::MAX {
                    comp[v] = c;
                    stck.push(v);
                }
            }
        }
        c += 1;
        gf(t, || format!("component {}", c - 1), &comp.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect::<Vec<_>>(), &[s], &[], &[]);
    }
    Ok(obj! { "count" => c, "component" => idx_json(&comp) })
}

fn components(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut d = Dsu::new(n);
    for (k, &(u, v, _)) in i.graph.edges.iter().enumerate() {
        t.op(1);
        d.union(u, v);
        gf(t, || format!("join along edge {k}"), &(0..n).map(|x| d.p[x] as f64).collect::<Vec<_>>(), &[u, v], &[k], &[]);
    }
    let mut roots: Vec<usize> = (0..n).map(|v| d.find(v)).collect();
    let mut ids: Vec<usize> = roots.clone();
    ids.sort();
    ids.dedup();
    for r in roots.iter_mut() {
        *r = ids.binary_search(r).unwrap();
    }
    Ok(obj! { "count" => ids.len(), "component" => idx_json(&roots) })
}

fn components_bfs(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut comp = vec![usize::MAX; n];
    let mut c = 0;
    for s in 0..n {
        if comp[s] != usize::MAX {
            continue;
        }
        comp[s] = c;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &(v, _, _) in &a[u] {
                t.read();
                if comp[v] == usize::MAX {
                    comp[v] = c;
                    q.push_back(v);
                }
            }
        }
        gf(t, || format!("component {c} from {s}"), &comp.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect::<Vec<_>>(), &[s], &[], &[]);
        c += 1;
    }
    Ok(obj! { "count" => c, "component" => idx_json(&comp) })
}

fn low_link(i: &Input, t: &mut Tracer) -> (Vec<usize>, Vec<usize>) {
    // (bridges as edge indices, articulation points), iterative DFS on an undirected graph.
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut tin = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut timer = 0;
    let mut bridges = Vec::new();
    let mut art = vec![false; n];
    for s in 0..n {
        if tin[s] != usize::MAX {
            continue;
        }
        let mut stck: Vec<(usize, usize, usize)> = vec![(s, usize::MAX, 0)];
        tin[s] = timer;
        low[s] = timer;
        timer += 1;
        let mut root_children = 0;
        while let Some(&mut (u, pe, ref mut k)) = stck.last_mut() {
            t.read();
            if *k < a[u].len() {
                let (v, _, ei) = a[u][*k];
                *k += 1;
                if ei == pe {
                    continue;
                }
                if tin[v] == usize::MAX {
                    tin[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    if u == s {
                        root_children += 1;
                    }
                    stck.push((v, ei, 0));
                } else {
                    low[u] = low[u].min(tin[v]);
                }
            } else {
                stck.pop();
                if let Some(&(p, _, _)) = stck.last() {
                    low[p] = low[p].min(low[u]);
                    if low[u] > tin[p] {
                        bridges.push(pe);
                    }
                    if p != s && low[u] >= tin[p] {
                        art[p] = true;
                    }
                }
                gf(t, || format!("{u} done, low {}", low[u]), &low.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[u], &bridges, &[]);
            }
        }
        if root_children > 1 {
            art[s] = true;
        }
    }
    bridges.sort();
    (bridges, (0..n).filter(|&v| art[v]).collect())
}

fn bridges(i: &Input, t: &mut Tracer) -> Res {
    let (b, _) = low_link(i, t);
    Ok(obj! { "bridges" => idx_json(&b) })
}

fn articulation(i: &Input, t: &mut Tracer) -> Res {
    let (_, a) = low_link(i, t);
    Ok(obj! { "points" => idx_json(&a) })
}

fn hierholzer(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let deg: Vec<usize> = a.iter().map(Vec::len).collect();
    let odd: Vec<usize> = (0..n).filter(|&v| deg[v] % 2 == 1).collect();
    if !odd.is_empty() && odd.len() != 2 {
        return Err(format!("no Euler path: {} nodes have odd degree", odd.len()));
    }
    let start = odd.first().copied().unwrap_or_else(|| (0..n).find(|&v| deg[v] > 0).unwrap_or(0));
    let mut used = vec![false; g.edges.len()];
    let mut ptr = vec![0; n];
    let mut st = vec![start];
    let mut path = Vec::new();
    while let Some(&u) = st.last() {
        while ptr[u] < a[u].len() && used[a[u][ptr[u]].2] {
            ptr[u] += 1;
        }
        t.op(1);
        if ptr[u] == a[u].len() {
            path.push(u);
            st.pop();
        } else {
            let (v, _, ei) = a[u][ptr[u]];
            used[ei] = true;
            st.push(v);
            let done: Vec<usize> = (0..used.len()).filter(|&k| used[k]).collect();
            gf(t, || format!("walk {u}→{v}"), &vec![0.0; n], &[v], &done, &path);
        }
    }
    if used.iter().any(|u| !u) {
        return Err("no Euler path: the edges are not connected".into());
    }
    path.reverse();
    Ok(obj! { "path" => idx_json(&path) })
}

fn bipartite(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut col = vec![-1.0; n];
    for s in 0..n {
        if col[s] >= 0.0 {
            continue;
        }
        col[s] = 0.0;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &(v, _, _) in &a[u] {
                t.cmp();
                if col[v] < 0.0 {
                    col[v] = 1.0 - col[u];
                    q.push_back(v);
                } else if col[v] == col[u] {
                    gf(t, || format!("odd cycle through {u}–{v}"), &col, &[u, v], &[], &[]);
                    return Ok(obj! { "bipartite" => false });
                }
            }
            gf(t, || format!("colour around {u}"), &col, &[u], &[], &[]);
        }
    }
    Ok(obj! { "bipartite" => true, "side" => nums_json(&col) })
}

fn cycle_detect(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if i.graph.directed {
        let r = topo(&i.graph, t);
        gf(t, || "Kahn's order covers every node only when there is no cycle".into(), &vec![0.0; n], &[], &[], &r.clone().unwrap_or_default());
        return Ok(obj! { "cycle" => r.is_none() });
    }
    let mut d = Dsu::new(n);
    for (k, e) in i.graph.edges.iter().enumerate() {
        t.op(1);
        if !d.union(e.0, e.1) {
            gf(t, || format!("edge {k} closes a cycle"), &vec![0.0; n], &[e.0, e.1], &[k], &[]);
            return Ok(obj! { "cycle" => true });
        }
    }
    Ok(obj! { "cycle" => false })
}

fn colour_with(i: &Input, t: &mut Tracer, order: Vec<usize>) -> Res {
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut col = vec![-1.0; n];
    for u in order {
        let used: Vec<f64> = a[u].iter().map(|&(v, _, _)| col[v]).collect();
        t.op(used.len() as u64);
        let mut c = 0.0;
        while used.contains(&c) {
            c += 1.0;
        }
        col[u] = c;
        gf(t, || format!("{u} gets colour {c}"), &col, &[u], &[], &[]);
    }
    let k = col.iter().copied().fold(-1.0, f64::max) + 1.0;
    Ok(obj! { "colours" => k, "colour" => nums_json(&col) })
}

fn greedy_colour(i: &Input, t: &mut Tracer) -> Res {
    colour_with(i, t, (0..i.graph.n).collect())
}

fn welsh_powell(i: &Input, t: &mut Tracer) -> Res {
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut o: Vec<usize> = (0..i.graph.n).collect();
    o.sort_by_key(|&v| std::cmp::Reverse(a[v].len()));
    colour_with(i, t, o)
}

fn dsatur(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut g = i.graph.clone();
    g.directed = false;
    let a = g.adj();
    let mut col = vec![-1.0f64; n];
    for _ in 0..n {
        // Most distinct neighbour colours, then highest degree.
        let u = (0..n)
            .filter(|&v| col[v] < 0.0)
            .max_by_key(|&v| {
                let mut s: Vec<i64> = a[v].iter().filter(|x| col[x.0] >= 0.0).map(|x| col[x.0] as i64).collect();
                s.sort();
                s.dedup();
                t.op(1);
                (s.len(), a[v].len(), std::cmp::Reverse(v))
            })
            .unwrap();
        let used: Vec<f64> = a[u].iter().map(|&(v, _, _)| col[v]).collect();
        let mut c = 0.0;
        while used.contains(&c) {
            c += 1.0;
        }
        col[u] = c;
        gf(t, || format!("{u} (most saturated) gets colour {c}"), &col, &[u], &[], &[]);
    }
    let k = col.iter().copied().fold(-1.0, f64::max) + 1.0;
    Ok(obj! { "colours" => k, "colour" => nums_json(&col) })
}

/// Complete distance matrix: edge weights, missing edges by shortest paths.
fn metric(i: &Input, t: &mut Tracer) -> Vec<Vec<f64>> {
    let n = i.graph.n;
    let mut m = vec![vec![INF; n]; n];
    for k in 0..n {
        m[k][k] = 0.0;
    }
    for &(u, v, w) in &i.graph.edges {
        m[u][v] = m[u][v].min(w);
        m[v][u] = m[v][u].min(w);
    }
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                t.op(1);
                if m[a][k] + m[k][b] < m[a][b] {
                    m[a][b] = m[a][k] + m[k][b];
                }
            }
        }
    }
    m
}

fn tour_out(t: &mut Tracer, n: usize, tour: &[usize], len: f64) -> Res {
    gf(t, || format!("tour length {len}"), &vec![0.0; n], tour, &[], tour);
    Ok(obj! { "length" => len, "tour" => idx_json(tour) })
}

fn tour_len(m: &[Vec<f64>], tour: &[usize]) -> f64 {
    (0..tour.len()).map(|k| m[tour[k]][tour[(k + 1) % tour.len()]]).sum()
}

fn tsp_nn(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let m = metric(i, t);
    let mut tour = vec![0];
    let mut used = vec![false; n];
    used[0] = true;
    for _ in 1..n {
        let u = *tour.last().unwrap();
        let v = (0..n).filter(|&v| !used[v]).min_by(|&a, &b| {
            t.cmp();
            m[u][a].total_cmp(&m[u][b])
        }).unwrap();
        used[v] = true;
        tour.push(v);
        gf(t, || format!("nearest to {u} is {v}"), &vec![0.0; n], &tour, &[], &tour);
    }
    let len = tour_len(&m, &tour);
    tour_out(t, n, &tour, len)
}

fn held_karp(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n > 16 {
        return Err("Held–Karp is limited to 16 nodes (2^n · n² states)".into());
    }
    let m = metric(i, t);
    let full = 1usize << n;
    let mut dp = vec![INF; full * n];
    let mut par = vec![usize::MAX; full * n];
    dp[n] = 0.0;
    for mask in 1..full {
        if mask & 1 == 0 {
            continue;
        }
        for u in 0..n {
            let cur = dp[mask * n + u];
            if cur.is_infinite() {
                continue;
            }
            for v in 0..n {
                if mask & (1 << v) != 0 {
                    continue;
                }
                t.cmp();
                let nm = mask | (1 << v);
                if cur + m[u][v] < dp[nm * n + v] {
                    dp[nm * n + v] = cur + m[u][v];
                    par[nm * n + v] = u;
                }
            }
        }
        if mask.count_ones() as usize == n / 2 {
            gf(t, || format!("subsets of size {}", n / 2), &(0..n).map(|v| dp[mask * n + v]).collect::<Vec<_>>(), &[], &[], &[]);
        }
    }
    let last = (0..n).min_by(|&a, &b| (dp[(full - 1) * n + a] + m[a][0]).total_cmp(&(dp[(full - 1) * n + b] + m[b][0]))).unwrap();
    let len = dp[(full - 1) * n + last] + m[last][0];
    let mut tour = Vec::new();
    let (mut mask, mut u) = (full - 1, last);
    while u != usize::MAX {
        tour.push(u);
        let p = par[mask * n + u];
        mask &= !(1 << u);
        u = p;
    }
    tour.reverse();
    tour_out(t, n, &tour, len)
}

fn two_opt(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let m = metric(i, t);
    let mut tour: Vec<usize> = (0..n).collect();
    let mut better = true;
    while better {
        better = false;
        for a in 1..n.saturating_sub(1) {
            for b in a + 1..n {
                t.cmp();
                let (p, q, r, s) = (tour[a - 1], tour[a], tour[b], tour[(b + 1) % n]);
                if m[p][r] + m[q][s] < m[p][q] + m[r][s] - 1e-12 {
                    tour[a..=b].reverse();
                    better = true;
                    let l = tour_len(&m, &tour);
                    gf(t, || format!("reverse {a}..{b}: length {l}"), &vec![0.0; n], &tour, &[], &tour);
                }
            }
        }
    }
    let len = tour_len(&m, &tour);
    tour_out(t, n, &tour, len)
}

fn pagerank(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n == 0 {
        return Err("empty graph".into());
    }
    let dmp = i.p("damping", 0.85);
    let a = i.graph.adj();
    let mut r = vec![1.0 / n as f64; n];
    for it in 0..200 {
        let mut nr = vec![(1.0 - dmp) / n as f64; n];
        let dangling: f64 = (0..n).filter(|&u| a[u].is_empty()).map(|u| r[u]).sum();
        for u in 0..n {
            for &(v, _, _) in &a[u] {
                t.op(1);
                nr[v] += dmp * r[u] / a[u].len() as f64;
            }
        }
        for x in nr.iter_mut() {
            *x += dmp * dangling / n as f64;
        }
        let diff: f64 = nr.iter().zip(&r).map(|(a, b)| (a - b).abs()).sum();
        r = nr;
        gf(t, || format!("iteration {}: change {diff:.2e}", it + 1), &r, &[], &[], &[]);
        if diff < 1e-12 {
            break;
        }
    }
    Ok(obj! { "rank" => nums_json(&r) })
}

fn brandes(i: &Input, t: &mut Tracer) -> Res {
    // Unweighted betweenness centrality.
    let n = i.graph.n;
    let a = i.graph.adj();
    let mut cb = vec![0.0; n];
    for s in 0..n {
        let mut stck = Vec::new();
        let mut pred = vec![Vec::new(); n];
        let mut sigma = vec![0.0; n];
        let mut d = vec![-1i64; n];
        sigma[s] = 1.0;
        d[s] = 0;
        let mut q = VecDeque::from([s]);
        while let Some(v) = q.pop_front() {
            stck.push(v);
            for &(w, _, _) in &a[v] {
                t.op(1);
                if d[w] < 0 {
                    d[w] = d[v] + 1;
                    q.push_back(w);
                }
                if d[w] == d[v] + 1 {
                    sigma[w] += sigma[v];
                    pred[w].push(v);
                }
            }
        }
        let mut delta = vec![0.0; n];
        while let Some(w) = stck.pop() {
            for &v in &pred[w] {
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w]);
            }
            if w != s {
                cb[w] += delta[w];
            }
        }
        gf(t, || format!("after source {s}"), &cb, &[s], &[], &[]);
    }
    if !i.graph.directed {
        for x in cb.iter_mut() {
            *x /= 2.0;
        }
    }
    Ok(obj! { "betweenness" => nums_json(&cb) })
}

fn closeness(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut c = vec![0.0; n];
    for s in 0..n {
        let mut q = Input { graph: i.graph.clone(), k: s, ..Default::default() };
        q.graph.edges.iter_mut().for_each(|e| e.2 = 1.0);
        let r = dijkstra(&q, &mut Tracer::quiet())?;
        let d: Vec<f64> = r.get("dist").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();
        let sum: f64 = d.iter().sum();
        t.op(n as u64);
        c[s] = if sum > 0.0 { (d.len() - 1) as f64 / sum } else { 0.0 };
        gf(t, || format!("closeness of {s}"), &c, &[s], &[], &[]);
    }
    Ok(obj! { "closeness" => nums_json(&c) })
}

fn simple_adj(i: &Input) -> Vec<Vec<bool>> {
    let n = i.graph.n;
    let mut m = vec![vec![false; n]; n];
    for &(u, v, _) in &i.graph.edges {
        if u != v {
            m[u][v] = true;
            m[v][u] = true;
        }
    }
    m
}

fn triangles(i: &Input, t: &mut Tracer) -> Res {
    // Node-iterator over ordered neighbours (u < v < w).
    let n = i.graph.n;
    let m = simple_adj(i);
    let mut c = 0;
    let mut per = vec![0.0; n];
    for u in 0..n {
        for v in u + 1..n {
            if !m[u][v] {
                continue;
            }
            for w in v + 1..n {
                t.op(1);
                if m[u][w] && m[v][w] {
                    c += 1;
                    per[u] += 1.0;
                    per[v] += 1.0;
                    per[w] += 1.0;
                    gf(t, || format!("triangle {u}, {v}, {w}"), &per, &[u, v, w], &[], &[]);
                }
            }
        }
    }
    Ok(obj! { "triangles" => c })
}

fn bron_kerbosch(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n > 64 {
        return Err("limited to 64 nodes".into());
    }
    let m = simple_adj(i);
    let nb: Vec<u64> = (0..n).map(|u| (0..n).filter(|&v| m[u][v]).fold(0u64, |a, v| a | (1 << v))).collect();
    let mut best = 0u64;
    fn bk(r: u64, mut p: u64, mut x: u64, nb: &[u64], best: &mut u64, t: &mut Tracer) {
        t.op(1);
        if t.over() {
            return;
        }
        if p == 0 && x == 0 {
            if r.count_ones() > best.count_ones() {
                *best = r;
                let v: Vec<usize> = (0..64).filter(|&k| r >> k & 1 == 1).collect();
                gf(t, || format!("maximal clique of size {}", v.len()), &vec![0.0; nb.len()], &v, &[], &v);
            }
            return;
        }
        let u = (p | x).trailing_zeros() as usize;
        let mut cand = p & !nb[u];
        while cand != 0 {
            let v = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            bk(r | (1 << v), p & nb[v], x & nb[v], nb, best, t);
            p &= !(1 << v);
            x |= 1 << v;
        }
    }
    let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    bk(0, all, 0, &nb, &mut best, t);
    let v: Vec<usize> = (0..n).filter(|&k| best >> k & 1 == 1).collect();
    Ok(obj! { "size" => v.len(), "clique" => idx_json(&v) })
}

fn warshall(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut r = vec![vec![false; n]; n];
    for k in 0..n {
        r[k][k] = true;
    }
    for &(u, v, _) in &i.graph.edges {
        r[u][v] = true;
        if !i.graph.directed {
            r[v][u] = true;
        }
    }
    for k in 0..n {
        for a in 0..n {
            if r[a][k] {
                for b in 0..n {
                    t.op(1);
                    if r[k][b] {
                        r[a][b] = true;
                    }
                }
            }
        }
        t.lazy(|| format!("through {k}"), || Frame::Matrix { m: super::Mat { r: n, c: n, v: r.iter().flatten().map(|&x| x as u8 as f64).collect() }, hi: (0..n).map(|x| (x, k)).collect() });
    }
    let count: usize = r.iter().flatten().filter(|&&x| x).count();
    Ok(obj! { "reachable_pairs" => count })
}

fn stoer_wagner(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n < 2 {
        return Err("needs two nodes".into());
    }
    let mut w = vec![vec![0.0; n]; n];
    for &(u, v, c) in &i.graph.edges {
        if u != v {
            w[u][v] += c;
            w[v][u] += c;
        }
    }
    let mut alive: Vec<usize> = (0..n).collect();
    let mut best = INF;
    while alive.len() > 1 {
        let mut a = vec![0.0f64; n];
        let mut added = vec![false; n];
        let (mut prev, mut last) = (alive[0], alive[0]);
        for _ in 0..alive.len() {
            let sel = *alive.iter().filter(|&&v| !added[v]).max_by(|&&x, &&y| {
                t.cmp();
                a[x].total_cmp(&a[y])
            }).unwrap();
            added[sel] = true;
            prev = last;
            last = sel;
            for &v in &alive {
                t.op(1);
                a[v] += w[sel][v];
            }
        }
        let cut = alive.iter().filter(|&&v| v != last).map(|&v| w[last][v]).sum::<f64>();
        best = best.min(cut);
        gf(t, || format!("phase cut {cut}; merge {last} into {prev}"), &a, &[prev, last], &[], &[]);
        for v in 0..n {
            w[prev][v] += w[last][v];
            w[v][prev] = w[prev][v];
        }
        w[prev][prev] = 0.0;
        alive.retain(|&v| v != last);
    }
    Ok(obj! { "min_cut" => best })
}

fn karger(i: &Input, t: &mut Tracer) -> Res {
    // Repeated random contractions (counts edges crossing; weights ignored).
    let n = i.graph.n;
    if n < 2 || i.graph.edges.is_empty() {
        return Err("needs edges".into());
    }
    let mut r = super::Rng(i.seed ^ 0xca);
    let trials = (n * n).clamp(10, 400);
    let mut best = usize::MAX;
    for tr in 0..trials {
        let mut d = Dsu::new(n);
        let mut left = n;
        while left > 2 {
            let e = i.graph.edges[r.below(i.graph.edges.len())];
            t.op(1);
            if d.union(e.0, e.1) {
                left -= 1;
            }
        }
        let cut = i.graph.edges.iter().filter(|e| d.find(e.0) != d.find(e.1)).count();
        if cut < best {
            best = cut;
            gf(t, || format!("trial {tr}: cut {cut}"), &(0..n).map(|v| d.find(v) as f64).collect::<Vec<_>>(), &[], &[], &[]);
        }
    }
    Ok(obj! { "min_cut_edges" => best, "trials" => trials })
}

fn tree_of(i: &Input) -> Result<Vec<Vec<(usize, f64)>>, String> {
    let n = i.graph.n;
    let mut a = vec![Vec::new(); n];
    for &(u, v, w) in &i.graph.edges {
        a[u].push((v, w));
        a[v].push((u, w));
    }
    if i.graph.edges.len() + 1 != n {
        return Err("needs a tree (n − 1 edges)".into());
    }
    Ok(a)
}

fn tree_input(i: &Input) -> Input {
    // Generated graphs have their spanning tree first: keep it.
    let mut q = i.clone();
    q.graph.edges.truncate(i.graph.n.saturating_sub(1));
    q.graph.directed = false;
    q
}

fn far(a: &[Vec<(usize, f64)>], s: usize, t: &mut Tracer) -> (usize, Vec<f64>) {
    let mut d = vec![INF; a.len()];
    d[s] = 0.0;
    let mut st = vec![s];
    while let Some(u) = st.pop() {
        for &(v, w) in &a[u] {
            t.read();
            if d[v].is_infinite() {
                d[v] = d[u] + w;
                st.push(v);
            }
        }
    }
    let f = (0..a.len()).max_by(|&x, &y| d[x].total_cmp(&d[y])).unwrap_or(0);
    (f, d)
}

fn tree_diameter(i: &Input, t: &mut Tracer) -> Res {
    let i = tree_input(i);
    let a = tree_of(&i)?;
    let (u, d1) = far(&a, 0, t);
    gf(t, || format!("farthest from 0 is {u}"), &d1, &[u], &[], &[]);
    let (v, d2) = far(&a, u, t);
    gf(t, || format!("farthest from {u} is {v}"), &d2, &[u, v], &[], &[]);
    Ok(obj! { "diameter" => d2[v], "ends" => idx_json(&[u, v]) })
}

fn lca(i: &Input, t: &mut Tracer) -> Res {
    // Binary lifting; answers LCA(n−1, n−2) and depth of every node from root 0.
    let i = tree_input(i);
    let a = tree_of(&i)?;
    let n = a.len();
    let lg = (usize::BITS - n.leading_zeros()) as usize + 1;
    let mut up = vec![vec![0usize; n]; lg];
    let mut depth = vec![0usize; n];
    let mut st = vec![0];
    let mut seen = vec![false; n];
    seen[0] = true;
    while let Some(u) = st.pop() {
        for &(v, _) in &a[u] {
            if !seen[v] {
                seen[v] = true;
                up[0][v] = u;
                depth[v] = depth[u] + 1;
                st.push(v);
            }
        }
    }
    for k in 1..lg {
        for v in 0..n {
            t.op(1);
            up[k][v] = up[k - 1][up[k - 1][v]];
        }
    }
    let query = |mut x: usize, mut y: usize, t: &mut Tracer| {
        if depth[x] < depth[y] {
            std::mem::swap(&mut x, &mut y);
        }
        for k in (0..lg).rev() {
            t.op(1);
            if depth[x] >= depth[y] + (1 << k) {
                x = up[k][x];
            }
        }
        if x == y {
            return x;
        }
        for k in (0..lg).rev() {
            t.op(1);
            if up[k][x] != up[k][y] {
                x = up[k][x];
                y = up[k][y];
            }
        }
        up[0][x]
    };
    let (x, y) = (n - 1, n.saturating_sub(2));
    let l = query(x, y, t);
    gf(t, || format!("lowest common ancestor of {x} and {y} is {l}"), &depth.iter().map(|&d| d as f64).collect::<Vec<_>>(), &[x, y, l], &[], &[l]);
    Ok(obj! { "lca" => l, "of" => idx_json(&[x, y]), "depth" => idx_json(&depth) })
}

fn prufer(i: &Input, t: &mut Tracer) -> Res {
    // Tree → Prüfer code → tree again.
    let i = tree_input(i);
    let a = tree_of(&i)?;
    let n = a.len();
    if n < 2 {
        return Err("needs two nodes".into());
    }
    let mut deg: Vec<usize> = a.iter().map(Vec::len).collect();
    let mut removed = vec![false; n];
    let mut code = Vec::new();
    for _ in 0..n.saturating_sub(2) {
        let leaf = (0..n).find(|&v| !removed[v] && deg[v] == 1).unwrap();
        t.op(n as u64);
        let p = a[leaf].iter().map(|x| x.0).find(|&v| !removed[v]).unwrap();
        code.push(p);
        removed[leaf] = true;
        deg[p] -= 1;
        gf(t, || format!("remove leaf {leaf}, write its neighbour {p}"), &deg.iter().map(|&d| d as f64).collect::<Vec<_>>(), &[leaf, p], &[], &(0..n).filter(|&v| removed[v]).collect::<Vec<_>>());
    }
    // Decode.
    let mut deg2 = vec![1usize; n];
    for &c in &code {
        deg2[c] += 1;
    }
    let mut edges = Vec::new();
    for &c in &code {
        let leaf = (0..n).find(|&v| deg2[v] == 1).unwrap();
        edges.push((leaf.min(c), leaf.max(c)));
        deg2[leaf] -= 1;
        deg2[c] -= 1;
    }
    let rest: Vec<usize> = (0..n).filter(|&v| deg2[v] == 1).collect();
    edges.push((rest[0].min(rest[1]), rest[0].max(rest[1])));
    edges.sort();
    let mut orig: Vec<(usize, usize)> = i.graph.edges.iter().map(|e| (e.0.min(e.1), e.0.max(e.1))).collect();
    orig.sort();
    Ok(obj! { "code" => idx_json(&code), "decodes_back" => edges == orig })
}

fn hamiltonian(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    if n > 20 {
        return Err("backtracking is limited to 20 nodes".into());
    }
    let m = simple_adj(i);
    let mut path = vec![0];
    let mut used = vec![false; n];
    used[0] = true;
    fn go(m: &[Vec<bool>], path: &mut Vec<usize>, used: &mut [bool], t: &mut Tracer) -> bool {
        let n = m.len();
        if path.len() == n {
            return m[*path.last().unwrap()][path[0]];
        }
        let u = *path.last().unwrap();
        for v in 0..n {
            t.op(1);
            if t.over() {
                return false;
            }
            if m[u][v] && !used[v] {
                used[v] = true;
                path.push(v);
                gf(t, || format!("extend to {v}"), &vec![0.0; m.len()], path, &[], path);
                if go(m, path, used, t) {
                    return true;
                }
                path.pop();
                used[v] = false;
            }
        }
        false
    }
    let ok = n > 0 && go(&m, &mut path, &mut used, t);
    Ok(obj! { "cycle" => if ok { idx_json(&path) } else { Json::Null }, "found" => ok })
}

fn kcore(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let m = simple_adj(i);
    let mut deg: Vec<usize> = m.iter().map(|r| r.iter().filter(|&&x| x).count()).collect();
    let mut core = vec![0usize; n];
    let mut removed = vec![false; n];
    let mut k = 0;
    for _ in 0..n {
        let u = (0..n).filter(|&v| !removed[v]).min_by_key(|&v| deg[v]).unwrap();
        t.op(n as u64);
        k = k.max(deg[u]);
        core[u] = k;
        removed[u] = true;
        for v in 0..n {
            if m[u][v] && !removed[v] {
                deg[v] -= 1;
            }
        }
        gf(t, || format!("peel {u}: core {k}"), &core.iter().map(|&c| c as f64).collect::<Vec<_>>(), &[u], &[], &(0..n).filter(|&v| removed[v]).collect::<Vec<_>>());
    }
    Ok(obj! { "core" => idx_json(&core), "degeneracy" => k })
}

// ---------- grids ----------

/// A maze-like grid from the seed: 1 = wall. Start top-left, goal bottom-right.
pub fn grid_of(i: &Input) -> (usize, usize, Vec<f64>) {
    let w = (i.p("width", 0.0) as usize).max(if i.k > 0 { i.k.clamp(4, 120) } else { 16 });
    let h = (w * 2 / 3).max(4);
    let mut r = super::Rng(i.seed ^ 0x9a1d);
    let mut g: Vec<f64> = (0..w * h).map(|_| if r.f() < i.p("walls", 0.25) { 1.0 } else { 0.0 }).collect();
    g[0] = 0.0;
    g[w * h - 1] = 0.0;
    (w, h, g)
}

fn grid_search(i: &Input, t: &mut Tracer, heuristic: f64) -> Res {
    let (w, h, g) = grid_of(i);
    let n = w * h;
    let goal = n - 1;
    let hfun = |v: usize| heuristic * (((v % w) as f64 - (goal % w) as f64).abs() + ((v / w) as f64 - (goal / w) as f64).abs());
    let mut d = vec![INF; n];
    let mut prev = vec![usize::MAX; n];
    let mut closed = vec![false; n];
    d[0] = 0.0;
    let mut q = BinaryHeap::from([Q(hfun(0), 0)]);
    let mut view = g.clone();
    while let Some(Q(_, u)) = q.pop() {
        if closed[u] {
            continue;
        }
        closed[u] = true;
        view[u] = 2.0;
        t.op(1);
        t.lazy(|| format!("expand ({}, {})", u % w, u / w), || Frame::Grid { w, h, v: view.clone(), hi: vec![u] });
        if u == goal {
            break;
        }
        let (x, y) = (u % w, u / w);
        let mut nb = Vec::new();
        if x > 0 {
            nb.push(u - 1);
        }
        if x + 1 < w {
            nb.push(u + 1);
        }
        if y > 0 {
            nb.push(u - w);
        }
        if y + 1 < h {
            nb.push(u + w);
        }
        for v in nb {
            t.cmp();
            if g[v] == 0.0 && d[u] + 1.0 < d[v] {
                d[v] = d[u] + 1.0;
                prev[v] = u;
                q.push(Q(d[v] + hfun(v), v));
                if view[v] == 0.0 {
                    view[v] = 3.0;
                }
            }
        }
    }
    let mut path = Vec::new();
    if d[goal].is_finite() {
        let mut v = goal;
        while v != usize::MAX {
            path.push(v);
            view[v] = 4.0;
            v = prev[v];
        }
        path.reverse();
    }
    t.step("path", Frame::Grid { w, h, v: view, hi: path.clone() });
    Ok(obj! { "length" => if d[goal].is_finite() { Json::from(d[goal]) } else { Json::Null }, "expanded" => closed.iter().filter(|&&c| c).count() })
}

fn astar(i: &Input, t: &mut Tracer) -> Res {
    grid_search(i, t, 1.0)
}
fn grid_dijkstra(i: &Input, t: &mut Tracer) -> Res {
    grid_search(i, t, 0.0)
}
fn greedy_best_first(i: &Input, t: &mut Tracer) -> Res {
    // Heuristic weight 1000: practically pure best-first (path not guaranteed shortest).
    let mut r = grid_search(i, t, 1000.0)?;
    r.insert("note", "greedy best-first: the path found is not always the shortest");
    Ok(r)
}

fn lee(i: &Input, t: &mut Tracer) -> Res {
    // BFS wave on the grid (Lee's maze router).
    let (w, h, g) = grid_of(i);
    let n = w * h;
    let mut d = vec![-1.0; n];
    d[0] = 0.0;
    let mut q = VecDeque::from([0usize]);
    let mut view = g.clone();
    while let Some(u) = q.pop_front() {
        let (x, y) = (u % w, u / w);
        for (ok, v) in [(x > 0, u.wrapping_sub(1)), (x + 1 < w, u + 1), (y > 0, u.wrapping_sub(w)), (y + 1 < h, u + w)] {
            t.read();
            if ok && g[v] == 0.0 && d[v] < 0.0 {
                d[v] = d[u] + 1.0;
                view[v] = 2.0;
                q.push_back(v);
            }
        }
        t.lazy(|| format!("wave {}", d[u]), || Frame::Grid { w, h, v: view.clone(), hi: vec![u] });
    }
    Ok(obj! { "length" => if d[n - 1] >= 0.0 { Json::from(d[n - 1]) } else { Json::Null } })
}

pub fn entries() -> Vec<Entry> {
    use Kind::Graph as G;
    use Shape::Graph as I;
    let f = "graphs";
    let g = |id: &str, name: &str, problem: &str, time: &str, space: &str, fun| e(id, name, f, problem, G, I, time, space, fun);
    vec![
        g("bfs", "Breadth-first search", "graph traversal", "V + E", "V", bfs).about("Explores the graph in rings: first the neighbours, then their neighbours. | A FIFO queue; distances in edges from the source. | Θ(V + E); the BFS tree gives unweighted shortest paths.").refs("Moore, 1959; Zuse, 1945").related("dfs,dijkstra,bidirectional-bfs").eq(r"d(v)=\min_{(u,v)\in E}d(u)+1"),
        g("dfs", "Depth-first search", "graph traversal", "V + E", "V", dfs).about("Follows one path as far as it goes, then backs up. | An explicit stack; neighbours visited in order. | Θ(V + E); the basis of SCC, bridges, topological order.").refs("Trémaux (19th c.); Tarjan, SIAM J. Comput. 1(2), 1972").related("bfs,tarjan-scc,topological-dfs"),
        g("iddfs", "Iterative deepening DFS", "unweighted shortest paths", "V + E", "V", iddfs).worst("2^n").about("Depth-first search with a depth limit that grows by one each round. | Finds shallow nodes first like BFS with DFS memory. | O(b^d) on trees; this version keeps the path to avoid cycles (exponential on dense graphs).").refs("Korf, AI 27, 1985").related("bfs,dfs"),
        g("bidirectional-bfs", "Bidirectional BFS", "s–t distance", "V + E", "V", bidir_bfs).about("Searches from the start and the goal at once until the two frontiers meet. | Alternating layer expansion. | Visits about 2·b^{d/2} nodes instead of b^d.").refs("Pohl, 1971").related("bfs"),
        g("dijkstra", "Dijkstra's algorithm", "shortest paths", "E log V", "V", dijkstra).about("Finds the cheapest route from one place to all others when no road has negative cost. | Repeatedly settles the closest unsettled node (binary heap) and relaxes its edges. | O((V + E) log V) with a binary heap; correct for w ≥ 0.").refs("Dijkstra, Numerische Mathematik 1, 1959").related("bellman-ford,a-star,prim,spfa").eq(r"d(v)\leftarrow\min\left(d(v),\,d(u)+w(u,v)\right)"),
        g("bellman-ford", "Bellman–Ford", "shortest paths", "V E", "V", bellman_ford).about("Shortest paths that also work with negative edges, by relaxing every edge again and again. | V−1 rounds over all edges; another change means a negative cycle. | Θ(VE) worst; early exit when a round changes nothing.").refs("Bellman, 1958; Ford, 1956; Moore, 1959").related("dijkstra,spfa,johnson"),
        g("spfa", "SPFA (queue-based Bellman–Ford)", "shortest paths", "V E", "V", spfa).about("Bellman–Ford that only re-relaxes nodes whose distance changed. | FIFO queue of changed nodes. | Same O(VE) worst case, often much faster.").refs("Moore, 1959; Duan, 1994").related("bellman-ford"),
        g("zero-one-bfs", "0–1 BFS", "shortest paths (0-1 weights)", "V + E", "V", zero_one_bfs).about("Shortest paths when every edge costs 0 or 1, using a double-ended queue. | 0-edges to the front, 1-edges to the back. | Θ(V + E). Here weights above 10 count as 1, the rest as 0.").refs("CP-algorithms, 0-1 BFS").related("bfs,dijkstra"),
        g("floyd-warshall", "Floyd–Warshall", "all-pairs shortest paths", "n^3", "n^2", floyd).about("Shortest distances between every pair, by allowing one more middle stop at a time. | d[i][j] = min(d[i][j], d[i][k] + d[k][j]) for k = 0..n. | Θ(V³), handles negative edges (no negative cycles).").refs("Floyd, CACM 5(6), 1962; Warshall, JACM 9, 1962").related("johnson,warshall-closure").eq(r"d_k(i,j)=\min\left(d_{k-1}(i,j),\,d_{k-1}(i,k)+d_{k-1}(k,j)\right)"),
        g("johnson", "Johnson's algorithm", "all-pairs shortest paths", "V E log V", "V^2", johnson).about("All-pairs shortest paths for sparse graphs: reweights edges so Dijkstra can run from every node. | Potentials h from Bellman–Ford, w'(u,v) = w + h(u) − h(v) ≥ 0. | O(VE log V).").refs("Johnson, JACM 24(1), 1977").related("bellman-ford,dijkstra,floyd-warshall"),
        g("dag-shortest", "DAG shortest paths", "shortest paths (negative weights)", "V + E", "V", dag_shortest).about("Shortest paths in a graph without cycles, relaxing nodes in topological order. | Works with negative weights. | Θ(V + E).").refs("CLRS §24.2").related("kahn,bellman-ford"),
        g("dag-longest", "DAG longest path (critical path)", "longest path in a DAG", "V + E", "V", dag_longest).about("The longest chain of tasks in a project plan (critical path). | DP in topological order. | Θ(V + E); NP-hard on general graphs.").refs("Kelley & Walker, 1959 (CPM)").related("dag-shortest,kahn"),
        g("kahn", "Kahn's topological sort", "topological order", "V + E", "V", kahn).about("Orders tasks so each comes after the ones it depends on. | Repeatedly removes a node with no incoming edges. | Θ(V + E); fails exactly when there is a cycle.").refs("Kahn, CACM 5(11), 1962").related("topological-dfs").eq(""),
        g("topological-dfs", "Topological sort (DFS)", "topological order", "V + E", "V", topo_dfs).about("Orders a DAG by reversed DFS finishing times. | A grey (on-stack) neighbour means a cycle. | Θ(V + E).").refs("Tarjan, 1976").related("kahn,dfs"),
        g("kruskal", "Kruskal's MST", "minimum spanning tree", "E log E", "V", kruskal).about("Connects all places as cheaply as possible by taking the cheapest edges that do not close a loop. | Sort edges, union–find for cycle checks. | O(E log E).").refs("Kruskal, PAMS 7, 1956").related("prim,boruvka,union-find,reverse-delete").eq(r"w(T)=\min_{T\text{ spanning}}\sum_{e\in T}w(e)"),
        g("prim", "Prim's MST", "minimum spanning tree", "E log V", "V", prim).about("Grows one tree from a start node, always adding the cheapest edge leaving it. | Binary heap of crossing edges (Jarník–Prim). | O(E log V).").refs("Jarník, 1930; Prim, BSTJ 36, 1957").related("kruskal,dijkstra"),
        g("boruvka", "Borůvka's MST", "minimum spanning tree", "E log V", "V", boruvka).about("Every group picks its cheapest outside edge at once; groups merge; repeat. | At most log V rounds. | O(E log V); parallel-friendly.").refs("Borůvka, 1926").related("kruskal,prim"),
        g("reverse-delete", "Reverse-delete MST", "minimum spanning tree", "E^2", "E", reverse_delete).about("Removes the most expensive edges unless that would disconnect the graph. | Connectivity re-checked after each removal. | O(E²) here (no dynamic connectivity).").refs("Kruskal, 1956").related("kruskal"),
        g("edmonds-karp", "Edmonds–Karp max flow", "max flow", "V E^2", "E", edmonds_karp).about("Pushes as much as possible from source to sink through pipes of limited capacity. | Ford–Fulkerson with shortest (BFS) augmenting paths. Source 0, sink n−1. | O(VE²).").refs("Edmonds & Karp, JACM 19(2), 1972").related("ford-fulkerson,dinic,push-relabel").eq(r"\max|f|=\min_{(S,T)}c(S,T)"),
        g("ford-fulkerson", "Ford–Fulkerson (DFS)", "max flow", "E f", "E", ford_fulkerson).about("Max flow by any augmenting path found by DFS. | Residual capacities updated along each path. | O(E·|f|) for integer capacities.").refs("Ford & Fulkerson, Can. J. Math 8, 1956").related("edmonds-karp"),
        g("dinic", "Dinic's max flow", "max flow", "V^2 E", "E", dinic).about("Max flow in phases: BFS levels, then a blocking flow along level-increasing paths. | Current-edge pointers. | O(V²E); O(E√V) on unit graphs.").refs("Dinitz, Soviet Math. Doklady 11, 1970").related("edmonds-karp"),
        g("push-relabel", "Push–relabel max flow", "max flow", "V^2 E", "E", push_relabel).about("Floods the source and pushes excess downhill; raises nodes that are stuck. | Generic FIFO push–relabel. | O(V²E).").refs("Goldberg & Tarjan, JACM 35(4), 1988").related("dinic"),
        g("min-cost-flow", "Min-cost flow (successive shortest paths)", "min-cost flow", "F V E", "E", min_cost_flow).param("cap", 1.0, 1.0, 100.0, "capacity of every edge").about("Sends flow where it is cheapest: shortest paths by cost on the residual graph. | Bellman–Ford per augmentation; capacity from the parameter, cost = weight. | O(F·VE).").refs("Busacker & Gowen, 1960; Ahuja, Magnanti & Orlin, Network Flows").related("bellman-ford,edmonds-karp"),
        g("kuhn-matching", "Kuhn's bipartite matching", "matching", "V E", "V", kuhn).about("Pairs left items (even nodes) with right items (odd nodes) by trying to re-route earlier pairs. | Augmenting paths by DFS. | O(VE).").refs("Kuhn, 1955 (Hungarian method)").related("hopcroft-karp").eq(""),
        g("hopcroft-karp", "Hopcroft–Karp", "matching", "E sqrt V", "V", hopcroft_karp).about("Maximum bipartite matching with many shortest augmenting paths per phase. | BFS layers, then vertex-disjoint DFS augmentations. | O(E√V).").refs("Hopcroft & Karp, SIAM J. Comput. 2(4), 1973").related("kuhn-matching,dinic"),
        g("tarjan-scc", "Tarjan's SCC", "strongly connected components", "V + E", "V", tarjan_scc).about("Finds groups where every node can reach every other. | One DFS with low-links and a stack. | Θ(V + E).").refs("Tarjan, SIAM J. Comput. 1(2), 1972").related("kosaraju,dfs"),
        g("kosaraju", "Kosaraju's SCC", "strongly connected components", "V + E", "V + E", kosaraju).about("SCCs with two DFS passes: finish order on the graph, then the reversed graph. | Each tree of the second pass is a component. | Θ(V + E).").refs("Kosaraju (1978, unpublished); Sharir, 1981").related("tarjan-scc"),
        g("connected-components-dsu", "Connected components (union–find)", "connected components", "E α(V)", "V", components).about("Groups nodes that are linked, joining groups edge by edge. | Union by size + path halving. | Near-linear: O(E α(V)).").refs("Galler & Fischer, CACM 1964; Tarjan, JACM 1975").related("union-find,connected-components-bfs").eq(""),
        g("connected-components-bfs", "Connected components (BFS)", "connected components", "V + E", "V", components_bfs).about("Groups linked nodes by flooding from each unvisited node. | One BFS per component. | Θ(V + E).").refs("Hopcroft & Tarjan, CACM 16, 1973").related("bfs,connected-components-dsu"),
        g("bridges", "Bridges (Tarjan)", "bridges", "V + E", "V", bridges).about("Finds links whose removal splits the network. | DFS low-links: edge (p, u) is a bridge when low(u) > tin(p). | Θ(V + E).").refs("Tarjan, IPL 2(6), 1974").related("articulation-points"),
        g("articulation-points", "Articulation points", "cut vertices", "V + E", "V", articulation).about("Finds nodes whose removal splits the network. | low(u) ≥ tin(p) for a child u; the root needs two children. | Θ(V + E).").refs("Hopcroft & Tarjan, CACM 16(6), 1973").related("bridges"),
        g("hierholzer", "Hierholzer's Euler path", "Euler path", "E", "E", hierholzer).about("Draws a figure without lifting the pen, using every line once. | Walk until stuck, splice sub-tours. | Θ(E); exists iff 0 or 2 odd-degree nodes and the edges are connected.").refs("Hierholzer & Wiener, Math. Annalen 6, 1873").related("dfs"),
        g("bipartite-check", "Bipartite check (2-colouring)", "bipartite check", "V + E", "V", bipartite).about("Checks whether nodes can be split into two teams with every edge between teams. | BFS 2-colouring; a same-coloured edge means an odd cycle. | Θ(V + E).").refs("König, 1936").related("bfs,greedy-colouring"),
        g("cycle-detection", "Cycle detection", "cycle detection", "V + E", "V", cycle_detect).about("Does the graph contain a loop? | Union–find for undirected graphs, Kahn's order for directed ones. | Near-linear.").refs("CLRS §22").related("kahn,connected-components-dsu"),
        g("greedy-colouring", "Greedy colouring", "graph colouring", "V + E", "V", greedy_colour).about("Colours nodes one by one with the first colour their neighbours do not use. | Node order 0..n−1. | Uses at most Δ + 1 colours.").refs("Welsh & Powell, 1967").related("welsh-powell,dsatur"),
        g("welsh-powell", "Welsh–Powell colouring", "graph colouring", "V^2", "V", welsh_powell).about("Greedy colouring that starts with the busiest nodes. | Order by decreasing degree. | At most max_i min(d_i + 1, i) colours.").refs("Welsh & Powell, Computer Journal 10, 1967").related("greedy-colouring"),
        g("dsatur", "DSatur colouring", "graph colouring", "V^2", "V", dsatur).about("Colours next the node that already sees the most different colours. | Saturation degree, ties by degree. | Exact on bipartite graphs; O(V²) here.").refs("Brélaz, CACM 22(4), 1979").related("greedy-colouring"),
        g("tsp-nearest-neighbour", "TSP nearest neighbour", "travelling salesman", "n^2", "n", tsp_nn).about("A salesperson always visits the closest city not yet seen. | Distances completed by shortest paths. | Fast heuristic; can be far from optimal.").refs("Rosenkrantz, Stearns & Lewis, SIAM J. Comput. 6, 1977").related("held-karp,two-opt"),
        g("held-karp", "Held–Karp (exact TSP)", "travelling salesman", "n^2 2^n", "n 2^n", held_karp).about("The shortest round trip, exactly, by remembering the best way to cover each subset of cities. | DP over (subset, last city). | Θ(n² 2ⁿ); limited to 16 nodes.").refs("Held & Karp, J. SIAM 10, 1962; Bellman, 1962").related("tsp-nearest-neighbour,two-opt").eq(r"C(S,j)=\min_{i\in S\setminus\{j\}}C(S\setminus\{j\},i)+d(i,j)"),
        g("two-opt", "2-opt local search", "travelling salesman", "n^2", "n", two_opt).about("Improves a round trip by uncrossing pairs of edges until no swap helps. | Reverse the segment between two edges when it shortens the tour. | Local optimum; O(n²) per sweep.").refs("Croes, Operations Research 6, 1958").related("held-karp"),
        g("pagerank", "PageRank", "centrality", "k E", "V", pagerank).param("damping", 0.85, 0.0, 1.0, "probability of following a link").about("Ranks pages by how likely a random surfer is to be on them. | Power iteration with damping and dangling-node mass. | Converges geometrically with rate d.").refs("Page, Brin, Motwani & Winograd, 1999").related("power-iteration").eq(r"r=\frac{1-d}{n}\mathbf{1}+d\,P^{\top}r"),
        g("brandes-betweenness", "Brandes betweenness centrality", "centrality", "V E", "V + E", brandes).about("How often a node lies on shortest paths between others. | One BFS per source with path counts, back-propagated dependencies. | O(VE) unweighted.").refs("Brandes, J. Math. Sociology 25, 2001").related("bfs,closeness").eq(r"\delta_s(v)=\sum_{w:v\in P_s(w)}\frac{\sigma_{sv}}{\sigma_{sw}}(1+\delta_s(w))"),
        g("closeness", "Closeness centrality", "centrality", "V E log V", "V", closeness).about("How close a node is to everyone else on average (hop distances). | (n−1) / Σ distances. | One shortest-path run per node.").refs("Bavelas, 1950").related("brandes-betweenness"),
        g("triangle-count", "Triangle counting", "triangles", "n^3", "n^2", triangles).about("Counts groups of three nodes that are all linked. | Ordered triples u < v < w on the adjacency matrix. | O(n³) here; O(E^{1.5}) with degree ordering.").refs("Schank & Wagner, 2005").related("bron-kerbosch"),
        g("bron-kerbosch", "Bron–Kerbosch (maximum clique)", "maximum clique", "3^(n/3)", "n", bron_kerbosch).about("Finds the largest group where everyone knows everyone. | Recursive with pivoting over bitsets. | O(3^{n/3}) worst (Moon–Moser bound).").refs("Bron & Kerbosch, CACM 16(9), 1973; Tomita et al., 2006").related("triangle-count"),
        g("warshall-closure", "Warshall transitive closure", "reachability", "n^3", "n^2", warshall).about("Which nodes can reach which, allowing one more middle node each round. | Boolean Floyd–Warshall. | Θ(n³).").refs("Warshall, JACM 9(1), 1962").related("floyd-warshall"),
        g("stoer-wagner", "Stoer–Wagner min cut", "min cut", "n^3", "n^2", stoer_wagner).about("The cheapest set of edges whose removal splits the graph in two. | Maximum adjacency ordering phases; merge the last two. | O(n³) with arrays.").refs("Stoer & Wagner, JACM 44(4), 1997").related("karger,edmonds-karp"),
        g("karger", "Karger's randomized min cut", "min cut (edges)", "n^2 E", "V", karger).about("Contract random edges until two groups remain; repeat many times and keep the smallest cut. | Success probability ≥ 2/(n(n−1)) per trial. | Counts edges, ignores weights.").refs("Karger, SODA 1993").related("stoer-wagner"),
        g("tree-diameter", "Tree diameter (two sweeps)", "tree diameter", "n", "n", tree_diameter).about("The longest path in a tree: go to the farthest node, then the farthest from there. | Two DFS sweeps. | Θ(n). Uses the generated graph's spanning tree.").refs("Handler, 1973").related("dfs"),
        g("lca-binary-lifting", "LCA (binary lifting)", "lowest common ancestor", "n log n", "n log n", lca).about("The nearest shared ancestor of two nodes in a tree. | Jump tables up[k][v] = 2^k-th ancestor. | O(n log n) build, O(log n) query.").refs("Bender & Farach-Colton, LATIN 2000").related("tree-diameter"),
        g("prufer", "Prüfer code", "tree coding", "n^2", "n", prufer).about("Writes a labelled tree as a list of n−2 numbers, and back. | Remove the smallest leaf, write its neighbour. | O(n²) here; proves Cayley's nⁿ⁻² formula.").refs("Prüfer, 1918").related("tree-diameter"),
        g("hamiltonian-backtracking", "Hamiltonian cycle (backtracking)", "Hamiltonian cycle", "n!", "n", hamiltonian).about("Looks for a round trip visiting every node exactly once by trying and undoing steps. | Depth-first backtracking. | NP-complete; exponential.").refs("Karp, 1972").related("held-karp"),
        g("k-core", "k-core decomposition", "k-core", "n^2", "n", kcore).about("Peels away the least-connected nodes to reveal the dense core. | Repeatedly remove a minimum-degree node. | O(n²) here; O(E) with buckets (Batagelj–Zaversnik).").refs("Seidman, 1983; Batagelj & Zaversnik, 2003").related("greedy-colouring"),
        e("a-star", "A* search (grid)", f, "grid path", Kind::Grid, Shape::Params, "E log V", "V", astar).param("walls", 0.25, 0.0, 0.6, "wall density").about("Finds a short path on a map by preferring squares that look closer to the goal. | f = g + h with the Manhattan heuristic (admissible on a 4-grid). | Optimal with an admissible heuristic; expands fewer cells than Dijkstra.").refs("Hart, Nilsson & Raphael, IEEE SSC 4(2), 1968").related("dijkstra,grid-dijkstra,greedy-best-first").eq(r"f(n)=g(n)+h(n),\quad h(n)\le h^*(n)"),
        e("grid-dijkstra", "Dijkstra on a grid", f, "grid path", Kind::Grid, Shape::Params, "E log V", "V", grid_dijkstra).param("walls", 0.25, 0.0, 0.6, "wall density").about("Dijkstra's algorithm on a maze grid (A* with h = 0). | Expands in all directions evenly. | Same optimal path as A*, more cells expanded.").refs("Dijkstra, 1959").related("a-star"),
        e("greedy-best-first", "Greedy best-first search (grid)", f, "grid path (heuristic)", Kind::Grid, Shape::Params, "E log V", "V", greedy_best_first).param("walls", 0.25, 0.0, 0.6, "wall density").about("Always steps toward the square that looks closest to the goal. | Ordering by h only. | Fast, not optimal.").refs("Doran & Michie, 1966").related("a-star"),
        e("lee-maze", "Lee's algorithm (grid BFS)", f, "grid path", Kind::Grid, Shape::Params, "V", "V", lee).param("walls", 0.25, 0.0, 0.6, "wall density").about("A wave spreads from the start one step at a time until it reaches the goal. | BFS on grid cells. | Θ(cells); used for circuit-board routing.").refs("Lee, IRE Trans. EC-10, 1961").related("bfs,a-star"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Registry};
    use modeldive_core::Json;

    fn f(j: &Json, k: &str) -> Vec<Option<f64>> {
        j.get(k).and_then(Json::as_array).unwrap().iter().map(Json::as_f64).collect()
    }

    fn graphs(directed: bool) -> Vec<Input> {
        let r = Registry::load(None);
        let mut v = Vec::new();
        for (k, n) in [2usize, 3, 5, 8, 12, 20, 33].iter().enumerate() {
            let x = if directed { r.get("kahn").unwrap() } else { r.get("dijkstra").unwrap() };
            let mut i = generate(x, "random", *n, 100 + k as u64);
            i.k = k % n;
            v.push(i);
        }
        // Disconnected and with parallel edges.
        v.push(Input::graph(6, &[(0, 1, 2.0), (1, 2, 1.0), (0, 1, 5.0), (3, 4, 1.0)], directed));
        v
    }

    #[test]
    fn shortest_paths_agree() {
        let r = Registry::load(None);
        for i in graphs(false).iter().chain(graphs(true).iter()) {
            let want = f(&run(r.get("floyd-warshall").unwrap(), i, 0).out.unwrap(), "dist");
            for id in ["dijkstra", "bellman-ford", "spfa", "johnson"] {
                let got = f(&run(r.get(id).unwrap(), i, 0).out.unwrap(), "dist");
                for (a, b) in got.iter().zip(&want) {
                    assert!(match (a, b) { (Some(a), Some(b)) => (a - b).abs() < 1e-9, (None, None) => true, _ => false }, "{id}: {got:?} vs {want:?}");
                }
            }
            if i.graph.directed {
                let got = f(&run(r.get("dag-shortest").unwrap(), i, 0).out.unwrap(), "dist");
                assert_eq!(got, want);
            }
            // Unweighted: BFS = IDDFS = Dijkstra on unit weights.
            let mut u = i.clone();
            u.graph.edges.iter_mut().for_each(|e| e.2 = 1.0);
            let want = f(&run(r.get("dijkstra").unwrap(), &u, 0).out.unwrap(), "dist");
            assert_eq!(f(&run(r.get("bfs").unwrap(), &u, 0).out.unwrap(), "dist"), want);
            assert_eq!(f(&run(r.get("iddfs").unwrap(), &u, 0).out.unwrap(), "dist"), want);
            if u.graph.directed {
                continue;
            }
            let b = run(r.get("bidirectional-bfs").unwrap(), &u, 0).out.unwrap();
            let goal = u.graph.n - 1;
            let d0 = f(&run(r.get("dijkstra").unwrap(), &u, 0).out.unwrap(), "dist")[goal];
            assert_eq!(b.get("distance").and_then(Json::as_f64), d0);
        }
        // Negative edges and a negative cycle.
        let i = Input::graph(4, &[(0, 1, 4.0), (0, 2, 5.0), (2, 1, -3.0), (1, 3, 1.0)], true);
        assert_eq!(f(&run(r.get("bellman-ford").unwrap(), &i, 0).out.unwrap(), "dist"), vec![Some(0.0), Some(2.0), Some(5.0), Some(3.0)]);
        let i = Input::graph(3, &[(0, 1, 1.0), (1, 2, -2.0), (2, 1, 1.0)], true);
        assert_eq!(run(r.get("bellman-ford").unwrap(), &i, 0).out.unwrap().get("negative_cycle").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("spfa").unwrap(), &i, 0).out.unwrap().get("negative_cycle").and_then(Json::as_bool), Some(true));
    }

    #[test]
    fn spanning_trees_flows_matchings_agree() {
        let r = Registry::load(None);
        for i in graphs(false) {
            let w = run(r.get("kruskal").unwrap(), &i, 0).out.unwrap().get("weight").and_then(Json::as_f64).unwrap();
            for id in ["prim", "boruvka", "reverse-delete"] {
                assert_eq!(run(r.get(id).unwrap(), &i, 0).out.unwrap().get("weight").and_then(Json::as_f64), Some(w), "{id}");
            }
            let fl = run(r.get("edmonds-karp").unwrap(), &i, 0).out.unwrap().get("flow").and_then(Json::as_f64).unwrap();
            for id in ["ford-fulkerson", "dinic", "push-relabel"] {
                let g = run(r.get(id).unwrap(), &i, 0).out.unwrap().get("flow").and_then(Json::as_f64).unwrap();
                assert!((g - fl).abs() < 1e-9, "{id} {g} vs {fl}");
            }
            // Max flow = min cut for the source/sink pair; Stoer–Wagner is the global minimum.
            if i.graph.n >= 2 {
                let sw = run(r.get("stoer-wagner").unwrap(), &i, 0).out.unwrap().get("min_cut").and_then(Json::as_f64).unwrap();
                assert!(sw <= fl + 1e-9);
                if i.graph.n <= 12 {
                    // Brute force the global min cut.
                    let n = i.graph.n;
                    let mut best = f64::INFINITY;
                    for m in 1..(1u32 << n) - 1 {
                        let c: f64 = i.graph.edges.iter().filter(|e| (m >> e.0 & 1) != (m >> e.1 & 1)).map(|e| e.2).sum();
                        best = best.min(c);
                    }
                    assert!((sw - best).abs() < 1e-9, "stoer-wagner {sw} vs {best}");
                }
            }
            let m = run(r.get("kuhn-matching").unwrap(), &i, 0).out.unwrap().get("size").and_then(Json::as_i64);
            assert_eq!(run(r.get("hopcroft-karp").unwrap(), &i, 0).out.unwrap().get("size").and_then(Json::as_i64), m);
        }
        // CLRS flow network: 23.
        let i = Input::graph(6, &[(0, 1, 16.0), (0, 2, 13.0), (1, 2, 10.0), (2, 1, 4.0), (1, 3, 12.0), (3, 2, 9.0), (2, 4, 14.0), (4, 3, 7.0), (3, 5, 20.0), (4, 5, 4.0)], true);
        for id in ["edmonds-karp", "ford-fulkerson", "dinic", "push-relabel"] {
            assert_eq!(run(r.get(id).unwrap(), &i, 0).out.unwrap().get("flow").and_then(Json::as_f64), Some(23.0), "{id}");
        }
        let mc = run(r.get("min-cost-flow").unwrap(), &Input::graph(4, &[(0, 1, 1.0), (0, 2, 2.0), (1, 3, 1.0), (2, 3, 1.0), (1, 2, 1.0)], true), 0).out.unwrap();
        assert_eq!((mc.get("flow").and_then(Json::as_f64), mc.get("cost").and_then(Json::as_f64)), (Some(2.0), Some(5.0)));
    }

    #[test]
    fn orders_components_cuts() {
        let r = Registry::load(None);
        for i in graphs(true) {
            for id in ["kahn", "topological-dfs"] {
                let o: Vec<usize> = run(r.get(id).unwrap(), &i, 0).out.unwrap().get("order").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
                let pos: Vec<usize> = (0..i.graph.n).map(|v| o.iter().position(|&x| x == v).unwrap()).collect();
                assert!(i.graph.edges.iter().all(|e| pos[e.0] < pos[e.1]), "{id}");
            }
            let mut s = i.clone();
            if s.graph.n > 2 {
                s.graph.edges.push((s.graph.n - 1, 0, 1.0));
                s.graph.edges.push((2, 1, 1.0));
            }
            let a = run(r.get("tarjan-scc").unwrap(), &s, 0).out.unwrap();
            let b = run(r.get("kosaraju").unwrap(), &s, 0).out.unwrap();
            assert_eq!(a.get("count"), b.get("count"));
            // Same partition: reachability both ways.
            let ca: Vec<i64> = a.get("component").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let n = s.graph.n;
            let reach = |from: usize| {
                let mut seen = vec![false; n];
                let mut st = vec![from];
                seen[from] = true;
                let adj = s.graph.adj();
                while let Some(u) = st.pop() {
                    for &(v, _, _) in &adj[u] {
                        if !seen[v] {
                            seen[v] = true;
                            st.push(v);
                        }
                    }
                }
                seen
            };
            let rs: Vec<Vec<bool>> = (0..n).map(reach).collect();
            for x in 0..n {
                for y in 0..n {
                    assert_eq!(ca[x] == ca[y], rs[x][y] && rs[y][x]);
                }
            }
        }
        for i in graphs(false) {
            let a = run(r.get("connected-components-dsu").unwrap(), &i, 0).out.unwrap();
            assert_eq!(a.get("count"), run(r.get("connected-components-bfs").unwrap(), &i, 0).out.unwrap().get("count"));
            // Bridges and articulation points against brute force.
            let n = i.graph.n;
            let count = |edges: &[(usize, usize, f64)], skip_node: Option<usize>| {
                let mut d = super::Dsu::new(n);
                let mut c = n - skip_node.is_some() as usize;
                for e in edges {
                    if Some(e.0) == skip_node || Some(e.1) == skip_node {
                        continue;
                    }
                    if d.union(e.0, e.1) {
                        c -= 1;
                    }
                }
                c
            };
            let base = count(&i.graph.edges, None);
            let br: Vec<i64> = run(r.get("bridges").unwrap(), &i, 0).out.unwrap().get("bridges").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let want: Vec<i64> = (0..i.graph.edges.len()).filter(|&k| { let mut e = i.graph.edges.clone(); e.remove(k); count(&e, None) > base }).map(|k| k as i64).collect();
            assert_eq!(br, want);
            let ap: Vec<i64> = run(r.get("articulation-points").unwrap(), &i, 0).out.unwrap().get("points").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let want: Vec<i64> = (0..n).filter(|&v| { let isolated = !i.graph.edges.iter().any(|e| (e.0 == v) != (e.1 == v)); !isolated && count(&i.graph.edges, Some(v)) > base }).map(|v| v as i64).collect();
            assert_eq!(ap, want, "{:?}", i.graph);
            // Colourings are proper.
            for id in ["greedy-colouring", "welsh-powell", "dsatur"] {
                let c = f(&run(r.get(id).unwrap(), &i, 0).out.unwrap(), "colour");
                assert!(i.graph.edges.iter().all(|e| e.0 == e.1 || c[e.0] != c[e.1]), "{id}");
            }
        }
    }

    #[test]
    fn tours_and_centrality() {
        let r = Registry::load(None);
        for n in [3usize, 4, 6, 8] {
            let i = generate(r.get("held-karp").unwrap(), "random", n, n as u64);
            let hk = run(r.get("held-karp").unwrap(), &i, 0).out.unwrap().get("length").and_then(Json::as_f64).unwrap();
            // Brute force over permutations of 1..n.
            let m = super::metric(&i, &mut super::Tracer::quiet());
            let mut p: Vec<usize> = (1..n).collect();
            let mut best = f64::INFINITY;
            fn perms(k: usize, p: &mut Vec<usize>, m: &[Vec<f64>], best: &mut f64) {
                if k == p.len() {
                    let mut t = vec![0];
                    t.extend(p.iter());
                    *best = best.min(super::tour_len(m, &t));
                    return;
                }
                for j in k..p.len() {
                    p.swap(k, j);
                    perms(k + 1, p, m, best);
                    p.swap(k, j);
                }
            }
            perms(0, &mut p, &m, &mut best);
            assert!((hk - best).abs() < 1e-9);
            for id in ["tsp-nearest-neighbour", "two-opt"] {
                let o = run(r.get(id).unwrap(), &i, 0).out.unwrap();
                assert!(o.get("length").and_then(Json::as_f64).unwrap() >= best - 1e-9);
                let mut t: Vec<i64> = o.get("tour").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                t.sort();
                assert_eq!(t, (0..n as i64).collect::<Vec<_>>());
            }
        }
        // Star graph: centre has all the betweenness.
        let star = Input::graph(5, &[(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0)], false);
        let b = f(&run(r.get("brandes-betweenness").unwrap(), &star, 0).out.unwrap(), "betweenness");
        assert_eq!(b, vec![Some(6.0), Some(0.0), Some(0.0), Some(0.0), Some(0.0)]);
        let pr = f(&run(r.get("pagerank").unwrap(), &star, 0).out.unwrap(), "rank");
        assert!((pr.iter().map(|x| x.unwrap()).sum::<f64>() - 1.0).abs() < 1e-9 && pr[0] > pr[1]);
        let k4 = Input::graph(5, &[(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0), (3, 4, 1.0)], false);
        assert_eq!(run(r.get("triangle-count").unwrap(), &k4, 0).out.unwrap().get("triangles").and_then(Json::as_i64), Some(4));
        assert_eq!(run(r.get("bron-kerbosch").unwrap(), &k4, 0).out.unwrap().get("size").and_then(Json::as_i64), Some(4));
        assert_eq!(run(r.get("k-core").unwrap(), &k4, 0).out.unwrap().get("degeneracy").and_then(Json::as_i64), Some(3));
        let path = Input::graph(4, &[(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0)], false);
        assert_eq!(run(r.get("tree-diameter").unwrap(), &path, 0).out.unwrap().get("diameter").and_then(Json::as_f64), Some(6.0));
        assert_eq!(run(r.get("lca-binary-lifting").unwrap(), &path, 0).out.unwrap().get("lca").and_then(Json::as_i64), Some(2));
        assert_eq!(run(r.get("prufer").unwrap(), &path, 0).out.unwrap().get("decodes_back").and_then(Json::as_bool), Some(true));
        let sq = Input::graph(4, &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)], false);
        assert_eq!(run(r.get("hamiltonian-backtracking").unwrap(), &sq, 0).out.unwrap().get("found").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("hierholzer").unwrap(), &sq, 0).out.unwrap().get("path").and_then(Json::as_array).map(|a| a.len()), Some(5));
        assert_eq!(run(r.get("bipartite-check").unwrap(), &sq, 0).out.unwrap().get("bipartite").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("cycle-detection").unwrap(), &sq, 0).out.unwrap().get("cycle").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("warshall-closure").unwrap(), &path, 0).out.unwrap().get("reachable_pairs").and_then(Json::as_i64), Some(16));
        // Grid searches: A* and Dijkstra and Lee agree on the length.
        for seed in 0..10 {
            let mut i = Input { seed, ..Default::default() };
            i.params.push(("walls".into(), 0.25));
            let a = run(r.get("a-star").unwrap(), &i, 0).out.unwrap();
            let d = run(r.get("grid-dijkstra").unwrap(), &i, 0).out.unwrap();
            let l = run(r.get("lee-maze").unwrap(), &i, 0).out.unwrap();
            assert_eq!(a.get("length"), d.get("length"));
            assert_eq!(a.get("length").and_then(Json::as_f64), l.get("length").and_then(Json::as_f64));
            assert!(a.get("expanded").and_then(Json::as_i64) <= d.get("expanded").and_then(Json::as_i64));
        }
    }
}
